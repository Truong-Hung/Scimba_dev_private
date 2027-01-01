"""Least-squares solvers for collocation schemes, square or overdetermined.

Two strategies, chosen like the Galerkin ones: :class:`LinearLeastSquares` for
a residual affine in the coefficients (one factorisation, reused by the
adjoint), and
:class:`GaussNewton` otherwise (rectangular steps in the least-squares sense,
square ones by ``square_solver``). Optional Tikhonov term on the coefficients.
Differentiable through the implicit function theorem.
"""

import functools
from dataclasses import dataclass
from typing import Any

import scimba
from scimba_jax.linear_approximation.solvers.base import make_report
from scimba_jax.linear_approximation.solvers.krylov import linear_solve
from scimba_jax.nonlinear_approximation.optimizers.optimizers import GRAM_SOLVERS

# --- Strategies ----------------------------------------------------------------


@dataclass(frozen=True)
class GaussNewton:
    """Gauss-Newton: least-squares Newton steps, exact Newton on a square system.

    Args:
        max_iter: Number of iterations (a cap).
        tol: Stop as soon as the step norm is below ``tol``.
        square_solver: Key of :data:`GRAM_SOLVERS` (``"lu"``, ``"qr"``,
            ``"cholesky"``) for a square unregularized step.
    """

    max_iter: int = 2
    tol: float = 1e-14
    square_solver: str = "lu"


@dataclass(frozen=True)
class LinearLeastSquares:
    """One least-squares solve, for a residual affine in the coefficients.

    The Jacobian is factorised once (SVD, or QR with a ridge term) and the
    factors are reused by the adjoint.

    Args:
        tol: Threshold on ``||F||`` used for ``report.converged`` (stops nothing).
    """

    tol: float = 1e-10


# --- Shared adjoint pieces -------------------------------------------------------


def _truncated_inverse_gram(
    s: scimba.xp.ndarray, vt: scimba.xp.ndarray, g: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``(J^T J)^+ g = V S^-2 V^T g``, singular values below sqrt(eps) truncated."""
    rcond = scimba.xp.sqrt(scimba.xp.finfo(s.dtype).eps)
    s_inv2 = scimba.xp.where(s > rcond * s[0], 1.0 / s**2, 0.0)
    return vt.T @ (s_inv2 * (vt @ g))


def _curvature_term(
    assembly_fn: Any,
    scheme_pytree: Any,
    dofsl_sol: scimba.xp.ndarray,
    res_val: scimba.xp.ndarray,
    mu: scimba.xp.ndarray,
) -> Any:
    """Term 2 of the exact adjoint: VJP of ``theta -> J(theta, u*) mu`` at ``r*``."""
    u_sol = scimba.lax.stop_gradient(dofsl_sol)
    direction = mu.reshape(dofsl_sol.shape)

    def operator_times_mu(sp):
        _, j_mu = scimba.jvp(lambda u: assembly_fn(sp, u), (u_sol,), (direction,))
        return j_mu

    _, vjp_fn_mu = scimba.vjp(operator_times_mu, scheme_pytree)
    (g_term2,) = vjp_fn_mu(-res_val)
    return g_term2


# --- Linear least squares with custom VJP ---------------------------------------


def _linear_solve_raw(
    scheme_pytree: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    matrix_regularization: float,
    tol: float,
) -> tuple[scimba.xp.ndarray, Any, tuple]:
    """One factorised solve; returns ``(dofsl, report, factors)``."""
    u0 = dofsl_init.reshape(-1)
    n = scimba.xp.size(u0)
    f_0 = assembly_fn(scheme_pytree, dofsl_init).reshape(-1)
    j = jacobian_fn(scheme_pytree, dofsl_init).reshape(f_0.shape[0], n)
    if matrix_regularization > 0.0:
        # The regularized Gauss-Newton step, solved once.
        sqrt_reg = scimba.xp.sqrt(matrix_regularization)
        j_aug = scimba.xp.concatenate([j, sqrt_reg * scimba.xp.eye(n)], axis=0)
        f_aug = scimba.xp.concatenate([f_0, sqrt_reg * u0], axis=0)
        q, r = scimba.xp.linalg.qr(j_aug, mode="reduced")
        delta = scimba.scipy.linalg.solve_triangular(r, -(q.T @ f_aug), lower=False)
        factors = (j, r)
    else:
        u, s, vt = scimba.xp.linalg.svd(j, full_matrices=False)
        # Same truncation as scimba.xp.linalg.lstsq.
        mask = (s > 0) & (s >= scimba.xp.finfo(s.dtype).eps * max(j.shape) * s[0])
        s_inv = scimba.xp.where(mask, 1.0 / scimba.xp.where(mask, s, 1.0), 0.0)
        delta = -vt.T @ (s_inv * (u.T @ f_0))
        factors = (u, s, s_inv, vt)
    residual = scimba.xp.linalg.norm(f_0 + j @ delta)
    dofsl = (u0 + delta).reshape(dofsl_init.shape)
    return dofsl, make_report(1, residual, tol), factors


@functools.partial(scimba.custom_vjp, nondiff_argnums=(1, 2, 4, 5, 6))
def _linear_solve_impl(
    scheme_pytree: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    matrix_regularization: float,
    tol: float,
    _gauss_newton_adjoint: bool,
) -> tuple[scimba.xp.ndarray, Any]:
    """Linear least-squares solve, the ``custom_vjp`` primitive."""
    dofsl, report, _ = _linear_solve_raw(
        scheme_pytree,
        assembly_fn,
        jacobian_fn,
        dofsl_init,
        matrix_regularization,
        tol,
    )
    return dofsl, report


def _linear_solve_fwd(
    scheme_pytree: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    matrix_regularization: float,
    tol: float,
    gauss_newton_adjoint: bool,
) -> tuple[Any, tuple]:
    """Forward pass: solve and stash the SVD for the backward."""
    dofsl, report, factors = _linear_solve_raw(
        scheme_pytree,
        assembly_fn,
        jacobian_fn,
        dofsl_init,
        matrix_regularization,
        tol,
    )
    return (dofsl, report), (scheme_pytree, dofsl, factors)


def _linear_solve_bwd(
    assembly_fn: Any,
    jacobian_fn: Any,
    matrix_regularization: float,
    tol: float,
    gauss_newton_adjoint: bool,
    res: tuple,
    g: tuple,
) -> tuple[Any, Any]:
    """Backward pass: the Gauss-Newton or exact adjoint, from the stashed factors."""
    scheme_pytree, dofsl_sol, factors = res
    g, _ = g  # the report carries no gradient
    g_flat = g.reshape(-1)
    regularized = matrix_regularization > 0.0

    # lam = -J mu, mu = (J^T J + reg I)^+ g.
    if regularized:
        j, r = factors
        y = scimba.scipy.linalg.solve_triangular(r.T, g_flat, lower=True)
        mu = scimba.scipy.linalg.solve_triangular(r, y, lower=False)
        lam_gn = -(j @ mu)
    else:
        u, s, s_inv, vt = factors
        lam_gn = -(u @ (s_inv * (vt @ g_flat)))
    res_val, vjp_fn = scimba.vjp(lambda sp: assembly_fn(sp, dofsl_sol), scheme_pytree)
    (g_term1,) = vjp_fn(lam_gn.reshape(res_val.shape))

    exact_fit = scimba.xp.size(res_val) == scimba.xp.size(dofsl_sol) and not regularized
    if gauss_newton_adjoint or exact_fit:
        return g_term1, scimba.xp.zeros_like(dofsl_sol)

    if not regularized:
        mu = _truncated_inverse_gram(s, vt, g_flat)
    g_term2 = _curvature_term(assembly_fn, scheme_pytree, dofsl_sol, res_val, mu)
    g_scheme = scimba.tree_util.tree_map(lambda a, b: a + b, g_term1, g_term2)
    return g_scheme, scimba.xp.zeros_like(dofsl_sol)


_linear_solve_impl.defvjp(_linear_solve_fwd, _linear_solve_bwd)


# --- Newton solver with custom VJP (implicit differentiation) -----------------


def _solve_step(
    j_k: scimba.xp.ndarray,
    f_k: scimba.xp.ndarray,
    n_dofsl: int,
    dofsl_flat: scimba.xp.ndarray,
    solve_square: Any,
    matrix_regularization: float,
) -> scimba.xp.ndarray:
    """Solve one step ``J delta = -f_k``, optionally Tikhonov-regularized."""
    n_residuals = f_k.shape[0]
    if matrix_regularization > 0.0:
        # QR of the augmented system [J; sqrt_reg I] delta = -[f_k; sqrt_reg dofsl].
        sqrt_reg = scimba.xp.sqrt(matrix_regularization)
        j_aug = scimba.xp.concatenate([j_k, sqrt_reg * scimba.xp.eye(n_dofsl)], axis=0)
        f_aug = scimba.xp.concatenate([f_k, sqrt_reg * dofsl_flat], axis=0)
        q, r = scimba.xp.linalg.qr(j_aug, mode="reduced")
        return scimba.scipy.linalg.solve_triangular(r, -(q.T @ f_aug), lower=False)
    if n_residuals == n_dofsl:
        return solve_square(j_k, -f_k)
    delta, _, _, _ = scimba.xp.linalg.lstsq(j_k, -f_k)
    return delta


def _newton_solve_raw(
    scheme_pytree: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    max_iter: int,
    tol: float,
    square_solver: Any,
    matrix_regularization: float,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """Newton-Raphson forward loop (square, least-squares, or ridge-regularized)."""
    n_dofsl = scimba.xp.size(dofsl_init)
    solve_square = GRAM_SOLVERS[square_solver]

    def newton_step(dofsl):
        f_k = assembly_fn(scheme_pytree, dofsl).reshape(-1)
        j_k = jacobian_fn(scheme_pytree, dofsl)
        j_k = j_k.reshape(f_k.shape[0], n_dofsl)
        delta = _solve_step(
            j_k, f_k, n_dofsl, dofsl.reshape(-1), solve_square, matrix_regularization
        )
        return (dofsl.reshape(-1) + delta).reshape(dofsl_init.shape), delta

    def cond(state):
        _, step_norm, k = state
        return (step_norm > tol) & (k < max_iter)

    def body(state):
        dofsl, _, k = state
        dofsl_new, delta = newton_step(dofsl)
        return dofsl_new, scimba.xp.linalg.norm(delta), k + 1

    # Test on the step: a least-squares residual need not vanish.
    dofsl, step_norm, k = scimba.lax.while_loop(
        cond, body, (dofsl_init, scimba.xp.inf, scimba.xp.zeros((), dtype=int))
    )
    return dofsl, k, step_norm


@functools.partial(scimba.custom_vjp, nondiff_argnums=(1, 2, 4, 5, 6, 7, 8))
def _newton_solve_impl(
    scheme_pytree: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    max_iter: int,
    tol: float,
    square_solver: Any,
    matrix_regularization: float,
    _gauss_newton_adjoint: bool,
) -> tuple[scimba.xp.ndarray, Any]:
    """Newton-Raphson forward solve, the ``custom_vjp`` primitive."""
    dofsl, n_iter, step_norm = _newton_solve_raw(
        scheme_pytree,
        assembly_fn,
        jacobian_fn,
        dofsl_init,
        max_iter,
        tol,
        square_solver,
        matrix_regularization,
    )
    return dofsl, make_report(n_iter, step_norm, tol)


def _newton_solve_fwd(
    scheme_pytree: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    max_iter: int,
    tol: float,
    square_solver: Any,
    matrix_regularization: float,
    gauss_newton_adjoint: bool,
) -> tuple[Any, tuple[Any, scimba.xp.ndarray]]:
    """Forward pass: run the solve and stash the residuals for the backward."""
    result = _newton_solve_impl(
        scheme_pytree,
        assembly_fn,
        jacobian_fn,
        dofsl_init,
        max_iter,
        tol,
        square_solver,
        matrix_regularization,
        gauss_newton_adjoint,
    )
    dofsl_sol, _ = result
    return result, (scheme_pytree, dofsl_sol)


def _newton_solve_bwd(
    assembly_fn: Any,
    jacobian_fn: Any,
    max_iter: int,
    tol: float,
    square_solver: Any,
    matrix_regularization: float,
    gauss_newton_adjoint: bool,
    res: tuple[Any, scimba.xp.ndarray],
    g: scimba.xp.ndarray,
) -> tuple[Any, Any]:
    """Backward pass: implicit derivative of the least-squares solution."""
    scheme_pytree, dofsl_sol = res
    g, _ = g  # the report carries no gradient
    n = scimba.xp.size(dofsl_sol)
    solve_square = GRAM_SOLVERS[square_solver]

    j_u = jacobian_fn(scheme_pytree, dofsl_sol)
    n_residuals = j_u.shape[0] // n if len(j_u.shape) == 1 else j_u.shape[0]
    j_u = j_u.reshape(n_residuals, n)
    is_square = n_residuals == n
    is_regularized = matrix_regularization > 0.0
    # r* = 0 only for an unregularized square solve.
    exact_fit = is_square and not is_regularized

    if is_regularized:
        # mu from the QR of [J; sqrt(reg) I], reused for both terms.
        j_aug = scimba.xp.concatenate(
            [j_u, scimba.xp.sqrt(matrix_regularization) * scimba.xp.eye(n)], axis=0
        )
        _, r_qr = scimba.xp.linalg.qr(j_aug, mode="reduced")
        y = scimba.scipy.linalg.solve_triangular(r_qr.T, g.reshape(-1), lower=True)
        mu = scimba.scipy.linalg.solve_triangular(r_qr, y, lower=False)
        lam_gn = -(j_u @ mu)
    else:
        # J mu as the min-norm solution of J^T x = -g, never through mu.
        mu = None  # computed lazily below only if Term2 is actually needed
        if is_square:
            lam_gn = solve_square(j_u.T, -g.reshape(-1))
        else:
            lam_gn, *_ = scimba.xp.linalg.lstsq(j_u.T, -g.reshape(-1))

    res_val, vjp_fn = scimba.vjp(lambda sp: assembly_fn(sp, dofsl_sol), scheme_pytree)
    (g_term1,) = vjp_fn(lam_gn.reshape(res_val.shape))

    if gauss_newton_adjoint or exact_fit:
        return g_term1, scimba.xp.zeros_like(dofsl_sol)

    if mu is None:
        _, s_svd, vt_svd = scimba.xp.linalg.svd(j_u, full_matrices=False)
        mu = _truncated_inverse_gram(s_svd, vt_svd, g.reshape(-1))

    g_term2 = _curvature_term(assembly_fn, scheme_pytree, dofsl_sol, res_val, mu)
    g_scheme = scimba.tree_util.tree_map(lambda a, b: a + b, g_term1, g_term2)

    return g_scheme, scimba.xp.zeros_like(dofsl_sol)


_newton_solve_impl.defvjp(_newton_solve_fwd, _newton_solve_bwd)


def newton_solve(
    scheme_pytree: Any,
    assembly_fn: Any,
    jacobian_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    solver: GaussNewton | LinearLeastSquares | None = None,
    matrix_regularization: float = 0.0,
    gauss_newton_adjoint: bool = True,
    danskin: bool = False,
    **newton_kwargs: Any,
) -> tuple[scimba.xp.ndarray, Any]:
    """Least-squares solve with custom VJP, square, rectangular or ridge-regularized.

    Args:
        scheme_pytree: Pytree with the differentiable parameters.
        assembly_fn: ``(scheme, dofsl) -> residual``.
        jacobian_fn: ``(scheme, dofsl) -> Jacobian``.
        dofsl_init: Initial coefficient array.
        solver: :class:`LinearLeastSquares` (residual affine in ``dofsl``) or
            :class:`GaussNewton`; exclusive with ``**newton_kwargs``.
        matrix_regularization: Tikhonov weight on the coefficients; ``0.0``
            disables it.
        gauss_newton_adjoint: If True (default), drop the curvature term of the
            exact adjoint (exact when the fit is exact).
        danskin: If True, return ``stop_gradient(dofsl)``. Valid only when the
            downstream loss is exactly ``||assembly_fn||^2`` (plus the same
            ridge term) at these points and weights; not checked.
        **newton_kwargs: Settings of the default :class:`GaussNewton`.

    Returns:
        ``(dofsl, report)``: the coefficients and a
        :class:`~scimba_jax.linear_approximation.solvers.base.SolveReport`,
        whose ``residual`` is the last step norm (Gauss-Newton) or ``||F||``
        (linear).

    Raises:
        TypeError: If ``**newton_kwargs`` is passed alongside ``solver``.
    """
    if solver is None:
        solver = GaussNewton(**newton_kwargs)
    elif newton_kwargs:
        raise TypeError(
            "pass the iteration settings to the solver itself, not to "
            f"newton_solve(): got {sorted(newton_kwargs)} alongside "
            f"solver={type(solver).__name__}(...)"
        )

    if isinstance(solver, LinearLeastSquares):
        if danskin:
            dofsl_sol, report, _ = _linear_solve_raw(
                scheme_pytree,
                assembly_fn,
                jacobian_fn,
                dofsl_init,
                matrix_regularization,
                solver.tol,
            )
            return scimba.lax.stop_gradient(dofsl_sol), report
        return _linear_solve_impl(
            scheme_pytree,
            assembly_fn,
            jacobian_fn,
            dofsl_init,
            matrix_regularization,
            solver.tol,
            gauss_newton_adjoint,
        )

    if danskin:
        dofsl_sol, n_iter, step_norm = _newton_solve_raw(
            scheme_pytree,
            assembly_fn,
            jacobian_fn,
            dofsl_init,
            solver.max_iter,
            solver.tol,
            solver.square_solver,
            matrix_regularization,
        )
        return scimba.lax.stop_gradient(dofsl_sol), make_report(
            n_iter, step_norm, solver.tol
        )
    return _newton_solve_impl(
        scheme_pytree,
        assembly_fn,
        jacobian_fn,
        dofsl_init,
        solver.max_iter,
        solver.tol,
        solver.square_solver,
        matrix_regularization,
        gauss_newton_adjoint,
    )


# --- Matrix-free variant (forward only, non-differentiable) -------------------


def newton_solve_matrix_free(
    residual_fn: Any,
    jvp_fn: Any,
    dofsl_init: scimba.xp.ndarray,
    max_iter: int = 2,
    tol: float = 1e-14,
    cg_solver: Any = "lax",
    max_iter_linear: int | None = None,
) -> tuple[scimba.xp.ndarray, Any]:
    """Matrix-free Newton: solve ``J(u_k) delta = -F(u_k)`` by a Krylov method.

    A rectangular step needs ``cg_solver="cgls"``; plain CG needs a symmetric
    square Jacobian. The shapes are static, so a rectangular system with any
    other solver raises a ``ValueError`` naming ``"cgls"`` at trace time:
    the solver is not switched silently (``"cgls"`` squares the condition
    number and is not what a square system wants), the caller chooses.

    Args:
        residual_fn: ``dofsl -> residual`` (flat).
        jvp_fn: ``(dofsl, v) -> J(dofsl) @ v`` (flat).
        dofsl_init: Initial coefficient array.
        max_iter: Cap on the Newton iterations.
        tol: Linear-solve tolerance, and the threshold on the Newton step
            below which the iteration stops.
        cg_solver: ``"lax"``/``"jax"`` (CG, symmetric square only),
            ``"gmres"``, ``"bicgstab"`` (nonsymmetric square), ``"cgls"``
            (rectangular, or square); forwarded to :func:`linear_solve`.
        max_iter_linear: Cap for the linear solver (defaults to the problem
            size, see :func:`linear_solve`).

    Returns:
        ``(dofsl, report)``.
    """
    shape = dofsl_init.shape

    def _step(dofsl_flat):
        # The pullback costs only when called (by "cgls").
        f_k, vjp_fn_local = scimba.vjp(
            lambda d: residual_fn(d.reshape(shape)).reshape(-1), dofsl_flat
        )
        if f_k.shape != dofsl_flat.shape and cg_solver != "cgls":
            raise ValueError(
                f"newton_solve_matrix_free: {f_k.shape[0]} residuals for "
                f"{dofsl_flat.shape[0]} unknowns is a rectangular system, which "
                f"cg_solver={cg_solver!r} would solve wrongly; pass "
                "cg_solver='cgls'."
            )
        delta, n_lin, _res_norm = linear_solve(
            cg_solver,
            lambda v: jvp_fn(dofsl_flat.reshape(shape), v),
            -f_k,
            tol,
            None,
            max_iter_linear,
            rmatvec=lambda w: vjp_fn_local(w)[0],
        )
        return dofsl_flat + delta, delta, n_lin

    def cond(state):
        _, step_norm, k, _ = state
        return (step_norm > tol) & (k < max_iter)

    def body(state):
        dofsl_flat, _, k, n_lin_total = state
        dofsl_new, delta, n_lin = _step(dofsl_flat)
        return dofsl_new, scimba.xp.linalg.norm(delta), k + 1, n_lin_total + n_lin

    dofsl, step_norm, k, n_lin = scimba.lax.while_loop(
        cond,
        body,
        (
            dofsl_init.reshape(-1),
            scimba.xp.inf,
            scimba.xp.zeros((), dtype=int),
            scimba.xp.zeros((), dtype=int),
        ),
    )
    return dofsl.reshape(dofsl_init.shape), make_report(k, step_norm, tol, n_lin)
