"""Newton strategies: one linear solve, Newton, Newton-Krylov.

They share the adjoint (see :mod:`.base`); ``max_iter`` is a cap, the loop
stops as soon as ``||F|| <= tol``.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.base import (
    AbstractNonlinearSolver,
    SolveReport,
    make_report,
)
from scimba_jax.linear_approximation.solvers.krylov import (
    linear_solve,
    preconditioner_for,
)
from scimba_jax.linear_approximation.solvers.line_search import apply_line_search
from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec


def _flat_operator(linear: Callable, shape: tuple) -> Callable:
    """``v_flat -> (J v)_flat`` from a linearisation's operator."""
    if isinstance(linear, BlockMatvec):
        return linear
    return lambda v: linear(v.reshape(shape)).reshape(-1)


#: The Krylov methods run as one compile site on torch (see NOTES.md).
SITE_KRYLOV = ("lax", "bicgstab")


def _site_operator(operator: Any) -> bool:
    """Whether ``operator`` is assembled blocks that are arrays only."""
    return isinstance(operator, BlockMatvec) and all(
        isinstance(leaf, scimba.Array)
        for leaf in scimba.tree_util.tree_leaves(operator.blocks)
    )


@scimba.torch_compile_site(static_argnames=("cg_solver", "max_iter"))
def _krylov_site(
    operator: Any,
    preconditioner: Any,
    precond_operator: Any,
    b: scimba.xp.ndarray,
    tol: Any,
    cg_solver: str,
    max_iter: int | None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """``linear_solve`` with the preconditioner built from pytrees, in one site."""
    precond = None
    if preconditioner is not None:
        target = operator if precond_operator is None else precond_operator
        precond = preconditioner.build(None, None, operator=target)
    return linear_solve(cg_solver, operator, b, tol, precond, max_iter)


def krylov_solve(
    cg_solver: str,
    operator: Callable,
    b: scimba.xp.ndarray,
    tol: Any,
    max_iter: int | None,
    preconditioner: Any,
    build: Callable[[], Any],
    precond_operator: Any = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """``linear_solve`` of a Newton step, as one compile site when it can.

    The site needs the operator as assembled blocks (a ``BlockMatvec`` whose
    blocks are arrays: a DG block carries numpy index tables, which a
    compiled site would receive as tensors) and a preconditioner that is
    none, or one that builds from itself and an operator only
    (``builds_from_operator``: a frozen Schwarz). Otherwise ``build()`` makes
    the preconditioner as before.

    Args:
        cg_solver: The Krylov method (:func:`linear_solve`).
        operator: ``v -> J v`` on flat vectors.
        b: The right-hand side, flat.
        tol: The Krylov tolerance.
        max_iter: The Krylov cap.
        preconditioner: The solver's preconditioner object, or None.
        build: ``() -> M^-1`` (the strategy's ``_precond``).
        precond_operator: The operator the preconditioner reads, if not
            ``operator`` (a Newton's preconditioner built once at the start).

    Returns:
        ``(x, n_iter, residual_norm)``.
    """
    if (
        cg_solver in SITE_KRYLOV
        and _site_operator(operator)
        and _site_preconditioner(preconditioner)
        and (precond_operator is None or _site_operator(precond_operator))
    ):
        if precond_operator is operator:
            precond_operator = None
        return _krylov_site(
            operator,
            preconditioner,
            precond_operator,
            b,
            tol,
            cg_solver=cg_solver,
            max_iter=max_iter,
        )
    return linear_solve(cg_solver, operator, b, tol, build(), max_iter)


def preconditioner_jvp(jvp_fn: Any, scheme: Any) -> Any:
    """The preconditioner-side JVP ``(dofsl, v) -> J v`` of a solver-side one.

    Two conventions circulate: the solver's ``jvp_fn(scheme, dofsl, v)`` and
    the preconditioner's ``(dofsl, v)`` (the scheme is bound). Handing the
    wrong one to either side used to fail with an arity error far from the
    cause, or reshape the wrong arrays silently.

    Args:
        jvp_fn: The solver-side JVP, ``(scheme, dofsl, v)``.
        scheme: The scheme to bind.

    Returns:
        ``(dofsl, v) -> J v``. A call with a third positional argument (code
        written for the solver-side convention) raises ``TypeError`` naming
        both conventions.

    Raises:
        TypeError: If ``jvp_fn`` is plainly a two-argument function (the
            preconditioner-side convention given where the solver's is
            expected).
    """
    try:
        params = inspect.signature(jvp_fn).parameters.values()
    except (TypeError, ValueError):  # pragma: no cover - not introspectable
        params = ()
    positional = [
        p
        for p in params
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        and p.default is p.empty
    ]
    if (
        params
        and len(positional) == 2
        and not any(p.kind is p.VAR_POSITIONAL for p in params)
    ):
        raise TypeError(
            "The solver-side jvp_fn is called as (scheme, dofsl, v) but this one "
            "takes two arguments: it looks like the preconditioner-side "
            "convention (dofsl, v). Pass (scheme, dofsl, v) to the solver."
        )

    def jvp(x: Any, v: Any, *unexpected: Any) -> Any:
        if unexpected:
            raise TypeError(
                "A preconditioner's jvp_fn is (dofsl, v) with the scheme already "
                "bound; it was called with a third argument, the solver-side "
                "convention (scheme, dofsl, v)."
            )
        return jvp_fn(scheme, x, v)

    return jvp


def _site_preconditioner(preconditioner: Any) -> bool:
    """Whether a site can build ``preconditioner`` (none, or from an operator)."""
    return preconditioner is None or getattr(
        preconditioner, "builds_from_operator", False
    )


@dataclass(frozen=True)
class LinearSolve(AbstractNonlinearSolver):
    """One linear solve: ``J(u0) delta = -F(u0)``, applied once.

    The residual is measured afterwards, so ``report.converged`` tells whether
    the problem was linear.

    Args:
        tol: Threshold on ``||F||`` used for ``report.converged`` (stops nothing).
    """

    tol: float = 1e-10
    needs_jacobian: bool = True
    needs_jvp: bool = False

    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        """Run one linear solve: ``J(u0) delta = -F(u0)``, applied once.

        Args:
            scheme_pytree: The scheme, carrying the differentiable parameters.
            dofsl_init: Starting DOFs.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or
                None.

        Returns:
            The solution DOFs and a report of the solve.
        """
        shape = dofsl_init.shape
        n = scimba.xp.size(dofsl_init)
        f_0 = assembly_fn(scheme_pytree, dofsl_init).reshape(-1)
        j_0 = jacobian_fn(scheme_pytree, dofsl_init).reshape(n, n)
        delta = scimba.xp.linalg.solve(j_0, -f_0)
        dofsl = (dofsl_init.reshape(-1) + delta).reshape(shape)
        res = scimba.xp.linalg.norm(assembly_fn(scheme_pytree, dofsl).reshape(-1))
        return dofsl, make_report(1, res, self.tol)


@dataclass(frozen=True)
class LinearKrylov(AbstractNonlinearSolver):
    """One linear solve, matrix-free: ``J(u0) delta = -F(u0)``, applied once.

    :class:`NewtonKrylov` without the outer loop: the residual is traced once.
    The reported residual is ``||F(u0) + J delta||``, exact for a linear problem.

    Args:
        tol: Krylov tolerance, and the threshold ``report.converged`` uses
            (the effective ``max(tol, rtol ||b||)`` with ``rtol``, also
            given by ``report.tol``).
        cg_solver: ``"lax"`` (CG, symmetric positive definite only),
            ``"gmres"`` (or ``"gmres:50"``), ``"bicgstab"``.
        preconditioner: An ``AbstractPreconditioner`` or None.
        max_iter_linear: Cap for the linear solver.
        rtol: Also stop at ``||F(u0) + J delta|| <= rtol ||b||``, ``b =
            J u0 - F(u0)`` the right-hand side (the residual at zero of the
            linear problem, independent of the starting point: a better
            guess does not tighten it); 0 keeps the absolute ``tol`` alone.
            For a time stage, a fraction of the local truncation error
            (NOTES, "Relative tolerance of a linear solve").
    """

    tol: float = 1e-14
    rtol: float = 0.0
    cg_solver: str = "lax"
    preconditioner: Any = None
    max_iter_linear: int | None = None
    #: Where residual and operator come from: ``"own"`` or ``"preconditioner"``.
    operator_source: str = "own"
    #: Adjoint route: ``"transpose"`` (Krylov on ``J^T``) or ``"complex_symmetric"``.
    adjoint: str = "transpose"
    needs_jacobian: bool = False
    # Both, always: a preconditioner is built from the JVP.
    needs_jvp: bool = True
    needs_linearize: bool = True

    def linearisation_point_ok(self, dofsl_init: Any) -> bool:
        """Whether the preconditioner's linearisation is at ``dofsl_init``.

        Eager: both arrays are concrete here. Always true for ``"own"``.

        Args:
            dofsl_init: The point the solve linearises at.

        Returns:
            ``True`` if the operator this solver will use is the one at
            ``dofsl_init``.
        """
        if self.operator_source != "preconditioner":
            return True
        point = getattr(self.preconditioner, "linearisation_point", None)
        if point is None:
            return False
        here = np.asarray(dofsl_init).reshape(-1)
        there = np.asarray(point).reshape(-1)
        return bool(np.array_equal(here, there))

    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        """Run one matrix-free linear solve via a Krylov method.

        Args:
            scheme_pytree: The scheme, carrying the differentiable parameters.
            dofsl_init: Starting DOFs.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or
                None.

        Returns:
            The solution DOFs and a report of the solve.

        Raises:
            ValueError: If ``operator_source="preconditioner"`` and the
                preconditioner has no linearisation to hand over.
        """
        shape = dofsl_init.shape
        provided = (
            getattr(self.preconditioner, "finest_linearisation", lambda: None)()
            if self.operator_source == "preconditioner"
            else None
        )
        if self.operator_source == "preconditioner" and provided is None:
            raise ValueError(
                "operator_source='preconditioner' needs a preconditioner that "
                "holds the blocks AND the residual at the solve's point (a "
                "multigrid or a coloured Jacobi on a scheme with "
                "linearization='blocks' and element_matrices_and_residual); "
                "this one does not."
            )
        if provided is not None:
            f_0_shaped, operator = provided[0].reshape(shape), provided[1]
        elif linearize_fn is not None:
            # Residual and operator out of one trace of the residual.
            f_0_shaped, linear = linearize_fn(scheme_pytree, dofsl_init)
            operator = _flat_operator(linear, shape)
        else:
            f_0_shaped = assembly_fn(scheme_pytree, dofsl_init)

            def operator(v):
                return jvp_fn(scheme_pytree, dofsl_init, v.reshape(shape)).reshape(-1)

        f_0 = f_0_shaped.reshape(-1)
        tol = self.tol
        if self.rtol > 0.0:
            # ||b|| of J x = b, b = J u0 - F(u0): one product
            rhs = operator(dofsl_init.reshape(-1)) - f_0
            tol = scimba.xp.maximum(tol, self.rtol * scimba.xp.linalg.norm(rhs))

        # The preconditioner is built after the linearisation and handed it, so
        # a multigrid does not trace the residual a second time.
        delta, n_cg, res = krylov_solve(
            self.cg_solver,
            operator,
            -f_0,
            tol,
            self.max_iter_linear,
            self.preconditioner,
            lambda: self._precond(
                scheme_pytree, dofsl_init, assembly_fn, jvp_fn, operator
            ),
        )
        dofsl = (dofsl_init.reshape(-1) + delta).reshape(shape)
        # `res` is the residual at the solution (exact for a linear problem).
        # `converged` and `report.tol` use the tolerance the solve stopped at:
        # max(tol, rtol ||b||), like NewtonKrylov.
        return dofsl, make_report(1, res, tol, n_cg)

    def _precond(
        self,
        scheme_pytree: Any,
        dofsl: scimba.xp.ndarray,
        assembly_fn: Any,
        jvp_fn: Any,
        operator: Any = None,
    ) -> Any:
        """The same preconditioner :class:`NewtonKrylov` builds."""
        return NewtonKrylov._precond(
            self, scheme_pytree, dofsl, assembly_fn, jvp_fn, operator
        )

    def adjoint_solve(
        self,
        scheme_pytree: Any,
        dofsl_sol: scimba.xp.ndarray,
        rhs: scimba.xp.ndarray,
        assembly_fn: Any,
        jacobian_fn: Any,
        jvp_fn: Any,
        linearize_fn: Any = None,
        lam_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """The same matrix-free adjoint :class:`NewtonKrylov` uses.

        With ``operator_source="preconditioner"`` it uses the preconditioner's
        operator, like the forward.

        Args:
            scheme_pytree: The scheme.
            dofsl_sol: The forward solution.
            rhs: The right-hand side of the adjoint system.
            assembly_fn: The residual, unbound.
            jacobian_fn: The Jacobian, unbound.
            jvp_fn: The JVP, unbound.
            linearize_fn: The forward's linearisation, or None.
            lam_init: Starting iterate of the adjoint Krylov, or None (zero).

        Returns:
            The adjoint solution.
        """
        return self.adjoint_solve_report(
            scheme_pytree,
            dofsl_sol,
            rhs,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            lam_init,
            with_report=False,
        )[0]

    def adjoint_solve_report(
        self,
        scheme_pytree: Any,
        dofsl_sol: scimba.xp.ndarray,
        rhs: scimba.xp.ndarray,
        assembly_fn: Any,
        jacobian_fn: Any,
        jvp_fn: Any,
        linearize_fn: Any = None,
        lam_init: scimba.xp.ndarray | None = None,
        with_report: bool = True,
    ) -> tuple:
        """:meth:`adjoint_solve`, with what the Krylov did.

        Args:
            scheme_pytree: The scheme.
            dofsl_sol: The forward solution.
            rhs: The right-hand side of the adjoint system.
            assembly_fn: The residual, unbound.
            jacobian_fn: The Jacobian, unbound.
            jvp_fn: The JVP, unbound.
            linearize_fn: The forward's linearisation, or None.
            lam_init: Starting iterate of the adjoint Krylov, or None (zero).
            with_report: Measure the initial residual (one more product).

        Returns:
            ``(lam, (n_iter, initial_residual, residual))``.
        """
        provided = (
            getattr(self.preconditioner, "finest_linearisation", lambda: None)()
            if self.operator_source == "preconditioner"
            else None
        )
        if provided is not None:
            linearize_fn = lambda _sp, _d, _op=provided[1]: (None, _op)  # noqa: E731
        return NewtonKrylov.adjoint_solve_report(
            self,
            scheme_pytree,
            dofsl_sol,
            rhs,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            lam_init,
            with_report,
        )


@dataclass(frozen=True)
class GaugedNewtonSolver(AbstractNonlinearSolver):
    """Newton-Raphson for a residual defined up to a constant, by a bordered LU.

    Borders ``J`` with the gauge ``k`` (mean of the DOFs in ``[start, stop)``):
    ``[[J, k], [k^T, 0]] [delta, mu] = [-F, 0]``. Meant for small (coarse) systems.

    Args:
        gauge: ``(start, stop)``, the range of flat DOFs whose mean is fixed
            (the pressure DOFs of a saddle scheme).
        max_iter: Cap on the number of iterations.
        tol: Stop as soon as ``||F|| <= tol``.
    """

    gauge: tuple[int, int] = (0, 0)
    max_iter: int = 30
    tol: float = 1e-12
    needs_jacobian: bool = True
    needs_jvp: bool = False

    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        """Run Newton-Raphson on the bordered system.

        Args:
            scheme_pytree: The scheme, carrying the differentiable parameters.
            dofsl_init: Starting DOFs.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or
                None.

        Returns:
            The solution DOFs and a report of the solve.
        """
        shape = dofsl_init.shape
        n = scimba.xp.size(dofsl_init)
        start, stop = self.gauge
        gauge = scimba.at(scimba.xp.zeros(n))[start:stop].set(1.0 / (stop - start))

        def residual_fn(dofsl_flat):
            return assembly_fn(scheme_pytree, dofsl_flat.reshape(shape)).reshape(-1)

        def cond(state):
            _, f_k, k = state
            return (scimba.xp.linalg.norm(f_k) > self.tol) & (k < self.max_iter)

        def body(state):
            dofsl_flat, f_k, k = state
            j_k = jacobian_fn(scheme_pytree, dofsl_flat.reshape(shape)).reshape(n, n)
            bordered = scimba.xp.block(
                [[j_k, gauge[:, None]], [gauge[None, :], scimba.xp.zeros((1, 1))]]
            )
            delta = scimba.xp.linalg.solve(
                bordered, scimba.xp.concatenate([-f_k, scimba.xp.zeros(1)])
            )
            dofsl_new = dofsl_flat + delta[:n]
            return dofsl_new, residual_fn(dofsl_new), k + 1

        flat = dofsl_init.reshape(-1)
        dofsl, f_k, k = scimba.lax.while_loop(
            cond, body, (flat, residual_fn(flat), scimba.xp.zeros((), dtype=int))
        )
        return dofsl.reshape(shape), make_report(
            k, scimba.xp.linalg.norm(f_k), self.tol
        )


@dataclass(frozen=True)
class NewtonSolver(AbstractNonlinearSolver):
    """Newton-Raphson with an assembled Jacobian.

    Args:
        max_iter: Cap on the number of iterations.
        tol: Stop as soon as ``||F|| <= tol``.
        line_search: ``"none"`` (default), ``"armijo"`` or
            ``"logarithmic_grid"``; see :mod:`.line_search`.
    """

    max_iter: int = 20
    tol: float = 1e-14
    line_search: str = "none"
    needs_jacobian: bool = True
    needs_jvp: bool = False

    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        """Run Newton-Raphson with an assembled Jacobian.

        Args:
            scheme_pytree: The scheme, carrying the differentiable parameters.
            dofsl_init: Starting DOFs.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or
                None.

        Returns:
            The solution DOFs and a report of the solve.
        """
        shape = dofsl_init.shape
        n = scimba.xp.size(dofsl_init)

        def residual_fn(dofsl_flat):
            return assembly_fn(scheme_pytree, dofsl_flat.reshape(shape)).reshape(-1)

        def cond(state):
            _, f_k, k = state
            return (scimba.xp.linalg.norm(f_k) > self.tol) & (k < self.max_iter)

        def body(state):
            dofsl_flat, f_k, k = state
            j_k = jacobian_fn(scheme_pytree, dofsl_flat.reshape(shape)).reshape(n, n)
            delta = scimba.xp.linalg.solve(j_k, -f_k)
            dofsl_new, f_new = apply_line_search(
                self.line_search, residual_fn, dofsl_flat, f_k, delta
            )
            return dofsl_new, f_new, k + 1

        flat = dofsl_init.reshape(-1)
        dofsl, f_k, k = scimba.lax.while_loop(
            cond, body, (flat, residual_fn(flat), scimba.xp.zeros((), dtype=int))
        )
        return dofsl.reshape(shape), make_report(
            k, scimba.xp.linalg.norm(f_k), self.tol
        )


def _initial_residual(
    matvec: Callable, b: scimba.xp.ndarray, x0: Any, with_report: bool
) -> scimba.xp.ndarray:
    """``||b - A x0||`` (``||b||`` from zero), or NaN when not asked."""
    if not with_report:
        return scimba.xp.asarray(np.nan)
    if x0 is None:
        return scimba.xp.linalg.norm(b)
    return scimba.xp.linalg.norm(b - matvec(x0))


@dataclass(frozen=True)
class NewtonKrylov(AbstractNonlinearSolver):
    """Newton with the linear step solved matrix-free by a Krylov method.

    Args:
        max_iter: Cap on the number of nonlinear iterations.
        tol: Stop as soon as ``||F|| <= tol``; also the Krylov tolerance.
        rtol: Relative tolerance: the solve uses ``max(tol, rtol ||F(u0)||)``
            in place of ``tol`` everywhere (stop, Krylov, forcing floors,
            report), ``u0`` the starting point, read inside the trace (a
            batch member gets its own). ``0``: ``tol`` alone, as before. The
            adjoint solve keeps ``tol`` (its right-hand side has another
            scale).
        cg_solver: ``"lax"`` (CG, symmetric positive definite only),
            ``"gmres"`` (or ``"gmres:50"``), ``"bicgstab"``.
        preconditioner: An ``AbstractPreconditioner`` or None.
        max_iter_linear: Cap for the linear solver.
        line_search: ``"none"`` (default), ``"armijo"`` or
            ``"logarithmic_grid"``; see :mod:`.line_search`.
        forcing: ``"none"`` (default) solves every linear step to ``tol``;
            ``"eisenstat_walker"`` uses ``eta_k = gamma (||F_k||/||F_{k-1}||)^alpha``;
            ``"constant"`` solves each step to ``eta_max ||F_k||`` (never below
            ``0.8 tol``).
        forcing_gamma: ``gamma`` above.
        forcing_alpha: ``alpha`` above.
        eta_max: Cap on the forcing term, and its value at the first iteration.
    """

    max_iter: int = 20
    tol: float = 1e-14
    cg_solver: str = "lax"
    preconditioner: Any = None
    max_iter_linear: int | None = None
    line_search: str = "none"
    forcing: str = "none"
    forcing_gamma: float = 0.9
    forcing_alpha: float = 1.618033988749895
    eta_max: float = 0.9
    #: Steps taken on one linearisation (and one preconditioner) before a fresh
    #: one; 1: Newton. Above, a step that contracts ``||F||`` by less than
    #: ``chord_ratio`` also asks for a fresh one (``_forward_chord``).
    chord_steps: int = 1
    chord_ratio: float = 0.2
    #: Rebuild the preconditioner at every Newton iterate (traceable ones only).
    rebuild_preconditioner: bool = False
    #: Adjoint route: ``"transpose"`` (Krylov on ``J^T``) or ``"complex_symmetric"``.
    adjoint: str = "transpose"
    #: Relative tolerance (docstring); last, so positional calls keep their order.
    rtol: float = 0.0
    needs_jacobian: bool = False
    needs_jvp: bool = True
    needs_linearize: bool = True

    def _effective_tol(self, norm_f0: Any) -> Any:
        """``max(tol, rtol ||F(u0)||)``; ``tol`` itself when ``rtol`` is 0."""
        if not self.rtol:
            return self.tol
        return scimba.xp.maximum(self.tol, self.rtol * norm_f0)

    def _precond(
        self,
        scheme_pytree: Any,
        dofsl: scimba.xp.ndarray,
        assembly_fn: Any,
        jvp_fn: Any,
        operator: Any = None,
    ) -> Any:
        """Build the preconditioner at a gradient-free copy of the state."""
        if self.preconditioner is None:
            return None
        sp = scimba.lax.stop_gradient(scheme_pytree)
        d = scimba.lax.stop_gradient(dofsl)
        residual_fn = lambda x: assembly_fn(sp, x)  # noqa: E731
        jvp = preconditioner_jvp(jvp_fn, sp)
        # A problem that is not itself a scheme (a time stage) names what the
        # preconditioner reads, and the operator it hands one that asks.
        target = getattr(sp, "preconditioner_scheme", None)
        target = sp if target is None else target
        if operator is None:
            operator = getattr(sp, "preconditioner_operator", None)
        if getattr(self.preconditioner, "wants_operator", False):
            return self.preconditioner.build(target, d, residual_fn, jvp, operator)
        return self.preconditioner.build(target, d, residual_fn, jvp)

    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        """Run Newton with the linear step solved matrix-free by a Krylov method.

        Args:
            scheme_pytree: The scheme, carrying the differentiable parameters.
            dofsl_init: Starting DOFs.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or
                None.

        Returns:
            The solution DOFs and a report of the solve.
        """
        if self.chord_steps > 1:
            return self._forward_chord(
                scheme_pytree, dofsl_init, assembly_fn, jvp_fn, linearize_fn
            )
        shape = dofsl_init.shape
        initial_operator = None
        if (
            not self.rebuild_preconditioner
            and linearize_fn is not None
            and getattr(self.preconditioner, "wants_operator", False)
        ):
            # the linearised operator at the start, for a preconditioner that
            # reads it (its COO triplets spare a Schwarz the probing)
            _, linear = linearize_fn(scheme_pytree, dofsl_init)
            initial_operator = _flat_operator(linear, shape)
        precond_op = (
            None
            if self.rebuild_preconditioner
            else self._precond(
                scheme_pytree, dofsl_init, assembly_fn, jvp_fn, initial_operator
            )
        )

        def residual_at(dofsl_flat):
            return assembly_fn(scheme_pytree, dofsl_flat.reshape(shape)).reshape(-1)

        flat = dofsl_init.reshape(-1)
        f_init = residual_at(flat)
        tol = self._effective_tol(scimba.xp.linalg.norm(f_init))

        def linear_tol(
            norm_f: scimba.xp.ndarray, norm_prev: scimba.xp.ndarray
        ) -> scimba.xp.ndarray:
            """How accurately to solve this step's linear system.

            Args:
                norm_f: The current nonlinear residual norm.
                norm_prev: The previous nonlinear residual norm.

            Returns:
                The linear tolerance for this step.

            Raises:
                ValueError: If ``self.forcing`` is neither ``"none"`` nor
                    ``"eisenstat_walker"``.
            """
            if self.forcing == "none":
                return tol
            if self.forcing == "constant":
                return scimba.xp.maximum(self.eta_max * norm_f, 0.8 * tol)
            if self.forcing != "eisenstat_walker":
                raise ValueError(
                    f"Unknown forcing '{self.forcing}'. Expected 'none', 'constant' "
                    "or 'eisenstat_walker'."
                )
            ratio = norm_f / scimba.xp.where(norm_prev > 0, norm_prev, 1.0)
            eta = self.forcing_gamma * ratio**self.forcing_alpha
            eta = scimba.xp.where(
                norm_prev > 0, scimba.xp.minimum(eta, self.eta_max), self.eta_max
            )
            # Never ask for less accuracy than the caller's own tolerance.
            return scimba.xp.maximum(eta * norm_f, tol)

        def cond(state):
            _, f_k, k, _, _ = state
            return (scimba.xp.linalg.norm(f_k) > tol) & (k < self.max_iter)

        def operator_at(dofsl_shaped):
            # Each step's operator is the scheme's linearisation.
            if linearize_fn is not None:
                # The residual returned is already in the state; unused here.
                _, linear = linearize_fn(scheme_pytree, dofsl_shaped)
                return _flat_operator(linear, shape)
            return lambda v: jvp_fn(
                scheme_pytree, dofsl_shaped, v.reshape(shape)
            ).reshape(-1)

        def body(state):
            dofsl_flat, f_k, k, n_cg_total, norm_prev = state
            dofsl_shaped = dofsl_flat.reshape(shape)
            norm_f = scimba.xp.linalg.norm(f_k)
            operator = operator_at(dofsl_shaped)
            if self.rebuild_preconditioner:

                def build():
                    return self._precond(
                        scheme_pytree, dofsl_shaped, assembly_fn, jvp_fn, operator
                    )

                precond_operator = operator
            else:

                def build():
                    return precond_op

                precond_operator = initial_operator
            delta, n_cg, _ = krylov_solve(
                self.cg_solver,
                operator,
                -f_k,
                linear_tol(norm_f, norm_prev),
                self.max_iter_linear,
                self.preconditioner,
                build,
                precond_operator,
            )
            dofsl_new, f_new = apply_line_search(
                self.line_search, residual_at, dofsl_flat, f_k, delta
            )
            return dofsl_new, f_new, k + 1, n_cg_total + n_cg, norm_f

        zero = scimba.xp.zeros((), dtype=int)
        dofsl, f_k, k, n_cg, _ = scimba.lax.while_loop(
            cond, body, (flat, f_init, zero, zero, scimba.xp.zeros(()))
        )
        return dofsl.reshape(shape), make_report(
            k, scimba.xp.linalg.norm(f_k), tol, n_cg
        )

    def _forward_chord(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        """Newton on a kept linearisation: up to ``chord_steps`` steps on each.

        The linearisation gives the first residual too: one step from a good
        start costs one linearisation, one preconditioner, one Krylov solve and
        one residual.
        """
        if self.forcing not in ("none", "constant"):
            raise ValueError(
                f"chord_steps > 1 takes forcing='none' or 'constant', not "
                f"{self.forcing!r}."
            )
        shape = dofsl_init.shape
        norm = scimba.xp.linalg.norm

        def residual_at(flat):
            return assembly_fn(scheme_pytree, flat.reshape(shape)).reshape(-1)

        def linearised(flat):
            point = flat.reshape(shape)
            if linearize_fn is not None:
                residual, linear = linearize_fn(scheme_pytree, point)
                return residual.reshape(-1), _flat_operator(linear, shape)

            def operator(v):
                return jvp_fn(scheme_pytree, point, v.reshape(shape)).reshape(-1)

            return residual_at(flat), operator

        # the starting residual only for a relative tolerance (``rtol`` 0:
        # the loop below as before, the first residual from its linearisation)
        tol = (
            self.tol
            if not self.rtol
            else self._effective_tol(norm(residual_at(dofsl_init.reshape(-1))))
        )

        def linear_tol(norm_f):
            if self.forcing == "none":
                return 0.8 * tol
            return scimba.xp.maximum(self.eta_max * norm_f, 0.8 * tol)

        def outer(state):
            flat, _, k, n_cg = state
            f, operator = linearised(flat)
            precond = self._precond(
                scheme_pytree, flat.reshape(shape), assembly_fn, jvp_fn, operator
            )

            def more(inner):
                _, _, norm_f, ratio, j, _ = inner
                keep = (j == 0) | (ratio < self.chord_ratio)
                left = (j < self.chord_steps) & (k + j < self.max_iter)
                return (norm_f > tol) & keep & left

            def step(inner):
                flat, f, norm_f, _, j, n_cg = inner
                delta, n_lin, _ = linear_solve(
                    self.cg_solver,
                    operator,
                    -f,
                    linear_tol(norm_f),
                    precond,
                    self.max_iter_linear,
                )
                flat, f = apply_line_search(
                    self.line_search, residual_at, flat, f, delta
                )
                new = norm(f)
                return flat, f, new, new / norm_f, j + 1, n_cg + n_lin

            start = (flat, f, norm(f), scimba.xp.zeros(()), 0 * k, n_cg)
            flat, _, norm_f, _, j, n_cg = scimba.lax.while_loop(more, step, start)
            return flat, norm_f, k + j, n_cg

        def unfinished(state):
            _, norm_f, k, _ = state
            return (norm_f > tol) & (k < self.max_iter)

        zero = scimba.xp.zeros((), dtype=int)
        infinite = scimba.xp.asarray(np.inf)  # the first residual comes with `outer`
        flat, norm_f, k, n_cg = scimba.lax.while_loop(
            unfinished, outer, (dofsl_init.reshape(-1), infinite, zero, zero)
        )
        return flat.reshape(shape), make_report(k, norm_f, tol, n_cg)

    def adjoint_solve(
        self,
        scheme_pytree: Any,
        dofsl_sol: scimba.xp.ndarray,
        rhs: scimba.xp.ndarray,
        assembly_fn: Any,
        jacobian_fn: Any,
        jvp_fn: Any,
        linearize_fn: Any = None,
        lam_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """Adjoint solved matrix-free, with the same Krylov method as the forward.

        ``J^T v`` is the transpose of the forward's linearised operator (a VJP of the
        residual without ``linearize_fn``); the preconditioner is applied through
        its ``transpose`` when it has one (a Schwarz operator), untransposed
        otherwise.

        Args:
            scheme_pytree: The scheme.
            dofsl_sol: The forward solution.
            rhs: The right-hand side of the adjoint system.
            assembly_fn: The residual, unbound.
            jacobian_fn: The Jacobian, unbound.
            jvp_fn: The JVP, unbound.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, the
                forward's linearisation, or None.
            lam_init: Starting iterate of the adjoint Krylov, flat, or None (zero).

        Returns:
            The adjoint solution (:meth:`adjoint_solve_report` raises on an
            unknown ``adjoint``).
        """
        return self.adjoint_solve_report(
            scheme_pytree,
            dofsl_sol,
            rhs,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            lam_init,
            with_report=False,
        )[0]

    def adjoint_solve_report(
        self,
        scheme_pytree: Any,
        dofsl_sol: scimba.xp.ndarray,
        rhs: scimba.xp.ndarray,
        assembly_fn: Any,
        jacobian_fn: Any,
        jvp_fn: Any,
        linearize_fn: Any = None,
        lam_init: scimba.xp.ndarray | None = None,
        with_report: bool = True,
    ) -> tuple:
        """:meth:`adjoint_solve`, with what the Krylov did.

        Args:
            scheme_pytree: The scheme.
            dofsl_sol: The forward solution.
            rhs: The right-hand side of the adjoint system.
            assembly_fn: The residual, unbound.
            jacobian_fn: The Jacobian, unbound.
            jvp_fn: The JVP, unbound.
            linearize_fn: The forward's linearisation, or None.
            lam_init: Starting iterate of the adjoint Krylov, flat, or None (zero).
            with_report: Measure the initial residual (one more product);
                False reports NaN for it.

        Returns:
            ``(lam, (n_iter, initial_residual, residual))``.

        Raises:
            ValueError: On an unknown ``adjoint``.
        """
        shape = dofsl_sol.shape
        if self.adjoint not in ("transpose", "complex_symmetric"):
            raise ValueError(
                "adjoint must be 'transpose' or 'complex_symmetric', "
                f"got {self.adjoint!r}"
            )
        if self.adjoint == "complex_symmetric":
            if linearize_fn is not None:
                _, linear = linearize_fn(scheme_pytree, dofsl_sol)
                operator = _flat_operator(linear, shape)
            else:
                _, operator = scimba.linearize(
                    lambda d: assembly_fn(scheme_pytree, d.reshape(shape)).reshape(-1),
                    dofsl_sol.reshape(-1),
                )
            precond_op = self._precond(
                scheme_pytree, dofsl_sol, assembly_fn, jvp_fn, operator
            )
            conjugate = scimba.xp.broadcast_to(
                scimba.xp.array([1.0, -1.0]), shape
            ).reshape(-1)
            start = None if lam_init is None else conjugate * lam_init
            lam, n_iter, residual = linear_solve(
                self.cg_solver,
                operator,
                conjugate * rhs,
                self.tol,
                precond_op,
                self.max_iter_linear,
                x0=start,
            )
            first = _initial_residual(operator, conjugate * rhs, start, with_report)
            return conjugate * lam, (n_iter, first, residual)
        if linearize_fn is not None:
            _, linear = linearize_fn(scheme_pytree, dofsl_sol)
            operator = _flat_operator(linear, shape)

            transposed = scimba.linear_transpose(operator, rhs)
            matvec_t = lambda v: transposed(v)[0]  # noqa: E731
        else:
            operator = None
            _, vjp_fn_dofsl = scimba.vjp(
                lambda d: assembly_fn(scheme_pytree, d.reshape(shape)).reshape(-1),
                dofsl_sol.reshape(-1),
            )
            matvec_t = lambda v: vjp_fn_dofsl(v)[0]  # noqa: E731
        precond_op = self._precond(
            scheme_pytree, dofsl_sol, assembly_fn, jvp_fn, operator
        )
        # M^T for the J^T solve when the preconditioner has it (a Schwarz
        # operator): the untransposed sweep left the adjoint unconverged.
        precond_op = preconditioner_for(self.cg_solver, precond_op)
        transpose = getattr(precond_op, "transpose", None)
        if callable(transpose):
            precond_op = transpose
        lam, n_iter, residual = linear_solve(
            self.cg_solver,
            matvec_t,
            rhs,
            self.tol,
            precond_op,
            self.max_iter_linear,
            x0=lam_init,
        )
        first = _initial_residual(matvec_t, rhs, lam_init, with_report)
        return lam, (n_iter, first, residual)


def make_solver(
    solver: AbstractNonlinearSolver | None = None,
    matrix_free: bool = True,
    **options: Any,
) -> AbstractNonlinearSolver:
    """``solver``, or the default one built from ``options``.

    ``NewtonKrylov(**options)``, or the dense ``NewtonSolver(**options)`` when
    ``matrix_free`` is False.

    Args:
        solver: A solver, or None.
        matrix_free: Which default to build.
        **options: Its settings; refused alongside ``solver``.

    Returns:
        The solver.

    Raises:
        TypeError: If ``options`` are given alongside ``solver``.
    """
    if solver is None:
        return NewtonKrylov(**options) if matrix_free else NewtonSolver(**options)
    if options:
        raise TypeError(
            "pass the iteration settings to the solver itself, not to "
            f"solve(): got {sorted(options)} alongside "
            f"solver={type(solver).__name__}(...)"
        )
    return solver


def deprecated_solver_options(
    owner: str,
    solver: AbstractNonlinearSolver | None,
    options: dict,
    defaults: dict | None = None,
) -> AbstractNonlinearSolver:
    """:func:`make_solver` for a time scheme, warning on its flat options.

    Args:
        owner: The class named in the warning.
        solver: The ``solver=`` argument.
        options: The flat options (``max_iter``, ``tol``, ``matrix_free``...).
        defaults: The class's default settings, under ``options``.

    Returns:
        The solver.
    """
    if options:
        import warnings

        warnings.warn(
            f"{owner}: the solver options {sorted(options)} are deprecated; "
            "pass solver=NewtonKrylov(...) (or NewtonSolver(...) for the dense "
            "Jacobian) instead.",
            DeprecationWarning,
            stacklevel=3,
        )
    if solver is not None:
        return make_solver(solver, **options)
    return make_solver(None, **{**(defaults or {}), **options})
