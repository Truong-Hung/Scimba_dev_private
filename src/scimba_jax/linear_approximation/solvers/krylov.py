"""Matrix-free Krylov solvers on ``lax.while_loop`` that report their iteration count.

The tolerance may be traced: an adaptive tolerance costs no recompilation.
"""

from collections.abc import Callable
from typing import Any

import scimba


def _initial_state(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    x0: scimba.xp.ndarray | None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """``(x, b - A x)`` for the starting iterate, without a product when it is zero."""
    if x0 is None:
        return scimba.xp.zeros_like(b), b
    x0 = x0.reshape(b.shape)
    return x0, b - matvec(x0)


def cg_lax(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: float = 1e-10,
    precond: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None = None,
    max_iter: int | None = None,
    x0: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """CG (PCG when ``precond`` is given), matrix-free, reporting its count.

    Args:
        matvec: ``v -> A @ v``, with ``A`` symmetric positive definite.
        b: Right-hand side.
        tol: Stop when ``||r|| <= tol``; may be traced.
        precond: ``r -> M^-1 r``, or None.
        max_iter: Iteration cap; defaults to the problem size.
        x0: Starting iterate; zero by default.

    Returns:
        ``(x, n_iter, residual_norm)``, the norm being ``||b - A x||``.
    """
    n = b.shape[0]
    max_iter = n if max_iter is None else max_iter

    # The preconditioner is applied at the top of the body, never hoisted out
    # of the loop (hoisted, a multigrid would be traced twice).
    def cond_fn(state):
        _, r, _, _, i = state
        return (scimba.xp.sqrt(scimba.xp.dot(r, r)) > tol) & (i < max_iter)

    def body_fn(state):
        x, r, p, rz_old, i = state
        z = precond(r) if precond is not None else r
        rz = scimba.xp.dot(r, z)
        p = z + scimba.xp.where(i == 0, 0.0, rz / rz_old) * p
        Ap = matvec(p)
        alpha = rz / scimba.xp.dot(p, Ap)
        return (x + alpha * p, r - alpha * Ap, p, rz, i + 1)

    x0, r0 = _initial_state(matvec, b, x0)
    state = (x0, r0, scimba.xp.zeros_like(b), 1.0, 0)
    x, r, _, _, n_iter = scimba.lax.while_loop(cond_fn, body_fn, state)
    return x, n_iter, scimba.xp.sqrt(scimba.xp.dot(r, r))


def bicgstab_lax(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: float = 1e-10,
    precond: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None = None,
    max_iter: int | None = None,
    x0: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """Preconditioned BiCGStab, matrix-free, reporting its count.

    Args:
        matvec: ``v -> A @ v``.
        b: Right-hand side.
        tol: Stop when ``||r|| <= tol``; may be traced.
        precond: ``r -> M^-1 r``, or None.
        max_iter: Iteration cap; defaults to the problem size.
        x0: Starting iterate; zero by default.

    Returns:
        ``(x, n_iter, residual_norm)``.
    """
    n = b.shape[0]
    max_iter = n if max_iter is None else max_iter
    m_inv = (lambda v: v) if precond is None else precond

    x, r = _initial_state(matvec, b, x0)
    rhat = r
    rho = scimba.xp.array(1.0, dtype=b.dtype)
    alpha = scimba.xp.array(1.0, dtype=b.dtype)
    omega = scimba.xp.array(1.0, dtype=b.dtype)
    v = scimba.xp.zeros_like(b)
    p = scimba.xp.zeros_like(b)

    def cond_fn(state):
        _, r, *_, i = state
        return (scimba.xp.sqrt(scimba.xp.dot(r, r)) > tol) & (i < max_iter)

    def body_fn(state):
        x, r, rhat, rho, alpha, omega, v, p, pivot_lost, i = state
        rho_new = scimba.xp.dot(rhat, r)
        # A breakdown is a zero that the recurrence would divide by (see
        # NOTES.md): rho = rhat . r now, omega or rhat . v at the last step.
        # Restart with r as the shadow residual and the direction; elsewhere
        # the iterates are the textbook ones, bit for bit.
        restart = (rho_new == 0) | (omega == 0) | pivot_lost
        rhat = scimba.xp.where(restart, r, rhat)
        rho_new = scimba.xp.where(restart, scimba.xp.dot(r, r), rho_new)
        safe_rho = scimba.xp.where(restart, 1.0, rho)
        safe_omega = scimba.xp.where(restart, 1.0, omega)
        beta = scimba.xp.where(
            restart, 0.0, (rho_new / safe_rho) * (alpha / safe_omega)
        )
        p = r + beta * (p - omega * v)
        phat = m_inv(p)
        v = matvec(phat)
        rv = scimba.xp.dot(rhat, v)
        # rhat . v = 0: skip the BiCG half step (alpha = 0), keep the
        # minimal-residual half, restart at the next iteration.
        pivot_lost = rv == 0
        alpha = rho_new / scimba.xp.where(pivot_lost, 1.0, rv)
        alpha = scimba.xp.where(pivot_lost, 0.0, alpha)
        s = r - alpha * v
        shat = m_inv(s)
        t = matvec(shat)
        tt = scimba.xp.dot(t, t)
        # t = 0 (s = 0, an exact half step): omega = 0 instead of 0/0.
        omega = scimba.xp.dot(t, s) / scimba.xp.where(tt == 0, 1.0, tt)
        x = x + alpha * phat + omega * shat
        r = s - omega * t
        return (x, r, rhat, rho_new, alpha, omega, v, p, pivot_lost, i + 1)

    no = scimba.xp.array(False)
    state = (x, r, rhat, rho, alpha, omega, v, p, no, 0)
    x, r, *_, n_iter = scimba.lax.while_loop(cond_fn, body_fn, state)
    return x, n_iter, scimba.xp.sqrt(scimba.xp.dot(r, r))


def minres_lax(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: float = 1e-10,
    precond: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None = None,
    max_iter: int | None = None,
    x0: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """Preconditioned MINRES (Paige & Saunders), matrix-free, reporting its count.

    For a symmetric operator of any signature (a saddle point), with a symmetric
    positive definite preconditioner; neither is checked. Restarts until the true
    residual meets ``tol``.

    Args:
        matvec: ``v -> A @ v``, ``A`` symmetric.
        b: Right-hand side.
        tol: Tolerance on the residual; may be traced.
        precond: ``r -> M^-1 r``, ``M`` symmetric positive definite, or None.
        max_iter: Iteration cap; defaults to the problem size.
        x0: Starting iterate; zero by default.

    Returns:
        ``(x, n_iter, residual_norm)``.
    """
    n = b.shape[0]
    max_iter = n if max_iter is None else max_iter

    def cond_restart(state):
        _, n_done, residual, n_restarts = state
        return (residual > tol) & (n_done < max_iter) & (n_restarts < 10)

    def body_restart(state):
        x, n_done, _, n_restarts = state
        x, n_inner = _minres_cycle(matvec, b, tol, precond, max_iter - n_done, x)
        residual = scimba.xp.linalg.norm(b - matvec(x))
        return x, n_done + scimba.xp.maximum(n_inner, 1), residual, n_restarts + 1

    x, r0 = _initial_state(matvec, b, x0)
    state = (x, 0, scimba.xp.linalg.norm(r0), 0)
    x, n_iter, residual, _ = scimba.lax.while_loop(cond_restart, body_restart, state)
    return x, n_iter, residual


def _minres_cycle(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: Any,
    precond: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None,
    max_iter: Any,
    x0: scimba.xp.ndarray,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """One MINRES run from ``x0``, stopped on its own estimate."""
    m_inv = (lambda v: v) if precond is None else precond
    x, r1 = _initial_state(matvec, b, x0)
    y = m_inv(r1)
    beta1 = scimba.xp.sqrt(scimba.xp.maximum(scimba.xp.dot(r1, y), 0.0))
    # ||.||_{M^-1} -> ||.||_2 at the start, so that `tol` keeps its meaning.
    scale = scimba.xp.linalg.norm(r1) / scimba.xp.where(beta1 > 0, beta1, 1.0)
    zero = scimba.xp.zeros_like(b)
    tiny = scimba.xp.finfo(b.dtype).eps

    def cond_fn(state):
        *_, phibar, i = state
        return (phibar * scale > tol) & (i < max_iter)

    def body_fn(state):
        (x, r1, r2, y, w, w2, beta, oldb, dbar, epsln, cs, sn, phibar, i) = state
        v = y / beta
        y = matvec(v)
        y = scimba.xp.where(i > 0, y - (beta / oldb) * r1, y)
        alfa = scimba.xp.dot(v, y)
        y = y - (alfa / beta) * r2
        r1, r2 = r2, y
        y = m_inv(r2)
        oldb, beta = beta, scimba.xp.sqrt(scimba.xp.maximum(scimba.xp.dot(r2, y), 0.0))
        oldeps = epsln
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta
        gamma = scimba.xp.maximum(scimba.xp.sqrt(gbar * gbar + beta * beta), tiny)
        cs, sn = gbar / gamma, beta / gamma
        phi = cs * phibar
        phibar = sn * phibar
        w1, w2 = w2, w
        w = (v - oldeps * w1 - delta * w2) / gamma
        x = x + phi * w
        # A Lanczos breakdown (beta = 0) is exact convergence: stop there.
        beta = scimba.xp.where(beta > 0, beta, tiny)
        return (x, r1, r2, y, w, w2, beta, oldb, dbar, epsln, cs, sn, phibar, i + 1)

    one = scimba.xp.array(1.0, dtype=b.dtype)
    state = (
        x, r1, r1, y, zero, zero,
        scimba.xp.where(beta1 > 0, beta1, tiny), one,
        0.0 * one, 0.0 * one, -one, 0.0 * one, beta1, 0,
    )  # fmt: skip
    x, *_, n_iter = scimba.lax.while_loop(cond_fn, body_fn, state)
    return x, n_iter


def fcg_lax(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: float = 1e-10,
    precond: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None = None,
    max_iter: int | None = None,
    truncation: int = 1,
    x0: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """Flexible CG (Notay 2000): CG for a preconditioner that is not fixed.

    Each direction is made ``A``-orthogonal to the last ``truncation`` ones;
    with a fixed ``M^-1`` and ``truncation = 1`` it gives the PCG iterates.

    Args:
        matvec: ``v -> A @ v``, with ``A`` symmetric positive definite.
        b: Right-hand side.
        tol: Stop when ``||r|| <= tol``; may be traced.
        precond: ``r -> M^-1 r``, or None.
        max_iter: Iteration cap; defaults to the problem size.
        truncation: Number of past directions kept (static).
        x0: Starting iterate; zero by default.

    Returns:
        ``(x, n_iter, residual_norm)``, as :func:`cg_lax`.
    """
    n = b.shape[0]
    max_iter = n if max_iter is None else max_iter
    m = max(int(truncation), 1)

    def cond_fn(state):
        _, r, _, _, _, i = state
        return (scimba.xp.sqrt(scimba.xp.dot(r, r)) > tol) & (i < max_iter)

    # The preconditioner at the top of the body, once (see `cg_lax`).
    def body_fn(state):
        x, r, directions, images, curvatures, i = state
        z = precond(r) if precond is not None else r
        # an empty slot has curvature inf: its coefficient is zero
        coefficients = (images @ z) / curvatures
        p = z - coefficients @ directions
        q = matvec(p)
        curvature = scimba.xp.dot(p, q)
        alpha = scimba.xp.dot(p, r) / curvature
        slot = scimba.lax.rem(i, m)
        return (
            x + alpha * p,
            r - alpha * q,
            scimba.at(directions)[slot].set(p),
            scimba.at(images)[slot].set(q),
            scimba.at(curvatures)[slot].set(curvature),
            i + 1,
        )

    x0, r0 = _initial_state(matvec, b, x0)
    empty = scimba.xp.zeros((m, n), dtype=b.dtype)
    state = (x0, r0, empty, empty, scimba.xp.full(m, scimba.xp.inf, dtype=b.dtype), 0)
    x, r, _, _, _, n_iter = scimba.lax.while_loop(cond_fn, body_fn, state)
    return x, n_iter, scimba.xp.sqrt(scimba.xp.dot(r, r))


#: Reorthogonalise when the projected norm falls below this ratio (DGKS).
_DGKS = 1.0 / 2.0**0.5


def fgmres_lax(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: float = 1e-10,
    precond: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None = None,
    max_iter: int | None = None,
    restart: int = 30,
    x0: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """Right-preconditioned flexible GMRES(m) (Saad 1993), reporting its count.

    The preconditioner may change between applications; the residual minimised
    is the true ``||b - A x||_2``. Arnoldi by classical Gram-Schmidt, the
    second pass only when the first lost precision (DGKS criterion).

    Args:
        matvec: ``v -> A @ v``.
        b: Right-hand side.
        tol: Stop when ``||b - A x|| <= tol``; may be traced.
        precond: ``r -> M^-1 r``, or None.
        max_iter: Cap on the total number of inner iterations (all restarts);
            defaults to the problem size.
        restart: Krylov dimension ``m`` between restarts (static).
        x0: Starting iterate; zero by default.

    Returns:
        ``(x, n_iter, residual_norm)``, ``n_iter`` the total inner count.
    """
    n = b.shape[0]
    max_iter = n if max_iter is None else max_iter
    m = int(min(restart, n))
    m_inv = (lambda v: v) if precond is None else precond
    x, r = _initial_state(matvec, b, x0)

    def arnoldi_cycle(x, r, n_done):
        beta = scimba.xp.linalg.norm(r)
        basis = scimba.at(scimba.xp.zeros((m + 1, n), dtype=b.dtype))[0].set(r / beta)
        directions = scimba.xp.zeros((m, n), dtype=b.dtype)
        hessenberg = scimba.xp.zeros((m + 1, m), dtype=b.dtype)
        cs = scimba.xp.zeros((m,), dtype=b.dtype)
        sn = scimba.xp.zeros((m,), dtype=b.dtype)
        g = scimba.at(scimba.xp.zeros((m + 1,), dtype=b.dtype))[0].set(beta)

        def cond_inner(state):
            _, _, _, _, _, g, j = state
            return (j < m) & (scimba.xp.abs(g[j]) > tol) & (n_done + j < max_iter)

        def body_inner(state):
            basis, directions, hessenberg, cs, sn, g, j = state
            z = m_inv(basis[j])
            w = matvec(z)
            active = (scimba.xp.arange(m + 1) <= j).astype(b.dtype)
            w_norm = scimba.xp.linalg.norm(w)
            h = (basis @ w) * active
            w = w - basis.T @ h

            # Second pass only where the first lost precision (Daniel, Gragg,
            # Kaufman and Stewart: the norm fell below 1/sqrt(2) of its value).
            # Each pass reads the whole basis twice; done always, they cost as
            # much as the preconditioner (ORAS at 206k DOFs, 50 vectors).
            def reorthogonalise(w_h):
                w, h = w_h
                h2 = (basis @ w) * active
                return w - basis.T @ h2, h + h2

            w, h = scimba.lax.cond(
                scimba.xp.linalg.norm(w) < _DGKS * w_norm,
                reorthogonalise,
                lambda w_h: w_h,
                (w, h),
            )
            h_next = scimba.xp.linalg.norm(w)
            basis = scimba.at(basis)[j + 1].set(
                w / scimba.xp.where(h_next > 0, h_next, 1.0)
            )
            directions = scimba.at(directions)[j].set(z)
            column = scimba.at(h)[j + 1].set(h_next)

            # The previous rotations, applied to the new column in order.
            def rotate(i, col):
                apply = i < j
                a, c = col[i], col[i + 1]
                new_a = cs[i] * a + sn[i] * c
                new_c = -sn[i] * a + cs[i] * c
                col = scimba.at(col)[i].set(scimba.xp.where(apply, new_a, a))
                return scimba.at(col)[i + 1].set(scimba.xp.where(apply, new_c, c))

            column = scimba.lax.fori_loop(0, m, rotate, column)
            a, c = column[j], column[j + 1]
            denom = scimba.xp.sqrt(a * a + c * c)
            denom = scimba.xp.where(denom > 0, denom, 1.0)
            cs = scimba.at(cs)[j].set(a / denom)
            sn = scimba.at(sn)[j].set(c / denom)
            column = scimba.at(scimba.at(column)[j].set(denom))[j + 1].set(0.0)
            hessenberg = scimba.at(hessenberg)[:, j].set(column)
            g = scimba.at(scimba.at(g)[j + 1].set(-sn[j] * g[j]))[j].set(cs[j] * g[j])
            return basis, directions, hessenberg, cs, sn, g, j + 1

        state = (basis, directions, hessenberg, cs, sn, g, 0)
        _, directions, hessenberg, _, _, g, j = scimba.lax.while_loop(
            cond_inner, body_inner, state
        )
        # The unused columns become the identity with a zero right-hand side,
        # so one fixed-size triangular solve gives y = 0 there.
        used = scimba.xp.arange(m) < j
        upper = hessenberg[:m, :m]
        upper = scimba.xp.where(used[None, :] & used[:, None], upper, scimba.xp.eye(m))
        y = scimba.scipy.linalg.solve_triangular(
            upper, scimba.xp.where(used, g[:m], 0.0), lower=False
        )
        x = x + directions.T @ y
        return x, j

    def cond_outer(state):
        _, r, n_done = state
        return (scimba.xp.linalg.norm(r) > tol) & (n_done < max_iter)

    def body_outer(state):
        x, r, n_done = state
        x, j = arnoldi_cycle(x, r, n_done)
        # True residual once per restart: the estimate drifts after a restart.
        return x, b - matvec(x), n_done + scimba.xp.maximum(j, 1)

    x, r, n_iter = scimba.lax.while_loop(cond_outer, body_outer, (x, r, 0))
    return x, n_iter, scimba.xp.linalg.norm(r)


def cgls_lax(
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    rmatvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: float = 1e-10,
    max_iter: int | None = None,
    x0: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """CGLS: matrix-free least-squares CG for a rectangular (or square) operator.

    Solves ``min_x ||A x - b||^2`` without forming ``A^T A``.

    Args:
        matvec: ``v -> A @ v``, shape ``(n,) -> (m,)``.
        rmatvec: ``w -> A^T @ w``, shape ``(m,) -> (n,)``.
        b: Right-hand side, shape ``(m,)``.
        tol: Stop when ``||A^T (b - A x)|| <= tol``; may be traced.
        max_iter: Iteration cap; defaults to ``b.shape[0]``.
        x0: Starting iterate, shape ``(n,)``; zero by default.

    Returns:
        ``(x, n_iter, residual_norm)``, ``x`` shape ``(n,)``, the norm being the
        normal-equation residual ``||A^T (b - A x)||``.
    """
    max_iter = b.shape[0] if max_iter is None else max_iter
    r = b if x0 is None else b - matvec(x0)
    s = rmatvec(r)
    x = scimba.xp.zeros_like(s) if x0 is None else x0
    p = s
    gamma = scimba.xp.dot(s, s)

    def cond_fn(state):
        _, _, _, _, gamma, i = state
        return (scimba.xp.sqrt(gamma) > tol) & (i < max_iter)

    def body_fn(state):
        x, r, s, p, gamma, i = state
        q = matvec(p)
        alpha = gamma / scimba.xp.dot(q, q)
        x = x + alpha * p
        r = r - alpha * q
        s = rmatvec(r)
        gamma_new = scimba.xp.dot(s, s)
        beta = gamma_new / gamma
        p = s + beta * p
        return (x, r, s, p, gamma_new, i + 1)

    x, _, _, _, gamma, n_iter = scimba.lax.while_loop(
        cond_fn, body_fn, (x, r, s, p, gamma, 0)
    )
    return x, n_iter, scimba.xp.sqrt(gamma)


#: The Krylov methods whose preconditioner must be symmetric.
SYMMETRIC_KRYLOV = ("lax", "minres")


def preconditioner_for(solver: str, precond: Any) -> Any:
    """The form of ``precond`` that the Krylov method ``solver`` needs.

    CG and MINRES assume a symmetric preconditioner. A preconditioner that
    is not (a multiplicative Schwarz sweep) may carry a ``symmetric`` form
    (``SchwarzOperator.symmetric``); with a non-symmetric one CG loses its
    conjugacy and stalls (schwarz NOTES, "Symmetric sweep as a CG
    preconditioner"). The other methods keep ``precond``.

    Args:
        solver: The method's name (:func:`linear_solve`).
        precond: The preconditioner, or None.

    Returns:
        ``precond.symmetric`` for CG and MINRES when it has one, else ``precond``.
    """
    symmetric = getattr(precond, "symmetric", None)
    if symmetric is not None and solver in SYMMETRIC_KRYLOV:
        return symmetric
    return precond


def linear_solve(
    solver: str,
    matvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
    b: scimba.xp.ndarray,
    tol: float,
    precond: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None,
    max_iter: int,
    rmatvec: Callable[[scimba.xp.ndarray], scimba.xp.ndarray] | None = None,
    x0: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """Dispatch the matrix-free linear solve to the chosen Krylov method.

    ``"gmres"`` (jax) reports no count (0 is returned); its residual is
    measured afterwards, one matvec.

    Args:
        solver: ``"lax"`` (CG, SPD), ``"gmres"`` (or ``"gmres:50"``),
            ``"bicgstab"``, ``"minres"`` (symmetric indefinite), ``"fgmres"``
            (or ``"fgmres:50"``), ``"fcg"`` (or ``"fcg:2"``), ``"cgls"``
            (rectangular).
        matvec: ``v -> A @ v``.
        b: Right-hand side.
        tol: Tolerance; may be traced.
        precond: Preconditioner operator, or None. Ignored by ``"cgls"``.
        max_iter: Iteration cap (outer restart cycles for GMRES).
        rmatvec: ``w -> A^T @ w``, required by ``"cgls"`` only.
        x0: Starting iterate, or None for zero.

    Returns:
        ``(x, n_iter, residual_norm)``.

    Raises:
        ValueError: On an unknown solver name, or ``"cgls"`` without
            ``rmatvec``.
    """
    precond = preconditioner_for(solver, precond)
    name, _, option = solver.partition(":")
    if name == "gmres":
        # "gmres" -> restart 30; "gmres:50" -> restart 50.
        x, _ = scimba.scipy.sparse.linalg.gmres(
            matvec,
            b,
            x0=x0,
            tol=0.0,
            atol=tol,
            restart=min(int(option or 30), b.shape[0]),
            maxiter=max_iter,
            M=precond,
        )
        residual = scimba.xp.linalg.norm(b - matvec(x))
        return x, scimba.xp.zeros((), dtype=int), residual
    if solver == "cgls":
        if rmatvec is None:
            raise ValueError("'cgls' requires rmatvec (A^T), got None.")
        return cgls_lax(matvec, rmatvec, b, tol=tol, max_iter=max_iter, x0=x0)
    method, keyword, default = _KRYLOV_METHODS.get(name, (None, None, None))
    if method is None or (option and keyword is None):
        raise ValueError(
            f"Unknown linear solver '{solver}'. "
            "Expected one of 'lax', 'gmres', 'bicgstab', 'minres', "
            "'fgmres', 'fcg', 'cgls'."
        )
    extra = {keyword: int(option or default)} if keyword else {}
    return method(
        matvec, b, tol=tol, precond=precond, max_iter=max_iter, x0=x0, **extra
    )


# name -> (method, keyword of the ``name:k`` option or None, its default).
_KRYLOV_METHODS = {
    "lax": (cg_lax, None, None),
    "minres": (minres_lax, None, None),
    "bicgstab": (bicgstab_lax, None, None),
    "fcg": (fcg_lax, "truncation", 1),
    "fgmres": (fgmres_lax, "restart", 30),
}
