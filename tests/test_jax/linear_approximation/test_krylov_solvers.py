"""Unit tests for the matrix-free Krylov solvers in ``solvers.krylov``.

Tiny (5-8 unknowns), dense-matrix-backed problems built with fixed seeds, so
these are direct linear-algebra checks of each method against
``scimba.xp.linalg.solve``/``scimba.xp.linalg.lstsq`` -- independent of any PDE scheme.
Everything here is exercised indirectly through ``NewtonKrylov``
(``test_nonlinear_solvers.py``) and through the collocation/MFS matrix-free
tests, but none of the four solvers had a direct unit test before.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.solvers.krylov import (
    bicgstab_lax,
    cg_lax,
    cgls_lax,
    fgmres_lax,
    linear_solve,
)

# --- Fixed, tiny, well-conditioned test problems ----------------------------

_KEY = scimba.random.key(0)
_K1, _K2, _K3 = scimba.random.split(_KEY, 3)


# Symmetric positive definite (5x5): valid for plain CG.
_M = scimba.random.normal(_K1, (5, 5))
_A_SPD = _M @ _M.T + 5.0 * scimba.xp.eye(5)
_X_TRUE_SQUARE = scimba.random.normal(_K2, (5,))
_B_SPD = _A_SPD @ _X_TRUE_SQUARE

# Nonsymmetric, well-conditioned square (5x5): needs GMRES/BiCGStab, not CG.
# Breaks symmetry while staying diagonally dominant.
_A_NONSYM = _A_SPD + 3.0 * scimba.xp.triu(_M, k=1)
_B_NONSYM = _A_NONSYM @ _X_TRUE_SQUARE

# Rectangular, well-conditioned (8x5): needs CGLS.
_A_RECT = scimba.random.normal(_K3, (8, 5)) + 3.0 * scimba.xp.eye(8, 5)
_X_TRUE_RECT = scimba.random.normal(scimba.random.key(4), (5,))

_B_RECT = _A_RECT @ _X_TRUE_RECT


def test_cg_lax_matches_direct_solve_on_spd_system():
    x, n_iter, res_norm = cg_lax(lambda v: _A_SPD @ v, _B_SPD, tol=1e-12)
    assert float(scimba.xp.linalg.norm(x - _X_TRUE_SQUARE)) < 1e-8
    assert int(n_iter) <= 5
    assert float(res_norm) < 1e-10


def test_bicgstab_lax_matches_direct_solve_on_nonsymmetric_system():
    x, n_iter, res_norm = bicgstab_lax(lambda v: _A_NONSYM @ v, _B_NONSYM, tol=1e-12)
    assert float(scimba.xp.linalg.norm(x - _X_TRUE_SQUARE)) < 1e-8
    assert int(n_iter) > 0
    assert float(res_norm) < 1e-10


def test_bicgstab_lax_restarts_on_rho_breakdown():
    # The first step gives r_1 = e_3, orthogonal to the shadow residual e_1:
    # rho = 0 exactly, and without a restart the next beta is 0/0 (NaN DOFs,
    # the failure of Newton-BiCGSTAB on the DG-Taylor quasi-linear benchmark).
    a = scimba.xp.array([[-1.0, -1.0, -1.0], [-1.0, -1.0, 0.0], [1.0, -1.0, -1.0]])
    b = scimba.xp.array([1.0, 0.0, 0.0])
    x, n_iter, res_norm = bicgstab_lax(lambda v: a @ v, b, tol=1e-12, max_iter=10)
    x_ref = scimba.xp.linalg.solve(a, b)
    assert float(scimba.xp.linalg.norm(x - x_ref)) < 1e-12
    assert float(res_norm) < 1e-12
    assert int(n_iter) <= 3


def test_bicgstab_lax_exact_half_step_stays_finite():
    # A = 2 I: the half step solves exactly, s = 0 and t = A s = 0, so the
    # unguarded omega = (t . s) / (t . t) is 0/0.
    b = scimba.xp.array([1.0, -2.0, 3.0])
    x, n_iter, res_norm = bicgstab_lax(lambda v: 2.0 * v, b, tol=1e-12)
    assert float(scimba.xp.linalg.norm(x - 0.5 * b)) < 1e-14
    assert float(res_norm) == 0.0
    assert int(n_iter) == 1


def test_bicgstab_lax_pivot_breakdown_reports_instead_of_nan():
    # A skew: rhat . A r = 0 for rhat = r, so alpha = rho / 0 at once, and a
    # restart cannot help (rhat = r again). BiCGStab cannot solve this; it
    # must say so through a finite residual, never through NaN.
    a = scimba.xp.array([[0.0, 1.0], [-1.0, 0.0]])
    b = scimba.xp.array([1.0, 0.0])
    x, n_iter, res_norm = bicgstab_lax(lambda v: a @ v, b, tol=1e-12, max_iter=5)
    assert bool(scimba.xp.all(scimba.xp.isfinite(x)))
    assert float(res_norm) == pytest.approx(1.0)
    assert int(n_iter) == 5


def test_cgls_lax_matches_lstsq_on_rectangular_system():
    x, n_iter, res_norm = cgls_lax(
        lambda v: _A_RECT @ v, lambda w: _A_RECT.T @ w, _B_RECT, tol=1e-12
    )
    assert float(scimba.xp.linalg.norm(x - _X_TRUE_RECT)) < 1e-8
    assert int(n_iter) > 0
    assert float(res_norm) < 1e-8  # normal-equation residual


def test_cgls_lax_matches_lstsq_on_overdetermined_inconsistent_system():
    # No exact solution exists (b not in the range of A): CGLS should still
    # converge to the least-squares minimizer that ``scimba.xp.linalg.lstsq`` gives.
    b_noisy = _B_RECT + 0.1 * scimba.random.normal(scimba.random.key(5), (8,))
    x_ref, *_ = scimba.xp.linalg.lstsq(_A_RECT, b_noisy)

    x, _, _ = cgls_lax(
        lambda v: _A_RECT @ v, lambda w: _A_RECT.T @ w, b_noisy, tol=1e-12
    )
    assert float(scimba.xp.linalg.norm(x - x_ref)) < 1e-6


def test_linear_solve_cg_on_spd_system():
    x, _, _ = linear_solve("lax", lambda v: _A_SPD @ v, _B_SPD, 1e-12, None, None)
    assert float(scimba.xp.linalg.norm(x - _X_TRUE_SQUARE)) < 1e-8


@pytest.mark.parametrize("solver", ["gmres", "gmres:10", "bicgstab"])
def test_linear_solve_nonsymmetric_variants_on_nonsymmetric_system(solver):
    x, _, _ = linear_solve(
        solver, lambda v: _A_NONSYM @ v, _B_NONSYM, 1e-12, None, None
    )
    assert float(scimba.xp.linalg.norm(x - _X_TRUE_SQUARE)) < 1e-8


def test_linear_solve_cgls_on_rectangular_system():
    x, _, _ = linear_solve(
        "cgls",
        lambda v: _A_RECT @ v,
        _B_RECT,
        1e-12,
        None,
        None,
        rmatvec=lambda w: _A_RECT.T @ w,
    )
    assert float(scimba.xp.linalg.norm(x - _X_TRUE_RECT)) < 1e-8


def test_linear_solve_cgls_without_rmatvec_raises():
    with pytest.raises(ValueError, match="cgls"):
        linear_solve("cgls", lambda v: _A_RECT @ v, _B_RECT, 1e-12, None, None)


def test_linear_solve_unknown_solver_raises():
    with pytest.raises(ValueError, match="Unknown linear solver"):
        linear_solve("not-a-solver", lambda v: _A_SPD @ v, _B_SPD, 1e-12, None, None)


@pytest.mark.parametrize("solver", ["lax", "bicgstab", "gmres", "minres", "fgmres"])
def test_a_starting_iterate_is_honoured(solver):
    """``x0 = A^-1 b`` needs no iteration; another ``x0`` reaches the same root."""
    a, b = _A_SPD, _B_SPD
    exact = scimba.xp.linalg.solve(a, b)
    x, n_iter, _ = linear_solve(solver, lambda v: a @ v, b, 1e-10, None, 200, x0=exact)
    assert float(scimba.xp.max(scimba.xp.abs(x - exact))) < 1e-8
    if solver in ("lax", "bicgstab", "minres", "fgmres"):
        assert int(n_iter) == 0
    x, _, _ = linear_solve(
        solver, lambda v: a @ v, b, 1e-10, None, 200, x0=scimba.xp.ones_like(b)
    )
    assert float(scimba.xp.max(scimba.xp.abs(x - exact))) < 1e-7


def test_cgls_starting_iterate_is_honoured():
    a, b = _A_RECT, _B_RECT
    exact = scimba.xp.linalg.lstsq(a, b)[0]
    x, n_iter, _ = cgls_lax(lambda v: a @ v, lambda w: a.T @ w, b, tol=1e-10, x0=exact)
    assert int(n_iter) == 0
    assert float(scimba.xp.max(scimba.xp.abs(x - exact))) < 1e-8


# ── Saddle points: MINRES (symmetric indefinite) and FGMRES (nonsymmetric) ──


def _saddle(n_u=6, n_p=3, seed=5):
    """``[[A, B^T], [B, 0]]``, A SPD, B full rank: symmetric, indefinite."""
    k1, k2 = scimba.random.split(scimba.random.key(seed))
    m = scimba.random.normal(k1, (n_u, n_u))
    a = m @ m.T + n_u * scimba.xp.eye(n_u)
    b = scimba.random.normal(k2, (n_p, n_u))
    top = scimba.xp.concatenate([a, b.T], axis=1)
    bottom = scimba.xp.concatenate([b, scimba.xp.zeros((n_p, n_p))], axis=1)
    return scimba.xp.concatenate([top, bottom], axis=0), a, b


def test_minres_solves_a_symmetric_saddle_point():
    k, _, _ = _saddle()
    x_true = scimba.xp.arange(k.shape[0], dtype=float)
    rhs = k @ x_true
    x, n_iter, res = linear_solve("minres", lambda v: k @ v, rhs, 1e-11, None, 100)
    assert float(scimba.xp.abs(x - x_true).max()) < 1e-8
    assert float(res) < 1e-9
    assert int(n_iter) <= k.shape[0] + 1


def test_minres_with_the_ideal_block_diagonal_takes_three_iterations():
    """``diag(A, B A^-1 B^T)``: three eigenvalues, so three iterations."""
    k, a, b = _saddle()
    schur = b @ scimba.xp.linalg.solve(a, b.T)
    n_u = a.shape[0]

    def precond(r):
        return scimba.xp.concatenate(
            [scimba.xp.linalg.solve(a, r[:n_u]), scimba.xp.linalg.solve(schur, r[n_u:])]
        )

    rhs = scimba.xp.ones(k.shape[0])
    x, n_iter, res = linear_solve("minres", lambda v: k @ v, rhs, 1e-10, precond, 50)
    assert int(n_iter) == 3
    assert float(res) < 1e-8


@pytest.mark.parametrize("restart", [30, 3])
def test_fgmres_solves_a_nonsymmetric_system_with_and_without_restarts(restart):
    x_true = _X_TRUE_SQUARE
    x, n_iter, res = fgmres_lax(
        lambda v: _A_NONSYM @ v, _B_NONSYM, tol=1e-11, max_iter=200, restart=restart
    )
    assert float(scimba.xp.abs(x - x_true).max()) < 1e-8
    assert float(res) < 1e-10
    if restart >= 5:
        assert int(n_iter) <= 5  # exact in n steps without restart


def test_fgmres_with_the_block_triangular_takes_two_iterations():
    """``[[A, B^T], [0, -S]]``: minimal polynomial of degree two."""
    k, a, b = _saddle()
    schur = -b @ scimba.xp.linalg.solve(a, b.T)
    n_u = a.shape[0]

    def precond(r):
        dp = scimba.xp.linalg.solve(schur, r[n_u:])
        du = scimba.xp.linalg.solve(a, r[:n_u] - b.T @ dp)
        return scimba.xp.concatenate([du, dp])

    rhs = scimba.xp.ones(k.shape[0])
    x, n_iter, res = fgmres_lax(lambda v: k @ v, rhs, tol=1e-10, precond=precond)
    assert int(n_iter) == 2
    assert float(res) < 1e-9


def test_linear_krylov_report_uses_the_effective_relative_tolerance():
    """``converged`` and ``report.tol`` follow ``max(tol, rtol ||b||)``."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

    def linearize(_scheme, u):
        return _A_SPD @ u - _B_SPD, lambda v: _A_SPD @ v

    u0 = scimba.xp.zeros(5)
    solver = LinearKrylov(tol=1e-14, rtol=0.5, cg_solver="lax")
    _, report = solver.forward(None, u0, None, None, None, linearize)
    effective = 0.5 * float(scimba.xp.linalg.norm(_B_SPD))
    assert float(report.tol) == pytest.approx(effective)
    assert float(report.residual) > 1e-14  # stopped at the loose tolerance
    assert bool(report.converged)


def test_newton_matrix_free_rejects_rectangular_system_without_cgls():
    from scimba_jax.linear_approximation.collocation.collocation_solve import (
        newton_solve_matrix_free,
    )

    def residual(u):
        return _A_RECT @ u - _A_RECT @ _X_TRUE_SQUARE

    def jvp(_u, v):
        return _A_RECT @ v

    u0 = scimba.xp.zeros(5)
    with pytest.raises(ValueError, match="cgls"):
        newton_solve_matrix_free(residual, jvp, u0, max_iter=1)
    sol, _ = newton_solve_matrix_free(residual, jvp, u0, max_iter=1, cg_solver="cgls")
    assert float(scimba.xp.linalg.norm(sol - _X_TRUE_SQUARE)) < 1e-6
