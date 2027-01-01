"""Worked example of doc_dev/guide_smoother.html.

A Gauss-Seidel smoother (multiplicative: forward sweeps before the coarse
correction, backward sweeps after it, so the V-cycle stays symmetric), written
against the ``AbstractSmoother`` contract and run in a real multigrid cycle.
"""

# --8<-- [start:imports]
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import (
    AbstractSmoother,
    ChebyshevSmoother,
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

# --8<-- [end:imports]


# --8<-- [start:smoother]
def _symmetric_gs_apply(data):
    """``r -> M^-1 r`` of symmetric Gauss-Seidel: ``(D+U)^-1 D (D+L)^-1 r``.

    A module-level function: it sits in the ``aux_data`` of the state, compared
    by identity, so it must be the same object for every level and every build.
    """
    lower_inverse, upper_inverse, diagonal = data
    return lambda r: upper_inverse @ (diagonal * (lower_inverse @ r))


class GaussSeidelSmoother(AbstractSmoother):
    """Gauss-Seidel sweeps, forward before the correction and backward after it.

    The state holds ``(D+L)^-1``, ``(D+U)^-1`` and ``diag(A)`` of the level, as
    dense arrays: written for clarity (the library's multiplicative smoothers
    sweep colours and never form a dense inverse).

    Args:
        omega: Relaxation factor of the sweep (1: plain Gauss-Seidel).
    """

    def __init__(self, omega: float = 1.0):
        self.omega = omega
        self.nonlinear = False  # a sweep on J v, not on F(u)

    # -- once per level, at setup (eager, concrete; also traced under per_solve) --
    def build_inverse(self, scheme_pytree, dofsl, residual_fn=None, matvec=None):
        n = int(scimba.xp.size(dofsl))
        dense = scimba.vmap(matvec)(scimba.xp.eye(n))  # columns; A symmetric
        diagonal = scimba.xp.diag(dense)
        d_over_omega = scimba.xp.diag(diagonal / self.omega)
        lower = scimba.xp.linalg.inv(d_over_omega + scimba.xp.tril(dense, -1))
        upper = scimba.xp.linalg.inv(d_over_omega + scimba.xp.triu(dense, 1))
        # `(make_apply, data)`: AbstractSmoother.setup wraps it in a SmootherState
        return _symmetric_gs_apply, (lower, upper, diagonal / self.omega)

    # -- the sweeps: `residual` is the level's OPERATOR u -> A u, flat --
    def smooth(self, state, u, b, nu, residual=None):
        lower_inverse = state.data[0]

        def body(_, current):
            return current + lower_inverse @ (b - residual(current))

        return scimba.lax.fori_loop(0, nu, body, u)

    def post_smooth(self, state, u, b, nu, residual=None):
        upper_inverse = state.data[1]  # the adjoint sweep: (D+U)^-1 = ((D+L)^-T)

        def body(_, current):
            return current + upper_inverse @ (b - residual(current))

        return scimba.lax.fori_loop(0, nu, body, u)


# --8<-- [end:smoother]


class ForwardOnlyGaussSeidel(GaussSeidelSmoother):
    """The trap: the same forward sweep after the correction (non symmetric cycle)."""

    def post_smooth(self, state, u, b, nu, residual=None):
        return self.smooth(state, u, b, nu, residual)


def _laplacian(n):
    mat = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    mat = scimba.xp.asarray(mat)
    return (lambda v: mat @ v), n


def _mode(n, k):
    return scimba.xp.sin(k * scimba.xp.pi * scimba.xp.arange(1, n + 1) / (n + 1))


def _scheme(n_cells):
    mesh = cartesian_mesh((n_cells[0],) * 2, quad_order=3)
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    return EllipticFEscheme(
        model, lagrange_space(mesh, 1, by_logical=False, value_equal=True)
    )


def _cycle(smoother, n=16):
    hierarchy = build_hierarchy_structured(_scheme, (n, n), 3, coarse_blocks="galerkin")
    return MG(hierarchy, smoother, nu_pre=1, nu_post=1)


def _dense(apply, n):
    return np.asarray(scimba.vmap(apply)(scimba.xp.eye(n)))


# --8<-- [start:tests]
def test_a_smoother_damps_high_frequencies_and_leaves_low_ones():
    matvec, n = _laplacian(63)
    smoother = GaussSeidelSmoother()
    zero = scimba.xp.zeros(n)
    state = smoother.setup(None, zero, matvec=matvec)  # setup(scheme, dofsl, ...)
    high = smoother.smooth(state, _mode(n, n), zero, 3, matvec)
    low = smoother.smooth(state, _mode(n, 1), zero, 3, matvec)
    ratio = lambda e, k: float(  # noqa: E731
        scimba.xp.linalg.norm(e) / scimba.xp.linalg.norm(_mode(n, k))
    )
    assert ratio(high, n) < 0.2 and ratio(low, 1) > 0.9  # a contrast, not a threshold


def test_the_backward_sweep_is_the_adjoint_of_the_forward_one():
    # S = I - (D+L)^-1 A and S* = I - (D+U)^-1 A: <S x, y>_A = <x, S* y>_A
    matvec, n = _laplacian(12)
    smoother = GaussSeidelSmoother()
    state = smoother.setup(None, scimba.xp.zeros(n), matvec=matvec)
    zero = scimba.xp.zeros(n)
    sweep = lambda f, x: f(state, x, zero, 1, matvec)  # noqa: E731
    x, y = (scimba.xp.asarray(np.random.default_rng(k).normal(size=n)) for k in (0, 1))
    left = scimba.xp.dot(matvec(sweep(smoother.smooth, x)), y)
    right = scimba.xp.dot(matvec(x), sweep(smoother.post_smooth, y))
    assert abs(float(left - right)) < 1e-11


def test_the_vcycle_is_symmetric_only_with_the_backward_post_sweep():
    for smoother, symmetric in (
        (GaussSeidelSmoother(), True),
        (ForwardOnlyGaussSeidel(), False),
    ):
        mg = _cycle(smoother)
        n = mg.hierarchy.finest.n_dofs
        m_inv = _dense(mg.build(), n)
        defect = np.abs(m_inv - m_inv.T).max() / np.abs(m_inv).max()
        assert (defect < 1e-12) == symmetric, (type(smoother).__name__, defect)


def test_multigrid_with_it_preconditions_cg():
    mg = _cycle(GaussSeidelSmoother())
    scheme = mg.hierarchy.finest.scheme
    solver = LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=mg)
    sol, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
    plain, report_plain = EllipticFEscheme.solve_pure(
        scheme, solver=LinearKrylov(tol=1e-10)
    )
    np.testing.assert_allclose(sol, plain, atol=1e-8)
    # measured on 16x16 Q1, 3 levels: 7 iterations
    # (CG alone 21, forward-only post sweep 17)
    assert int(report.n_linear) <= 9 < int(report_plain.n_linear)


def test_refresh_is_a_set_up_on_the_new_values_with_the_same_structure():
    matvec, n = _laplacian(10)
    smoother, zero = GaussSeidelSmoother(), scimba.xp.zeros(10)
    state = smoother.setup(None, zero, matvec=matvec)
    scaled = lambda v: 3.0 * matvec(v)  # noqa: E731
    new = smoother.refresh(
        smoother.refresh_plan(None, matvec, state), state, None, zero, scaled
    )
    assert scimba.tree_util.tree_structure(new) == scimba.tree_util.tree_structure(
        state
    )
    fresh = smoother.setup(None, zero, matvec=scaled)
    np.testing.assert_allclose(new.data[0], fresh.data[0], rtol=1e-12)


def test_value_equality_and_wrappers():
    assert GaussSeidelSmoother(1.0) == GaussSeidelSmoother(
        1.0
    )  # one treedef per config
    assert GaussSeidelSmoother(1.0) != GaussSeidelSmoother(0.8)
    assert not GaussSeidelSmoother()._fuses_residual()  # overrides smooth: own sweep
    assert DampedJacobiSmoother()._fuses_residual()  # the base sweep: residual fused
    # Chebyshev takes any linear symmetric smoother as its inner M^-1
    matvec, n = _laplacian(20)
    cheb = ChebyshevSmoother(inner=GaussSeidelSmoother())
    state = cheb.setup(None, scimba.xp.zeros(n), matvec=matvec)
    out = cheb.smooth(state, _mode(n, n), scimba.xp.zeros(n), 3, matvec)
    assert float(scimba.xp.linalg.norm(out)) < 0.2 * float(
        scimba.xp.linalg.norm(_mode(n, n))
    )


# --8<-- [end:tests]
