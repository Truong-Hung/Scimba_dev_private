"""What every solve of a batch did, read through the warm-start channel.

``solve_pure_batch(..., stats_init=zeros)``: the cotangent of ``stats_init``
holds, per member, the forward and adjoint iterations and their initial and
final residuals (``solvers.base.SOLVE_STATS``). A reaction-diffusion problem on
3 x 3 Q2 cells, the source varying over the batch, matrix-free BiCGSTAB.
"""

import copy

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.base import N_SOLVE_STATS, SOLVE_STATS
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="the batch's custom VJP channel (JAX)"
)

TOL = 1e-10
SOLVER = LinearKrylov(tol=TOL, cg_solver="bicgstab", max_iter_linear=500)


def _zero(x):
    return scimba.xp.zeros(1)


class _Source(ScimbaPytree):
    """``f(x) = a (1 + x_0)``, ``a`` a leaf."""

    def __init__(self, a):
        self.a = a

    def __call__(self, x):
        return self.a * (1.0 + x[0])


def _model(a):
    return AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_Source(a)), dirichlet=_zero
    )


@pytest.fixture(scope="module")
def template():
    mesh = cartesian_mesh(n_cells=(3, 3), quad_order=6)
    return EllipticFEscheme(_model(scimba.xp.asarray(1.0)), lagrange_space(mesh, 2))


def _build(template):
    def build(shared, item):
        scheme = copy.copy(template)
        scheme.pde = _model(shared * item)
        return scheme

    return build


def _stats(template, items, adjoint_init):
    build = _build(template)
    shape = items.shape + template._initial_dofs().shape

    def loss(shared, state):
        dofs, report = EllipticFEscheme.solve_pure_batch(
            build,
            shared,
            items,
            state["dofsl_init"],
            solver=SOLVER,
            adjoint_init=state["adjoint_init"],
            stats_init=state["stats"],
        )
        return 0.5 * scimba.xp.sum(dofs**2), report

    state = {
        "dofsl_init": scimba.xp.zeros(shape),
        "adjoint_init": adjoint_init
        if adjoint_init is not None
        else scimba.xp.zeros(shape),
        "stats": scimba.xp.zeros(items.shape + (N_SOLVE_STATS,)),
    }
    grad = scimba.jit(scimba.grad(loss, argnums=1, has_aux=True))
    cotangents, report = grad(scimba.xp.asarray(2.0), state)
    return cotangents, report


def test_the_stats_are_what_each_solve_did(template):
    items = scimba.xp.asarray([1.0, 3.0])
    cotangents, report = _stats(template, items, None)
    stats = np.asarray(cotangents["stats"])
    assert stats.shape == (2, N_SOLVE_STATS)
    named = dict(zip(SOLVE_STATS, stats.T))
    np.testing.assert_array_equal(named["forward_iterations"], report.n_linear)
    np.testing.assert_allclose(named["forward_residual"], report.residual)
    assert np.all(named["forward_residual"] <= TOL)
    # from zero, the initial residual is ||F(0)||: linear in the source
    first = named["forward_initial_residual"]
    np.testing.assert_allclose(first[1] / first[0], 3.0, rtol=1e-12)
    assert np.all(named["adjoint_iterations"] > 2)
    assert np.all(named["adjoint_residual"] <= TOL)
    assert np.all(named["adjoint_initial_residual"] > 1e3 * TOL)


def test_an_adjoint_started_at_its_solution_costs_nothing(template):
    """The adjoint's start is the previous adjoint (not the forward solution)."""
    items = scimba.xp.asarray([1.0, 3.0])
    cold, _ = _stats(template, items, None)
    lam = cold["adjoint_init"]
    assert float(scimba.xp.max(scimba.xp.abs(lam - cold["dofsl_init"]))) > 1e-3
    warm, _ = _stats(template, items, lam)
    named = dict(zip(SOLVE_STATS, np.asarray(warm["stats"]).T))
    # measured 0 iterations from the adjoint's own solution
    assert np.all(named["adjoint_iterations"] <= 1)
    assert np.all(named["adjoint_initial_residual"] <= 10 * TOL)
