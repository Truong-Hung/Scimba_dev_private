"""Slow runs moved from tests/test_jax/linear_approximation/test_multigrid_3d.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_multigrid_3d import (
    DIM,
    _cycle_rate,
    _hiptmair,
    _lagrange,
    _laplacian_factory,
    _mesh,
    _vector,
    _vector_factory,
    _velocity_factory,
    xp,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    ChebyshevInverse,
    MultigridInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
    transfer_between,
)
from scimba_jax.linear_approximation.transfer.vector_element import (
    NestedVectorElementTransfer,
    VectorElementTransfer,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet


def bench_preconditioned_stokes_iterations():
    """Block-diagonal + MINRES and block-triangular + FGMRES, the 2-D recipe
    (velocity multigrid down to 2^3 cells, pressure mass by Chebyshev).

    Measured at 4^3 / 8^3 with this source: MINRES 46 / 49, FGMRES 24 / 25
    (tol 1e-8). With the manufactured source of ``test_multi_space_3d.py``:
    MINRES 22 / 47, FGMRES 16 / 24, against 73 / 554 unpreconditioned.
    The test runs 4^3 only (2 velocity levels) with bounds; the h study is a
    benchmark.
    """
    counts = {"minres": [], "fgmres": []}
    for n in (4,):
        mesh = _mesh((n,) * DIM, 4)
        model = AbstractPhysicalWeakModel(dim=DIM)
        model.add_weak_form(
            "main",
            StokesWeakForm(dim=DIM, f=lambda x: xp.stack([x[1], -x[0], x[2] * x[0]])),
        )
        model.add_boundary_condition("0/boundary", Dirichlet(lambda x: xp.zeros(DIM)))
        scheme = EllipticSaddleScheme(
            model, [_lagrange(mesh, 2, DIM), _lagrange(mesh, 1)]
        )
        zeros = scheme._initial_dofs()
        hierarchy = build_hierarchy_structured(
            _velocity_factory, (n,) * DIM, int(np.log2(n // 2)) + 1
        )
        mg = MG(hierarchy, DampedJacobiSmoother(omega=0.5))
        velocity = MultigridInverse.frozen_component(mg, scheme, zeros, 0)
        mass = ChebyshevInverse(
            EllipticFEscheme(
                AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=DIM)),
                _lagrange(mesh, 1),
            )
        )
        for krylov, sweep, mode, sign in (
            ("minres", [0, 1], "jacobi", 1.0),
            ("fgmres", [1, 0], "gauss_seidel", -1.0),
        ):
            pc = BlockSchurPreconditioner(
                sweep=sweep,
                inverses={0: velocity, 1: ScaledInverse(mass, sign)},
                mode=mode,
            )
            solver = LinearKrylov(
                tol=1e-8, cg_solver=krylov, preconditioner=pc, max_iter_linear=500
            )
            _, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
            assert bool(report.converged)
            counts[krylov].append(int(report.n_linear))
    assert counts["minres"][0] <= 55, counts  # measured 46
    assert counts["fgmres"][0] <= 30, counts  # measured 24


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def bench_the_vector_transfer_is_local_and_exact(kind):
    """The dispatcher's per-cell transfer is the dense least-squares one, and
    a coarse field read on the fine mesh is itself (order 1, on an anisotropic
    ``1 x 2 x 1 -> 2 x 4 x 2`` refinement, so an axis swap in the child slots
    is caught). Measured: 1e-14 between the two matrices."""
    order = 1

    def scheme(n_cells):
        mesh = _mesh(n_cells, order + 2)
        weak_form = (HdivWeakForm if kind == "rt" else HcurlWeakForm)(dim=DIM)
        model = AbstractPhysicalWeakModel.from_weak_form(
            weak_form, dirichlet=lambda x: xp.zeros(DIM)
        )
        return EllipticFEscheme(model, _vector(kind, order, mesh))

    coarse, fine = scheme((1, 2, 1)), scheme((2, 4, 2))
    transfer = transfer_between(coarse, fine)
    assert isinstance(transfer, NestedVectorElementTransfer)
    oracle = VectorElementTransfer(coarse.variables, fine.variables)

    n = int(xp.size(coarse.variables.dofsl))
    shape = coarse.variables.dofsl.shape
    columns = xp.eye(n).reshape(n, *shape)
    local = scimba.vmap(lambda e: transfer.prolong(e).reshape(-1))(columns)
    dense = scimba.vmap(lambda e: oracle.prolong(e).reshape(-1))(columns)
    assert float(xp.abs(local - dense).max()) < 1e-11

    dofs = xp.asarray(np.random.default_rng(1).normal(size=shape))
    points = xp.asarray(np.random.default_rng(2).uniform(0.03, 0.97, (100, DIM)))
    space_c, space_f = coarse.variables, fine.variables
    space_c.dofsl = dofs
    space_f.dofsl = transfer.prolong(dofs)
    a, b = np.asarray(space_c.evaluate(points)), np.asarray(space_f.evaluate(points))
    assert np.abs(a - b).max() < 1e-11 * np.abs(a).max()
    back = transfer.restrict_primal(transfer.prolong(dofs))
    assert float(xp.abs(back - dofs).max()) < 1e-11


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def bench_the_lowest_order_hiptmair_cycle_is_bounded(kind):
    """Rates at 4^3 (2 levels) and 8^3 (3 levels), measured: RT_0 0.309 /
    0.302, Nedelec_0 0.323 / 0.348 (16^3: 0.296 / 0.302 and 0.357 / 0.359 on
    2 / 3 levels). Point Jacobi on the same cycle: RT_0 0.89, Nedelec_0 0.80
    at 4^3, rising with the mesh (0.95 and 0.89 at 16^3)."""
    rates = []
    for n_fine, n_levels in ((4, 2), (8, 3)):
        hierarchy = build_hierarchy_structured(
            _vector_factory(kind, 0), (n_fine,) * DIM, n_levels
        )
        mg = MG(hierarchy, _hiptmair(kind, 0), nu_pre=2, nu_post=2)
        rates.append(_cycle_rate(mg, hierarchy.finest.n_dofs))
        if n_fine == 4:
            point = MG(hierarchy, DampedJacobiSmoother(omega=0.25), nu_pre=2, nu_post=2)
            assert _cycle_rate(point, hierarchy.finest.n_dofs) > 0.75
    assert max(rates) < 0.45, rates
    assert abs(rates[0] - rates[1]) < 0.06, rates


@pytest.mark.parametrize("order,n_fine,bound", [(1, 8, 0.15), (2, 4, 0.3)])
def bench_lagrange_cycle_rate_does_not_depend_on_the_levels(order, n_fine, bound):
    """Measured: Q1 0.0977 / 0.0977 at 8^3 (0.0991 at 16^3; plain PCG
    preconditioned by it, 4 iterations at both sizes), Q2 0.223 / 0.223 at
    4^3 (0.214 at 8^3, 6-7 PCG iterations), 2 / 3 levels."""
    rates = []
    for n_levels in (2, 3):
        hierarchy = build_hierarchy_structured(
            _laplacian_factory(order), (n_fine,) * DIM, n_levels
        )
        omega = 2.0 / 3.0 if order == 1 else 0.5
        mg = MG(hierarchy, DampedJacobiSmoother(omega=omega), nu_pre=2, nu_post=2)
        rates.append(_cycle_rate(mg, hierarchy.finest.n_dofs))
    assert max(rates) < bound, rates
    assert abs(rates[0] - rates[1]) < 0.02, rates
