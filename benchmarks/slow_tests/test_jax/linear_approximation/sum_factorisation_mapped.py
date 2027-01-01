"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_sum_factorisation_mapped import (
    _HESSIAN,
    _MAPPED,
    _VECTOR,
    _blocks_and_residual,
    _check_against_general,
    _gap,
    _pair,
    xp,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    SumFactorisedOperator,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve


@pytest.mark.parametrize("kind, geometry, form", _MAPPED)
def bench_mapped_cells_are_the_general_path(kind, geometry, form):
    """Slow check: mapped cells are the general path."""
    fast, general = _pair(kind, geometry, form)
    blocks = _check_against_general(fast, general)
    assert blocks.layout.mapped
    assert not blocks.plan.kronecker


@pytest.mark.parametrize(
    "kind, geometry, form",
    [
        ("hb1", "sector", "laplace"),
        ("bs3", "spline", "aniso"),
        ("q2", "ubox2", "elasticity"),
        ("hb1", "ubox2", "biharmonic"),
    ],
)
def bench_multigrid_counts_are_the_general_ones(kind, geometry, form):
    """Galerkin levels of factorised fine blocks: the same MG-CG count (2 -> 4)."""
    from scimba_jax.linear_approximation.solvers import smoothers as sm
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured

    counts = []
    for which in (0, 1):

        def factory(cells, _w=which):
            return _pair(kind, geometry, form, cells=int(cells[0]))[_w]

        hierarchy = build_hierarchy_structured(factory, (2, 2), 2)
        fine = hierarchy.finest
        assert isinstance(fine.blocks, SumFactorisedOperator) == (which == 0)
        mg = MG(
            hierarchy, Schwarz(patches=sm.cell_closure_patches), nu_pre=1, nu_post=1
        )
        b = np.random.default_rng(0).normal(size=fine.n_dofs)
        b[np.asarray(fine.constrained)] = 0.0
        _, n_iter, _ = cg_lax(fine.matvec, xp.asarray(b), tol=1e-8, precond=mg.build())
        counts.append(int(n_iter))
    assert counts[0] == counts[1], counts


def bench_hessian_solution_is_the_general_one():
    fast, general = _pair("hb1", "box2", "biharmonic_var", cells=3)
    u = EllipticFEscheme.solve(fast, solver=LinearSolve()).variables.dofsl
    u_g = EllipticFEscheme.solve(general, solver=LinearSolve()).variables.dofsl
    assert _gap(u, u_g) < 1e-11


def bench_small_cells_keep_the_element_matrices(monkeypatch):
    """The default gate: a 2D mapped Q2 Laplacian (an element matrix of 81
    entries, D 36 per cell) and a mapped biharmonic keep the fast engine; a 3D
    HB1 Laplacian (4096 against 576) is factorised; a Kronecker form always."""
    from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
    from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf

    monkeypatch.setattr(sf, "POINTS_DENSE_RATIO", 5.0)
    fast_assembly._SUMFACT_PLANS.clear()
    small, _ = _pair("q2", "sector", "laplace")
    assert small._sumfact_plan is None
    assert _pair("hb1", "sector", "biharmonic")[0]._sumfact_plan is None
    large, _ = _pair("hb1", "shell", "laplace")
    assert large._sumfact_plan is not None and not large._sumfact_plan.kronecker
    vector, _ = _pair("q2", "box2", "elasticity")
    assert vector._sumfact_plan.kronecker


@pytest.mark.parametrize("kind, geometry, form, kronecker", _VECTOR)
def bench_vector_fields_are_the_general_path(kind, geometry, form, kronecker):
    fast, general = _pair(kind, geometry, form)
    blocks = _check_against_general(fast, general)
    assert blocks.plan.n_comp == fast.variables.dofsl.shape[1] > 1
    assert blocks.plan.kronecker == kronecker
