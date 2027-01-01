"""Slow runs moved from tests/test_jax/linear_approximation/test_sum_factorisation.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_sum_factorisation import (
    MG,
    Schwarz,
    _bump_model,
    _check_against_general,
    _gap,
    _hierarchy,
    _load,
    _MixedModel,
    _pair,
    cg_lax,
    sm,
    xp,
)

from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    SumFactorisedOperator,
)
from scimba_jax.linear_approximation.galerkin.projection import CellProjector
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec


@pytest.mark.parametrize("limit", [None, 0])
def bench_a_coefficient_varying_in_one_cell_is_not_kronecker(monkeypatch, limit):
    """``D`` constant except at one point: the operator reads ``D`` per point.

    ``limit=0`` forbids the check at every point: a coefficient of ``x``
    (a static field) is then not structurally constant and the plan keeps
    ``D`` at the points; a constant Laplacian stays Kronecker (structural,
    confirmed on a sample).
    """
    from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
    from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf

    if limit is not None:
        monkeypatch.setattr(sf, "POINT_CHECK_LIMIT", limit)
    fast_assembly._SUMFACT_PLANS.clear()
    fast, general = _pair("q2", 2, None, cells=3, model=_bump_model())
    assert not fast._sumfact_plan.kronecker
    assert not sf._structurally_constant(fast, fast._sumfact_plan)
    _check_against_general(fast, general)
    u = EllipticFEscheme.solve(fast, solver=LinearSolve()).variables.dofsl
    u_g = EllipticFEscheme.solve(general, solver=LinearSolve()).variables.dofsl
    assert _gap(u, u_g) < 1e-11
    laplace, _ = _pair("q2", 2, "laplace", cells=3)
    assert laplace._sumfact_plan.kronecker
    assert sf._structurally_constant(laplace, laplace._sumfact_plan)
    fast_assembly._SUMFACT_PLANS.clear()


@pytest.mark.parametrize("form", ["laplace", "aniso"])
def bench_galerkin_levels_from_factorised_blocks(form):
    """The coarse levels of factorised fine blocks: ``P^T A_h P``.

    Constant coefficients give a factorised coarse level (Kronecker); a
    variable one projects the element matrices. Compared, as operators on
    the free coarse DOFs, with the projection of the fine element matrices.
    """
    hierarchy = _hierarchy("hb1", 2, 4, 2, form)
    fine, coarse = hierarchy.finest, hierarchy.levels[0]
    assert isinstance(fine.blocks, SumFactorisedOperator)
    assert isinstance(coarse.blocks, SumFactorisedOperator) == (form == "laplace")
    per_cell, parent = hierarchy.transfers[0].local_prolongation()
    n_coarse = int(coarse.scheme.variables.connectivity.shape[0])
    projected = CellProjector(per_cell, per_cell, parent, n_coarse)(
        fine.blocks.element_matrices(fine.scheme.variables.connectivity)
    )
    x = np.random.default_rng(0).normal(size=coarse.n_dofs)
    x[coarse.constrained] = 0.0
    x = xp.asarray(x)
    expected = BlockMatvec(coarse.scheme, projected, coarse.shape)(x)
    assert _gap(coarse.matvec(x), expected) < 1e-13


@pytest.mark.parametrize("kind", ["bs2", "hb1"])
def bench_flux_conditions_are_added_to_the_factorised_blocks(kind):
    fast, general = _pair(kind, 2, None, cells=3, model=_MixedModel())
    blocks = _check_against_general(fast, general)
    assert blocks.extra_cells is not None


@pytest.mark.parametrize(
    "kind, n_fine, n_levels, smoother, cap",
    [("hb1", 4, 2, "dense", 11), ("hb2", 4, 2, "coupling", 9)],
)
def bench_multigrid_counts_on_tensor_spaces(kind, n_fine, n_levels, smoother, cap):
    """2D, two levels (counts measured in 3D, up to 3 levels: caps kept, bound
    not probed at this size; the growth over levels is a benchmark)."""
    hierarchy = _hierarchy(kind, 2, n_fine, n_levels)
    if smoother == "coupling":
        rule = Schwarz(
            patches=sm.cell_closure_patches,
            sweep_colours="coupling",
            local_solver="auto",
        )
    else:
        rule = Schwarz(
            patches=sm.cell_closure_patches,
            local_solver="inverse" if smoother == "dense" else "auto",
        )
    mg = MG(hierarchy, rule, nu_pre=1, nu_post=1)
    if smoother != "dense":
        # the factorised finest level is solved by fast diagonalisation
        assert mg._states[-1].sizes[1] == "kronecker"
    fine = hierarchy.finest
    b = _load(fine)
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=mg.build())
    assert int(n_iter) <= cap, int(n_iter)
    residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 1e-6
