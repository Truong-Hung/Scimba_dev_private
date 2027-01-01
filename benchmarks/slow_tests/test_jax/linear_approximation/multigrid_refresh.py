"""Slow runs moved from tests/test_jax/linear_approximation/test_multigrid_refresh.py (each over 10 s cold); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_multigrid_refresh import (
    CASES,
    FIRST,
    ON_CPU,
    SECOND,
    THIRD,
    N,
    _action_gap,
    _compilations,
    _conductivity,
    _cycle_of,
    _one,
    _zero,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schwarz import (
    Schwarz,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.functional_fields import ParametricField


@pytest.mark.parametrize("kind", ["cell-list", "container"])
def bench_a_cell_list_and_a_container_refresh(kind):
    """Nested cell-list levels (Schwarz on cell blocks) and a C^1 container
    (the patchwise fast diagonalisation): measured gaps 2e-16 and 8e-16.
    One case per test (each pays its own compilations).
    """
    from test_jax.linear_approximation import test_cell_maps as cell_maps
    from test_jax.linear_approximation import test_patch_fast_diagonalisation as pfd

    from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (  # noqa: E501
        ConformingBlockStructuredFEscheme,
    )
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        physical_boundary_sides,
    )
    from scimba_jax.linear_approximation.meshes.cell_maps import (
        PatchCells,
        cells_hierarchy,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_nested,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    def model(params, sides):
        out = AbstractPhysicalWeakModel(dim=2)
        out.add_weak_form(
            "main",
            EllipticWeakForm(dim=2, A=ParametricField(_conductivity, params), f=_one),
        )
        for side in sides:
            out.add_boundary_condition(side, Dirichlet(_zero))
        return out

    cells = PatchCells([cell_maps._Piece(0.0), cell_maps._Piece(1.0)], [(2, 3), (2, 3)])
    meshes = cells_hierarchy(
        [cells], 2, cell_maps._quad(4), refines=(1, 2), coarse_order=1
    )

    def cell_levels(params):
        def scheme(mesh):
            base = cell_maps._fe_scheme(mesh, mesh.order)
            return EllipticFEscheme(model(params, ("boundary",)), base.variables)

        return build_hierarchy_nested(scheme, meshes, coarse_blocks="galerkin")

    def container(n, params):
        macro, block, extraction = pfd._section("bs", n)
        sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
        every = tuple(sorted({s for patch in sides for s in patch}))
        schemes = [
            EllipticFEscheme(
                model(params, every),
                pfd._space(mesh, "bs"),
                boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            )
            for p, mesh in enumerate(block.meshes)
        ]
        return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)

    def container_levels(params):
        return build_hierarchy_structured(
            lambda c: container(c[0], params), (2,), 2, coarse_blocks="galerkin"
        )

    for levels_of, smoother in {
        "cell-list": [(cell_levels, lambda: Schwarz(patches=cell_maps._CellBlocks()))],
        "container": [(container_levels, lambda: None)],
    }[kind]:
        first = levels_of(FIRST)
        mg = MG(first, smoother(), 1, 1)
        plan = mg.refresh_plan()
        second = levels_of(SECOND)
        refreshed = mg.refreshed(plan, scheme=second.finest.scheme)
        fresh = MG(second, smoother(), 1, 1)
        gap = _action_gap(fresh, refreshed, fresh.hierarchy.finest.n_dofs)
        assert gap < 1e-12, gap
        third = levels_of(THIRD).finest.scheme
        _, count = _compilations(lambda: mg.refreshed(plan, scheme=third))
        assert count == 0, count


@pytest.mark.parametrize("case", list(CASES))
def bench_every_smoother_refreshes_to_a_fresh_set_up(case):
    """Same action as a set-up on the new operator, same treedef, no compilation.

    The action is compared, not the leaves: a fast diagonalisation's
    eigenvectors may come out with other signs. Measured: gaps 0 to 6e-16
    (float32: 0), 0 compilations for the third values.
    """
    scheme, smoother, kw = CASES[case]
    mg = _cycle_of(scheme, smoother, FIRST, **kw)
    plan = mg.refresh_plan()
    refreshed = mg.refreshed(plan, scheme=scheme(N, SECOND))
    assert scimba.tree_util.tree_structure(refreshed) == (
        scimba.tree_util.tree_structure(mg)
    )
    fresh = _cycle_of(scheme, smoother, SECOND, **kw)
    gap = _action_gap(fresh, refreshed, fresh.hierarchy.finest.n_dofs)
    tol = 1e-5 if "float32" in case else (1e-12 if ON_CPU else 1e-9)
    assert gap < tol, gap
    third = scheme(N, THIRD)
    _, count = _compilations(lambda: mg.refreshed(plan, scheme=third))
    assert count == 0, f"{count} compilations for a refresh with new values"
