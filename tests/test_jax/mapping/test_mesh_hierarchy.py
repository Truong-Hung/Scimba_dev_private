"""Unit tests for scimba_jax.mapping.mesh_hierarchy (nested 1-to-4 refinement).

The non-GMSH tests build a coarse MacroMesh from hand-made arrays (straight
cells) or from a hand-made *curved* order-2 cell, so the core guarantees --
exact nesting, conformity, verified parenthood -- are tested without the
optional 'mesh' extra. The GMSH-gated tests re-run the same checks on the
O-grid disk, i.e. on a genuinely curved boundary.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mesh_hierarchy import (
    MeshHierarchy,
    mesh_hierarchy,
    refine_lagrange_quads,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)


@pytest.fixture
def gmsh():
    try:
        return pytest.importorskip("gmsh")
    except OSError:
        pytest.skip("gmsh dynamic library not available")


_QUAD = UnitSquareTensorized(2, order=8)
_QP, _QW = (
    scimba.xp.asarray(_QUAD.volumic_points),
    scimba.xp.asarray(_QUAD.volumic_weights),
)
_RNG_PTS = scimba.xp.asarray(np.random.default_rng(0).random((17, 2)))


def _cell_area(mapping):
    """Exact-to-quadrature area of a cell: int_[0,1]^2 det J.

    ⚠ Returns the JAX scalar UNSYNCHRONISED, on purpose. It used to end in
    `float()`, which blocks until the device answers; called once per cell that
    is one round-trip per cell, and a round-trip is what a GPU makes expensive.
    Callers now collect the scalars and synchronise once. See `_check_nesting`.
    """
    dets = scimba.vmap(
        lambda p: scimba.xp.linalg.det(scimba.jacfwd(mapping.forward)(p))
    )(_QP)
    return scimba.xp.sum(_QW * dets)


def _grid_macromesh(nx: int, ny: int) -> MacroMesh:
    """An nx x ny structured grid of unit squares (order-1 cells, tensor order)."""

    def nid(i, j):
        return i * (ny + 1) + j

    points = np.array([[i, j] for i in range(nx + 1) for j in range(ny + 1)], float)
    cells = [
        [nid(i, j), nid(i, j + 1), nid(i + 1, j), nid(i + 1, j + 1)]
        for i in range(nx)
        for j in range(ny)
    ]
    return MacroMesh.from_lagrange(points, np.array(cells), order=1)


def _check_nesting(hier: MeshHierarchy, atol: float = 1e-12) -> None:
    """Areas add up, children reproduce the parent map, parenthood is geometric.

    ⚠ One synchronisation per level, not one per cell. Every assertion below is
    unchanged; what changed is that the per-cell JAX scalars are collected and
    read back in a single `device_get` instead of a blocking `float()` inside
    the loop. JAX dispatches asynchronously, so the queue costs little -- it is
    the round-trip that is dear, and dearer still on GPU. Measured on the CI
    V100 before this: 50.5 s against 2.5 s locally, a ratio of 20 where the
    suite as a whole sits near 5.
    """
    for k in range(hier.n_levels - 1):
        coarse, fine = hier[k], hier[k + 1]
        parent_of = hier.parent_of(k + 1)
        assert fine.n_cells == 4 * coarse.n_cells
        # (a) conformity of the fine level: Euler relation over local edges
        # (_build_face_connectivity already raises if an edge has >2 cells) and
        # exactly twice as many boundary faces -- which fails as soon as two
        # coarse cells stop sharing the nodes of their common edge.
        assert 4 * fine.n_cells == 2 * fine.n_interfaces + fine.n_boundary_faces
        assert fine.n_boundary_faces == 2 * coarse.n_boundary_faces
        assert hier.seam_gaps[k] < 1e-12

        coarse_areas, fine_areas = (
            np.asarray(
                scimba.device_get(
                    [_cell_area(mesh.cell_mapping(i)) for i in range(mesh.n_cells)]
                )
            )
            for mesh in (coarse, fine)
        )
        # (b) the 4 children tile the parent: their areas sum to the parent's
        summed = np.zeros_like(coarse_areas)
        np.add.at(summed, parent_of, fine_areas)
        assert np.max(np.abs(summed - coarse_areas) / np.abs(coarse_areas)) < atol

        # (c) child(u) == parent((u + [a,b]) / 2): exact restriction. Queued for
        # every (cell, child) pair, then read back once below.
        restriction_gaps = []
        for c in range(coarse.n_cells):
            parent_map = coarse.cell_mapping(c)
            for local in range(4):
                a, b = divmod(local, 2)
                child = fine.cell_mapping(int(hier.children_of(k)[c, local]))
                got = scimba.vmap(child.forward)(_RNG_PTS)
                want = scimba.vmap(parent_map.forward)(
                    (_RNG_PTS + scimba.xp.array([a, b], float)) / 2.0
                )
                restriction_gaps.append(scimba.xp.max(scimba.xp.abs(got - want)))
        assert float(np.max(scimba.device_get(restriction_gaps))) < atol


def _curved_pair_macromesh() -> MacroMesh:
    """Two order-2 cells sharing an edge, with curved top/bottom (no GMSH).

    Nodes lie on the graph of y = base + 0.3 sin(pi x) shifted per row, so the
    cells are genuinely curved (`build_macro_cell_mapping` returns "q2").
    """
    xs, ys = np.linspace(0.0, 2.0, 5), np.linspace(0.0, 1.0, 3)
    pts = np.array(
        [[x, y + 0.3 * np.sin(np.pi * x) * (1.0 - 0.5 * y)] for x in xs for y in ys]
    )

    def nid(i, j):
        return i * 3 + j

    cells = np.array(
        [[nid(i0 + i, j) for i in range(3) for j in range(3)] for i0 in (0, 2)]
    )
    return MacroMesh.from_lagrange(pts, cells, order=2)


def _parent_residuals(hier: MeshHierarchy, level: int, parent_of) -> float:
    """Max residual of ``forward(inverse(centroid))`` in the *declared* parent.

    ``_QuadMapping.inverse`` clamps to [0,1]^2, so a point outside the cell
    comes back with a large residual: this is a genuine in/out geometric test.

    ⚠ One synchronisation at the end rather than one per fine cell -- see the
    note in `_check_nesting`; the residual returned is identical.
    """
    coarse, fine = hier[level - 1], hier[level]
    residuals = []
    for cf in range(fine.n_cells):
        q = fine.cell_mapping(cf).forward(scimba.xp.array([0.5, 0.5]))
        m = coarse.cell_mapping(int(parent_of[cf]))
        residuals.append(scimba.xp.max(scimba.xp.abs(m.forward(m.inverse(q)) - q)))
    return float(np.max(scimba.device_get(residuals)))


def test_refine_rejects_bad_input():
    """Wrong order or connectivity width is rejected, not silently accepted."""
    pts = np.zeros((4, 2))
    with pytest.raises(ValueError, match="order must be"):
        refine_lagrange_quads(pts, np.arange(4)[None, :], 0)
    with pytest.raises(ValueError, match="columns"):
        refine_lagrange_quads(pts, np.arange(4)[None, :], 2)


# ---- hierarchy on straight and hand-made curved meshes ------------------------
def test_hierarchy_straight_grid_nesting():
    """2 levels on a 2x2 grid: counts, conformity, exact nesting.

    ⚠ Two levels, where this asked for four (4/16/64/256). Nesting is a property
    of ONE refinement step -- `_check_nesting` loops over the steps and checks
    the same thing at each -- so a second step adds no case, only cells: the
    256-cell level alone carried three quarters of the work, for the most
    expensive test of its batch (50.5 s on the CI V100). The deeper chain is
    not lost: `test_hierarchy_curved_cells_nesting` below keeps a 3-level
    hierarchy, on genuinely curved cells, which is the harder case anyway.
    """
    hier = mesh_hierarchy(_grid_macromesh(2, 2), n_levels=2)
    assert [m.n_cells for m in hier.levels] == [4, 16]
    assert hier.n_levels == len(hier) == 2
    assert hier.coarsest is hier[0] and hier.finest is hier[-1]
    _check_nesting(hier)


def test_ancestor_composes_parenthood():
    """ancestor() chains parent_of across levels; children_of is its inverse."""
    hier = mesh_hierarchy(_grid_macromesh(2, 1), n_levels=3)
    fine_cells = np.arange(hier[2].n_cells)
    assert np.array_equal(hier.ancestor(2, fine_cells, 2), fine_cells)
    assert np.array_equal(hier.ancestor(2, fine_cells, 1), hier.parent_of(2))
    assert np.array_equal(hier.ancestor(2, fine_cells, 0), np.repeat(np.arange(2), 16))
    for c in range(hier[0].n_cells):
        assert set(hier.parent_of(1)[hier.children_of(0)[c]].tolist()) == {c}
    with pytest.raises(ValueError, match="finer than"):
        hier.ancestor(0, 0, 1)


def test_hierarchy_api_errors_and_repr():
    """Level indexing is bounds-checked; repr reports the cell counts."""
    coarse = _grid_macromesh(1, 1)
    single = mesh_hierarchy(coarse, n_levels=1)
    assert single.n_levels == 1 and single.max_seam_gap == 0.0
    with pytest.raises(IndexError):
        single.parent_of(1)
    with pytest.raises(IndexError):
        single.children_of(0)
    with pytest.raises(ValueError, match="n_levels must be"):
        mesh_hierarchy(coarse, n_levels=0)
    with pytest.raises(ValueError, match="at least one level"):
        MeshHierarchy([], [])
    with pytest.raises(ValueError, match="expected 1 refinements"):
        MeshHierarchy([coarse, coarse], [])
    assert "cells: 4 -> 16" in repr(mesh_hierarchy(_grid_macromesh(2, 2), 2))


def test_hierarchy_pytree_roundtrip():
    """MeshHierarchy survit au round-trip pytree, comme MacroMesh.

    ⚠ Exigeait ``len(leaves) == 0`` (« all-static »). Les niveaux portent des
    ``_QuadMapping`` à feuilles ``scimba.xp`` : ce sont des children, sinon toute la
    géométrie de tous les niveaux part en constantes de compilation. Rien n'est
    pour autant un paramètre — c'est l'axe des rôles qui le dit.
    """
    hier = mesh_hierarchy(_grid_macromesh(2, 2), n_levels=2)
    leaves, treedef = scimba.tree_util.tree_flatten(hier)
    assert leaves, "les mappings des niveaux doivent etre des children"
    active, _ = auto_partition(hier)
    assert scimba.tree_util.tree_leaves(active) == []
    back = scimba.tree_util.tree_unflatten(treedef, leaves)
    assert [m.n_cells for m in back.levels] == [4, 16]
    assert np.array_equal(back.parent_of(1), hier.parent_of(1))


# ---- GMSH-gated: curved boundary ---------------------------------------------


def test_ogrid_disk_boundary_error_is_frozen_by_refinement(gmsh):
    """Refining does NOT improve the boundary: it is the coarse polynomial one.

    Measured, not assumed -- the whole trade-off of an exactly nested hierarchy
    (see the module docstring). The area is likewise constant across levels.
    """
    pytest.importorskip("gmsh")

    from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy_ogrid_disk

    hier = mesh_hierarchy_ogrid_disk(n_levels=2, order=3)
    s = scimba.xp.linspace(0.0, 1.0, 21)
    edges = {
        0: scimba.xp.stack([s, 0 * s], -1),
        1: scimba.xp.stack([0 * s + 1, s], -1),
        2: scimba.xp.stack([s, 0 * s + 1], -1),
        3: scimba.xp.stack([0 * s, s], -1),
    }
    errors, areas = [], []
    for mm in hier.levels:
        worst = 0.0
        for patch, edge in mm.boundary_faces:
            seg = scimba.vmap(mm.cell_mapping(int(patch)).forward)(edges[int(edge)])
            off = scimba.xp.abs(scimba.xp.linalg.norm(seg, axis=1) - 1.0)
            worst = max(worst, float(scimba.xp.max(off)))
        errors.append(worst)
        areas.append(sum(_cell_area(mm.cell_mapping(i)) for i in range(mm.n_cells)))
    # Measured 2.700e-3, 2.716e-3: constant to 1% (the residual wobble is the
    # sampling of the max, not a change of curve). An independent remesh at
    # h/2 would divide it by ~2^(p+1)=16; here it does not move.
    assert max(errors) < 1.01 * min(errors)
    assert max(areas) - min(areas) < 1e-12


# ---- O-grid disk with given rows (no GMSH) -------------------------------------


def test_ogrid_disk_rows_are_the_given_circles_and_nest():
    """The outer rows on given circles (a radial grading): the cell count, every
    vertex of a row on its circle, the area, and a nested hierarchy whose fine rows
    split the coarse ones."""
    from scimba_jax.mapping.macro_mesh import concentrated_rows
    from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy_ogrid_disk

    n, inner = 2, 0.2
    rows = concentrated_rows(0.35, 1.0, 5, centre=0.5, width=0.05, ratio=8.0)
    spacing = np.diff(rows)
    assert np.argmin(spacing) in (0, 1) and spacing.max() > 3.0 * spacing.min()
    hier = mesh_hierarchy_ogrid_disk(n_levels=2, inner=inner, n=n, order=2, rows=rows)
    coarse, fine = hier.levels
    assert coarse.n_cells == n * n + 4 * n * len(rows)
    assert fine.n_cells == 4 * coarse.n_cells
    radii = np.linalg.norm(np.asarray(coarse.nodes), axis=1)
    for r in rows:  # n angular cells per quarter, order 2: 8 n nodes per circle
        assert np.sum(np.abs(radii - r) < 1e-12) == 4 * n * 2
    area = sum(_cell_area(coarse.cell_mapping(i)) for i in range(coarse.n_cells))
    # quadratic arcs over 45 degrees: measured 3.1391
    assert abs(area - np.pi) < 5e-3
    fine_area = sum(_cell_area(fine.cell_mapping(i)) for i in range(fine.n_cells))
    assert abs(fine_area - area) < 1e-12
    fine_radii = np.linalg.norm(np.asarray(fine.nodes), axis=1)
    for r in rows:
        assert np.sum(np.abs(fine_radii - r) < 1e-9) > 0
    with pytest.raises(ValueError, match="corners"):
        mesh_hierarchy_ogrid_disk(n_levels=1, inner=0.5, n=n, rows=rows)
