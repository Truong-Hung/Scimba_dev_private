"""Unit tests for scimba_jax.mapping.macro_mesh.

Connectivity / orientation / pytree tests build a MacroMesh from hand-made arrays
(no GMSH). The generator and high-level-API tests are gated on the optional
'mesh' extra via ``pytest.importorskip``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)


@pytest.fixture
def gmsh():
    try:
        return pytest.importorskip("gmsh")
    except OSError:
        pytest.skip("gmsh dynamic library not available")


def _grid_macromesh(nx: int, ny: int) -> MacroMesh:
    """An ``nx``×``ny`` structured grid of unit squares (order-1 bilinear cells).

    Cells are given in tensor order ``i*(p+1)+j`` with ``p=1`` (nodes at
    ``(0,0),(0,1),(1,0),(1,1)``), so ``from_lagrange`` builds bilinear mappings.
    """

    def nid(i, j):
        return i * (ny + 1) + j

    points = np.array([[i, j] for i in range(nx + 1) for j in range(ny + 1)], float)
    cells = [
        [nid(i, j), nid(i, j + 1), nid(i + 1, j), nid(i + 1, j + 1)]
        for i in range(nx)
        for j in range(ny)
    ]
    return MacroMesh.from_lagrange(points, np.array(cells), order=1)


def test_neighbor_symmetry():
    """neighbor(neighbor(p, e)) == (p, e) with matching orientation."""
    mm = _grid_macromesh(3, 2)
    for p in range(mm.n_cells):
        for e in range(4):
            q, f, rev = mm.neighbor(p, e)
            if q != -1:
                assert mm.neighbor(q, f) == (p, e, rev)


def test_face_connectivity_matches_the_per_cell_loop():
    """The sort-based grouping reproduces the per-cell dict loop, exactly.

    ``_build_face_connectivity`` used to walk every macro-cell and every local
    edge in Python and group them in a ``dict`` of ``frozenset``s; it now
    groups them by sorting. What could drift is not the adjacency (the other
    tests would catch that) but the EMISSION ORDER of ``interface_faces`` and
    ``boundary_faces``, which the dict gave for free -- first appearance of
    each macro-edge -- and which nothing else pins down. The reference below
    is that loop, inlined.
    """
    from scimba_jax.mapping.macro_mesh import (
        _EDGE_CORNER_SLOTS,
        _build_face_connectivity,
        _corner_cols,
        macro_mesh_ogrid_disk,
    )

    def reference(cells, order):
        n = cells.shape[0]
        ccols = _corner_cols(order)
        nb_p = -np.ones((n, 4), dtype=int)
        nb_e = -np.ones((n, 4), dtype=int)
        nb_r = np.zeros((n, 4), dtype=bool)
        edge_map = {}
        for p in range(n):
            for e, (sa, sb) in enumerate(_EDGE_CORNER_SLOTS):
                a, b = int(cells[p, ccols[sa]]), int(cells[p, ccols[sb]])
                edge_map.setdefault(frozenset((a, b)), []).append((p, e, (a, b)))
        interface, boundary = [], []
        for occ in edge_map.values():
            if len(occ) == 1:
                boundary.append(occ[0][:2])
                continue
            (p1, e1, (a1, b1)), (p2, e2, (a2, b2)) = occ
            nb_p[p1, e1], nb_e[p1, e1] = p2, e2
            nb_p[p2, e2], nb_e[p2, e2] = p1, e1
            nb_r[p1, e1] = nb_r[p2, e2] = not (a1 == a2 and b1 == b2)
            interface.append((p1, e1, p2, e2))
        return (
            nb_p,
            nb_e,
            nb_r,
            np.array(interface, dtype=int).reshape(-1, 4),
            np.array(boundary, dtype=int).reshape(-1, 2),
        )

    # A structured grid, and the O-grid disk whose petals are the cells whose
    # local edges disagree on orientation (the `reversed` flag).
    for mesh in (_grid_macromesh(3, 2), macro_mesh_ogrid_disk(n=2, order=2)):
        got = _build_face_connectivity(mesh.cells, mesh.order)
        for a, b in zip(got, reference(mesh.cells, mesh.order)):
            assert np.array_equal(a, b)
    assert mesh.neighbor_reversed.any(), "the O-grid must exercise `reversed`"


def test_adjacency_matrices_symmetric():
    """Cell- and node-adjacency matrices are symmetric; cell edges = interfaces."""
    mm = _grid_macromesh(3, 3)
    a_cell = mm.cell_adjacency_matrix()
    a_node = mm.node_adjacency_matrix()
    assert a_cell.shape == (mm.n_cells, mm.n_cells)
    assert bool((a_cell == a_cell.T).all())
    assert bool((a_node == a_node.T).all())
    assert mm.cell_edges.shape[0] == mm.n_interfaces
    # sparse variant matches dense
    sp = mm.node_adjacency_matrix(sparse=True)
    assert bool((sp.toarray() == a_node).all())


def test_pytree_roundtrip_preserves_mesh():
    """MacroMesh survives tree_flatten/unflatten.

    ⚠ This test used to require ``len(leaves) == 0`` ("all-static geometry").
    That was the old rule: the only way not to differentiate an array was to
    put it in the ``aux_data``. The ``_QuadMapping`` are pytrees with
    ``scimba.xp`` leaves: they are CHILDREN, otherwise their ``coords`` become
    compilation constants again and two identical macro-meshes no longer
    share a treedef. The rest (nodes, connectivity, tables) is ``numpy`` and
    stays static by itself. What must stay true: nothing is a parameter.
    """
    mm = _grid_macromesh(2, 2)
    leaves, treedef = scimba.tree_util.tree_flatten(mm)
    assert leaves, "the mappings must be children"
    active, _ = auto_partition(mm)
    assert scimba.tree_util.tree_leaves(active) == []
    mm2 = scimba.tree_util.tree_unflatten(treedef, leaves)
    assert mm2.n_cells == mm.n_cells
    assert mm2.n_interfaces == mm.n_interfaces
    x = mm2.forward(0, scimba.xp.array([0.3, 0.7]))
    assert (
        float(
            scimba.xp.max(
                scimba.xp.abs(mm2.inverse(0, x) - scimba.xp.array([0.3, 0.7]))
            )
        )
        < 1e-12
    )


# ---- GMSH-gated: generators and high-level API --------------------------------
def _cell_audit(m, g):
    q = scimba.vmap(m.forward)(g)
    err = scimba.xp.max(scimba.xp.abs(scimba.vmap(m.inverse)(q) - g))
    det = scimba.xp.min(
        scimba.vmap(lambda p: scimba.xp.linalg.det(scimba.jacfwd(m.forward)(p)))(g)
    )
    return err, det


def _audit_inverse_and_jacobian(mm):
    """Max inverse round-trip error and min det J over all cells."""
    g = scimba.xp.stack(
        scimba.xp.meshgrid(scimba.xp.linspace(0, 1, 6), scimba.xp.linspace(0, 1, 6)), -1
    ).reshape(-1, 2)
    audit = scimba.jit(_cell_audit)  # one program per mapping type, not per cell
    c2, md = 0.0, 1e18
    for i in range(mm.n_cells):
        err, det = audit(mm.cell_mapping(i), g)
        c2, md = max(c2, float(err)), min(md, float(det))
    return c2, md


def test_disk_is_a_valid_unstructured_mesh(gmsh):
    """macro_mesh_disk: a free (non-block-structured) disk, valid and invertible."""
    pytest.importorskip("gmsh")

    from scimba_jax.mapping.macro_mesh import macro_mesh_disk, macro_mesh_ogrid_disk

    mm = macro_mesh_disk(order=2, mesh_size=0.4)
    assert mm.n_cells > 5  # more than the O-grid's fixed 5 macro-cells
    assert 4 * mm.n_cells == 2 * mm.n_interfaces + mm.n_boundary_faces
    c2, md = _audit_inverse_and_jacobian(mm)
    assert c2 < 1e-12 and md > 0.0

    mm_ogrid = macro_mesh_ogrid_disk(order=2, n=1)
    assert mm.n_cells != mm_ogrid.n_cells  # genuinely a different mesh, not O-grid


def test_piecewise_smooth_hole_keeps_its_corners_and_grades_the_size(gmsh):
    """A hole given as two splines meets at sharp corners; a size callable grades.

    A lens: two circular arcs from (-1, 0) to (1, 0). As ONE closed spline
    the corners would be rounded off and no node would sit on them; as two
    pieces both corners are nodes of the mesh. The graded size puts small
    cells at the hole and large ones at the far boundary.
    """
    pytest.importorskip("gmsh")

    from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops

    theta = np.linspace(np.pi / 4, 3 * np.pi / 4, 15)
    radius = np.sqrt(2.0)
    upper = np.stack([radius * np.cos(theta), radius * np.sin(theta) - 1.0], axis=1)
    lower = np.stack(
        [radius * np.cos(theta[::-1]), 1.0 - radius * np.sin(theta[::-1])], axis=1
    )
    corners = np.array([[1.0, 0.0], [-1.0, 0.0]])

    def size(x, y):
        return float(min(0.15 + 0.3 * np.hypot(x, y), 2.0))

    mm = macro_mesh_from_loops(
        ExactCircle(0.0, 0.0, 8.0), holes=[[upper, lower]], order=1, mesh_size=size
    )
    nodes = np.asarray(mm.nodes)
    for corner in corners:
        assert np.linalg.norm(nodes - corner, axis=1).min() < 1e-9
    assert 4 * mm.n_cells == 2 * mm.n_interfaces + mm.n_boundary_faces
    # Graded: cells near the hole are much smaller than at the far boundary.
    centres = nodes[np.asarray(mm.cells)[:, :4]].mean(axis=1)
    spans = np.ptp(nodes[np.asarray(mm.cells)[:, :4]], axis=1).max(axis=1)
    near, far = (
        spans[np.linalg.norm(centres, axis=1) < 1.5],
        spans[np.linalg.norm(centres, axis=1) > 6],
    )
    assert near.mean() < 0.3 * far.mean()


def test_a_region_smaller_than_the_mesh_size_is_still_meshed(gmsh):
    """A 0.2 square at ``h = 0.3``: each side gets two segments, all quads.

    With one segment per side GMSH's full-quad recombination stops with "1D
    mesh cannot be divided by 2" (the 1.2 cm MAST-U solenoid at 3 cm).
    """
    from scimba_jax.mapping.macro_mesh import ExactHalfDisk, macro_mesh_from_regions

    small = np.array([[1.0, 0.0], [1.2, 0.0], [1.2, 0.2], [1.0, 0.2]])
    macro, region = macro_mesh_from_regions(
        ExactHalfDisk(5.0), [small], order=1, mesh_size=0.3
    )
    corners = np.asarray(macro.nodes)[np.asarray(macro.cells)[:, [0, 1, 3, 2]]]
    x, y = corners[..., 0], corners[..., 1]
    area = 0.5 * np.abs(
        np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1)
    )
    assert np.sum(region == 1) >= 4
    assert np.isclose(area[region == 1].sum(), 0.04, rtol=1e-12)


def test_second_order_inverse_expansion_reads_the_map_curvature():
    """``inverse_expansion_order = 2``: the Hessian of ``F^-1`` at a patch point.

    The exact inverse of a polar sector is ``(r - 1, theta / w)``; order 1
    drops the ``-J^-1 D^2 F[J^-1, J^-1]`` term and is wrong by O(1) there.
    """
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        BlockStructuredMesh,
    )
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors

    macro = macro_mesh_annulus_sectors(1.0, 2.0, [0.0, 1.0, 2.5])
    x_hat = scimba.xp.array([0.3, 0.6])
    cell, n = 3, 2  # cell (1, 1) of 2 x 2: logical point (0.65, 0.8)
    y = (np.array([1, 1]) + np.asarray(x_hat)) / n

    def exact(x):
        r = scimba.xp.sqrt(x[0] * x[0] + x[1] * x[1])
        theta = scimba.xp.arctan2(x[1], x[0])
        return scimba.xp.stack([(r - 1.0) * n - 1.0, theta * n - 1.0])

    point = macro.mappings[0].forward(scimba.xp.asarray(y))
    reference = np.asarray(scimba.jacfwd(scimba.jacfwd(exact))(point))
    gaps = {}
    for order in (1, 2):
        block = BlockStructuredMesh(
            macro,
            n,
            UnitSquareTensorized(dim=2, order=2),
            inverse_expansion_order=order,
        )
        mesh = block.meshes[0]

        def expansion(x, mesh=mesh):
            return mesh.local_inverse_expansion(cell, x_hat, x)

        assert float(scimba.xp.max(scimba.xp.abs(expansion(point) - x_hat))) < 1e-14
        hessian = np.asarray(scimba.jacfwd(scimba.jacfwd(expansion))(point))
        gaps[order] = np.abs(hessian - reference).max()
    # Measured 3e-16 (order 2) against 0.73 (order 1).
    assert gaps[2] < 1e-12 and gaps[1] > 1e-2, gaps


def test_rectangle_is_a_conforming_straight_grid(order=1):
    """``macro_mesh_rectangle``: counts, straight cells, the order-1 grid's cells."""
    from scimba_jax.mapping.macro_mesh import macro_mesh_rectangle

    mesh = macro_mesh_rectangle((0.2, 2.0), (-1.0, 1.0), (3, 2), order=order)
    assert mesh.n_cells == 6
    assert mesh.n_nodes == (3 * order + 1) * (2 * order + 1)
    assert mesh.n_interfaces == 7  # 2 x 2 vertical and 3 x 1 horizontal faces
    assert all(kind == "bilinear" for kind in mesh.cell_types)
    # The corners of every cell are the grid's: the area is the rectangle's.
    coords = mesh.nodes[mesh.cells]
    lo, hi = coords.min(axis=1), coords.max(axis=1)
    assert np.isclose(np.prod(hi - lo, axis=1).sum(), 1.8 * 2.0)
    assert np.allclose(np.prod(hi - lo, axis=1), 0.6 * 1.0)


def test_the_ogrid_polar_ring_is_polar_beyond_the_ring():
    """Nine patches: the square, four to the ring, four exact polar sectors.
    The maps agree on every interface (the same points from both sides), the
    sectors are polar (radius affine in y0, angle in y1), the corner nodes
    are where the maps put them and the Jacobians keep one sign."""
    from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_polar_ring

    macro = macro_mesh_ogrid_polar_ring(1.0, 0.15, 0.4)
    assert macro.n_cells == 9 and len(macro.interface_faces) == 16
    assert len(macro.boundary_faces) == 4
    s = np.linspace(0.0, 1.0, 7)

    def side(patch, edge):
        axis, value = {0: (0, 0.0), 1: (0, 1.0), 2: (1, 0.0), 3: (1, 1.0)}[edge]
        y = np.zeros((s.size, 2))
        y[:, axis], y[:, 1 - axis] = value, s
        f = macro.mappings[patch].forward
        return np.stack([np.asarray(f(scimba.xp.asarray(p))) for p in y])

    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        macro_face_side,
    )

    for p, e_p, q, e_q in np.asarray(macro.interface_faces):
        a = side(int(p), _edge_of(macro_face_side(2, int(e_p))))
        b = side(int(q), _edge_of(macro_face_side(2, int(e_q))))
        gap = min(np.abs(a - b).max(), np.abs(a - b[::-1]).max())
        assert gap < 1e-14, (p, q, gap)
    rng = np.random.default_rng(0)
    for patch in range(9):
        f = macro.mappings[patch].forward
        y = rng.random((20, 2))
        jac = np.stack(
            [
                np.linalg.det(np.asarray(scimba.jacfwd(f)(scimba.xp.asarray(p))))
                for p in y
            ]
        )
        assert np.all(jac > 0.0), patch
        for c, corner in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            x = np.asarray(f(scimba.xp.asarray(np.array(corner, dtype=float))))
            assert np.abs(x - macro.nodes[macro.cells[patch][c]]).max() < 1e-14
        if patch >= 5:
            x = np.stack([np.asarray(f(scimba.xp.asarray(p))) for p in y])
            r = np.hypot(x[:, 0], x[:, 1])
            assert np.abs(r - (0.4 + 0.6 * y[:, 0])).max() < 1e-14
            inv = np.stack(
                [
                    np.asarray(macro.mappings[patch].inverse(scimba.xp.asarray(q)))
                    for q in x
                ]
            )
            assert np.abs(inv - y).max() < 1e-12


def _edge_of(side):
    """``(axis, is_max)`` -> the edge numbering of the test's ``side``."""
    axis, is_max = side
    return 2 * axis + int(is_max)
