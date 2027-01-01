"""Sparse graph data built from meshes and point clouds."""

import itertools

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_rectilinear
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.data_for_no.hierarchic_mesh_data import (
    HierarchicMeshData,
)
from scimba_jax.neural_operator.data_for_no.hierarchic_point_cloud_data import (
    HierarchicPointCloudData,
)
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData


def _structured(n_cells):
    return Mesh(
        dim=2,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=2, order=2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _unstructured(n_cells=(2, 1), order=1):
    """Regular cells written in the tensor-node order expected by the mesh."""
    nx, ny = n_cells
    side_x, side_y = nx * order + 1, ny * order + 1
    nodes = np.array(
        [
            [i / (side_x - 1), j / (side_y - 1)]
            for i in range(side_x)
            for j in range(side_y)
        ]
    )
    cells = [
        [
            (r * order + a) * side_y + c * order + b
            for a, b in itertools.product(range(order + 1), repeat=2)
        ]
        for r in range(nx)
        for c in range(ny)
    ]
    return UnstructuredMesh(
        nodes=nodes,
        cells=np.asarray(cells),
        ref_quad=UnitSquareTensorized(dim=2, order=2),
        order=order,
    )


def test_structured_mesh_cell_graph_and_sparse_layer_neighbors():
    data = MeshData(
        dim=2,
        mesh=_structured((3, 1)),
        density=lambda points: 2.0 + points[:, 0],
    )

    assert data.entity == "cells"
    assert data.n_nodes == 3
    assert data.n_edges == 4
    np.testing.assert_array_equal(data.degrees, [1, 2, 1])

    senders, receivers = data.build_neighbors(n_layers=2)
    assert set(zip(np.asarray(senders), np.asarray(receivers))) == {
        (0, 1),
        (1, 0),
        (1, 2),
        (2, 1),
        (0, 2),
        (2, 0),
    }
    x = scimba.xp.arange(6.0).reshape(3, 2)
    np.testing.assert_allclose(data.laplacian_matvec(x), [[-2, -2], [0, 0], [2, 2]])
    np.testing.assert_allclose(
        scimba.jit(data.adjacency_matvec)(x), [[2, 3], [4, 6], [2, 3]]
    )
    compiled = scimba.jit(lambda graph, values: graph.laplacian_matvec(values))
    np.testing.assert_allclose(compiled(data, x), [[-2, -2], [0, 0], [2, 2]])
    np.testing.assert_allclose(data.integrate(scimba.xp.ones(3)), 2.5)
    np.testing.assert_allclose(data.sampling_density(), [1.0, 1.0, 1.0])

    nodal = MeshData(dim=2, mesh=_structured((2, 1)), entity="nodes")
    assert nodal.n_nodes == 6
    assert nodal.n_edges == 14
    np.testing.assert_allclose(
        nodal.integration_weights(), [0.125, 0.125, 0.25, 0.25, 0.125, 0.125]
    )


def test_unstructured_cell_and_nodal_graphs_have_the_expected_topology():
    mesh = _unstructured()
    cell_data = MeshData(dim=2, mesh=mesh)
    node_data = MeshData(dim=2, mesh=mesh, entity="nodes")

    assert cell_data.n_nodes == 2
    assert cell_data.n_edges == 2
    # Two Q1 cells: six geometric nodes, seven unique undirected grid edges.
    assert node_data.n_nodes == 6
    assert node_data.n_edges == 14
    np.testing.assert_array_equal(node_data.degrees, [2, 2, 3, 3, 2, 2])
    np.testing.assert_allclose(cell_data.sampling_density(), [1.0, 1.0])
    np.testing.assert_allclose(
        node_data.integration_weights(), [0.125, 0.125, 0.25, 0.25, 0.125, 0.125]
    )
    np.testing.assert_allclose(
        node_data.integrate(scimba.xp.ones(node_data.n_nodes)), 1.0
    )


def test_block_structured_interfaces_are_added_to_the_cell_graph():
    # Collinear vertices deliberately leave two macro-cells in the rectangle.
    macro = macro_mesh_rectilinear(
        np.asarray([[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1]])
    )
    block = BlockStructuredMesh(macro, (2, 1), UnitSquareTensorized(dim=2, order=2))
    data = MeshData(dim=2, mesh=block)

    assert len(block.meshes) == 2
    assert data.n_nodes == 4
    # A four-cell chain: two local patch edges and one interface edge.
    assert data.n_edges == 6
    np.testing.assert_array_equal(np.sort(np.asarray(data.degrees)), [1, 1, 2, 2])
    np.testing.assert_allclose(data.sampling_density(), [0.5, 0.5, 0.5, 0.5])

    nodal = MeshData(dim=2, mesh=block, entity="nodes")
    assert nodal.n_nodes == 10
    assert nodal.n_edges == 26
    np.testing.assert_allclose(nodal.integrate(scimba.xp.ones(nodal.n_nodes)), 2.0)

    non_conforming = BlockStructuredMesh(
        macro, [(2, 1), (1, 1)], UnitSquareTensorized(dim=2, order=2)
    )
    nodal_non_conforming = MeshData(dim=2, mesh=non_conforming, entity="nodes")
    assert nodal_non_conforming.n_nodes == 8
    np.testing.assert_allclose(
        nodal_non_conforming.integrate(scimba.xp.ones(nodal_non_conforming.n_nodes)),
        2.0,
    )


def test_nested_macro_mesh_becomes_a_jittable_graph_hierarchy():
    macro = macro_mesh_rectilinear(np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]]))
    macro_hierarchy = mesh_hierarchy(macro, n_levels=3)
    data = HierarchicMeshData.from_mesh_hierarchy(
        macro_hierarchy, UnitSquareTensorized(dim=2, order=2)
    )

    assert data.n_levels == 3
    assert [level.n_nodes for level in data.levels] == [1, 4, 16]
    np.testing.assert_array_equal(data.parents[0], [0, 0, 0, 0])
    np.testing.assert_array_equal(data.parents[1], np.repeat(np.arange(4), 4))
    transfer = data.transfer_info(1)
    np.testing.assert_array_equal(transfer.children, np.arange(16))
    np.testing.assert_array_equal(transfer.child_offsets, [0, 4, 8, 12, 16])
    np.testing.assert_array_equal(
        transfer.parent_of[transfer.children], np.repeat(np.arange(4), 4)
    )
    assert data.parent_of(2, 11) == 2
    np.testing.assert_array_equal(data.children_of(1, 2), [8, 9, 10, 11])

    coarse = scimba.xp.asarray([[2.0, -1.0]])
    fine = data.prolong(0, coarse)
    np.testing.assert_allclose(fine, np.repeat(coarse, 4, axis=0))
    np.testing.assert_allclose(data.restrict_mean(0, fine), coarse)
    pooled = scimba.jit(lambda hierarchy, values: hierarchy.restrict_mean(0, values))(
        data, fine
    )
    np.testing.assert_allclose(pooled, coarse)


def test_block_structured_hierarchy_preserves_patches_and_interfaces():
    macro = macro_mesh_rectilinear(
        np.asarray([[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1]])
    )
    quadrature = UnitSquareTensorized(dim=2, order=2)
    coarse = BlockStructuredMesh(macro, (1, 1), quadrature)
    fine = BlockStructuredMesh(macro, (2, 2), quadrature)
    data = HierarchicMeshData.from_block_meshes([coarse, fine])

    assert [level.n_nodes for level in data.levels] == [2, 8]
    # The graph still includes the inter-patch faces at the fine level.
    assert data.finest.n_edges == 20
    transfer = data.transfer_info(0)
    np.testing.assert_array_equal(transfer.parent_of, np.repeat(np.arange(2), 4))
    np.testing.assert_array_equal(transfer.child_offsets, [0, 4, 8])
    assert data.parent_of(1, 6) == 1
    np.testing.assert_array_equal(data.children_of(0, 1), [4, 5, 6, 7])

    coarse_values = scimba.xp.asarray([[1.0], [3.0]])
    np.testing.assert_allclose(
        data.restrict_mean(0, data.prolong(0, coarse_values)), coarse_values
    )


def test_point_cloud_clustering_builds_complete_spatial_levels():
    points = np.asarray([[i, j] for i in range(4) for j in range(4)], dtype=float)
    fine = PointCloudData.from_points(points, radii=(1.1, 2.1))
    data = HierarchicPointCloudData.from_fine(fine, n_levels=3)

    assert [level.cloud_size for level in data.levels] == [1, 4, 16]
    assert data.finest is fine
    assert all(level.radii == fine.radii for level in data.levels)
    np.testing.assert_allclose(
        [level.integrate(scimba.xp.ones(level.cloud_size)) for level in data.levels],
        [1.0, 1.0, 1.0],
    )
    np.testing.assert_array_equal(data.parents[0], [0, 0, 0, 0])
    np.testing.assert_array_equal(
        np.bincount(np.asarray(data.parents[1]), minlength=4), [4, 4, 4, 4]
    )
    assert data.parent_of(2, 9) in range(4)
    assert len(data.children_of(1, data.parent_of(2, 9))) == 4

    coarse_values = scimba.xp.asarray([[2.0]])
    middle_values = data.prolong(0, coarse_values)
    fine_values = data.prolong(1, middle_values)
    np.testing.assert_allclose(data.restrict_mean(1, fine_values), middle_values)
    np.testing.assert_allclose(data.restrict_mean(0, middle_values), coarse_values)
    pooled = scimba.jit(lambda hierarchy, values: hierarchy.restrict_mean(1, values))(
        data, fine_values
    )
    np.testing.assert_allclose(pooled, middle_values)


def test_radius_neighbors_are_compact_and_grid_uses_dynamic_coordinates():
    domain = HypercubeND([(0.0, 1.0), (-1.0, 1.0)])
    grid = GridData(dim=2, domain=domain, grid_refinement=(3, 4))
    assert grid.grid.shape == (3, 4, 2)
    np.testing.assert_allclose(grid.grid_size, [0.5, 2.0 / 3.0])

    class Sampler:
        def sample(self, key, n):
            return key, scimba.xp.asarray([[0.0], [0.5], [1.0]])[:n]

    data = PointCloudData(dim=1, sampler=Sampler(), cloud_size=3, radii=(0.51, 1.01))
    assert data.n_edges == 6
    np.testing.assert_array_equal(data.neighbor_offsets, [0, 2, 4, 6])
    np.testing.assert_array_equal(data.counts.sum(axis=0), [4, 6])
    np.testing.assert_allclose(data.distances, [0.5, 1.0, 0.5, 0.5, 1.0, 0.5])
    weighted = PointCloudData.from_points(
        scimba.xp.asarray([[0.0], [0.5], [1.0]]),
        radii=(0.51,),
        density=lambda points: 1.0 + (points[:, 0] == 0.5),
    )
    np.testing.assert_allclose(weighted.integration_weights, [1 / 3, 1 / 6, 1 / 3])
    np.testing.assert_allclose(weighted.integrate(scimba.xp.ones(3)), 5 / 6)


def test_geodesic_ball_does_not_shortcut_a_diagonal():
    """On a plain grid, geodesic (edge-summed) and Euclidean distance disagree
    exactly where a straight line and a graph path differ: the diagonal. That
    is also the mechanism a physical hole relies on -- two nodes close in
    space but connected only by a long way around are geodesically far apart
    even though ``ball_neighbors("euclidean")`` would still call them close.
    """
    data = MeshData(dim=2, mesh=_structured((3, 3)), entity="nodes")
    step = 1.0 / 3.0
    corner, diagonal = 0, 5  # node (0, 0) and node (1, 1) on the 4x4 grid
    np.testing.assert_allclose(
        float(
            scimba.xp.linalg.norm(data.point_cloud[diagonal] - data.point_cloud[corner])
        ),
        step * scimba.xp.sqrt(2.0),
    )
    geodesic = data.distances_from_point(data.point_cloud[corner], "geodesic")
    np.testing.assert_allclose(float(geodesic[diagonal]), 2 * step)

    # A radius that reaches the diagonal in a straight line (step * sqrt(2))
    # but not around the graph (2 * step): the two distances must disagree on
    # whether (corner, diagonal) is a ball neighbour.
    radius = 0.5 * (step * scimba.xp.sqrt(2.0) + 2 * step)
    euclid_senders, euclid_receivers, _ = data.ball_neighbors(radius, "euclidean")
    geo_senders, geo_receivers, geo_rho = data.ball_neighbors(radius, "geodesic")
    euclid_pairs = set(zip(np.asarray(euclid_senders), np.asarray(euclid_receivers)))
    geo_pairs = set(zip(np.asarray(geo_senders), np.asarray(geo_receivers)))
    assert (corner, diagonal) in euclid_pairs
    assert (corner, diagonal) not in geo_pairs
    assert bool(scimba.xp.all(geo_rho <= radius))

    # Declared at construction, the same ball is stored and read by radius.
    stored = MeshData(
        dim=2,
        mesh=_structured((3, 3)),
        entity="nodes",
        ball_radii=(radius,),
        ball_distance="geodesic",
    )
    np.testing.assert_array_equal(stored.ball(radius)[0], geo_senders)
    np.testing.assert_allclose(stored.ball(radius)[2], geo_rho)

    # distances_from_point("euclidean") agrees with the plain norm everywhere,
    # including at points that are not graph nodes.
    x = scimba.xp.array([0.05, 0.02])
    np.testing.assert_allclose(
        data.distances_from_point(x, "euclidean"),
        scimba.xp.linalg.norm(data.point_cloud - x[None, :], axis=-1),
    )

    # distances_from_point("geodesic") at an off-mesh point anchors to the
    # nearest node and adds that hop -- it must match the anchor's own
    # geodesic distances plus a constant, and be exactly 0 at the anchor.
    anchor = corner
    near_anchor = data.point_cloud[anchor] + scimba.xp.array([0.01, 0.0])
    from_near = data.distances_from_point(near_anchor, "geodesic")
    hop = float(scimba.xp.linalg.norm(data.point_cloud[anchor] - near_anchor))
    np.testing.assert_allclose(
        np.asarray(from_near), np.asarray(geodesic) + hop, atol=1e-6
    )


def test_grids_built_alike_share_a_treedef():
    """Two grids built alike share one compiled program; other bounds do not.

    The FNO reads ``domain.bounds`` at trace time, so the bounds must stay in
    the treedef. Before the fix, the domain compared by identity and two
    identical grids had two treedefs.
    """

    def grid(upper):
        domain = HypercubeND([(0.0, upper), (0.0, 1.0)], is_main_domain=True)
        return GridData(dim=2, domain=domain, grid_refinement=(4, 5))

    def treedef(g):
        return scimba.tree_util.tree_structure(g)

    first = grid(1.0)
    assert treedef(first) == treedef(grid(1.0))
    assert treedef(first) != treedef(grid(2.0))
    rebuilt = scimba.tree_util.tree_unflatten(
        treedef(first), scimba.tree_util.tree_leaves(first)
    )
    np.testing.assert_allclose(rebuilt.domain.bounds, [[0.0, 1.0], [0.0, 1.0]])
