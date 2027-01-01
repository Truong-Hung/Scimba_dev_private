"""Graphs of DIFFERENT meshes padded to one shape: one program, a vmap over meshes.

The use case: a graph operator trained on one mesh -- the mesh a constant of
the problem as far as the gradient goes, but an ARGUMENT of the program --
then evaluated on a batch of other meshes in one ``vmap``. What has to hold:

* padding changes nothing on the real nodes, in both modes (edges and balls);
* two meshes of different sizes, padded to one capacity, have the same treedef
  and the same shapes, and stack;
* the ``vmap`` over the stacked graphs gives, mesh by mesh, the network's
  output on each UNPADDED graph -- the test that catches a batch that silently
  reads one mesh only (it is a loop against a ``vmap``, never a loop alone);
* the same for a graph U-Net over padded hierarchies;
* nothing of the graph is trained, and a capacity too small raises.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_rectilinear
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.neural_operator.data_for_no.hierarchic_mesh_data import (
    HierarchicMeshData,
)
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.neural_operator.layers.graph_based import GraphNetwork
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)

jax.config.update("jax_enable_x64", True)

RADIUS = 0.35
KEY = scimba.random.key(0)

MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)
QUAD = UnitSquareTensorized(dim=2, order=2)
SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]
PENTAGON = [[0, 0], [1, 0], [1.3, 0.6], [0.8, 1.1], [0, 1]]


def _graph(n, capacity=None):
    mesh = Mesh(dim=2, n_cells=(n, n), ref_quad=QUAD, mapping=Mapping([MAPPING_ID]))
    return MeshData(2, mesh, entity="cells", ball_radii=(RADIUS,), capacity=capacity)


def _common_capacity(graphs):
    return {
        "nodes": max(g.n_nodes for g in graphs) + 1,
        "edges": max(g.n_edges for g in graphs) + 3,
        "balls": max(int(g.ball(RADIUS)[0].shape[0]) for g in graphs) + 3,
    }


def _features(n_nodes, capacity_nodes, seed):
    real = scimba.random.normal(scimba.random.key(seed), (n_nodes, 2))
    padded = scimba.xp.concatenate(
        [real, scimba.xp.zeros((capacity_nodes - n_nodes, 2))]
    )

    return real, padded


@pytest.fixture(scope="module")
def graphs():
    exact = [_graph(4), _graph(6)]
    capacity = _common_capacity(exact)
    return exact, [_graph(4, capacity), _graph(6, capacity)], capacity


@pytest.mark.parametrize("mode", ["gnn", "gno"])
def test_padding_changes_nothing_on_the_real_nodes(graphs, mode):
    (exact, _), (padded, _), capacity = graphs
    network = GraphNetwork(2, 2, 1, 8, 2, mode, RADIUS, key=KEY)
    real, filled = _features(exact.n_nodes, capacity["nodes"], 1)
    out = network(filled, padded)[: exact.n_nodes]
    # measured 0 on the real nodes: the padding never reaches them
    np.testing.assert_allclose(out, network(real, exact), atol=1e-12)


def test_two_meshes_padded_to_one_capacity_share_a_treedef_and_stack(graphs):
    _, (a, b), _ = graphs
    leaves_a, tree_a = scimba.tree_util.tree_flatten(a)
    leaves_b, tree_b = scimba.tree_util.tree_flatten(b)
    assert tree_a == tree_b
    assert [x.shape for x in leaves_a] == [x.shape for x in leaves_b]
    scimba.tree_util.tree_map(lambda x, y: scimba.xp.stack([x, y]), a, b)


@pytest.mark.parametrize("mode", ["gnn", "gno"])
def test_a_vmap_over_meshes_is_the_network_on_each_mesh(graphs, mode):
    exact, padded, capacity = graphs
    network = GraphNetwork(2, 2, 1, 8, 2, mode, RADIUS, key=KEY)
    pairs = [_features(g.n_nodes, capacity["nodes"], s) for s, g in enumerate(exact)]
    stacked_graphs = scimba.tree_util.tree_map(lambda *x: scimba.xp.stack(x), *padded)
    stacked_f = scimba.xp.stack([filled for _, filled in pairs])
    batched = scimba.jit(scimba.vmap(lambda f, g: network(f, g)))(
        stacked_f, stacked_graphs
    )
    for k, (graph, (real, _)) in enumerate(zip(exact, pairs, strict=True)):
        np.testing.assert_allclose(
            batched[k, : graph.n_nodes], network(real, graph), atol=1e-12
        )


def test_nothing_of_the_graph_is_trained(graphs):
    _, (a, _), _ = graphs
    active, _ = auto_partition(a)
    assert sum(int(np.size(x)) for x in scimba.tree_util.tree_leaves(active)) == 0


def test_a_capacity_too_small_raises_and_padding_needs_a_padded_node():
    graph = _graph(4)
    with pytest.raises(ValueError, match="too small"):
        _graph(4, {"nodes": graph.n_nodes - 1})
    with pytest.raises(ValueError, match="padded node"):
        _graph(4, {"edges": graph.n_edges + 2})


def _hierarchy(polygon, capacities=None, cross_capacity=None):
    macro = macro_mesh_rectilinear(np.asarray(polygon, dtype=float))
    return HierarchicMeshData.from_mesh_hierarchy(
        mesh_hierarchy(macro, n_levels=3),
        QUAD,
        ball_radii=(4 * RADIUS, 2 * RADIUS, RADIUS),
        cross_radii=(RADIUS, 2 * RADIUS),
        capacities=capacities,
        cross_capacity=cross_capacity,
    )
