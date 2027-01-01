"""The graph layers: message, aggregation over a neighbourhood, update.

What has to hold, on the smallest mesh that exercises each branch:

* the aggregation must BE the slides' formula -- checked against a dense
  reference for both neighbourhoods: ``sum_j (1/d_i) phi`` over the edges,
  and ``sum_j mu_j phi`` over the ball, self term included;
* the fixed and given-at-call classes must agree, and the latter must jit
  through a ``MeshData`` that already carries the ball;
* a ball layer read at a node through ``at`` must reproduce its discrete
  output exactly, in both metrics, and stay differentiable in the query
  point under the Euclidean one;
* the door rule must hold on the MoNet family: ``"monet"`` trains centres
  and widths, ``"geodesic"`` neither, ``"anisotropic"`` widths only;
* MeshGraphNets must carry edge features of a fixed width across blocks.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.neural_operator.layers.graph_based import (
    BALL,
    SUM,
    GraphKernelLayer,
    GraphLayer,
    GraphSAGELayer,
    LocalCoordinatesMessage,
    MeshGraphNetLayer,
    MessagePassingLayer,
    MLPMessage,
    MoNetLayer,
    VaryingGraphLayer,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)

MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)
RADIUS = 0.3
KEY = scimba.random.key(0)


def _mesh_data(distance="euclidean", n_cells=(4, 4)):
    mesh = Mesh(
        dim=2,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=2, order=2),
        mapping=Mapping(mappings=[MAPPING_ID]),
    )
    return MeshData(
        dim=2, mesh=mesh, entity="nodes", ball_radii=(RADIUS,), ball_distance=distance
    )


def _features(data, width=3, seed=1):
    return scimba.random.normal(scimba.random.key(seed), (data.n_nodes, width))


def _dense_reference(layer, data, f):
    """The layer's formula on EVERY pair, masked -- no scatter, no gather."""
    points = data.point_cloud
    n = data.n_nodes
    delta = points[None, :, :] - points[:, None, :]  # delta[i, j] = x_j - x_i
    if layer.neighborhood == BALL:
        rho = scimba.xp.stack(
            [data.distances_from_point(p, data.ball_distance) for p in points]
        )
        mu = data.integration_weights() * data.density
        weight = scimba.xp.where(rho <= layer.radius, mu[None, :], 0.0)
    else:
        rho = scimba.xp.linalg.norm(delta, axis=-1)
        adjacency = scimba.at(scimba.xp.zeros((n, n)))[
            data.senders, data.receivers
        ].set(1.0)
        degree = scimba.xp.sum(adjacency, axis=1)
        weight = adjacency / scimba.xp.maximum(degree, 1.0)[:, None]
    g = layer.message.transform_nodes(f)
    h_i = scimba.xp.broadcast_to(f[:, None, :], (n, n, f.shape[1])).reshape(n * n, -1)
    h_j = scimba.xp.broadcast_to(g[None, :, :], (n, n, g.shape[1])).reshape(n * n, -1)
    messages = layer.message(h_i, h_j, delta.reshape(n * n, 2), rho.reshape(-1))
    m = scimba.xp.sum(messages.reshape(n, n, -1) * weight[..., None], axis=1)
    return layer.update(f, m)


@pytest.mark.parametrize("distance", ["euclidean", "geodesic"])
@pytest.mark.parametrize(
    "build",
    [
        lambda d: MessagePassingLayer(d, 3, 4, key=KEY),
        lambda d: MessagePassingLayer(
            d, 3, 4, key=KEY, neighborhood=BALL, radius=RADIUS
        ),
        lambda d: GraphSAGELayer(d, 3, 4, key=KEY),
        lambda d: MoNetLayer(d, 3, 4, RADIUS, kind="monet", key=KEY),
        lambda d: MoNetLayer(
            d, 3, 4, RADIUS, kind="geodesic", key=KEY, neighborhood=BALL
        ),
        lambda d: GraphKernelLayer(d, RADIUS, 3, 4, key=KEY),
    ],
    ids=["mp-graph", "mp-ball", "sage", "monet", "geodesic-ball", "gkn"],
)
def test_every_named_layer_matches_the_dense_formula_and_jits(build, distance):
    data = _mesh_data(distance)
    f = _features(data)
    layer = build(data)
    out = layer(f)
    assert out.shape == (data.n_nodes, 4)
    np.testing.assert_allclose(out, _dense_reference(layer, data, f), atol=1e-5)
    np.testing.assert_allclose(
        scimba.jit(lambda layer_, x: layer_(x))(layer, f), out, atol=1e-6
    )


@pytest.mark.parametrize("distance", ["euclidean", "geodesic"])
def test_varying_layer_agrees_with_the_fixed_one_and_jits_through_the_ball(distance):
    data = _mesh_data(distance)
    f = _features(data)
    fixed = GraphKernelLayer(data, RADIUS, 3, 4, key=KEY)
    varying = VaryingGraphLayer(fixed.message, None, neighborhood=BALL, radius=RADIUS)
    np.testing.assert_allclose(varying(f, data), fixed(f), atol=1e-6)
    # The ball is READ from the graph, so the call traces with the graph as
    # a pytree argument -- nothing host-side stands in the way.
    compiled = scimba.jit(lambda layer_, x, g: layer_(x, g))
    np.testing.assert_allclose(compiled(varying, f, data), fixed(f), atol=1e-6)


@pytest.mark.parametrize("distance", ["euclidean", "geodesic"])
def test_continuous_evaluation_reproduces_the_discrete_output_at_a_node(distance):
    data = _mesh_data(distance)
    f = _features(data)
    node = 7
    for layer in (
        GraphKernelLayer(data, RADIUS, 3, 4, key=KEY),
        GraphKernelLayer(data, RADIUS, 0, 4, key=KEY),
        MessagePassingLayer(data, 3, 4, key=KEY, neighborhood=BALL, radius=RADIUS),
    ):
        field = None if layer.in_channels == 0 else f
        out = layer(field)
        at = layer.at(data.point_cloud[node], field)
        np.testing.assert_allclose(at, out[node], atol=1e-5)


def test_continuous_evaluation_is_differentiable_in_x_under_euclidean_distance():
    data = _mesh_data("euclidean")
    f = _features(data)
    layer = GraphKernelLayer(data, RADIUS, 3, 4, key=KEY)
    grad = scimba.grad(lambda x: scimba.xp.sum(layer.at(x, f)))(
        scimba.xp.array([0.13, 0.27])
    )
    assert bool(scimba.xp.all(scimba.xp.isfinite(grad))) and not bool(
        scimba.xp.all(grad == 0.0)
    )


def test_a_graph_layer_refuses_to_be_read_off_the_nodes():
    data = _mesh_data()
    layer = GraphSAGELayer(data, 3, 4, key=KEY)
    with pytest.raises(ValueError, match="ball"):
        layer.at(scimba.xp.array([0.1, 0.2]), _features(data))


def test_the_door_rule_on_the_monet_family():
    def n_active(message):
        active, _ = auto_partition(message)
        return sum(
            int(scimba.xp.size(np.asarray(x)))
            for x in scimba.tree_util.tree_leaves(active)
        )

    maps = 3 * 4  # one (out, in) map per bump
    for kind, expected in (
        ("monet", maps + 2 * 3),
        ("geodesic", maps),
        ("anisotropic", maps + 3),
    ):
        message = LocalCoordinatesMessage(
            3, 4, 2, RADIUS, kind=kind, n_rings=1, n_directions=1
        )
        assert message.n_kernels == 1
        assert n_active(message) == expected, kind


def test_mesh_graph_net_carries_edge_features_across_blocks():
    data = _mesh_data()
    f = _features(data)
    block = MeshGraphNetLayer(data, 3, 8, key=KEY)
    f1, e1 = block(f)
    f2, e2 = block(f1, e1)
    assert f2.shape == f.shape
    assert e1.shape == e2.shape == (block.senders.shape[0], 8)
    assert not np.allclose(f2, f1)
    f_jit, e_jit = scimba.jit(lambda b, x, e: b(x, e))(block, f1, e1)
    np.testing.assert_allclose(f_jit, f2, atol=1e-6)
    np.testing.assert_allclose(e_jit, e2, atol=1e-6)


def test_sum_and_mean_differ_and_a_custom_pair_is_accepted():
    data = _mesh_data()
    f = _features(data)
    message = MLPMessage(3, 4, 2, key=KEY)
    mean = GraphLayer(data, message)
    summed = GraphLayer(data, message, combine=SUM)
    assert not np.allclose(mean(f), summed(f))
    # A corner node has 2 neighbours: its mean is its sum halved.
    corner = 0
    np.testing.assert_allclose(summed(f)[corner], 2.0 * mean(f)[corner], atol=1e-5)
