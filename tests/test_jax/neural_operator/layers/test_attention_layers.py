"""Attention layers and normalisations as integral operators.

What has to hold, mode by mode:

* ``"no"`` with uniform weights is the ``"nn"`` layer;
* ``"no"`` is a quadrature: splitting a point in two, each with half its
  weight, changes nothing, and ``"nn"`` does change (that is the test that
  catches weights read from the wrong place);
* a zero-weight (padded) point changes nothing;
* patched attention in ``"no"`` does not depend on the number of reference
  nodes, ``"nn"`` does;
* the networks run under ``jit`` and ``vmap``, and the padding of a cloud
  changes nothing on its real points.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.neural_operator.data_for_no.macro_patch_data import (
    MacroPatchData,
    reference_nodes,
)
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.neural_operator.discrete_no.pointcloud_based.attention_no import (
    PatchTransformerNeuralOperator,
    TransformerNeuralOperator,
    Transolver,
)
from scimba_jax.neural_operator.layers.graph_based import GraphNetwork
from scimba_jax.neural_operator.layers.normalization import InstanceNorm, LayerNorm
from scimba_jax.neural_operator.layers.pointcloud_based.attention_layer import (
    CloudAttention,
    PatchAttention,
    PhysicsAttention,
    chunked_softmax_attention,
    weighted_softmax_attention,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)
N, C = 12, 8


def _cloud(seed=0, n=N):
    keys = scimba.random.split(scimba.random.key(seed), 2)
    x = scimba.random.normal(keys[0], (n, C))
    w = scimba.random.uniform(keys[1], (n,), minval=0.5, maxval=2.0)
    return x, w


def _split_first(x, w):
    """The same quadrature with the first point split in two halves."""
    x2 = scimba.xp.concatenate([x[:1], x])
    w2 = scimba.xp.concatenate([w[:1] / 2, w[:1] / 2, w[1:]])
    return x2, w2


def _layers(mode):
    return [
        lambda x, w, layer=CloudAttention(C, 2, KEY, mode): layer(x, w),
        lambda x, w, layer=PhysicsAttention(C, 2, 4, KEY, mode): layer(x, w),
        lambda x, w, layer=InstanceNorm(C, mode): layer(x, w),
    ]


@pytest.mark.parametrize("index", range(3))
def test_no_with_uniform_weights_is_nn(index):
    x, _ = _cloud()
    uniform = scimba.xp.full((N,), 0.37)
    out_no = _layers("no")[index](x, uniform)
    out_nn = _layers("nn")[index](x, uniform)
    # Transolver's "nn" guard (1e-5 on slice masses near N / M = 3) is the
    # only difference: measured 2e-6 relative; the others are exact.
    np.testing.assert_allclose(out_no, out_nn, rtol=1e-4 if index == 1 else 1e-12)


@pytest.mark.parametrize("index", range(3))
def test_no_is_a_quadrature_and_nn_is_not(index):
    x, w = _cloud()
    x2, w2 = _split_first(x, w)
    no = _layers("no")[index]
    nn = _layers("nn")[index]
    # measured 1e-16 (no) against 1e-2 or more (nn)
    np.testing.assert_allclose(no(x2, w2)[1:], no(x, w), atol=1e-10)
    assert float(scimba.xp.max(scimba.xp.abs(nn(x2, w2)[1:] - nn(x, w)))) > 1e-4


@pytest.mark.parametrize("mode", ["nn", "no"])
@pytest.mark.parametrize("index", range(3))
def test_a_zero_weight_point_changes_nothing(mode, index):
    x, w = _cloud()
    padded_x = scimba.xp.concatenate([x, 10.0 * scimba.xp.ones((3, C))])
    padded_w = scimba.xp.concatenate([w, scimba.xp.zeros(3)])
    layer = _layers(mode)[index]
    np.testing.assert_allclose(layer(padded_x, padded_w)[:N], layer(x, w), atol=1e-12)


def test_cross_attention_reads_the_context_with_its_weights():
    x, _ = _cloud(0, 5)
    context, w = _cloud(1)
    layer = CloudAttention(C, 2, KEY, "no")
    c2, w2 = _split_first(context, w)
    out = layer(x, None, context=context, context_weights=w)
    assert out.shape == (5, C)
    np.testing.assert_allclose(
        layer(x, None, context=c2, context_weights=w2), out, atol=1e-10
    )


@pytest.mark.parametrize("chunk", [5, 40])
def test_chunked_attention_is_the_full_one(chunk):
    keys = scimba.random.split(scimba.random.key(7), 4)
    q = scimba.random.normal(keys[0], (9, 2, 3))
    k = scimba.random.normal(keys[1], (12, 2, 3))
    v = scimba.random.normal(keys[2], (12, 2, 4))
    mu = scimba.random.uniform(keys[3], (12,), minval=0.5, maxval=2.0)
    mu = scimba.xp.concatenate([mu[:9], scimba.xp.zeros(3)])  # padded keys
    # chunks that divide neither 9 nor 12, one key per chunk, one chunk
    np.testing.assert_allclose(
        chunked_softmax_attention(q, k, v, mu, chunk),
        weighted_softmax_attention(q, k, v, mu),
        atol=1e-12,
    )


def test_chunked_layer_under_vmap_and_grad():
    x, w = _cloud()
    batch = scimba.xp.stack([x, 2.0 * x])
    full = CloudAttention(C, 2, KEY, "no")
    chunked = CloudAttention(C, 2, KEY, "no", chunk_size=5)

    def loss(layer, xs):
        return scimba.xp.sum(scimba.vmap(lambda y: layer(y, w))(xs) ** 2)

    np.testing.assert_allclose(loss(chunked, batch), loss(full, batch), rtol=1e-12)
    np.testing.assert_allclose(
        scimba.grad(lambda b: loss(chunked, b))(batch),
        scimba.grad(lambda b: loss(full, b))(batch),
        atol=1e-12,
    )
    context, cw = _cloud(1, 7)
    np.testing.assert_allclose(
        chunked(x, None, context=context, context_weights=cw),
        full(x, None, context=context, context_weights=cw),
        atol=1e-12,
    )


def test_layer_norm_is_pointwise():
    x, w = _cloud()
    out = LayerNorm(C)(x, w)
    np.testing.assert_allclose(scimba.xp.mean(out, axis=-1), 0.0, atol=1e-12)
    np.testing.assert_allclose(LayerNorm(C)(x[:3]), out[:3], atol=1e-12)


# ── patched attention ────────────────────────────────────────────────────────

# Four affine patches of [0, 2] x [0, 1]; x = origin + diag(scale) xi.
_ORIGINS = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 0.5]])
_SCALES = np.array([[0.5, 1.0], [0.5, 1.0], [1.0, 0.5], [1.0, 0.5]])


def _patches(n_per_dim):
    xi, w = reference_nodes(n_per_dim)
    points = _ORIGINS[:, None, :] + _SCALES[:, None, :] * xi[None]
    det = np.prod(_SCALES, axis=1)[:, None] * np.ones_like(w)[None]
    return MacroPatchData(points, det * w[None], w), xi


def _affine_field(points):
    x, y = points[..., 0], points[..., 1]
    return scimba.xp.stack([1.0 + x - 0.5 * y, 0.5 * x + y], axis=-1)


def _patch_output(layer, n_per_dim):
    patches, xi = _patches(n_per_dim)
    u = _affine_field(patches.points)
    return layer(u, patches.reference_weights), xi


@pytest.mark.parametrize("mode", ["nn", "no"])
def test_patched_attention_in_no_does_not_see_the_reference_nodes(mode):
    # The field is affine on every patch, the scores integrate quadratics
    # (exact from 2 Gauss nodes) and the output is affine in xi: read on 2x2
    # nodes and extended, it must be the output on 3x3 nodes.
    layer = PatchAttention(2, 1, KEY, mode, head_channels=4)
    coarse, xi_c = _patch_output(layer, 2)
    fine, xi_f = _patch_output(layer, 3)
    coarse, fine = np.asarray(coarse), np.asarray(fine)

    def basis(xi):
        return np.stack([np.ones(len(xi)), xi[:, 0], xi[:, 1]], axis=1)

    coefficients = np.linalg.lstsq(
        basis(xi_c), np.moveaxis(coarse, 1, 0).reshape(4, -1)
    )[0]
    extended = np.moveaxis((basis(xi_f) @ coefficients).reshape(9, 4, 2), 0, 1)
    gap = float(np.max(np.abs(extended - fine)))
    if mode == "no":
        assert gap < 1e-10  # measured 2e-16 (nn: 8e-3)
    else:
        assert gap > 1e-4


def test_patched_cross_attention_and_masked_patches():
    patches, _ = _patches(2)
    u = _affine_field(patches.points)
    layer = PatchAttention(2, 1, KEY, "no", head_channels=4)
    out = layer(u, patches.reference_weights)
    padded = scimba.xp.concatenate([u, 5.0 + u[:1]])
    mask = scimba.xp.array([True] * 4 + [False])
    np.testing.assert_allclose(
        layer(padded, patches.reference_weights, mask)[:4], out, atol=1e-12
    )
    cross = layer(u[:2], patches.reference_weights, context=u)
    np.testing.assert_allclose(cross, out[:2], atol=1e-12)


# ── networks ─────────────────────────────────────────────────────────────────


def _network_cloud(n=20):
    points = scimba.random.uniform(scimba.random.key(3), (n, 2))
    weights = scimba.xp.full((n,), 1.0 / n)
    f = scimba.xp.sin(3 * points[:, :1])
    return points, weights, f


@pytest.mark.parametrize(
    "mode, norm", [("nn", "layer"), ("no", "instance"), ("nn", None)]
)
def test_cloud_networks_run_batched_and_ignore_padding(mode, norm):
    points, weights, f = _network_cloud()
    pad_points = scimba.xp.concatenate([points, scimba.xp.zeros((4, 2))])
    pad_weights = scimba.xp.concatenate([weights, scimba.xp.zeros(4)])
    pad_f = scimba.xp.concatenate([f, scimba.xp.ones((4, 1))])
    for cls, extra in ((TransformerNeuralOperator, {}), (Transolver, {"n_slices": 4})):
        net = cls(
            points,
            weights,
            1,
            1,
            d_model=8,
            n_layers=2,
            n_heads=2,
            mode=mode,
            norm=norm,
            key=KEY,
            **extra,
        )
        batch = scimba.jit(lambda op, u: scimba.vmap(op)(u))(
            net, scimba.xp.stack([f, 2 * f])
        )
        assert batch.shape == (2, 20, 1)
        np.testing.assert_allclose(batch[0], net(f), atol=1e-12)
        np.testing.assert_allclose(
            net(pad_f, points=pad_points, weights=pad_weights)[:20], net(f), atol=1e-10
        )


def test_transformer_decoder_reads_other_points():
    points, weights, f = _network_cloud()
    net = TransformerNeuralOperator(
        points, weights, 1, 1, d_model=8, n_layers=1, n_heads=2, decoder=True, key=KEY
    )
    queries = scimba.random.uniform(scimba.random.key(4), (7, 2))
    assert net(f, query_points=queries).shape == (7, 1)
    with pytest.raises(ValueError):
        TransformerNeuralOperator(points, weights, 1, 1, d_model=8, n_layers=1)(
            f, query_points=queries
        )


@pytest.mark.parametrize("mode", ["nn", "no"])
def test_patch_network_changes_resolution(mode):
    patches, _ = _patches(2)
    net = PatchTransformerNeuralOperator(
        patches, 1, 1, d_model=8, n_layers=2, n_heads=2, mode=mode, key=KEY
    )
    f = _affine_field(patches.points)[..., :1]
    assert net(f).shape == (4, 4, 1)
    finer, _ = _patches(3)
    assert net(_affine_field(finer.points)[..., :1], patches=finer).shape == (4, 9, 1)


# ── normalisation in the graph networks ──────────────────────────────────────


@pytest.mark.parametrize("mode, norm", [("gnn", "layer"), ("gno", "instance")])
def test_graph_network_with_a_norm_ignores_padding(mode, norm):
    quad = UnitSquareTensorized(dim=2, order=2)
    mesh = Mesh(
        dim=2,
        n_cells=(4, 4),
        ref_quad=quad,
        mapping=Mapping([InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    exact = MeshData(2, mesh, entity="cells", ball_radii=(0.35,))
    capacity = {
        "nodes": exact.n_nodes + 2,
        "edges": exact.n_edges + 3,
        "balls": int(exact.ball(0.35)[0].shape[0]) + 3,
    }
    padded = MeshData(2, mesh, entity="cells", ball_radii=(0.35,), capacity=capacity)
    network = GraphNetwork(2, 2, 1, 8, 2, mode, 0.35, key=KEY, norm=norm)
    real = scimba.random.normal(scimba.random.key(1), (exact.n_nodes, 2))
    filled = scimba.xp.concatenate([real, 3.0 * scimba.xp.ones((2, 2))])
    np.testing.assert_allclose(
        network(filled, padded)[: exact.n_nodes], network(real, exact), atol=1e-10
    )
