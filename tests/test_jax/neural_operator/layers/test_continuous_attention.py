"""Attention decoders evaluated at a point, for physics-informed operators.

What has to hold:

* the output is a smooth function of ``x``: autodiff gradient and Hessian
  match finite differences (what a PDE residual differentiates);
* a ``vmap`` over points is the layer point by point;
* ``"no"`` integrates over the support: splitting a point in two halves
  changes nothing, ``"nn"`` does change; a zero-weight point changes nothing;
* the patch layer in ``"no"`` converges when the reference quadrature is
  refined, and ``"nn"`` does not.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.neural_operator.data_for_no.macro_patch_data import reference_nodes
from scimba_jax.neural_operator.layers.continuous.attention_decoder import (
    ContinuousCrossAttention,
    ContinuousPatchAttention,
    ContinuousSliceAttention,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)
N, C, DIM = 15, 8, 2
X0 = scimba.xp.asarray([0.3, -0.2])


def _cloud(seed=0, n=N):
    keys = scimba.random.split(scimba.random.key(seed), 2)
    latent = scimba.random.normal(keys[0], (n, C))
    weights = scimba.random.uniform(keys[1], (n,), minval=0.5, maxval=2.0)
    return latent, weights


def _cloud_layers(mode):
    cross = ContinuousCrossAttention(DIM, C, C, 2, KEY, mode, hidden_sizes=(16,))
    slices = ContinuousSliceAttention(DIM, C, 2, 4, KEY, mode, hidden_sizes=(16,))
    return [cross, slices]


def _patch_data(n_per_dim, n_patches=3):
    nodes, w = reference_nodes(n_per_dim)
    # A smooth field of the reference coordinate, different on each patch:
    # latent[k, n, c] = sin((k + 1) xi_0 + c xi_1 + 0.3 c).
    k = np.arange(n_patches)[:, None, None] + 1.0
    c = np.arange(C)[None, None, :]
    latent = np.sin(k * nodes[None, :, :1] + c * nodes[None, :, 1:] + 0.3 * c)
    return scimba.xp.asarray(latent), scimba.xp.asarray(nodes), scimba.xp.asarray(w)


def _patch_layer(mode):
    return ContinuousPatchAttention(DIM, C, C, 2, KEY, mode, hidden_sizes=(16,))


def _all_fields(mode):
    """Each layer as a function of the point alone."""
    latent, weights = _cloud()
    fields = [
        lambda x, layer=layer: layer(latent, weights, x)
        for layer in _cloud_layers(mode)
    ]
    patch_latent, nodes, w = _patch_data(3)
    layer = _patch_layer(mode)
    fields.append(lambda x: layer(patch_latent, nodes, w, x))
    return fields


@pytest.mark.parametrize("mode", ["nn", "no"])
@pytest.mark.parametrize("index", range(3))
def test_the_output_is_smooth_in_x(mode, index):
    field = _all_fields(mode)[index]
    h = 1e-5
    gradient = scimba.jacfwd(field)(X0)
    hessian = scimba.jacfwd(scimba.jacfwd(field))(X0)
    for axis in range(DIM):
        step = scimba.xp.asarray(np.eye(DIM)[axis] * h)
        central = (field(X0 + step) - field(X0 - step)) / (2 * h)
        np.testing.assert_allclose(gradient[:, axis], central, atol=1e-8)
        second = (scimba.jacfwd(field)(X0 + step) - scimba.jacfwd(field)(X0 - step)) / (
            2 * h
        )
        np.testing.assert_allclose(hessian[:, :, axis], second, atol=1e-7)


@pytest.mark.parametrize("index", range(3))
def test_a_vmap_over_points_is_the_layer_point_by_point(index):
    field = _all_fields("no")[index]
    points = scimba.random.normal(scimba.random.key(5), (4, DIM))
    batched = scimba.vmap(field)(points)
    for i in range(4):
        np.testing.assert_allclose(batched[i], field(points[i]), atol=1e-12)


@pytest.mark.parametrize("index", range(2))
def test_no_integrates_over_the_cloud_and_nn_does_not(index):
    latent, weights = _cloud()
    split_latent = scimba.xp.concatenate([latent[:1], latent])
    split_weights = scimba.xp.concatenate(
        [weights[:1] / 2, weights[:1] / 2, weights[1:]]
    )
    no = _cloud_layers("no")[index]
    nn = _cloud_layers("nn")[index]
    np.testing.assert_allclose(
        no(split_latent, split_weights, X0), no(latent, weights, X0), atol=1e-10
    )
    gap = scimba.xp.max(
        scimba.xp.abs(nn(split_latent, split_weights, X0) - nn(latent, weights, X0))
    )
    assert float(gap) > 1e-4


@pytest.mark.parametrize("mode", ["nn", "no"])
@pytest.mark.parametrize("index", range(2))
def test_a_zero_weight_point_changes_nothing(mode, index):
    latent, weights = _cloud()
    padded = scimba.xp.concatenate([latent, 9.0 * scimba.xp.ones((3, C))])
    padded_w = scimba.xp.concatenate([weights, scimba.xp.zeros(3)])
    layer = _cloud_layers(mode)[index]
    np.testing.assert_allclose(
        layer(padded, padded_w, X0), layer(latent, weights, X0), atol=1e-12
    )


def test_a_masked_patch_changes_nothing():
    latent, nodes, w = _patch_data(3)
    layer = _patch_layer("no")
    padded = scimba.xp.concatenate([latent, 5.0 + latent[:1]])
    mask = scimba.xp.asarray([True, True, True, False])
    np.testing.assert_allclose(
        layer(padded, nodes, w, X0, mask), layer(latent, nodes, w, X0), atol=1e-12
    )


def test_the_patch_layer_in_no_converges_with_the_reference_quadrature():
    gaps = {}
    for mode in ("nn", "no"):
        layer = _patch_layer(mode)
        coarse = layer(*_patch_data(6), X0)
        fine = layer(*_patch_data(10), X0)
        gaps[mode] = float(scimba.xp.max(scimba.xp.abs(coarse - fine)))
    # measured: 7e-8 (no) against 2e-3 (nn), Gauss 6x6 against 10x10
    assert gaps["no"] < 1e-6
    assert gaps["nn"] > 1e2 * gaps["no"]


@pytest.mark.parametrize("mode", ["nn", "no"])
def test_the_patch_layer_is_its_attention_formula(mode):
    """The per-head products give the brackets of the docstring, as einsums."""
    latent, nodes, w = _patch_data(3)
    layer = _patch_layer(mode)
    n_patches, n_nodes = latent.shape[:2]
    heads, d = layer.n_heads, layer.head_channels
    inputs = scimba.xp.concatenate(
        [scimba.xp.broadcast_to(X0, (n_nodes, DIM)), nodes], axis=-1
    )
    functions = scimba.vmap(layer.reference_net)(inputs).reshape(n_nodes, 2, heads, d)
    q, r = functions[:, 0], functions[:, 1]
    k = layer.key_map(latent).reshape(n_patches, n_nodes, heads, d)
    v = layer.value(latent).reshape(n_patches, n_nodes, heads, d)
    if mode == "no":
        score_mu = value_mu = w / scimba.xp.sum(w)
        scale = 1.0 / np.sqrt(d)
    else:
        score_mu = scimba.xp.ones_like(w)
        value_mu = score_mu / n_nodes
        scale = 1.0 / np.sqrt(n_nodes * d)
    logits = scale * scimba.xp.einsum("n,nhd,knhd->hk", score_mu, q, k)
    p = scimba.nn.softmax(logits, axis=-1)
    values = scimba.xp.einsum("n,nhd,knhd->khd", value_mu, r, v)
    out = scimba.xp.einsum("hk,khd->hd", p, values).reshape(heads * d)
    expected = layer.point_net(X0) + layer.output(out)
    np.testing.assert_allclose(layer(latent, nodes, w, X0), expected, atol=1e-13)
