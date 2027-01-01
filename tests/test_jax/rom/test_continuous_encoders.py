"""Encoders of the continuous decoder (``rom/manifold/continuous_encoders.py``).

U1 PointNet permutation invariance; U2 mask = explicit subset; U3 shapes and
gradients vs finite differences; U4 PointNet in ``FeatureManifold.encode`` /
``project``; U5 no recompilation on new weights / fields; U6 auto-decoder and
POD encoder shapes and gradients.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    dof_coordinates,
)
from scimba_jax.rom.manifold.continuous_encoders import (
    POOLINGS,
    AutoDecoderLatents,
    PODCoefficientEncoder,
    PointNetEncoder,
)
from tests.test_jax.helpers import rom_continuous_cases as cc

R = 2


@pytest.fixture(scope="module")
def setup():
    problem = cc.p1(9)
    coords = dof_coordinates(problem.shared)
    mus = cc.uniform("P1", 0, 3)
    values = np.asarray(problem.snapshots(mus).values).T
    return problem, coords, values


def small(coords, pooling="mean+max", key=0):
    return PointNetEncoder(
        coords, R, (8, 16), (8,), pooling, key=scimba.random.key(key)
    )


@pytest.mark.parametrize("pooling", POOLINGS)
def test_u1_permutation_invariance(setup, pooling):
    _, coords, values = setup
    enc = small(coords, pooling)
    perm = np.random.default_rng(0).permutation(coords.shape[0])
    z = enc(scimba.xp.asarray(values[0]))
    zp = enc.encode_points(coords[perm], scimba.xp.asarray(values[0][perm]))
    assert np.max(np.abs(np.asarray(z - zp))) <= 1e-12


@pytest.mark.parametrize("pooling", POOLINGS)
def test_u2_mask_equals_subset(setup, pooling):
    _, coords, values = setup
    enc = small(coords, pooling)
    keep = np.random.default_rng(1).uniform(size=coords.shape[0]) < 0.4
    u = scimba.xp.asarray(values[1])
    a = enc(u, mask=scimba.xp.asarray(keep))
    b = enc.encode_points(coords[keep], u[keep])
    assert np.max(np.abs(np.asarray(a - b))) <= 1e-12


def _fd_check(fun, x, direction, h=1e-6):
    grad = scimba.grad(fun)(x)
    fd = (fun(x + h * direction) - fun(x - h * direction)) / (2 * h)
    exact = float(scimba.xp.sum(grad * direction))
    return abs(exact - float(fd)) / max(abs(exact), 1e-30)


def test_u3_shape_and_gradients(setup):
    _, coords, values = setup
    enc = small(coords)
    u = scimba.xp.asarray(values[0]) / np.abs(values[0]).max()
    assert enc(u).shape == (R,)
    d = scimba.xp.asarray(np.random.default_rng(2).normal(size=u.shape))
    assert _fd_check(lambda v: scimba.xp.sum(enc(v) ** 2), u, d) < 1e-6
    w = enc.head.layers[0].weight
    dw = scimba.xp.asarray(np.random.default_rng(3).normal(size=w.shape))

    def in_weight(weight):
        nets = enc.networks()
        head = scimba.tree_util.tree_map(lambda a: a, nets["head"])
        head.layers[0].weight = weight
        return scimba.xp.sum(enc.with_networks({**nets, "head": head})(u) ** 2)

    assert _fd_check(in_weight, w, dw) < 1e-6


def test_u4_plugs_into_feature_manifold(setup):
    problem, coords, values = setup
    enc = small(coords)
    net = MLP(R + 2, 1, [8], key=scimba.random.key(4))
    m = ContinuousDecoderManifold(net, coords, space=problem.shared, r=R, encoder=enc)
    u = scimba.xp.asarray(values[0])
    assert np.array_equal(np.asarray(m.encode(u)), np.asarray(enc(u)))
    assert np.allclose(np.asarray(m.project(u)), np.asarray(m.decode(enc(u))))


def test_u5_no_recompilation(setup):
    _, coords, values = setup
    enc = small(coords)
    fn = scimba.jit(lambda e, u: e(u))
    fn(enc, scimba.xp.asarray(values[0]))

    def again():
        fn(small(coords, key=7), scimba.xp.asarray(values[1]))
        fn(enc, scimba.xp.asarray(values[2]))

    assert scimba.count_compilations(again) == 0


def test_u6_autodecoder_and_pod(setup):
    _, coords, values = setup
    ad = AutoDecoderLatents(5, R)
    assert ad(3).shape == (R,) and ad.networks()["latents"].shape == (5, R)
    g = scimba.grad(
        lambda lat: scimba.xp.sum(ad.with_networks({"latents": lat})(2) ** 2)
    )(ad.latents)
    assert np.allclose(np.asarray(g[2]), 2 * np.asarray(ad.latents[2]))
    assert np.all(np.asarray(g)[[0, 1, 3, 4]] == 0)
    proj = np.random.default_rng(5).normal(size=(4, coords.shape[0]))
    pod = PODCoefficientEncoder(proj, R, (8, 8), key=scimba.random.key(6))
    u = scimba.xp.asarray(values[0]) / np.abs(values[0]).max()
    assert pod(u).shape == (R,)
    d = scimba.xp.asarray(np.random.default_rng(7).normal(size=u.shape))
    assert _fd_check(lambda v: scimba.xp.sum(pod(v) ** 2), u, d) < 1e-6
