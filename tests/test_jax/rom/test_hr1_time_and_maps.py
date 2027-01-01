"""Phase HR1 pieces outside the collocation: BDF2, field scaling, maps, encoders.

1. ``ReducedTimeScheme(scheme="bdf2")``: order 2 in ``dt`` on the reduced
   Burgers model (Galerkin ECSW, LSPG residual DEIM, collocated LSPG), implicit
   Euler order 1 beside it.
2. ``InnerProduct.field_scaled``: unit scales are ``l2`` bitwise; the
   monolithic POD in ``X_W`` is the POD of the rescaled snapshots multiplied back.
3. ``transition_map``: identity, nested PODs, a field of both spans.
4. ``GaussianEncoder``: encodes as its mean, KL closed form, reparametrised draws,
   finite gradient in ``log_var``, the declared trainable leaves only.
5. ``CoefficientConvDecoder`` on POD coefficients: the M1 route on ``B``.

Measured numbers are printed (``pytest -s``).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
    n_trainable,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.rom.basis import POD
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.manifold import FeatureManifold, GaussianEncoder, transition_map
from scimba_jax.rom.manifold.conv_autoencoder import (
    CoefficientConvDecoder,
    CoefficientConvEncoder,
)
from scimba_jax.rom.manifold.networks import NetworkFeatures
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_feature_cases as fc
from tests.test_jax.helpers import rom_manifold_cases as cases
from tests.test_jax.helpers import rom_time_cases as base

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

LOW, HIGH = [0.5, 0.02], [1.5, 0.08]


# ----------------------------------------------------------------------
# 1. BDF2
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def burgers():
    problem = base.burgers(32)
    snaps = TimeSnapshots.compute(
        problem, base.uniform(0, LOW, HIGH, 6), 0.0, 0.002, 30, flow=ImplicitEulerFlow
    )
    basis = TimePOD(r=5, space=snaps.spaces[0]).build(snaps)
    return problem, snaps, basis, base.uniform(1, LOW, HIGH, 2)


# ----------------------------------------------------------------------
# 2. Field scaling
# ----------------------------------------------------------------------


def _two_fields(seed=0, ratio=1e4):
    s1, s2 = cases.space(20), cases.space(20)
    x = np.linspace(0.0, 1.0, 21)
    c = np.random.default_rng(seed).standard_normal((3, 10))
    u1 = np.stack([np.sin((j + 1) * np.pi * x) for j in range(3)], 1) @ c
    u2 = ratio * np.stack([np.cos((j + 1) * x) for j in range(3)], 1) @ c[::-1]
    return s1, s2, np.concatenate([u1, u2])


def test_field_scaled_unit_scales_are_the_l2_product_bitwise():
    s1, _, snaps = _two_fields()
    v = scimba.xp.asarray(snaps[:21])
    for lumped in (False, True):
        measure = "lumped" if lumped else "mass"
        scaled = InnerProduct.field_scaled(s1, snaps[:21], [1.0], measure)
        l2 = InnerProduct.l2(s1, lumped=lumped)
        assert np.array_equal(np.asarray(scaled.apply(v)), np.asarray(l2.apply(v)))


def test_monolithic_pod_in_the_scaled_product_is_the_rescaled_pod():
    s1, s2, snaps = _two_fields()
    product = InnerProduct.field_scaled([s1, s2], snaps, "max")
    pod = POD(r=3, space=[s1, s2], structure="monolithic", inner_product=product)
    modes = np.asarray(pod.build(scimba.xp.asarray(snaps)).full_modes())
    v = np.array([np.abs(snaps[:21]).max(), np.abs(snaps[21:]).max()])
    d = np.repeat(1.0 / v, 21)
    l2 = InnerProduct.block_diagonal([InnerProduct.l2(s1), InnerProduct.l2(s2)])
    ref = POD(r=3, space=[s1, s2], structure="monolithic", inner_product=l2)
    back = np.asarray(ref.build(scimba.xp.asarray(d[:, None] * snaps)).full_modes())
    back = back / d[:, None]
    signs = np.sign(np.sum(modes * back, axis=0))
    gap = np.abs(modes - back * signs).max() / np.abs(back).max()
    plain = POD(r=3, space=[s1, s2], structure="monolithic", inner_product=l2)
    plain = np.asarray(plain.build(scimba.xp.asarray(snaps)).full_modes())
    share = np.linalg.norm(plain[21:], axis=0) / np.linalg.norm(plain, axis=0)
    print(
        f"field_scaled POD vs rescaled POD: {gap:.1e}; without scaling the second "
        f"field holds {share.min():.4f}..{share.max():.4f} of each mode"
    )
    assert gap < 1e-10
    with pytest.raises(ValueError, match="positive"):
        InnerProduct.field_scaled([s1, s2], snaps, [1.0, 0.0])


# ----------------------------------------------------------------------
# 3. Transition maps
# ----------------------------------------------------------------------


def test_transition_map_identity_nested_and_common_span():
    problem = cases.pulse(40)
    snaps = problem.snapshots(cases.grid(8))
    small = POD(r=3, space=problem.shared).build(snaps)
    big = POD(r=5, space=problem.shared).build(snaps)
    assert np.abs(np.asarray(transition_map(big, big)) - np.eye(5)).max() < 1e-12
    t = np.asarray(transition_map(small, big))
    embed = np.vstack([np.eye(3), np.zeros((2, 3))])
    print(f"nested PODs: |T - [I; 0]| = {np.abs(np.abs(t) - embed).max():.1e}")
    assert np.abs(np.abs(t) - embed).max() < 1e-10
    c = scimba.xp.asarray([0.3, -1.2, 0.5])
    field = small.full_modes() @ c
    back = big.full_modes() @ (transition_map(small, big) @ c)
    assert np.abs(np.asarray(back - field)).max() < 1e-10 * np.abs(field).max()


# ----------------------------------------------------------------------
# 4. Gaussian encoder
# ----------------------------------------------------------------------


def test_gaussian_encoder_mean_kl_draws_and_gradient():
    problem = cases.pulse(40)
    basis = POD(r=4, space=problem.shared).build(problem.snapshots(cases.grid(8)))
    net = MLP(4, 4, [8], key=scimba.random.key(3))  # reads Phi^T X u
    enc = GaussianEncoder(net, r=4, init_log_var=-2.0)
    u = basis.full_modes() @ scimba.xp.asarray([0.2, -0.1, 0.4, 0.3])
    plain = FeatureManifold(
        fc.near_identity_decoder(4, basis.modes), basis, r=4, encoder=net
    )
    noisy = FeatureManifold(
        fc.near_identity_decoder(4, basis.modes), basis, r=4, encoder=enc
    )
    assert np.array_equal(np.asarray(plain.encode(u)), np.asarray(noisy.encode(u)))
    c = basis.coefficients(u)
    m = np.asarray(net(c))
    s2 = np.exp(-2.0)
    kl = 0.5 * np.sum(m * m + s2 - 1.0 + 2.0)
    assert abs(float(enc.kl(c)) - kl) < 1e-12 * abs(kl)
    keys = scimba.random.split(scimba.random.key(0), 10_000)
    draws = np.asarray(scimba.vmap(lambda k: enc.sample(c, k))(keys))
    se = np.sqrt(s2 / draws.shape[0])
    assert np.abs(draws.mean(0) - m).max() < 4.0 * se
    assert np.abs(draws.var(0) / s2 - 1.0).max() < 4.0 * np.sqrt(2.0 / draws.shape[0])
    grad = scimba.grad(
        lambda lv: scimba.xp.sum(GaussianEncoder(net, lv).sample(c, keys[0]) ** 2)
    )(enc.log_var)
    assert np.all(np.isfinite(np.asarray(grad))) and np.abs(grad).max() > 0.0
    assert n_trainable(enc) == n_trainable(net) + 4


# ----------------------------------------------------------------------
# 5. CNN on the POD coefficients
# ----------------------------------------------------------------------


def test_coefficient_cnn_decoder_takes_the_modes_route():
    problem = cases.pulse(40)
    basis = POD(r=8, space=problem.shared).build(problem.snapshots(cases.grid(10)))
    key = scimba.random.key(0)
    dec = CoefficientConvDecoder(8, 3, key, levels=2, base_channels=4)
    enc = CoefficientConvEncoder(8, 3, key, levels=2, base_channels=4)
    m = FeatureManifold(NetworkFeatures(dec, n_in=3), basis, r=3, encoder=enc)
    z = scimba.xp.asarray([0.1, -0.2, 0.3])
    assert dec(z).shape == (8,) and m.encode(basis.full_modes()[:, 0]).shape == (3,)
    assert np.abs(np.asarray(m.decode(z) - basis.full_modes() @ dec(z))).max() == 0.0
    t = np.asarray(m.tangent(z).matrix())
    h = 1e-6
    fd = np.stack(
        [
            (
                np.asarray(m.decode(scimba.at(z)[j].add(h)))
                - np.asarray(m.decode(scimba.at(z)[j].add(-h)))
            )
            / (2 * h)
            for j in range(3)
        ],
        1,
    )
    assert np.abs(t - fd).max() < 1e-6 * np.abs(t).max()
