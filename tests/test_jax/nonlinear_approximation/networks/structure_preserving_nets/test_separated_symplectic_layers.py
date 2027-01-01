"""Separated symplectic layers (linear, activation, gradient of a potential).

Each one is inverted by ``backward`` and has a unit Jacobian determinant.
"""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.separated_symplectic_layers import (  # noqa: E501
    ActivationSymplecticLayer,
    GradPotentialSymplecticLayer,
    LinearSymplecticLayer,
)

xp = scimba.xp
B, COND = 3, 2


@pytest.mark.parametrize(
    "cls, half, kwargs",
    [
        (LinearSymplecticLayer, 2, {}),
        (ActivationSymplecticLayer, 3, {"activation_type": "tanh"}),
        (GradPotentialSymplecticLayer, 8, {"width": 8}),
    ],
)
def test_separated_layer_inverts_and_preserves_volume(cls, half, kwargs):
    size = half if cls is GradPotentialSymplecticLayer else 2 * half
    layer = cls(size=size, conditional_size=COND, key=scimba.random.key(0), **kwargs)
    assert layer.size == size
    keys = scimba.random.split(scimba.random.key(42), 3)
    a = scimba.random.normal(keys[0], (B, half))
    b = scimba.random.normal(keys[1], (B, half))
    mu = scimba.random.normal(keys[2], (B, COND))
    out = scimba.vmap(layer)(a, b, mu)
    if cls is GradPotentialSymplecticLayer:  # (q, p) -> (q, p)
        back = scimba.vmap(layer.backward)(*out, mu)
        assert xp.allclose(back[0], a, atol=1e-5) and xp.allclose(back[1], b, atol=1e-5)
    else:  # (p, q) -> concat(p, q)
        assert out.shape == (B, size)
        back = scimba.vmap(layer.backward)(*xp.split(out, 2, axis=-1), mu)
        assert xp.allclose(back, xp.concatenate([a, b], -1), atol=1e-5)
    assert xp.allclose(scimba.vmap(layer.log_abs_det_jacobian)(a, b, mu), 0.0)
    assert xp.allclose(scimba.vmap(layer.abs_det_jacobian)(a, b, mu), 1.0)
