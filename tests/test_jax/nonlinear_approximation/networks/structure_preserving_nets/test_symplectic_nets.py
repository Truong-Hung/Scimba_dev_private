"""Symplectic networks (G, periodic G, LA, P): inverse, determinant 1, periodicity."""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.symplectic_nets import (  # noqa: E501
    GSymplecticNet,
    LASymplecticNet,
    PeriodicGSymplecticNet,
    PSymplecticNet,
)

xp = scimba.xp
SIZE, COND, B = 6, 3, 3


@pytest.mark.parametrize(
    "cls, kwargs, atol",
    [
        (GSymplecticNet, {"width": 8, "activation": "tanh"}, 1e-5),
        (PeriodicGSymplecticNet, {"width": 8, "activation": "tanh", "period": 1}, 1e-5),
        (LASymplecticNet, {"width": 8, "activation": "tanh"}, 1e-5),
        (PSymplecticNet, {"deg": 3}, 1e-3),
    ],
)
def test_symplectic_net_inverts_and_preserves_volume(cls, kwargs, atol):
    net = cls(
        size=SIZE,
        conditional_size=COND,
        nb_layers=3,
        key=scimba.random.key(0),
        **kwargs,
    )
    assert (net.size, net.conditional_size, net.nb_layers, len(net.layers)) == (
        SIZE,
        COND,
        3,
        3,
    )
    y = scimba.random.normal(scimba.random.key(0), (B, SIZE))
    mu = scimba.random.normal(scimba.random.key(1), (B, COND))
    if cls is PeriodicGSymplecticNet:  # positions in one period
        y = scimba.at(y)[:, : SIZE // 2].set(xp.mod(y[:, : SIZE // 2], 1.0))
    x = xp.concatenate([y, mu], -1)
    out = scimba.vmap(net)(x)
    back = scimba.vmap(net.backward)(xp.concatenate([out, mu], -1))
    assert xp.allclose(back, y, atol=atol)
    assert xp.allclose(scimba.vmap(net.log_abs_det_jacobian)(x), 0.0)
    assert xp.allclose(scimba.vmap(net.abs_det_jacobian)(x), 1.0)
    if cls is PeriodicGSymplecticNet:
        shifted = scimba.at(x)[:, : SIZE // 2].add(1.0)
        out_shifted = scimba.vmap(net)(shifted)
        assert xp.allclose(out[:, : SIZE // 2], out_shifted[:, : SIZE // 2], atol=1e-5)
