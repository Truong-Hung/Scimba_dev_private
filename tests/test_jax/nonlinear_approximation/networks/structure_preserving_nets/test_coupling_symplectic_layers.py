"""G and LA layers: symplectic, inverted by ``backward``, batch-independent."""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.coupling_symplectic_layers import (  # noqa: E501
    GSymplecticLayer,
    LASymplecticLayer,
)

xp = scimba.xp


@pytest.mark.parametrize("cls", [GSymplecticLayer, LASymplecticLayer])
def test_symplectic_layer_inverts_and_preserves_volume(cls):
    layer = cls(
        size=8,
        conditional_size=3,
        width=16,
        key=scimba.random.key(0),
        activation="tanh",
    )
    assert (layer.size, layer.conditional_size, layer.n) == (8, 3, 4)
    y = scimba.random.normal(scimba.random.key(0), (4, 8))
    mu = scimba.random.normal(scimba.random.key(1), (4, 3))
    out = scimba.vmap(layer)(y, mu)
    assert xp.allclose(out, xp.stack([layer(a, b) for a, b in zip(y, mu)]), atol=1e-5)
    assert xp.allclose(scimba.vmap(layer.backward)(out, mu), y, atol=1e-5)
    assert xp.allclose(scimba.vmap(layer.log_abs_det_jacobian)(y, mu), 0.0)
    assert xp.allclose(scimba.vmap(layer.abs_det_jacobian)(y, mu), 1.0)
    jac = scimba.jacfwd(lambda z: layer(z, mu[0]))(y[0])
    J = xp.kron(xp.array([[0.0, 1.0], [-1.0, 0.0]]), xp.eye(4))
    assert xp.allclose(jac.T @ J @ jac, J, atol=1e-5)
