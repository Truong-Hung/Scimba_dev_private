"""PSymplecticLayer: the matrix J, the polynomial derivative, near-inverse, volume."""

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.nilpotent_symplectic_layer import (  # noqa: E501
    PSymplecticLayer,
)

xp = scimba.xp


def test_p_symplectic_layer():
    layer = PSymplecticLayer(
        size=8, conditional_size=3, deg=3, key=scimba.random.key(0)
    )
    assert (layer.n, layer.deg, layer.poly_coeffs.shape) == (4, 3, (4,))
    eye = xp.eye(4)
    ref_j = xp.block([[0 * eye, eye], [-eye, 0 * eye]])
    assert xp.allclose(layer.J, ref_j)
    y = scimba.random.normal(scimba.random.key(0), (3, 8))
    mu = scimba.random.normal(scimba.random.key(1), (3, 3))
    z = scimba.vmap(layer)(y, mu)
    assert xp.allclose(z, xp.stack([layer(a, b) for a, b in zip(y, mu)]), atol=1e-5)
    assert xp.allclose(scimba.vmap(layer.backward)(z, mu), y, atol=1e-3)
    assert xp.allclose(scimba.vmap(layer.log_abs_det_jacobian)(y, mu), 0.0)
    assert xp.allclose(scimba.vmap(layer.abs_det_jacobian)(y, mu), 1.0)
    # alpha(x) = 1 + 2x + 3x^2 + 4x^3, alpha'(1) = 2 + 6 + 12
    layer.poly_coeffs = xp.array([1.0, 2.0, 3.0, 4.0])
    assert xp.allclose(layer._eval_poly_derivative(xp.ones(8)), 20.0)
    layer.poly_coeffs = xp.zeros(4)
    assert xp.allclose(scimba.vmap(layer)(y, mu), y, atol=1e-5)
