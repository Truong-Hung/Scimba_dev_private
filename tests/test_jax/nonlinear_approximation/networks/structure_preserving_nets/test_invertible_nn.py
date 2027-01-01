"""CouplingLayer and InvertibleNet (a stack of coupling layers).

Both move their input, are inverted by ``backward`` and have
``|det J| = exp(log|det J|)``; the coupling permutation is fixed by its seed.
"""

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.affine_ode_layers import (  # noqa: E501
    ConstantFlowLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.coupling_layers import (  # noqa: E501
    CouplingLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleNet,
)

xp = scimba.xp
SIZE, COND, B = 12, 3, 5


def _coupling(key, num_splits=3, **kwargs):
    return CouplingLayer(
        size=SIZE,
        conditional_size=COND,
        num_splits=num_splits,
        ode_layer_type=ConstantFlowLayer,
        hidden_sizes=[8],
        activation="relu",
        key=scimba.random.key(key),
        **kwargs,
    )


def test_coupling_layer_inverts_and_its_permutation_follows_the_seed():
    assert _coupling(0, seed=123).permutation == _coupling(1, seed=123).permutation
    assert _coupling(0, seed=123).permutation != _coupling(0, seed=456).permutation
    y = scimba.random.normal(scimba.random.key(0), (B, SIZE))
    mu = scimba.random.normal(scimba.random.key(1), (B, COND))
    for num_splits in (2, 3):
        layer = _coupling(42, num_splits)
        out = scimba.vmap(layer)(y, mu)
        assert not xp.allclose(out, y)
        assert xp.allclose(scimba.vmap(layer.backward)(out, mu), y, atol=1e-5)
        log_det = scimba.vmap(layer.log_abs_det_jacobian)(y, mu)
        det = scimba.vmap(layer.abs_det_jacobian)(y, mu)
        assert log_det.shape == det.shape == (B,)
        assert xp.allclose(det, xp.exp(log_det), rtol=1e-4)


def test_invertible_net_inverts_and_has_consistent_determinants():
    net = InvertibleNet(
        size=SIZE, conditional_size=COND, layers_list=[_coupling(k) for k in range(3)]
    )
    assert (net.size, net.conditional_size, net.nb_layers, len(net.layers)) == (
        SIZE,
        COND,
        3,
        3,
    )
    x = scimba.random.normal(scimba.random.key(0), (B, SIZE + COND))
    out = scimba.vmap(net)(x)
    assert out.shape == (B, SIZE)
    y, mu = xp.split(x, [SIZE], axis=-1)
    back = scimba.vmap(net.backward)(xp.concatenate([out, mu], -1))
    assert xp.allclose(back, y, atol=1e-5)
    log_det = scimba.vmap(net.log_abs_det_jacobian)(x)
    assert log_det.shape == (B,)
    assert xp.allclose(scimba.vmap(net.abs_det_jacobian)(x), xp.exp(log_det), rtol=1e-4)
