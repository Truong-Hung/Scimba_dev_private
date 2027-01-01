"""ConstantFlowLayer and AffineFlowLayer: part ``y`` conditions the others.

The layer keeps ``y``, moves the other parts, is inverted by ``backward``, and
its Jacobian determinant is 1 (constant flow) or ``exp(log|det J|)`` (affine).
"""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.affine_ode_layers import (  # noqa: E501
    AffineFlowLayer,
    ConstantFlowLayer,
)

xp = scimba.xp
SPLITS, OTHERS, B = (3, 4, 5), (1, 2), 6


@pytest.mark.parametrize("cls", [ConstantFlowLayer, AffineFlowLayer])
def test_flow_layer_keeps_y_inverts_and_has_its_determinant(cls):
    layer = cls(
        size=3,
        conditional_size=2,
        split_sizes=SPLITS,
        split_index=0,
        other_indices=OTHERS,
        hidden_sizes=[8],
        activation="relu",
        key=scimba.random.key(1),
    )
    nets = layer.networks if cls is ConstantFlowLayer else layer.s_networks
    assert len(nets) == len(OTHERS) and layer.split_sizes == SPLITS
    keys = scimba.random.split(scimba.random.key(0), 4)
    y = scimba.random.normal(keys[0], (B, 3))
    mu = scimba.random.normal(keys[1], (B, 2))
    others = [scimba.random.normal(k, (B, SPLITS[i])) for k, i in zip(keys[2:], OTHERS)]

    def batched(method):
        return scimba.vmap(lambda y, mu, *o: method(y, mu, list(o)))

    out = batched(layer)(y, mu, *others)
    assert out.shape == (B, sum(SPLITS))
    parts = xp.split(out, [3, 7], axis=-1)
    assert xp.allclose(parts[0], y)
    assert not xp.allclose(parts[1], others[0])
    back = batched(layer.backward)(parts[0], mu, *parts[1:])
    assert xp.allclose(back, xp.concatenate([y, *others], -1), atol=1e-5)
    log_det = batched(layer.log_abs_det_jacobian)(y, mu, *others)
    det = batched(layer.abs_det_jacobian)(y, mu, *others)
    assert xp.allclose(det, xp.exp(log_det), rtol=1e-4)
    if cls is ConstantFlowLayer:
        assert xp.allclose(det, 1.0)


@pytest.mark.parametrize("num_splits", [4])
def test_affine_coupling_log_det_is_the_jacobian_one(num_splits):
    """``log|det J|`` of an affine coupling layer against ``slogdet(jacfwd)``.

    Regression: for ``K >= 3`` the forward conditions part ``i`` on the
    already TRANSFORMED parts ``0..i-1``, while ``log_abs_det_jacobian``
    conditioned ``t_i`` on the untransformed ones (right for ``K = 2`` only).
    """
    from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.coupling_layers import (  # noqa: E501
        CouplingLayer,
    )

    size, conditional_size = 8, 2
    layer = CouplingLayer(
        size=size,
        conditional_size=conditional_size,
        num_splits=num_splits,
        ode_layer_type=AffineFlowLayer,
        seed=3,
        hidden_sizes=[6],
        activation="tanh",
        key=scimba.random.key(4),
    )
    y = scimba.random.normal(scimba.random.key(5), (size,))
    mu = scimba.random.normal(scimba.random.key(6), (conditional_size,))
    jac = scimba.jacfwd(lambda z: layer(z, mu))(y)
    _, expected = scimba.xp.linalg.slogdet(jac)
    got = layer.log_abs_det_jacobian(y, mu)
    assert abs(float(got) - float(expected)) < 1e-5 * max(1.0, abs(float(expected)))
    assert abs(
        float(layer.abs_det_jacobian(y, mu)) - float(scimba.xp.exp(expected))
    ) < (1e-5 * float(scimba.xp.exp(expected)))


def test_icnn_map_abs_det_is_its_jacobian_determinant():
    """``InvertibleNetBasedICNN.abs_det_jacobian`` is ``|det grad^2 u|``, not 1.

    Regression: it inherited ``InvertibleNet.abs_det_jacobian``, a product over
    an empty layer list, hence 1.
    """
    from scimba_jax.nonlinear_approximation.networks.icnn import ICNN
    from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertiblenet_based_icnn import (  # noqa: E501
        InvertibleNetBasedICNN,
    )

    u = ICNN(in_size=2, out_size=1, hidden_sizes=[6], key=scimba.random.key(7))
    net = InvertibleNetBasedICNN(u, size=2)
    x = scimba.xp.asarray([0.3, -0.2])
    jac = scimba.jacfwd(net)(x)
    expected = abs(float(scimba.xp.linalg.det(jac)))
    assert abs(float(net.abs_det_jacobian(x)) - expected) < 1e-6 * max(1.0, expected)
    assert (
        abs(float(net.log_abs_det_jacobian(x)) - float(scimba.xp.log(expected))) < 1e-6
    )
