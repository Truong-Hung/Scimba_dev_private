"""The patched-attention PhysicNO: shapes, a smooth decoder, an exact boundary."""

import jax
import numpy as np

import scimba
from scimba_jax.neural_operator.data_for_no.macro_patch_data import (
    MacroPatchData,
    reference_nodes,
)
from scimba_jax.neural_operator.physic_no.pointcloud_based.attention_physic_no import (
    PatchAttentionPhysicNO,
)

jax.config.update("jax_enable_x64", True)

# Four affine patches of [0, 1]^2, sampled at 2x2 Gauss nodes.
_ORIGINS = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]])


def _operator(boundary=None):
    xi, w = reference_nodes(2)
    points = _ORIGINS[:, None, :] + 0.5 * xi[None]
    patches = MacroPatchData(
        points, 0.25 * np.ones((4, 1)) * w[None], w, reference_nodes=xi
    )
    return PatchAttentionPhysicNO(
        patches,
        1,
        1,
        scimba.random.key(0),
        d_model=8,
        n_layers=1,
        n_heads=2,
        decoder_hidden=(8,),
        boundary=boundary,
    )


def _solution(operator):
    points = operator.patches.flat_points()
    values = scimba.xp.sin(3.0 * points[:, :1])
    beta = operator.propagator(operator.encode_values(values))
    return beta, lambda x: operator.decoder(beta, x)


def test_shapes_and_a_smooth_decoder():
    operator = _operator()
    beta, u = _solution(operator)
    assert beta.shape == operator.beta_shape() == (4, 4, 8)
    x = scimba.xp.asarray([0.3, 0.6])
    assert u(x).shape == (1,)
    h = 1e-5
    laplacian = np.trace(scimba.jacfwd(scimba.jacfwd(lambda p: u(p)[0]))(x))
    step = [scimba.xp.asarray(np.eye(2)[i] * h) for i in range(2)]
    differences = sum((u(x + s)[0] - 2 * u(x)[0] + u(x - s)[0]) / h**2 for s in step)
    # measured 3e-6: rounding of the second differences, eps / h^2
    np.testing.assert_allclose(laplacian, differences, atol=1e-4)


def test_a_boundary_function_is_applied_last():
    operator = _operator(boundary=lambda x, v: x[0] * (1.0 - x[0]) * v)
    _, u = _solution(operator)
    for x in ([0.0, 0.4], [1.0, 0.7]):
        assert float(scimba.xp.abs(u(scimba.xp.asarray(x)))[0]) == 0.0
