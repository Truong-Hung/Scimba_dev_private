"""The residual shown by the plots: residual minus right-hand side, point by point.

A right-hand side of one value per point comes back ``(n,)`` from its vmap,
the residual ``(n, size)``: subtracted as is they broadcast to ``(n, n)``
(262144^2 values on the default 512^2 grid, and a wrong residual).
"""

import numpy as np

import scimba
from scimba_jax.plots._utils.eval_utilities import _minus_rhs

rng = np.random.default_rng(0)
N = 5


def test_one_value_per_point_against_a_residual_of_two_components():
    residual = scimba.xp.asarray(rng.standard_normal((N, 2)))
    rhs = scimba.xp.asarray(rng.standard_normal(N))
    out = _minus_rhs(residual, rhs)
    assert out.shape == (N, 2)
    np.testing.assert_allclose(out, residual - rhs[:, None])


def test_one_value_per_component_and_a_flat_residual():
    residual = scimba.xp.asarray(rng.standard_normal((N, 2)))
    rhs = scimba.xp.asarray(rng.standard_normal((N, 2)))
    np.testing.assert_allclose(_minus_rhs(residual, rhs), residual - rhs)
    flat = scimba.xp.asarray(rng.standard_normal(N))
    column = scimba.xp.asarray(rng.standard_normal((N, 1)))
    out = _minus_rhs(flat, column)
    assert out.shape == (N,)
    np.testing.assert_allclose(out, flat - column[:, 0])
