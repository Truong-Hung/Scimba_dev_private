"""``ComposedInverse``: a product of block inverses and fixed maps, right to left.

Against the dense product, the relinearisation passed to the inverse factors
only, and a batch of right-hand sides equal to the loop.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.schur import (
    AbstractBlockInverse,
    ComposedInverse,
    DiagonalInverse,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class _Matrix(ScimbaPytree):
    """A fixed linear map ``r -> A r``."""

    def __init__(self, a):
        self.a = scimba.xp.asarray(a)

    def __call__(self, r):
        return self.a @ r


class _Recording(AbstractBlockInverse):
    """Doubles its argument; ``relinearised`` returns one that triples it."""

    def __init__(self, factor=2.0):
        self.factor = float(factor)

    def relinearised(self, dofsl, blocks=None, scheme=None):
        return _Recording(3.0)

    def apply(self, r):
        return self.factor * r


def test_the_factors_apply_right_to_left():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 5))
    d1, d2 = 1.0 + rng.random(5), 1.0 + rng.random(5)
    composed = ComposedInverse(
        [DiagonalInverse(d1), _Matrix(a), DiagonalInverse(d2)], scale=-0.5
    )
    r = rng.normal(size=5)
    expected = -0.5 * np.diag(1 / d1) @ a @ np.diag(1 / d2) @ r
    assert np.allclose(composed.apply(scimba.xp.asarray(r)), expected)
    batch = scimba.vmap(composed.apply)(scimba.xp.asarray(np.stack([r, 2 * r])))
    assert np.allclose(batch, np.stack([expected, 2 * expected]))


def test_relinearised_reaches_the_inverses_and_keeps_the_maps():
    a = np.arange(4.0).reshape(2, 2)
    composed = ComposedInverse([_Recording(), _Matrix(a)])
    fresh = composed.relinearised(scimba.xp.zeros((2, 1)))
    r = scimba.xp.asarray([1.0, -1.0])
    assert np.allclose(composed.apply(r), 2.0 * a @ np.asarray(r))
    assert np.allclose(fresh.apply(r), 3.0 * a @ np.asarray(r))
    assert fresh.factors[1] is composed.factors[1]
