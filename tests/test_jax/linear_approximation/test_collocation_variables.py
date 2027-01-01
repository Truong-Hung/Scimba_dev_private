"""Tests for the polynomial augmentation of kernel collocation variables."""

import numpy as np

import scimba
import scimba_jax  # noqa: F401  (enables jax_enable_x64)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
    monomials,
)

EXPONENTS = CollocationVariables._generate_monomials(2, 2)  # 1, x, y, x^2, xy, y^2


def test_monomials_match_powers():
    point = scimba.xp.array([0.3, -0.7])
    expected = np.prod(np.asarray(point)[None, :] ** EXPONENTS, axis=-1)
    assert np.allclose(monomials(point, EXPONENTS), expected, rtol=1e-14)


def test_monomial_laplacian_is_finite_at_a_zero_coordinate():
    """``x ** e`` with an array exponent gave NaN here (``0 * 0 ** -1``)."""

    def total(point):
        return scimba.xp.sum(monomials(point, EXPONENTS))

    for point in (scimba.xp.array([0.0, 0.4]), scimba.xp.array([0.0, 0.0])):
        laplacian = scimba.xp.trace(scimba.hessian(total)(point))
        assert float(laplacian) == 4.0  # Laplacian of x^2 + y^2 (+ lower terms)
