"""Slow runs moved from tests/test_jax/neural_operator/test_physic_informed_fno.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.neural_operator.test_physic_informed_fno import (
    BASES,
    grid,
    make,
    spectrum,
)

import scimba


@pytest.mark.parametrize("basis", BASES)
def bench_the_decoder_carries_a_second_derivative(grid, basis):
    """The reason this operator exists: the series has a Laplacian.

    A Q1 expansion has a piecewise-zero second derivative, so it suits an
    energy but not a strong residual. A truncated spectral series does not.
    """
    operator = make(grid, basis)
    beta = spectrum(operator, grid)
    point = scimba.xp.array([0.3, 0.7])

    laplacian = scimba.xp.trace(
        scimba.hessian(lambda p: operator.decoder(beta, p)[0])(point)
    )
    assert scimba.xp.isfinite(laplacian)
    assert abs(float(laplacian)) > 1e-8
