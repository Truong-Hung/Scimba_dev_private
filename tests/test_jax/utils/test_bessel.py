import numpy as np
import pytest
import scipy.special as sp

import scimba
from scimba_jax.utils.bessel import hankel1_0, j0, y0

# Dense grid over both branches, for the checks that do not divide by zero.
X_GRID = np.linspace(0.01, 60.0, 2001)


def _relative_error(value, reference):
    return np.abs(np.asarray(value) - reference) / np.abs(reference)


def test_hankel1_0_against_scipy():
    # |H0^(1)|^2 = J0^2 + Y0^2 never vanishes, so the relative error is
    # meaningful on the whole grid: measured at most 6.2e-8, threshold 1e-6.
    value = hankel1_0(scimba.xp.asarray(X_GRID))
    assert scimba.xp.iscomplexobj(value)
    rel = _relative_error(value, sp.hankel1(0, X_GRID))
    assert rel.max() < 1e-6


@pytest.mark.parametrize("func, reference", [(j0, sp.j0), (y0, sp.y0)])
def test_error_relative_to_local_amplitude(func, reference):
    # Near a zero of J0 or Y0 the pointwise relative error blows up (measured
    # 1e-3 next to x = 5.52), which says nothing about the approximation.
    # Relative to the local amplitude max(|ref|, sqrt(2 / (pi x))) instead:
    # measured at most 6e-8 on the grid, threshold 1e-6.
    ref = reference(X_GRID)
    envelope = np.sqrt(2.0 / (np.pi * np.maximum(X_GRID, 1.0)))
    amplitude = np.maximum(np.abs(ref), envelope)
    err = np.abs(np.asarray(func(scimba.xp.asarray(X_GRID))) - ref) / amplitude
    assert err.max() < 1e-6
