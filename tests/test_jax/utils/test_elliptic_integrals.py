"""Complete elliptic integrals by AGM, against scipy (which takes ``m = k^2``)."""

import numpy as np
from scipy.special import ellipe, ellipk

import scimba
from scimba_jax.utils.elliptic_integrals import complete_elliptic_integrals


def test_values_match_scipy_up_to_the_log_singularity():
    k = np.array([0.0, 1e-8, 0.1, 0.5, 0.9, 0.99, 1 - 1e-6, 1 - 1e-10, 1 - 1e-14])
    ellip_k, ellip_e = complete_elliptic_integrals(scimba.xp.asarray(k))
    # Measured 2.0e-12 (K, at k = 1 - 1e-14, where the input itself is rounded)
    # and 5.1e-15 (E).
    assert np.max(np.abs(np.asarray(ellip_k) / ellipk(k**2) - 1)) < 1e-10
    assert np.max(np.abs(np.asarray(ellip_e) / ellipe(k**2) - 1)) < 1e-13
