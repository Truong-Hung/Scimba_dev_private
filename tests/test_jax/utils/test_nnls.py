"""``utils/nnls.py``: Lawson-Hanson with a bounded support, traceable."""

import numpy as np
import pytest
import scipy.optimize

import scimba
from scimba_jax.utils.nnls import nnls

pytestmark = pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX only")


def test_nnls_matches_scipy_and_runs_under_jit():
    rng = np.random.default_rng(0)
    solve = scimba.jit(nnls)
    for _ in range(3):
        a, b = rng.normal(size=(30, 20)), rng.normal(size=30)
        reference, norm = scipy.optimize.nnls(a, b)
        out = solve(scimba.xp.asarray(a), scimba.xp.asarray(b))
        np.testing.assert_allclose(np.asarray(out.x), reference, atol=1e-12)
        assert float(out.residual) == pytest.approx(norm / np.linalg.norm(b))
        assert np.all(np.asarray(out.x) >= 0.0)
