"""Slow runs moved from tests/test_jax/linear_approximation/test_critical_points.py (each over 5 s); run by hand, not by pytest."""

import numpy as np

from scimba_jax.utils.critical_points import grid_critical_points


def bench_grid_search_on_a_smooth_field():
    """Two minima and the saddle between them: three points, one saddle."""

    def f(x):
        return ((x[0] - 0.5) ** 2 - 0.04) ** 2 + x[1] ** 2

    crit = grid_critical_points(f, (0.0, -0.4), (1.0, 0.4), 0.05)
    found = np.asarray(crit.found)
    x = np.asarray(crit.x)[found]
    saddle = np.asarray(crit.saddle)[found]
    assert found.sum() == 3 and saddle.sum() == 1
    np.testing.assert_allclose(x[saddle][0], [0.5, 0.0], atol=1e-10)
