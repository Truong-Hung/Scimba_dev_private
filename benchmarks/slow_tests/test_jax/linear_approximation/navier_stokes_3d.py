"""Slow runs moved from tests/test_jax/linear_approximation/test_navier_stokes_3d.py (order three); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_navier_stokes_3d import (  # noqa: F401
    _beltrami_error,
)


def bench_beltrami_velocity_converges_at_order_three():
    """Measured relative errors 2.7e-3, 3.1e-4 at 2, 4 cells (rate 3.1), 3
    Newton steps each; the threshold leaves a margin of 0.6 on the rate."""
    (coarse, newton), (fine, _) = _beltrami_error(2), _beltrami_error(4)
    assert np.log2(coarse / fine) > 2.5, (coarse, fine)
    assert fine < 1e-3 and newton <= 5
