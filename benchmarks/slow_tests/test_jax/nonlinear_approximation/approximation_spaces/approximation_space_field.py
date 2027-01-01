"""Slow runs moved from tests/test_jax/nonlinear_approximation/approximation_spaces/test_approximation_space_field.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.nonlinear_approximation.approximation_spaces.test_approximation_space_field import (
    SADDLE,
    space,
)


def bench_critical_points_finds_the_saddle(space):
    crit = space.critical_points(box=((-1.0, -1.0), (1.0, 1.0)), spacing=0.1)
    found = np.asarray(crit.found)
    assert found.sum() == 1
    assert np.max(np.abs(np.asarray(crit.x)[found][0] - SADDLE)) < 1e-4
    assert bool(np.asarray(crit.saddle)[found][0])
