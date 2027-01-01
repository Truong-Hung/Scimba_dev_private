"""Slow checks moved out of unit tests (over 10 s cold)."""

import pytest
from test_jax.linear_approximation.test_orientation_reversing_mapping import _dg_error


@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
def bench_sipg_reproduces_a_quadratic_under_a_reflection(reflected):
    """Face terms (consistency, symmetry, penalty, Dirichlet) keep their sign."""
    # measured 1.7e-7 on both (linear-solve tolerance); 0.12 with the old sign
    assert _dg_error(reflected) < 1e-5
