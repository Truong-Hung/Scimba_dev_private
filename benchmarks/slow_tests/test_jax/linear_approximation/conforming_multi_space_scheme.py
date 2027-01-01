"""Slow runs moved from tests/test_jax/linear_approximation/test_conforming_multi_space_scheme.py (flat in h); run by hand, not by pytest."""

from test_jax.linear_approximation.test_conforming_multi_space_scheme import (  # noqa: F401
    _spline_pair_counts,
    _taylor_hood_counts,
)


def bench_block_schur_on_taylor_hood_is_flat_in_h():
    """Measured 47, 52 and 52 MINRES iterations at 4, 8 and 16 cells per patch
    (flat from 8 on; +10.6 % from 4 to 8, where the coarsest level is the whole
    2-level hierarchy)."""
    counts = _taylor_hood_counts((4, 8))
    assert counts[1] <= 1.15 * counts[0] and counts[1] <= 60, counts


def bench_block_schur_on_the_spline_pair_is_flat_in_h():
    """Measured 35, 33 and 35 MINRES iterations at 4, 8 and 16 cells per patch
    (``kappa(B M)`` 1.34; Jacobi-Chebyshev on Wathen's loose bound: 71 / 80 / 79
    with 8 steps)."""
    counts = _spline_pair_counts((4, 8))
    assert counts[1] <= 1.1 * counts[0] and counts[1] <= 40, counts
