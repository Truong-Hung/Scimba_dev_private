"""Slow runs moved from tests/test_jax/linear_approximation/test_multigrid_dg.py (each over 5 s); run by hand, not by pytest."""

from test_jax.linear_approximation.test_multigrid_dg import (
    finest_matvecs,
    hierarchies,
    smoother_rate,
)


def bench_the_cell_block_smoother_beats_the_diagonal_ones(smoother_rate):
    """What a cell block buys on SIPG, measured -- and what it does not.

    ⚠ Franck's prediction was that DG would behave like Nitsche, and it does:
    the diagonal smoothers stall the same way. A cell block does invert the
    local coupling INCLUDING its share of the ``sigma/h`` penalty, and it helps
    -- but not nearly as much as the continuous case::

        levels  dofs   point Jacobi   Chebyshev   cell block (w=0.8)
             2   256          0.613       0.640                0.524
             3  1024          0.603       0.629                0.530

    Two readings, and the second is the important one. The block **is** the
    right kind of fix: its rate is FLAT in h (0.524 -> 0.530) where nothing else
    here is, which is the uniform-convergence claim of the DG multigrid
    literature. But the constant is poor next to the 0.05 of a continuous
    Laplacian, so a cell block is not the end of the story -- block
    Gauss-Seidel, or blocks built around a vertex rather than a cell, are what
    that literature reaches for next.
    """
    rate_block, norms = smoother_rate("block", 2)
    rate_point, _ = smoother_rate("point", 2)

    assert rate_block < 0.60, f"cell block {rate_block:.3f}, norms {norms}"
    assert rate_block < rate_point
