"""Slow runs moved from tests/test_jax/linear_approximation/test_schwarz_strips.py (each over 5 s); run by hand, not by pytest."""

from test_jax.linear_approximation.test_schwarz_strips import _iterations

from scimba_jax.linear_approximation.solvers.schwarz import CellStrips


def bench_the_overlap_in_length_keeps_the_count_through_a_band_of_thin_cells():
    """Measured (Q2, Galerkin chain 1 -> 2 -> 4 under a Q1 level, V(2, 2), CG
    1e-10; the band's cells up to aspect 140): 4 / 5 / 7 iterations at
    refine 1 / 2 / 4 with the overlap in length, 5 / 9 / 13 with the cut
    pieces only. The bars keep a margin of one iteration and ask the growth
    to be less than half."""
    by_length = [_iterations(r, CellStrips()) for r in (1, 2, 4)]
    cut_only = [_iterations(r, CellStrips(overlap_length=0.0)) for r in (1, 2, 4)]
    assert by_length[-1] <= 8 and cut_only[-1] >= 11, (by_length, cut_only)
    growth, growth_cut = by_length[-1] - by_length[0], cut_only[-1] - cut_only[0]
    assert 2 * growth < growth_cut, (by_length, cut_only)
