"""Unit test of ``probe_colours``: the coupled patch pairs read as ``P^T A P``."""

import numpy as np

from scimba_jax.linear_approximation.solvers.preconditioners import greedy_colours
from scimba_jax.linear_approximation.solvers.schwarz.local import probe_colours


def _random_case(seed: int, n_dofs: int = 60, n_blocks: int = 25, width: int = 9):
    """A padded ``blocks_of_dof`` table with heavy overlap, and random edges."""
    rng = np.random.default_rng(seed)
    table = np.full((n_dofs, width), -1, dtype=np.int64)
    for dof in range(n_dofs):
        count = rng.integers(0, width + 1)
        table[dof, :count] = rng.choice(n_blocks, size=count, replace=False)
    rows = rng.integers(0, n_dofs, size=300)
    cols = rng.integers(0, n_dofs, size=300)
    return (np.r_[rows, cols], np.r_[cols, rows]), table, n_blocks, n_dofs


def _pairs_by_enumeration(edges, table):
    """Every (block of row, block of col) pair, one edge at a time."""
    pairs = set()
    for i, j in zip(*edges):
        for a in table[i][table[i] >= 0]:
            for b in table[j][table[j] >= 0]:
                pairs.add((int(a), int(b)))
    return pairs


def test_the_colours_are_those_of_the_enumerated_pairs():
    for seed in range(3):
        edges, table, n_blocks, n_dofs = _random_case(seed)
        colours = probe_colours(edges, table, n_blocks, n_dofs)
        pairs = np.array(sorted(_pairs_by_enumeration(edges, table)))
        expected = greedy_colours(n_blocks, pairs[:, 0], pairs[:, 1])
        assert np.array_equal(colours, expected)
        # and two patches of one colour share no coupling
        for a, b in pairs:
            assert a == b or colours[a] != colours[b]


def test_a_table_with_a_scratch_row_is_read_up_to_n_dofs():
    edges, table, n_blocks, n_dofs = _random_case(7)
    scratch = np.vstack([table, np.full((1, table.shape[1]), -1)])
    assert np.array_equal(
        probe_colours(edges, scratch, n_blocks, n_dofs),
        probe_colours(edges, table, n_blocks, n_dofs),
    )
