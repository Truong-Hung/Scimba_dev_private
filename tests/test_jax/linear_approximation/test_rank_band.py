"""The numerical rank of the continuity builder about its tolerance.

Constraints sampled on a geometry glued to a finite accuracy have rows that
are dependent only to that accuracy (1e-10 on the flux-aligned meshes of
scimba-plasma-dev): their singular values straddle the rank threshold, and
a fixed threshold kept one of them at 1.2e-10, giving weights of 1e16 in
``E``. The rank is now decided by the largest gap in a band about the
threshold (``_numerical_rank``, basis NOTES).
"""

import numpy as np

from scimba_jax.linear_approximation.basis.continuity import (
    _numerical_rank,
    extraction_from_constraints,
)


def test_a_clean_gap_gives_the_threshold_count():
    sv = np.array([1.0, 0.3, 1e-3, 1e-15, 1e-16])
    assert _numerical_rank(sv, 1e-10) == 3
    assert _numerical_rank(np.zeros(3), 1e-10) == 0
    assert _numerical_rank(np.array([1.0, 0.5]), 1e-10) == 2


def test_values_straddling_the_threshold_are_dropped_together():
    """The case measured on the flux-aligned mesh: 1.2e-10 and 9e-11 about a
    threshold of 1e-10, the next value 1e-2; and one value just above the
    band's floor over rounding-level ones (1.3e-12 over 1e-16)."""
    sv = np.array([1.0, 1e-2, 1.2e-10, 9e-11, 1e-16])
    assert int(np.sum(sv > 1e-10)) == 3  # the fixed threshold kept 1.2e-10
    assert _numerical_rank(sv, 1e-10) == 2
    sv = np.array([1.0, 1e-2, 1.3e-12, 1e-16])
    assert _numerical_rank(sv, 1e-10) == 2


def test_the_largest_gap_decides_in_the_band():
    """A band value close to a kept one stays (9e-9 under 2e-8), one far
    under the kept values goes (5e-9 under 1e-2: the rule leans to dropping,
    the builder's a posteriori check guards it)."""
    assert _numerical_rank(np.array([1.0, 2e-8, 9e-9, 1e-15]), 1e-10) == 3
    assert _numerical_rank(np.array([1.0, 1e-2, 5e-9, 1e-15]), 1e-10) == 2


def test_nearly_dependent_rows_do_not_kill_a_dof():
    """Two rows equal up to 3e-10 (a gluing ratio constant to that accuracy):
    ``c0 = c1`` and ``c0 = (1 + 3e-10) c1``. A fixed threshold reads two
    constraints and keeps ``c0 = c1 = 0`` only (one DOF, c2); the gap rule
    one constraint (two DOFs), with ``|C E|`` at the rows' accuracy."""
    delta = 3e-10
    c = np.array([[1.0, -1.0, 0.0], [1.0, -(1.0 + delta), 0.0]])
    operator, report = extraction_from_constraints(c, [3])
    assert report.n_global == 2
    e = operator.matrix().toarray()
    assert np.abs(e).max() < 2.0
    assert np.abs(c @ e).max() < 10 * delta
