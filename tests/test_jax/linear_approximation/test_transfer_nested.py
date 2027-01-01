"""The child interpolation matrices of the nested (unstructured) transfer.

The transfer itself is held to the common properties in ``test_transfers.py``.
``_macro_grid``, ``_space`` and ``pair_at`` stay importable here
(``test_multigrid.py`` and benchmarks/slow_tests use them).
"""

import itertools

import numpy as np
import pytest

from scimba_jax.linear_approximation.transfer.nested import (
    NestedTransfer,
    child_interpolation_matrices,
)
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from tests.test_jax.helpers.la_transfers import macro_grid as _macro_grid
from tests.test_jax.helpers.la_transfers import unstructured_lagrange as _space


def _pair(order, nx=2, ny=2):
    hierarchy = mesh_hierarchy(_macro_grid(nx, ny), n_levels=2)
    coarse, fine = _space(hierarchy[0], order), _space(hierarchy[1], order)
    return coarse, fine, NestedTransfer(coarse, fine, hierarchy.children_of(0))


@pytest.fixture(scope="module")
def pair_at():
    """``order -> _pair(order)``, built at most once each (nothing mutates it)."""
    built: dict[int, tuple] = {}

    def get(order):
        if order not in built:
            built[order] = _pair(order)
        return built[order]

    return get


def test_child_matrices_reproduce_polynomials():
    # The parent nodal values of a polynomial of degree <= p, interpolated into
    # a child, are that polynomial's values at the child's nodes.
    order = 2
    matrices = child_interpolation_matrices(order)
    local = np.array(list(itertools.product(range(order + 1), repeat=2))) / order

    def poly(pts):
        return (1.0 + pts[:, 0]) ** order * (1.0 + 2.0 * pts[:, 1]) ** order

    for a, b in itertools.product((0, 1), repeat=2):
        child_pts = np.column_stack([(a + local[:, 0]) / 2, (b + local[:, 1]) / 2])
        got = matrices[2 * a + b] @ poly(local)
        assert np.allclose(got, poly(child_pts), atol=1e-12)
