"""Slow runs moved from tests/test_jax/linear_approximation/test_transfer_nested.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_transfer_nested import (
    _macro_grid,
    _space,
    pair_at,
)

import scimba
from scimba_jax.linear_approximation.transfer import ProjectionOracle
from scimba_jax.linear_approximation.transfer.nested import NestedTransfer
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy


@pytest.mark.parametrize("order", [1, 2])
def bench_nested_prolong_matches_the_oracle(order, pair_at):
    coarse, fine, fast = pair_at(order)
    slow = ProjectionOracle(coarse, fine)
    d_coarse = scimba.xp.asarray(
        np.random.default_rng(0).normal(size=coarse.dofsl.shape)
    )
    # Mesure : 6.7e-16 (Q1), 1.4e-15 (Q2).
    assert np.allclose(fast.prolong(d_coarse), slow.prolong(d_coarse), atol=1e-13)


def bench_a_composed_transfer_spans_two_levels():
    """``ComposedTransfer``: two nested transfers, the coarsest space to the
    finest (the oracle), its dual the adjoint, its injection the inverse."""
    from scimba_jax.linear_approximation.transfer import ComposedTransfer

    hierarchy = mesh_hierarchy(_macro_grid(2, 2), n_levels=3)
    spaces = [_space(hierarchy[k], 1) for k in range(3)]
    composed = ComposedTransfer(
        [
            NestedTransfer(spaces[k], spaces[k + 1], hierarchy.children_of(k))
            for k in range(2)
        ]
    )
    assert composed.coarse is spaces[0] and composed.fine is spaces[2]
    rng = np.random.default_rng(3)
    d_coarse = scimba.xp.asarray(rng.normal(size=spaces[0].dofsl.shape))
    r_fine = scimba.xp.asarray(rng.normal(size=spaces[2].dofsl.shape))
    oracle = ProjectionOracle(spaces[0], spaces[2])
    assert np.allclose(composed.prolong(d_coarse), oracle.prolong(d_coarse), atol=1e-12)
    left = scimba.xp.vdot(composed.prolong(d_coarse), r_fine)
    right = scimba.xp.vdot(d_coarse, composed.restrict_dual(r_fine))
    assert np.allclose(left, right, rtol=1e-12, atol=1e-12)
    back = composed.restrict_primal(composed.prolong(d_coarse))
    assert np.allclose(back, d_coarse, atol=1e-12)
