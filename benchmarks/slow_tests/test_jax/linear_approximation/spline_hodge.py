"""Slow runs moved from tests/test_jax/linear_approximation/test_spline_hodge.py (each took more than 10 s)."""

import pytest
from test_jax.linear_approximation.test_spline_hodge import (
    _HODGE_LAPLACIANS,
    RADIUS,
    _constant,
    _dense,
    _iterations,
    pytest,
    seq,
)

from scimba_jax.linear_approximation.solvers import spline_hodge as H  # noqa: N812


@pytest.mark.parametrize("kind,tau", sorted(_HODGE_LAPLACIANS))
def bench_the_three_hodge_laplacians_iterate_alike_on_two_refinements(kind, tau):
    counts = [_iterations(kind, tau, n, 2) for n in (4, 8)]
    assert counts[1] <= counts[0] + 1, counts
    assert counts[1] <= _HODGE_LAPLACIANS[(kind, tau)], counts


@pytest.mark.parametrize("kind", H.MEMBERS)
def bench_weighted_and_axisymmetric_masses_integrate_their_weight(seq, kind):
    """``c^T M[w] c = int w |f|^2`` for a constant ``f``: 1 and 1/2 (``w = R``)."""
    f = (0.6, 0.8) if kind in ("hcurl", "hdiv") else 1.0
    c = _constant(seq, kind, f)
    for weight, exact in ((None, 1.0), (RADIUS, 0.5)):
        mass = _dense(H.spline_mass(seq, kind, weight))
        assert abs(c @ mass @ c - exact) < 1e-13
