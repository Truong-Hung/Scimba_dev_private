"""Convergence rates moved out of unit tests (3 levels, orders 2 and 3)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_dirichlet_trace_mono_patch import _errors


@pytest.mark.parametrize("order", [2, 3])
def bench_rates_are_p_plus_one_in_l2_and_p_in_h1(order):
    """Before the trace collocation, L2 stagnated near order 2 for p = 3."""
    levels = [_errors(n, order) for n in (3, 6, 12)]
    l2 = [e[0] for e in levels]
    h1 = [e[1] for e in levels]
    rate_l2 = np.log2(l2[-2] / l2[-1])
    rate_h1 = np.log2(h1[-2] / h1[-1])
    print(order, l2, h1, rate_l2, rate_h1)
    assert rate_l2 > order + 1 - 0.4, (l2, rate_l2)
    assert rate_h1 > order - 0.3, (h1, rate_h1)
