import numpy as np
from test_jax.linear_approximation.test_nitsche_anisotropic import _error


def bench_nitsche_anisotropic_converges_at_order_two():
    errors = [_error(n) for n in (4, 8, 16)]
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(rates > 1.8), (errors, rates)


def bench_nitsche_anisotropic_error_decreases_with_refinement():
    """Tiny version of the order-two check (the bound 1.0 is not probed)."""
    e2, e4 = _error(2), _error(4)
    assert np.log2(e2 / e4) > 1.0, (e2, e4)
