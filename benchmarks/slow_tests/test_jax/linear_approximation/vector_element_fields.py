"""Slow runs moved from tests/test_jax/linear_approximation/test_vector_element_fields.py (each over 10 s cold); run by hand, not by pytest."""

from test_jax.linear_approximation.test_vector_element_fields import _complex_error


def bench_the_complex_coupling_converges():
    coarse, fine = _complex_error(4), _complex_error(8)
    # Lowest-order Nedelec: first order in L-infinity. Measured 1.01 (n=4),
    # 0.49 (8), 0.27 (16), 0.14 (32); a wrong coupling sign stalls the error.
    assert fine < 0.6
    assert coarse / fine > 1.7
