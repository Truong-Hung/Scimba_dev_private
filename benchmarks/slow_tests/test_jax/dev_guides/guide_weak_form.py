"""Order-2 rate of the weak-form dev guide cut from the pipeline; run by hand."""

from test_jax.dev_guides.test_guide_weak_form import fem_scheme, rates, solve_error


def bench_fem_converges_at_the_optimal_rate_p2():
    errors = [solve_error(fem_scheme(n, 2, "lagrange")) for n in (4, 8)]
    assert rates(errors)[0] > 3.0 - 0.2, (errors, rates(errors))
