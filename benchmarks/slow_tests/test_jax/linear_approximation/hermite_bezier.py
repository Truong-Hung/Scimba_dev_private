# ruff: noqa: F821
"""Convergence studies moved from tests/test_jax/linear_approximation/test_hermite_bezier.py (rates under refinement)."""

import pytest
import test_jax.linear_approximation.test_hermite_bezier as _src

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


@pytest.mark.parametrize("order", [1, 2])
def bench_the_interpolation_converges_at_order_n_plus_one(order):
    """Max error on 2, 4 cells: order ``N + 1 = 2n + 2``.

    The 4 -> 8 level is a convergence study, kept out of the tests.
    """
    points = np.random.default_rng(1).uniform(size=(200, 1))
    errors = []
    for n_cells in (2, 4):
        variables = _space(cartesian_mesh((n_cells,), quad_order=2 * order + 2), order)
        dofs = hermite_bezier_interpolation(variables, lambda x: xp.sin(3.0 * x))
        exact = np.sin(3.0 * points[:, 0])
        errors.append(np.max(np.abs(_evaluate(variables, dofs, points) - exact)))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    # Measured on 2, 4, 8 cells (order 1) 3.67, 3.99; (order 2) 5.67, 6.00;
    # the first pair is the one tested.
    assert np.all(rates > 2 * order + 2 - 0.7), (errors, rates)


def bench_bicubic_poisson_converges_at_order_four():
    errors = [
        float(
            l2_error(
                _poisson(cartesian_mesh((n, n), quad_order=4), 1, _sine, _sine_source),
                _sine,
            )
        )
        for n in (2, 4)
    ]
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    # Measured 2.2e-3, 2.0e-4, 1.4e-5 on 2, 4, 8: rates 3.47, 3.83
    # (pre-asymptotic on 2 x 2 cells, tending to 4); the 4 -> 8 rate is a
    # convergence study, kept out of the tests.
    assert rates[0] > 3.2, (errors, rates)
