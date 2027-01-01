"""Natural-parameter continuation on scalar problems solved by a small Newton.

``u + u^3 = mu`` has one smooth branch: a fixed step too long for the Newton
budget fails, the adaptive one reaches the end and lands on the stops.
``u^2 = mu`` from ``mu = 1`` down has a fold at 0: the path must stop there
cleanly (``"min_step"``), not raise.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.solvers import make_report
from scimba_jax.linear_approximation.solvers.continuation import (
    natural_continuation,
)

xp = scimba.xp


def _newton(residual, derivative, max_iter, tol=1e-10):
    def solve_at(mu, u):
        u = xp.asarray(1.0 if u is None else u)
        n = 0
        while n < max_iter and abs(float(residual(u, mu))) > tol:
            u = u - residual(u, mu) / derivative(u, mu)
            n += 1
        return u, make_report(xp.asarray(n), xp.abs(residual(u, mu)), tol)

    return solve_at


CUBIC = _newton(lambda u, mu: u + u**3 - mu, lambda u, mu: 1.0 + 3.0 * u**2, 4)


def test_the_adaptive_step_reaches_the_end_and_lands_on_the_stops():
    path = natural_continuation(
        CUBIC, 2.0, 1000.0, step=200.0, stops=(500.0, 30.0), target_iters=3
    )
    assert path.stopped == "end"
    assert path.rejected > 0  # the first step was too long for 4 Newton steps
    assert 30.0 in path.mu and 500.0 in path.mu and path.mu[-1] == 1000.0
    for mu, u in zip(path.mu, path.dofsl):
        assert float(u + u**3) == pytest.approx(mu, rel=1e-9)
    u = path.at(500.0)
    assert float(u + u**3) == pytest.approx(500.0)


def test_a_fixed_step_of_the_same_length_fails():
    u, report = CUBIC(202.0, xp.asarray(1.0))
    assert not bool(report.converged)


def test_the_secant_predictor_saves_newton_steps():
    def total(predictor):
        path = natural_continuation(
            CUBIC, 2.0, 50.0, step=0.5, max_step=0.5, predictor=predictor
        )
        assert path.stopped == "end"
        return sum(int(r.n_iter) for r in path.reports[1:])

    assert total("secant") < total("constant")


def test_the_fold_stops_the_path():
    square = _newton(lambda u, mu: u**2 - mu, lambda u, mu: 2.0 * u, 8)
    path = natural_continuation(square, 1.0, -1.0, step=0.1, min_step=1e-4)
    assert path.stopped == "min_step"
    assert 0.0 < path.mu[-1] < 1e-2  # as close to the fold as the steps allow
