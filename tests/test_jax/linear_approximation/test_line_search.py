"""Unit tests of the Newton line searches, on a scalar residual with a known minimum.

``F(u) = u^3 - 1``: from ``u = 3`` the Newton step ``delta = -F/F'`` is
``-26/27`` and overshoots nothing, from ``u = 0.1`` it is ``+33.3`` and
overshoots the root by two orders of magnitude -- exactly the case a line
search is for.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.solvers.line_search import (
    ARMIJO_C1,
    GRID_STEPS,
    LINE_SEARCHES,
    apply_line_search,
)


def residual(u):
    return u**3 - 1.0


def newton_step(u):
    return -residual(u) / (3.0 * u**2)


def merit(f):
    return 0.5 * float(scimba.xp.dot(f, f))


@pytest.mark.parametrize("kind", LINE_SEARCHES)
def test_a_good_full_step_is_taken_whole(kind):
    """Near the root every strategy accepts the Newton step unchanged."""
    u = scimba.xp.array([1.2])
    delta = newton_step(u)
    u_new, f_new = apply_line_search(kind, residual, u, residual(u), delta)
    assert scimba.xp.allclose(u_new, u + delta)
    assert scimba.xp.allclose(f_new, residual(u_new))


@pytest.mark.parametrize("kind", ["logarithmic_grid", "armijo"])
def test_an_overshooting_step_is_shortened_and_decreases_the_merit(kind):
    u = scimba.xp.array([0.1])
    f_k = residual(u)
    delta = newton_step(u)  # +33.3: lands far past the root
    u_new, f_new = apply_line_search(kind, residual, u, f_k, delta)
    alpha = float(((u_new - u) / delta)[0])
    assert 0.0 < alpha < 1.0
    assert merit(f_new) < merit(f_k) * (1.0 - 2.0 * ARMIJO_C1 * alpha)
    # "none" takes the full step and the merit explodes: the control
    u_none, f_none = apply_line_search("none", residual, u, f_k, delta)
    assert merit(f_none) > merit(f_k)


def test_the_grid_keeps_the_largest_acceptable_step():
    """Not the smallest residual: the largest alpha that passes Armijo."""
    u = scimba.xp.array([0.1])
    f_k = residual(u)
    delta = newton_step(u)
    u_new, _ = apply_line_search("logarithmic_grid", residual, u, f_k, delta)
    alpha = float(((u_new - u) / delta)[0])
    assert any(abs(alpha - float(a)) < 1e-12 for a in GRID_STEPS)
    phi_0 = merit(f_k)
    for a in GRID_STEPS:
        a = float(a)
        if a <= alpha + 1e-12:
            break
        # every larger candidate fails the test
        assert merit(residual(u + a * delta)) > phi_0 * (1.0 - 2.0 * ARMIJO_C1 * a)


def test_a_non_finite_candidate_is_never_selected():
    """An overflowing full step is skipped, not chosen for its NaN merit."""

    def overflowing(u):
        return scimba.xp.where(u > 5.0, scimba.xp.inf, residual(u))

    u = scimba.xp.array([0.1])
    u_new, f_new = apply_line_search(
        "logarithmic_grid", overflowing, u, overflowing(u), newton_step(u)
    )
    assert bool(scimba.xp.all(scimba.xp.isfinite(f_new)))
    assert float(u_new[0]) <= 5.0


def test_the_grid_is_jit_and_vmap_able():
    """Fixed candidates, no data-dependent loop: a batch of cells at once."""
    u = scimba.xp.array([[0.1], [1.2], [3.0]])
    f_k = scimba.vmap(residual)(u)
    delta = scimba.vmap(newton_step)(u)
    batched = scimba.jit(
        scimba.vmap(
            lambda u_, f_, d_: apply_line_search(
                "logarithmic_grid", residual, u_, f_, d_
            )
        )
    )
    u_new, f_new = batched(u, f_k, delta)
    assert u_new.shape == u.shape
    for i in range(3):
        one, _ = apply_line_search("logarithmic_grid", residual, u[i], f_k[i], delta[i])
        assert scimba.xp.allclose(u_new[i], one)


def test_an_unknown_strategy_is_refused():
    u = scimba.xp.array([1.0])
    with pytest.raises(ValueError, match="Unknown line search"):
        apply_line_search("wolfe", residual, u, residual(u), newton_step(u))
