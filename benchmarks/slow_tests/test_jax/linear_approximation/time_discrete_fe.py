"""Slow runs moved from tests/test_jax/linear_approximation/test_time_discrete_fe.py (each over 5 s); run by hand, not by pytest."""

from test_jax.linear_approximation.test_time_discrete_fe import _trajectory

import scimba


def bench_kept_jacobian_gives_the_same_trajectory():
    """Newton's direction ages, its root does not: the residual stays exact.

    Both routes converge to the same tolerance -- measured ``|F| = 4e-12``
    against ``7e-12`` at ``tol = 1e-11`` -- and what separates the states is
    that tolerance seen through the problem's conditioning, accumulated over
    ten steps: 1.6e-09 with the operator checked every two steps, 1.1e-06
    every five, 1.2e-10 once a second Newton iteration on a fresh operator
    is allowed to polish the stage. Hence the bounds below.

    ⚠ On THIS problem (a diffusivity ``1 + 10 u^2`` on a solution that
    halves in ten steps) an operator kept for all ten without a single check
    stops converging at all -- the last stage ends at ``|F| = 2.7e-05``
    against a ``1e-11`` tolerance. That is the trade-off the two knobs
    manage, and the reason ``jacobian_steps`` is a CHECKING period rather
    than a lifetime: the probe cannot fire between two checks.
    """
    reference = _trajectory()
    for kwargs, bound in (
        ({"jacobian_steps": 2}, 1e-7),
        ({"jacobian_steps": 2, "jacobian_tol": 1e-2}, 1e-7),
        ({"jacobian_steps": 5}, 1e-5),
        ({"jacobian_steps": 5, "jacobian_newton": 2}, 1e-8),
    ):
        kept = _trajectory(**kwargs)
        error = float(
            scimba.xp.linalg.norm(kept - reference) / scimba.xp.linalg.norm(reference)
        )
        assert error < bound, f"{kwargs} drifted by {error:.1e}"
