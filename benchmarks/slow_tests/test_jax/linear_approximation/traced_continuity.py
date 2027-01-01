"""Slow runs moved from tests/test_jax/linear_approximation/test_traced_continuity.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_traced_continuity import (
    _functional,
    jax_only,
    problem,
    xp,
)


@jax_only
def bench_the_derivative_matches_finite_differences(problem):
    """``dJ/dt`` (implicit differentiation of the solve, ``J = |g|^2 / 2``,
    ``t`` the moves of the two cuts) against central differences of step
    1e-5."""
    import jax

    t0 = xp.asarray([0.1, -0.05])
    grad = np.asarray(jax.jit(jax.grad(lambda t: _functional(problem, t)))(t0))
    value = jax.jit(lambda t: _functional(problem, t))
    step = 1e-5
    fd = []
    for i in range(2):
        e = np.zeros(2)
        e[i] = step
        plus = float(value(t0 + xp.asarray(e)))
        minus = float(value(t0 - xp.asarray(e)))
        fd.append((plus - minus) / (2 * step))
    fd = np.asarray(fd)
    gap = np.abs(grad - fd).max() / np.abs(fd).max()
    assert np.all(np.abs(fd) > 1e-6), fd
    assert gap < 1e-6, (grad, fd, gap)
