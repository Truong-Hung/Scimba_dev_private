"""Slow runs moved from tests/test_jax/linear_approximation/test_differentiable_geometry.py (each over 10 s cold); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_differentiable_geometry import (
    _compilations,
    _functional,
    _geometry_of,
    problem,
    xp,
)

from scimba_jax.linear_approximation.solvers.newton import LinearSolve


def bench_at_the_reference_the_rebuilt_geometry_is_the_reference(problem):
    """At ``t = 0`` the traced ``E`` and maps give back the container's (the
    weights by ``frame_weights``, the maps by ``E X``), and the solution.
    """
    import jax

    container = problem["container"]
    rebuilt = _geometry_of(problem, xp.zeros(2))
    for p in range(container.extraction.n_patches):
        np.testing.assert_allclose(
            np.asarray(rebuilt.extraction.weights[p]),
            np.asarray(container.extraction.weights[p]),
            rtol=1e-14,
            atol=1e-14,
        )
    macro, new = container.block_mesh.macro, rebuilt.block_mesh.macro
    for old_map, new_map in zip(macro.mappings, new.mappings):
        np.testing.assert_allclose(
            np.asarray(new_map.coefficients),
            np.asarray(old_map.coefficients),
            rtol=1e-13,
            atol=1e-13,
        )
    reference, _ = type(container).solve_pure(container, solver=LinearSolve())
    traced = jax.jit(lambda t: _functional(problem, t))(xp.zeros(2))
    expected = 0.5 * float(xp.sum(reference * reference))
    assert abs(float(traced) - expected) < 1e-12 * expected


def bench_the_derivative_matches_finite_differences(problem):
    """``dJ/dt`` (implicit differentiation of the solve, ``J = |g|^2 / 2``)
    against central differences of step 1e-5: measured relative gap 8e-10
    (3e-7 at step 1e-3, the truncation), so 1e-6 leaves a wide margin.
    """
    import jax

    t0 = xp.asarray([0.1, 0.2])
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
    assert np.all(np.abs(fd) > 1e-6), fd  # both parameters move J
    assert gap < 1e-6, (grad, fd, gap)


def bench_two_geometries_batch_like_the_loop(problem):
    """``vmap`` over two parameter values equals the loop; a new pair of
    values compiles nothing."""
    import jax

    batched = jax.jit(jax.vmap(lambda t: _functional(problem, t)))
    ts = xp.asarray([[0.0, 0.0], [0.2, -0.3]])
    out = np.asarray(batched(ts))
    single = jax.jit(lambda t: _functional(problem, t))
    loop = np.asarray([float(single(t)) for t in ts])
    np.testing.assert_allclose(out, loop, rtol=1e-11)
    assert abs(out[0] - out[1]) > 1e-3 * abs(out[0])
    _, count = _compilations(
        lambda: batched(xp.asarray([[0.1, 0.1], [-0.1, 0.25]])).block_until_ready()
    )
    assert count == 0, count
