"""``NewtonKrylov.rtol``: a tolerance relative to the starting residual.

A small nonlinear system, ``F(u) = u^3 + u - b`` component by component
(``J = diag(3 u^2 + 1)``, symmetric positive definite), solved by the
solver's own forward paths with a plain function as the residual.
"""

import dataclasses
import functools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers import NewtonKrylov

xp = scimba.xp


def _residual(params, u):
    return u**3 + u - params["b"]


def _jvp(params, u, v):
    return (3.0 * u**2 + 1.0) * v


def _solve(solver, b):
    params = {"b": b}
    return solver.forward(params, xp.zeros_like(b), _residual, None, _jvp)


@functools.partial(scimba.jit, static_argnums=0)
def _solve_jit(solver, b):
    return _solve(solver, b)


B = xp.asarray(np.linspace(0.5, 3.0, 12))
PATHS = [
    {},
    {"forcing": "eisenstat_walker"},
    {"forcing": "constant", "eta_max": 0.5},
    {"chord_steps": 3},
]


@pytest.mark.parametrize("options", PATHS)
def test_a_negligible_rtol_is_the_absolute_tolerance(options):
    """``rtol`` so small that ``max(tol, rtol ||F0||) = tol`` gives the
    solution, the counts and the report of ``rtol = 0`` bit for bit, on every
    forward path (the traced effective tolerance against the Python ``tol``)."""
    plain = NewtonKrylov(tol=1e-10, max_iter_linear=50, **options)
    tiny = dataclasses.replace(plain, rtol=1e-300)
    u0, r0 = _solve_jit(plain, B)
    u1, r1 = _solve_jit(tiny, B)
    np.testing.assert_array_equal(np.asarray(u0), np.asarray(u1))
    for field in ("n_iter", "residual", "converged", "n_linear", "tol"):
        assert np.array_equal(
            np.asarray(getattr(r0, field)), np.asarray(getattr(r1, field))
        ), field
    assert float(r0.tol) == 1e-10 and bool(r0.converged)


@pytest.mark.parametrize("options", PATHS[:2] + PATHS[3:])
def test_the_solve_stops_at_the_relative_tolerance(options):
    """``tol = 0``: the solve stops at the first iterate with
    ``||F|| <= rtol ||F(u0)||`` (one iteration fewer is above it), and the
    report carries that tolerance."""
    rtol = 1e-6
    solver = NewtonKrylov(tol=0.0, rtol=rtol, max_iter_linear=50, **options)
    _, report = _solve_jit(solver, B)
    target = rtol * float(np.linalg.norm(np.asarray(_residual({"b": B}, 0.0 * B))))
    assert bool(report.converged)
    assert float(report.residual) <= target
    np.testing.assert_allclose(float(report.tol), target, rtol=1e-14)
    fewer = dataclasses.replace(solver, max_iter=int(report.n_iter) - 1)
    _, short = _solve_jit(fewer, B)
    assert float(short.residual) > target


def test_each_member_of_a_batch_has_its_own_tolerance():
    """Under ``vmap`` the starting residuals differ (``b`` and ``10 b``): each
    member stops at its own ``rtol ||F0||``, and the batch is one program for
    any new right-hand sides with the same ``rtol``."""
    solver = NewtonKrylov(tol=0.0, rtol=1e-6, max_iter_linear=50)
    batch = xp.stack([B, 10.0 * B])
    solve = scimba.jit(scimba.vmap(functools.partial(_solve, solver)))
    _, report = solve(batch)
    starts = np.linalg.norm(np.asarray(batch), axis=1)  # F(0) = -b
    np.testing.assert_allclose(np.asarray(report.tol), 1e-6 * starts, rtol=1e-14)
    assert np.all(np.asarray(report.residual) <= 1e-6 * starts)
    assert np.all(np.asarray(report.converged))
    other = xp.stack([2.0 * B, 3.0 * B])  # built outside the count
    again = scimba.count_compilations(lambda: solve(other))
    assert again == 0
