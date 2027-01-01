"""A non-finite residual makes the solve loud: NaN DOFs, not the warm start.

``F(u) = u^3 + u - b``, ``b`` the scheme. Every loop stops on ``||F|| > tol``,
which a NaN never passes, so before the guard a NaN in ``b`` returned the
starting point unchanged.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.solvers import (
    NewtonKrylov,
    NewtonSolver,
    solve_batch_with_implicit_diff,
    solve_with_implicit_diff,
)


def assembly(b, u):
    return u * u * u + u - b


def jacobian(b, u):
    return scimba.xp.diag(3.0 * u * u + 1.0)


def jvp(b, u, v):
    return (3.0 * u * u + 1.0) * v


SOLVERS = [
    NewtonSolver(tol=1e-12),
    NewtonKrylov(tol=1e-12),
]


def solve(solver, b, start):
    return solve_with_implicit_diff(
        solver,
        assembly,
        jacobian if solver.needs_jacobian else None,
        jvp if solver.needs_jvp else None,
        None,
        b,
        start,
    )


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
def test_a_finite_residual_converges(solver):
    """The guard leaves a regular solve alone."""
    b = scimba.xp.asarray([2.0, 10.0, -2.0])
    u, report = solve(solver, b, scimba.xp.zeros(3))
    assert bool(report.converged)
    assert scimba.xp.allclose(u, scimba.xp.asarray([1.0, 2.0, -1.0]))


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
def test_a_nan_residual_gives_nan_dofs(solver):
    """A NaN in the data is a NaN solution, not the warm start returned."""
    b = scimba.xp.asarray([2.0, scimba.xp.nan, -2.0])
    u, report = solve(solver, b, scimba.xp.ones(3))
    assert not bool(report.converged)
    assert bool(scimba.xp.all(scimba.xp.isnan(u)))


def test_the_batch_marks_only_the_failed_item():
    """In a batch, the guard is per item: the finite solve keeps its answer."""
    b = scimba.xp.asarray([[2.0, 10.0], [scimba.xp.nan, 2.0]])
    u, report = solve_batch_with_implicit_diff(
        NewtonSolver(tol=1e-12),
        assembly,
        jacobian,
        None,
        None,
        lambda shared, item: item,
        None,
        b,
        scimba.xp.zeros((2, 2)),
    )
    assert scimba.xp.allclose(u[0], scimba.xp.asarray([1.0, 2.0]))
    assert bool(scimba.xp.all(scimba.xp.isnan(u[1])))
    assert [bool(c) for c in report.converged] == [True, False]
