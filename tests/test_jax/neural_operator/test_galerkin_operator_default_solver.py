"""The default propagator of a Galerkin operator reaches the Galerkin solution.

It used to be ``NewtonSolver(max_iter=1)``: exact on a linear scheme, but on a
nonlinear one the operator returned the first Newton iterate, and the implicit
gradient (which assumes ``F(theta, u*) = 0``) was the gradient of nothing.

* on ``-Lap u + u^3 = a f`` one step leaves a large residual; the default now
  converges, and its implicit gradient matches finite differences;
* on ``-Lap u = a f`` the default still takes one Newton iteration;
* an explicit fixed-step solver is still honoured.
"""

from __future__ import annotations

import functools

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.neural_operator.physic_no.solver_based import FEMSolverOperator
from scimba_jax.neural_operator.physic_no.solver_based.galerkin_operator import (
    DEFAULT_SOLVER,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.utils.scimba_pytree import ScimbaPytree

ORDER = 1
N_CELLS = 3
_MAPPING = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


class Source(ScimbaPytree):
    """``f(x) = a``, the amplitude a leaf so the gradient reaches it.

    Args:
        a: The amplitude.
    """

    def __init__(self, a):
        self.a = scimba.xp.asarray(a, dtype=float)

    def __call__(self, x):
        """The source at ``x``, shape ``(1,)``."""
        return self.a * scimba.xp.ones(1)


class CubicReaction(AbstractWeakForm):
    """``-Lap u + k u^3 = f``; ``k = 0`` is the linear control.

    Args:
        f: The source.
        k: The cubic coefficient (a Python float: structure, not data).
    """

    def __init__(self, f, k):
        super().__init__(dim=2)
        self.f = f
        self.k = k

    def bilinear_form(self, u, v):
        """``grad u . grad v + k u^3 v``."""
        diffusion = u.gradient("x").dot(v.gradient("x"))
        if self.k == 0.0:
            return diffusion
        return diffusion + self.k * (u * u * u) * v

    def linear_form(self, v):
        """``f v``."""
        return self.get_fields()["f"] * v


def _zero(x):
    return scimba.xp.zeros(1)


def _model(a, k):
    return AbstractPhysicalWeakModel.from_weak_form(
        CubicReaction(Source(a), k), dirichlet=_zero
    )


@functools.cache
def _operator(solver=None):
    mesh = Mesh(
        dim=2,
        n_cells=(N_CELLS, N_CELLS),
        ref_quad=UnitSquareTensorized(dim=2, order=ORDER + 3),
        mapping=_MAPPING,
    )
    space = lagrange_space(mesh, ORDER, by_logical=False)
    return FEMSolverOperator(space, solver=solver)


def _solve(operator, a, k):
    return operator.propagator_with_report(operator.encoder(_model(a, k)))


# Strong enough that u^3 matters (max u ~ 2), monotone so Newton from 0 converges.
A_NONLINEAR = 120.0
K = 1.0


def test_the_default_is_a_newton_to_a_tolerance():
    operator = _operator()
    assert operator.solver is DEFAULT_SOLVER
    assert DEFAULT_SOLVER.tol > 0.0 and DEFAULT_SOLVER.max_iter > 1


def test_nonlinear_default_reaches_the_root_where_one_step_does_not():
    _, one_step = _solve(_operator(NewtonSolver(max_iter=1, tol=0.0)), A_NONLINEAR, K)
    dofs, report = _solve(_operator(), A_NONLINEAR, K)
    # The control: one Newton step is far from the root on this problem.
    assert float(one_step.residual) > 1e-2
    assert int(one_step.n_iter) == 1
    assert bool(report.converged)
    assert float(report.residual) <= DEFAULT_SOLVER.tol
    assert int(report.n_iter) > 2
    assert float(scimba.xp.max(scimba.xp.abs(dofs))) > 0.5


def test_linear_default_takes_one_newton_iteration():
    _, report = _solve(_operator(), A_NONLINEAR, 0.0)
    assert int(report.n_iter) == 1
    assert bool(report.converged)


def _loss(operator, a):
    dofs = operator.propagator(operator.encoder(_model(a, K)))
    return scimba.xp.sum(dofs * dofs)


@pytest.mark.parametrize("default", [True, False], ids=["default", "one_step"])
def test_implicit_gradient_matches_finite_differences(default):
    """The default's gradient is the derivative of the solution map; one
    capped step's is not (the implicit gradient assumes a root)."""
    operator = _operator() if default else _operator(NewtonSolver(max_iter=1))
    loss = scimba.jit(lambda a: _loss(operator, a))
    grad = float(scimba.jit(scimba.grad(lambda a: _loss(operator, a)))(A_NONLINEAR))
    h = 1e-3
    fd = float((loss(A_NONLINEAR + h) - loss(A_NONLINEAR - h)) / (2.0 * h))
    rel = abs(grad - fd) / abs(fd)
    if default:
        assert rel < 1e-6, (grad, fd)
    else:
        assert rel > 1e-2, (grad, fd)


def test_the_default_batches_like_the_loop():
    """Members may take different Newton counts; vmap equals the loop."""
    operator = _operator()
    amplitudes = scimba.xp.array([10.0, A_NONLINEAR])

    def solve(a):
        return operator.propagator(operator.encoder(_model(a, K)))

    batched = scimba.jit(scimba.vmap(solve))(amplitudes)
    for i in range(2):
        assert scimba.xp.allclose(batched[i], solve(amplitudes[i]), atol=1e-12)
