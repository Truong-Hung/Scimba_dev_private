# ruff: noqa: E402
"""Worked examples of ``doc_dev/guide_fem_optimiser.html``.

Two contracts are exercised with toy rules:

* a nonlinear solver of ``F(scheme, u) = 0`` (``DampedNewton``, a Newton step
  shortened until the residual decreases), plugged in ``solve_with_implicit_diff``
  and in ``Galerkin.solve_pure(solver=...)``;
* a training optimizer (``ScimbaSignMomentum``, a signed heavy ball), plugged in
  ``NATIVE_OPTIMIZERS`` and driven by ``optimize_pytree``.

The code between ``# --8<-- name`` and ``# --8<-- end`` is shown verbatim in the
guide.
"""

from __future__ import annotations

# --8<-- solver_imports
from dataclasses import dataclass
from typing import Any, Callable

# --8<-- end
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers.base import (
    AbstractNonlinearSolver,
    SolveReport,
    make_report,
    solve_with_implicit_diff,
)

JAX_ONLY = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="uses scimba.jit / jax.config directly"
)
if scimba.get_backend() == "jax":
    import jax

    jax.config.update("jax_enable_x64", True)


# --8<-- damped_newton
@dataclass(
    frozen=True
)  # hashable: a solver is a non-differentiable custom_vjp argument
class DampedNewton(AbstractNonlinearSolver):
    """Newton with an assembled Jacobian; the step is halved until ``||F||`` drops.

    Args:
        max_iter: Cap on the number of Newton iterations.
        tol: Stop as soon as ``||F|| <= tol``.
        shrink: Factor applied to the step length after a rejected trial.
        max_halvings: Cap on the number of halvings per iteration.
    """

    max_iter: int = 30
    tol: float = 1e-12
    shrink: float = 0.5
    max_halvings: int = 10
    # what the caller must build for us: the dense Jacobian, nothing else
    needs_jacobian: bool = True
    needs_jvp: bool = False

    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        shape = dofsl_init.shape  # static
        n = scimba.xp.size(dofsl_init)  # static
        norm = scimba.xp.linalg.norm

        def residual(u_flat):
            return assembly_fn(scheme_pytree, u_flat.reshape(shape)).reshape(-1)

        def cond(state):  # a genuine stopping test: no backward goes through it
            _, f, k = state
            return (norm(f) > self.tol) & (k < self.max_iter)

        def body(state):
            u, f, k = state
            jac = jacobian_fn(scheme_pytree, u.reshape(shape)).reshape(n, n)
            delta = scimba.xp.linalg.solve(jac, -f)

            def too_long(trial):  # ||F(u + a d)|| has not decreased (or is NaN)
                _, f_a, j = trial
                return ~(norm(f_a) < norm(f)) & (j < self.max_halvings)

            def halve(trial):
                a, _, j = trial
                a = a * self.shrink
                return a, residual(u + a * delta), j + 1

            one = scimba.xp.ones((), dtype=u.dtype)
            zero = scimba.xp.zeros((), dtype=int)
            a, f_new, _ = scimba.lax.while_loop(
                too_long, halve, (one, residual(u + delta), zero)
            )
            return u + a * delta, f_new, k + 1

        flat = dofsl_init.reshape(-1)
        k0 = scimba.xp.zeros((), dtype=int)
        u, f, k = scimba.lax.while_loop(cond, body, (flat, residual(flat), k0))
        return u.reshape(shape), make_report(k, norm(f), self.tol)
        # adjoint_solve is inherited: dense solve of J^T lam = rhs at the solution


# --8<-- end


# --8<-- toy_problem
def arctan_residual(b, u):
    """``F(b, u) = arctan(u) - b``, the textbook case where Newton diverges."""
    return scimba.xp.arctan(u) - b


def arctan_jacobian(b, u):
    return scimba.xp.diag(1.0 / (1.0 + u * u))


def solve(solver, b, u0):
    return solve_with_implicit_diff(
        solver,
        arctan_residual,  # assembly_fn(scheme, u)
        arctan_jacobian if solver.needs_jacobian else None,  # jacobian_fn
        None,  # jvp_fn (needs_jvp is False)
        None,  # linearize_fn (needs_linearize is False)
        b,  # scheme_pytree: here the data theta itself
        u0,
    )


# --8<-- end


def test_damped_newton_converges_where_newton_diverges():
    from scimba_jax.linear_approximation.solvers import NewtonSolver

    b = scimba.xp.asarray([0.5, -0.3])
    u0 = scimba.xp.asarray([3.0, -3.0])  # |u0| > 1.39: plain Newton blows up
    # --8<-- toy_run
    u, report = solve(DampedNewton(), b, u0)
    assert bool(report.converged)
    assert scimba.xp.allclose(u, np.tan(b))
    # --8<-- end
    plain, plain_report = solve(NewtonSolver(max_iter=30), b, u0)
    assert not bool(plain_report.converged)


def test_gradient_by_implicit_differentiation():
    # --8<-- toy_grad
    def loss(b):
        u, _ = solve(DampedNewton(), b, scimba.xp.asarray([3.0]))
        return scimba.xp.sum(u)

    b = scimba.xp.asarray([0.5])
    # u*(b) = tan(b), so du*/db = 1 + tan(b)^2 = -(dF/du)^-1 dF/db
    expected = 1.0 + np.tan(b) ** 2
    assert scimba.xp.allclose(scimba.grad(loss)(b), expected)
    # --8<-- end


@JAX_ONLY
def test_one_trace_for_many_data():
    traces = []

    def counted(b, u):
        traces.append(1)
        return arctan_residual(b, u)

    @scimba.jit
    def run(b):
        return solve_with_implicit_diff(
            DampedNewton(), counted, arctan_jacobian, None, None, b,
            scimba.xp.asarray([2.0]),
        )[0]  # fmt: skip

    for value in (0.1, 0.2, 0.3):
        assert scimba.xp.allclose(run(scimba.xp.asarray([value])), np.tan(value))
    n_after_first = len(traces)
    run(scimba.xp.asarray([0.4]))
    assert len(traces) == n_after_first  # same executable, no retrace


# ---------------------------------------------------------------------------
# On a real scheme: nonlinear diffusion  -div((1 + a u^2) grad u) = f on Q1 cells
# ---------------------------------------------------------------------------
def _nonlinear_scheme(a):
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
        NLEllipticWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
    from scimba_jax.utils.scimba_pytree import ScimbaPytree

    class Conductivity(ScimbaPytree):
        def __init__(self, a):
            self.a = scimba.xp.asarray(a)

        def __call__(self, x, u):
            return (1.0 + self.a * u * u) * scimba.xp.eye(2)

    def source(x):
        return (
            10.0
            * scimba.xp.sin(scimba.xp.pi * x[0])
            * scimba.xp.sin(scimba.xp.pi * x[1])
        )

    mesh = cartesian_mesh(n_cells=(4, 4), quad_order=3)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", NLEllipticWeakForm(dim=2, A=Conductivity(a), f=source))
    model.add_boundary_condition("boundary", Dirichlet(lambda x: scimba.xp.zeros(1)))
    return EllipticFEscheme(model, lagrange_space(mesh, 1, by_logical=False))


def test_plugged_in_a_galerkin_scheme():
    from scimba_jax.linear_approximation.solvers import NewtonSolver

    scheme = _nonlinear_scheme(2.0)
    # --8<-- galerkin_run
    # `solver=` replaces the default NewtonKrylov: solve_pure reads needs_jacobian
    # and builds jacobian_fn = cls._make_jacobian_fn() for us.
    dofs, report = type(scheme).solve_pure(scheme, solver=DampedNewton(tol=1e-10))
    assert bool(report.converged)
    # --8<-- end
    reference, _ = type(scheme).solve_pure(scheme, solver=NewtonSolver(tol=1e-10))
    assert scimba.xp.allclose(dofs, reference, atol=1e-8)


def test_gradient_through_a_galerkin_solve():
    def loss(a):
        scheme = _nonlinear_scheme(a)
        dofs, _ = type(scheme).solve_pure(scheme, solver=DampedNewton(tol=1e-11))
        return scimba.xp.sum(dofs)

    a = scimba.xp.asarray(2.0)
    g = scimba.grad(loss)(a)
    h = 1e-5
    fd = (loss(a + h) - loss(a - h)) / (2 * h)
    assert scimba.xp.allclose(g, fd, rtol=1e-5)


# ---------------------------------------------------------------------------
# The training side: a native optimizer
# ---------------------------------------------------------------------------
# --8<-- optimizer_imports
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    NATIVE_OPTIMIZERS,
    AbstractNativeOptimizer,
    optimize_pytree,
)

# --8<-- end


# --8<-- sign_momentum
class ScimbaSignMomentum(AbstractNativeOptimizer):
    """Heavy ball on the sign of the gradient.

    ``v <- b v + g``, ``theta -= lr sign(v)``.

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: ``learning_rate`` (1e-2), ``b`` (0.9).
    """

    learning_rate: float  # plain floats: aux_data, compile constants
    b: float

    def _configure(self, **kwargs):
        # check_options reads these literal names with an AST walk: keep the
        # kwargs.pop("name", default) form
        self.learning_rate = float(kwargs.pop("learning_rate", 1e-2))
        self.b = float(kwargs.pop("b", 0.9))

    def _init_state(self, theta):
        # jnp leaves: pytree children, carried through the scan and the vmap
        return {"velocity": scimba.xp.zeros_like(theta)}

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn=None):
        del theta, unravel, value_and_grad_fn  # a first-order rule needs neither
        velocity = self.b * state["velocity"] + gradient
        updates = -self.learning_rate * scimba.xp.sign(velocity)  # added to theta
        return updates, {"velocity": velocity}


NATIVE_OPTIMIZERS["SignMomentum"] = ScimbaSignMomentum  # by name, for Projector
# --8<-- end


def test_sign_momentum_descends_a_quadratic():
    # --8<-- optimizer_run
    target = scimba.xp.asarray([1.0, -2.0, 0.5])

    def objective(theta):
        return scimba.xp.sum((theta - target) ** 2)

    optimizer = optimize_pytree(
        ScimbaSignMomentum, scimba.xp.zeros(3), objective, learning_rate=2e-2
    )

    @scimba.jit
    def step(optimizer, theta):
        # the optimizer is a pytree: it travels as an argument of the jit
        return optimizer.update(theta, {})

    theta = scimba.xp.zeros(3)
    for _ in range(300):
        losses, theta, optimizer = step(optimizer, theta)
    assert float(losses["total"]) < 1e-2
    assert scimba.xp.allclose(theta, target, atol=0.1)
    # --8<-- end


@JAX_ONLY
def test_one_compilation_for_all_steps():
    target = scimba.xp.asarray([1.0, -2.0])
    optimizer = optimize_pytree(
        ScimbaSignMomentum,
        scimba.xp.zeros(2),
        lambda t: scimba.xp.sum((t - target) ** 2),
    )
    traces = []

    @scimba.jit
    def step(optimizer, theta):
        traces.append(1)
        return optimizer.update(theta, {})

    theta = scimba.xp.zeros(2)
    for _ in range(5):
        _, theta, optimizer = step(optimizer, theta)
    assert len(traces) == 1  # state is a child, hyper-parameters are static


def test_registered_by_name_and_option_check():
    from scimba_jax.utils.options import check_options

    assert NATIVE_OPTIMIZERS["SignMomentum"] is ScimbaSignMomentum
    check_options({"learning_rate": 1e-2, "b": 0.8}, ScimbaSignMomentum)
    with pytest.raises(TypeError):
        check_options({"learning_rat": 1e-2}, ScimbaSignMomentum)
