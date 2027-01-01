"""Slow runs moved from tests/test_jax/linear_approximation/test_helmholtz_dg_pml.py (each over 10 s cold); run by hand, not by pytest."""

import copy
import dataclasses

import numpy as np
import pytest
from test_jax.linear_approximation.test_helmholtz_dg_pml import (
    Gaussian,
    K,
    Medium,
    gaussian,
    pml_model,
    pml_scheme,
)

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.helmholtz import (
    shifted_laplacian_solver,
)
from scimba_jax.linear_approximation.solvers.newton import LinearSolve


@pytest.mark.parametrize("kind, n", [("FEM", 12), ("DG", 20)])
def bench_gradient_through_the_shifted_laplacian_solve(kind, n):
    """``d/dθ`` of a solve with a Krylov preconditioned by the CSL multigrid.

    Two bugs this guards: the multigrid, passed to the solve as an argument,
    sat in the ``custom_vjp``'s non-differentiable solver ("No constant
    handler" under ``grad``); and the adjoint ``J^T`` solve with that cycle
    did not converge, silently (23 % off in FEM, 7e4 in DG). Measured with
    the complex-symmetric adjoint: 3.5e-10 (FEM) and 4.4e-9 (DG).
    """

    def factory(n_cells, shift=0.0, medium=None):
        return pml_scheme(kind, n_cells[0], shift=shift, medium=medium or Medium(0.3))

    cls = EllipticFEscheme if kind == "FEM" else EllipticDGscheme
    solver = shifted_laplacian_solver(
        factory, (n, n), shift=2 * K, tol=1e-11, max_iter=400
    )
    probe = scimba.xp.asarray(np.random.default_rng(3).uniform(0.1, 0.9, (40, 2)))

    def loss(theta, solver):
        scheme = factory((n, n), medium=Medium(theta))
        dofs, _ = cls.solve_pure(scheme, scheme._initial_dofs(), solver=solver)
        at = copy.copy(scheme.variables)
        at.dofsl = dofs
        return scimba.xp.sum(at.evaluate(probe) ** 2)

    gradient = float(scimba.grad(loss)(0.3, solver))
    eps = 1e-5
    reference = float(
        (loss(0.3 + eps, LinearSolve()) - loss(0.3 - eps, LinearSolve())) / (2 * eps)
    )
    assert abs(gradient - reference) < 1e-6 * abs(reference)


def bench_warm_started_adjoint_returns_lam_and_leaves_the_gradient_unchanged():
    """``adjoint_init``: the backward's Krylov starts there, its cotangent is ``lam``.

    The contract an optimisation loop relies on, on the CSL solve (FEM,
    12 x 12): the gradient does not depend on where either solve starts
    (the default, a zero start, the previous adjoint, the previous adjoint at
    another medium); the ``lam`` handed back IS the adjoint -- restarted
    from it, the solve returns it again; and in this warm-start mode the
    cotangent of the starting DOFs is the solution itself, so one gradient
    w.r.t. the two starts returns the next evaluation's two starts.
    """
    n = 12

    def factory(n_cells, shift=0.0, medium=None):
        return pml_scheme("FEM", n_cells[0], shift=shift, medium=medium or Medium(0.3))

    solver = shifted_laplacian_solver(
        factory, (n, n), shift=2 * K, tol=1e-11, max_iter=400
    )
    probe = scimba.xp.asarray(np.random.default_rng(3).uniform(0.1, 0.9, (40, 2)))
    u0 = factory((n, n))._initial_dofs()

    def loss(theta, lam0, dofs0):
        scheme = factory((n, n), medium=Medium(theta))
        dofs, _ = EllipticFEscheme.solve_pure(
            scheme, dofs0, solver=solver, adjoint_init=lam0
        )
        at = copy.copy(scheme.variables)
        at.dofsl = dofs
        return scimba.xp.sum(at.evaluate(probe) ** 2), dofs

    both = scimba.grad(loss, argnums=(0, 1, 2), has_aux=True)
    default, _ = scimba.grad(loss, has_aux=True)(0.3, None, u0)
    (cold, lam, u_back), u = both(0.3, scimba.xp.zeros_like(u0), u0)
    (warm, lam_again, _), _ = both(0.3, lam, u)
    (moved_cold, _, _), _ = both(0.31, scimba.xp.zeros_like(u0), u0)
    (moved_warm, _, _), _ = both(0.31, lam, u)

    def rel(a, b):
        return float(scimba.xp.linalg.norm(a - b) / scimba.xp.linalg.norm(b))

    # measured 1.7e-10, 0 (restarted AT the adjoint, the Krylov takes no step:
    # the same lam, bit for bit), 0 and 1.2e-9
    assert rel(cold, default) < 1e-8
    assert rel(warm, cold) < 1e-8
    assert rel(lam_again, lam) < 1e-8
    assert rel(moved_warm, moved_cold) < 1e-8
    assert rel(u_back, u) == 0.0


def bench_a_batch_of_solves_is_the_vmap_of_single_solves():
    """``solve_pure_batch``: same DOFs, same gradients, same adjoints as a vmap.

    The medium is SHARED and the source centres are the batch; the gradient is
    taken w.r.t. both, through the CSL solve (FEM, 12 x 12), and the adjoints
    handed back through ``adjoint_init`` are compared too. The batch entry only
    moves where the sum over the batch is taken in the backward pass, so every
    difference is round-off and Krylov tolerance.
    """
    n = 12

    def factory(n_cells, shift=0.0, medium=None, source=gaussian):
        return pml_scheme(
            "FEM", n_cells[0], shift=shift, medium=medium or Medium(0.3), source=source
        )

    solver = shifted_laplacian_solver(
        factory, (n, n), shift=2 * K, tol=1e-11, max_iter=400
    )
    probe = scimba.xp.asarray(np.random.default_rng(3).uniform(0.1, 0.9, (40, 2)))
    centres = scimba.xp.array([[0.5, 0.5], [0.4, 0.6], [0.6, 0.45]])
    template = factory((n, n))

    def build(theta, centre):
        scheme = copy.copy(template)
        scheme.pde = pml_model(medium=Medium(theta), source=Gaussian(centre))
        return scheme

    def read(dofs):
        at = copy.copy(template.variables)
        at.dofsl = dofs
        return at.evaluate(probe)

    def batched(theta, centres, lam0):
        dofs, _ = EllipticFEscheme.solve_pure_batch(
            build,
            theta,
            centres,
            solver=solver,
            adjoint_init=lam0,
        )
        return scimba.xp.sum(scimba.vmap(read)(dofs) ** 2), dofs

    def mapped(theta, centres, lam0):
        def one(centre, start):
            scheme = build(theta, centre)
            dofs, _ = EllipticFEscheme.solve_pure(
                scheme, scheme._initial_dofs(), solver=solver, adjoint_init=start
            )
            return dofs

        dofs = scimba.vmap(one)(centres, lam0)
        return scimba.xp.sum(scimba.vmap(read)(dofs) ** 2), dofs

    lam0 = scimba.xp.zeros((3,) + template._initial_dofs().shape)
    grad = scimba.jit(scimba.value_and_grad(batched, argnums=(0, 1, 2), has_aux=True))
    grad_ref = scimba.jit(
        scimba.value_and_grad(mapped, argnums=(0, 1, 2), has_aux=True)
    )
    (value, dofs), (g_theta, g_centres, lam) = grad(0.3, centres, lam0)
    (value_ref, dofs_ref), (g_theta_ref, g_centres_ref, lam_ref) = grad_ref(
        0.3, centres, lam0
    )

    def rel(a, b):
        return float(scimba.xp.linalg.norm(a - b) / scimba.xp.linalg.norm(b))

    # measured 0 on the DOFs, the centres' gradient and the adjoints, 1.1e-15
    # on the medium's, on a CPU -- but 9.8e-10 on the DOFs on the CI runner,
    # whose XLA fuses the two paths differently: the Krylov stops at a residual
    # of 1e-11, and two orders of summation may stop one iteration apart. The
    # bound is the solve's tolerance, as in the grouped test below.
    assert rel(dofs, dofs_ref) < 1e-8
    assert rel(g_theta, g_theta_ref) < 1e-8
    assert rel(g_centres, g_centres_ref) < 1e-8
    assert rel(lam, lam_ref) < 1e-8


def bench_a_grouped_batch_is_the_vmap_of_batches():
    """``grouped=True``: two groups with their own preconditioner, one pullback.

    Two media (the groups) of two sources each, the multigrid of each group
    relinearised on its medium and stacked: the same DOFs and the same
    gradient as a vmap of ungrouped batches over the groups.
    """
    n = 12

    def factory(n_cells, shift=0.0, medium=None, source=gaussian):
        return pml_scheme(
            "FEM", n_cells[0], shift=shift, medium=medium or Medium(0.3), source=source
        )

    solver = shifted_laplacian_solver(
        factory, (n, n), shift=2 * K, tol=1e-11, max_iter=400
    )
    template, shifted = factory((n, n)), factory((n, n), shift=2 * K)
    zeros = scimba.xp.zeros(scimba.xp.size(template._initial_dofs()))
    centres = scimba.xp.array([[0.5, 0.5], [0.4, 0.6]])
    thetas = scimba.xp.array([0.2, 0.4])

    def preconditioner(theta):
        scheme = copy.copy(shifted)
        scheme.pde = pml_model(shift=2 * K, medium=Medium(theta))
        return solver.preconditioner.relinearise(zeros, scheme=scheme)

    stacked = scimba.vmap(preconditioner)(thetas)
    probe = scimba.xp.asarray(np.random.default_rng(4).uniform(0.1, 0.9, (20, 2)))

    def build(scale, item):
        theta, centre = item
        scheme = copy.copy(template)
        scheme.pde = pml_model(medium=Medium(scale * theta), source=Gaussian(centre))
        return scheme

    def read(dofs):
        at = copy.copy(template.variables)
        at.dofsl = dofs
        return at.evaluate(probe)

    items = (thetas, scimba.xp.stack([centres] * 2))

    def grouped(scale):
        run = dataclasses.replace(solver, preconditioner=stacked)
        dofs, _ = EllipticFEscheme.solve_pure_batch(
            build, scale, items, solver=run, grouped=True
        )
        return scimba.xp.sum(scimba.vmap(scimba.vmap(read))(dofs) ** 2), dofs

    def mapped(scale):
        def group(precond, group_items):
            run = dataclasses.replace(solver, preconditioner=precond)
            dofs, _ = EllipticFEscheme.solve_pure_batch(
                build, scale, group_items, solver=run
            )
            return dofs

        members = (scimba.xp.broadcast_to(thetas[:, None], (2, 2)), items[1])
        dofs = scimba.vmap(group)(stacked, members)
        return scimba.xp.sum(scimba.vmap(scimba.vmap(read))(dofs) ** 2), dofs

    (value, dofs), g = scimba.jit(scimba.value_and_grad(grouped, has_aux=True))(1.0)
    (value_ref, dofs_ref), g_ref = scimba.jit(
        scimba.value_and_grad(mapped, has_aux=True)
    )(1.0)
    # measured 4.1e-10 relative, 1.0e-11 absolute: the Krylov tolerance (1e-11)
    # on DOFs of norm 0.026 -- the grouped batch reaches the same solutions
    # through another order of the arithmetic
    assert (
        float(scimba.xp.linalg.norm(dofs - dofs_ref) / scimba.xp.linalg.norm(dofs_ref))
        < 1e-8
    )
    assert abs(float(g) - float(g_ref)) < 1e-7 * abs(float(g_ref))


def bench_a_float32_multigrid_under_a_float64_krylov_gives_the_same_solve():
    """``MG(precision="float32")``: the cycle in float32, the FGMRES in float64.

    The solution and its gradient are those of the float64 preconditioner to
    the Krylov tolerance: the preconditioner only steers the iteration.
    """
    n = 12

    def factory(n_cells, shift=0.0, medium=None):
        return pml_scheme("FEM", n_cells[0], shift=shift, medium=medium or Medium(0.3))

    solver = shifted_laplacian_solver(
        factory, (n, n), shift=2 * K, tol=1e-10, max_iter=400, krylov="fgmres:20"
    )
    mixed = shifted_laplacian_solver(
        factory,
        (n, n),
        shift=2 * K,
        tol=1e-10,
        max_iter=400,
        krylov="fgmres:20",
        precision="float32",
    )
    probe = scimba.xp.asarray(np.random.default_rng(5).uniform(0.1, 0.9, (20, 2)))

    def loss(theta, run):
        scheme = factory((n, n), medium=Medium(theta))
        dofs, report = EllipticFEscheme.solve_pure(
            scheme, scheme._initial_dofs(), solver=run
        )
        at = copy.copy(scheme.variables)
        at.dofsl = dofs
        return scimba.xp.sum(at.evaluate(probe) ** 2)

    value, grad = scimba.value_and_grad(loss)(0.3, solver)
    value32, grad32 = scimba.value_and_grad(loss)(0.3, mixed)
    blocks = mixed.preconditioner.hierarchy.levels[-1].blocks
    assert scimba.tree_util.tree_leaves(blocks)[0].dtype == scimba.xp.float32
    assert abs(float(value32) - float(value)) < 1e-8 * abs(float(value))
    assert abs(float(grad32) - float(grad)) < 1e-6 * abs(float(grad))
