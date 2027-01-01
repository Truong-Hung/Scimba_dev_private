"""Slow runs moved from tests/test_jax/linear_approximation/test_divergence_conforming_stokes.py (each over 5 s); run by hand, not by pytest."""

import jax
import numpy as np
import pytest
from test_jax.linear_approximation.test_divergence_conforming_stokes import (  # noqa: F401
    _BOX_FORM,
    _DISK_FORM,
    _SEQ,
    _U_BOX,
    _U_DISK,
    _applied_and_triplets,
    _boxes,
    _container,
    _dense_jacobian,
    _divergence,
    _inf_sup_constants,
    _nu_container,
    _nu_mg_container,
    _ogrid,
    _ogrid_layout,
    _preconditioned_minres,
    _pressure_inverse,
    _quadrature_points,
    _velocity,
    _velocity_container,
    _velocity_cycle,
    _velocity_of,
    mp,
    th,
    xp,
)

import scimba


from test_jax.linear_approximation.test_divergence_conforming_stokes import (StokesWeakForm, _gradient_force, _p_box)  # noqa: F401

def bench_the_o_grid_converges_at_rate_two_with_a_pointwise_zero_divergence():
    """Curved patches, valence-3 vertices, ``u = rot psi`` (zero normal trace
    on the circle): relative L2 error of the velocity 0.121 / 0.031 at 2 / 4
    cells per patch (rate 1.95, the H(div) degree-2 sequence holds Q1 vector
    fields), ``div u_h`` at the quadrature points 4e-14 / 1e-14."""
    errors = []
    for n in (2, 4):
        seq = _ogrid(n)
        container = _container(seq, _DISK_FORM, _U_DISK)
        # the divergence is zero at the solution: a tight solve (D c ~ tol)
        flat = container.solve_linear(tol=1e-12, max_iter_linear=2500)
        weights, points = _quadrature_points(container)
        u, exact = _velocity(container, points), np.asarray(jax.vmap(_U_DISK)(points))
        errors.append(
            np.sqrt(np.sum(weights[:, None] * (u - exact) ** 2))
            / np.sqrt(np.sum(weights[:, None] * exact**2))
        )
        assert np.abs(_divergence(container, flat, seq, points)).max() < 1e-11
    assert np.log2(errors[0] / errors[1]) > 1.8, errors


def bench_the_o_grid_pair_is_inf_sup_stable():
    """Valence-3 vertices: ``beta`` 0.308 / 0.325 at 2 / 4 cells per patch."""
    betas = _inf_sup_constants(_ogrid_layout)
    assert min(betas) > 0.25 and betas[1] > 0.9 * betas[0], betas


def bench_the_star5_pair_is_inf_sup_stable():
    """An interior valence-5 vertex (the pentagon of five patches): ``beta``
    0.192 / 0.184 at 2 / 4 cells per patch, then 0.175 / 0.171 at 8 / 16 (the
    decrements 4.4 / 4.7 / 2.6 % level off; the lowest mode is double, the
    five-fold symmetry)."""
    betas = _inf_sup_constants(lambda n: mp._layout("star5", n, 1.0, quad_order=4))
    assert min(betas) > 0.15 and betas[1] > 0.9 * betas[0], betas


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def bench_a_batch_of_viscosities_equals_the_loop_without_recompiling():
    """``solve_pure_batch`` over ``nu``: the container is built in the trace
    from a concrete stand-in, ``nu`` reaching the volume form, the interface
    flux and the boundary Nitsche form. Equal to the loop (measured 3e-15)
    and no compilation for new values."""
    from scimba_jax.linear_approximation.solvers import LinearKrylov

    _SEQ["boxes"] = _boxes(2)
    solver = LinearKrylov(tol=1e-11, cg_solver="minres", max_iter_linear=1000)
    cls = type(_nu_container(None, xp.asarray(1.0)))

    @scimba.jit
    def batch(viscosities):
        return cls.solve_pure_batch(_nu_container, None, viscosities, solver=solver)

    viscosities = xp.asarray([0.5, 4.0])
    dofs, report = batch(viscosities)
    assert bool(np.all(np.asarray(report.converged)))
    for b, nu in enumerate(np.asarray(viscosities)):
        one, _ = cls.solve_pure(_nu_container(None, xp.asarray(nu)), solver=solver)
        np.testing.assert_allclose(
            np.asarray(dofs[b]), np.asarray(one), atol=1e-11, rtol=0.0
        )
    assert th._compiled(lambda: batch(xp.asarray([2.0, 3.0]))) == 0


def bench_the_block_preconditioner_is_flat_in_h():
    """Rule 9. Measured at 4 / 8 (16 / 32) cells per patch: ``kappa(B_u A)``
    5.3 / 5.9 (5.96 / 5.94); MINRES 59 / 65 (70 / 73) iterations, the
    increments 6 / 5 / 3 level off with the spectrum (both intervals fixed
    from 8 cells per patch, notes/multi_space_container_plan.md)."""
    (its_4, kappa_4), (its_8, kappa_8) = (_preconditioned_minres(n) for n in (4, 8))
    assert kappa_8 < 1.2 * kappa_4 and kappa_8 < 7.0, (kappa_4, kappa_8)
    assert its_8 <= 1.15 * its_4 and its_8 <= 72, (its_4, its_8)


def bench_the_face_blocks_give_the_jacobian_and_its_triplets():
    """The interface terms join the element blocks: ``_block_apply`` and
    ``coo_from_blocks`` equal the JVP's Jacobian, on the velocity container of
    the O-grid (curved interfaces) and on the H(div) x L2 container (measured
    2e-15 and 2e-16)."""
    for container in (
        _velocity_container(_ogrid(2)),
        _container(_boxes(2), _BOX_FORM, _U_BOX),
    ):
        jacobian = _dense_jacobian(container)
        blocks, applied, summed = _applied_and_triplets(container)
        assert len(blocks) == 3
        scale = np.abs(jacobian).max()
        assert np.abs(applied - jacobian).max() < 1e-13 * scale
        assert np.abs(summed - jacobian).max() < 1e-13 * scale


def bench_the_velocity_multigrid_is_flat_in_h():
    """Rule 9, at 4 / 8 cells per patch: CG on the velocity container 6 / 8
    (9 at 16), MINRES on Stokes with ``diag(V-cycle on the velocity block,
    M_p^-1)`` 43 / 40 (the auxiliary space preconditioner of
    ``_preconditioned_minres``: 59 / 65)."""
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schur import (
        BlockSchurPreconditioner,
        MultigridInverse,
    )

    velocity_counts, stokes_counts = [], []
    for n in (4, 8):
        mg = _velocity_cycle(n, int(np.log2(n // 2)) + 1)
        for container, counts in (
            (_velocity_of(n), velocity_counts),
            (_container(_boxes(n), _BOX_FORM, _U_BOX), stokes_counts),
        ):
            cls = type(container)
            initial = np.linalg.norm(
                cls._assembly_scheme_pure(container, container._initial_dofs())
            )
            if counts is velocity_counts:
                solver = LinearKrylov(tol=1e-8 * initial, preconditioner=mg)
            else:
                preconditioner = BlockSchurPreconditioner(
                    [0, 1],
                    {
                        0: MultigridInverse.frozen_component(
                            mg, container, container._initial_dofs(), 0
                        ),
                        1: _pressure_inverse(_boxes(n), container._dof_sizes[1]),
                    },
                    mode="jacobi",
                )
                solver = LinearKrylov(
                    tol=1e-8 * initial,
                    cg_solver="minres",
                    preconditioner=preconditioner,
                    max_iter_linear=300,
                )
            _, report = cls.solve_pure(container, solver=solver)
            assert bool(report.converged)
            counts.append(int(report.n_linear))
    assert velocity_counts[1] <= velocity_counts[0] + 3, velocity_counts
    assert stokes_counts[1] <= 1.1 * stokes_counts[0], stokes_counts


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def bench_a_batch_of_viscosities_with_the_velocity_multigrid_equals_the_loop():
    """``per_solve``: the cycle is rebuilt on each member's velocity block
    (its face blocks projected under the trace), the pressure inverse scaled
    by its ``nu``. Equal to the loop (measured 6e-16), 66 MINRES iterations
    for every ``nu``, no compilation for new values."""
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
    from scimba_jax.linear_approximation.solvers.schur import (
        BlockSchurPreconditioner,
        MultigridInverse,
        ScaledInverse,
    )

    n = 4
    _SEQ["mg"] = _boxes(n)
    reference = _nu_mg_container(None, xp.asarray(1.0))
    cls = type(reference)
    velocity = MultigridInverse.frozen_component(
        _velocity_cycle(n, 2), reference, reference._initial_dofs(), 0
    )
    pressure = _pressure_inverse(_SEQ["mg"], reference._dof_sizes[1])
    preconditioner = per_solve(
        BlockSchurPreconditioner(
            [0, 1],
            {0: velocity, 1: ScaledInverse(pressure, th._viscosity)},
            mode="jacobi",
        )
    )
    solver = LinearKrylov(
        tol=1e-11,
        cg_solver="minres",
        preconditioner=preconditioner,
        max_iter_linear=400,
    )

    @scimba.jit
    def batch(viscosities):
        return cls.solve_pure_batch(_nu_mg_container, None, viscosities, solver=solver)

    viscosities = xp.asarray([0.5, 4.0])
    dofs, report = batch(viscosities)
    assert bool(np.all(np.asarray(report.converged)))
    for b, nu in enumerate(np.asarray(viscosities)):
        one, _ = cls.solve_pure(_nu_mg_container(None, xp.asarray(nu)), solver=solver)
        np.testing.assert_allclose(
            np.asarray(dofs[b]), np.asarray(one), atol=1e-12, rtol=0.0
        )
    assert th._compiled(lambda: batch(xp.asarray([2.0, 3.0]))) == 0


def bench_an_exact_solution_is_reproduced_and_divergence_free():
    """``u = rot(x(1-x)y(1-y))`` lies in V2 (zero normal trace, a tangential
    one carried by Nitsche), ``p = x y`` in V3: exact on two affine patches,
    the pressure modulo its mean. Measured 7.5e-15 (u), 3.0e-13 (p), ``div
    u_h`` 1e-15 at the points."""
    seq = _boxes(1)
    container = _container(seq, _BOX_FORM, _U_BOX)
    flat, report = container.solve_linear(
        tol=1e-13, return_report=True, max_iter_linear=1000
    )
    assert bool(report.converged)
    points = th._POINTS
    u = _velocity(container, points)
    assert np.abs(u - np.asarray(scimba.vmap(_U_BOX)(points))).max() < 1e-11
    p = np.asarray(container.space(1).variables.evaluate(points)).reshape(-1)
    exact = np.asarray(scimba.vmap(_p_box)(points))
    assert np.abs(th._modulo_mean(p) - th._modulo_mean(exact)).max() < 1e-10
    assert np.abs(_divergence(container, flat, seq, points)).max() < 1e-11


def bench_a_gradient_force_moves_the_pressure_only():
    """``f = grad(phi)``: the exact velocity is zero, and so is the discrete
    one (``(grad phi, v) = -(phi, div v)`` and ``div V2 = V3``). Measured
    1e-15; the spline Taylor-Hood pair on the same boxes gives 1.8e-5 (its
    discrete divergence-free fields are not divergence free, the force leaks
    into the velocity)."""
    seq = _boxes(1)
    form = StokesWeakForm(dim=2, f=_gradient_force, vector_element=True)
    divergence_free = _container(seq, form)
    divergence_free.solve_linear(tol=1e-13, max_iter_linear=1000)
    taylor_hood, _ = th._spline_container(
        1, StokesWeakForm(dim=2, f=_gradient_force), th._zero
    )
    taylor_hood.solve_linear(tol=1e-13, max_iter_linear=1000)
    assert np.abs(_velocity(divergence_free, th._POINTS)).max() < 1e-12
    assert np.abs(_velocity(taylor_hood, th._POINTS)).max() > 1e-6


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def bench_the_residual_compiles_one_program_per_size_and_none_on_a_rebuild():
    """Rule 10: build + residual at a new size is one program (the residual;
    the set-up compiles nothing of its own), a rebuild at the same size none."""
    residual = scimba.jit(lambda c, d: type(c)._assembly_scheme_pure(c, d))

    def run(n):
        def go():
            container = _container(_boxes(n), _BOX_FORM, _U_BOX)
            scimba.block_until_ready(residual(container, container._initial_dofs()))

        return th._compiled(go)

    counts = [run(1), run(2), run(2)]
    assert counts[1] <= 10 and counts[2] == 0, counts
