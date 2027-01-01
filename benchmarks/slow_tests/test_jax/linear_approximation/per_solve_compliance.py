"""Slow runs moved from tests/test_jax/linear_approximation/test_per_solve_compliance.py (each took more than 10 s)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_per_solve_compliance import (
    MG,
    OTHERS,
    PARAMS,
    SCHWARZ,
    STOKES_MUS,
    STOKES_OTHERS,
    DampedJacobiSmoother,
    EllipticDGscheme,
    EllipticFEscheme,
    EllipticSaddleScheme,
    _batch,
    _body,
    _build_dg_blocks,
    _build_dg_jvp,
    _build_field,
    _build_field_16,
    _build_helmholtz,
    _build_nonlinear,
    _build_stokes,
    _check_batch,
    _compilations,
    _csl,
    _fas_template,
    _field_mg,
    _identity_scheme,
    _jax_only,
    _krylov,
    _lagrange,
    _lid,
    _pressure_mass,
    _schur_mass_of,
    _velocity_scheme,
    _viscosity,
    _zero2,
    build_hierarchy_structured,
    np,
    per_solve,
    pytest,
    scimba,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import FASSolver
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, NewtonSolver
from scimba_jax.linear_approximation.solvers.preconditioners import (
    BlockJacobiPreconditioner,
    PerSolve,
    per_solve,
)
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    CellBlockInverse,
    ChebyshevInverse,
    DenseInverse,
    MultigridInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann


def bench_a_frozen_multigrid_refuses_a_batch_whose_operator_varies():
    _jax_only()
    with pytest.raises(ValueError, match="per_solve"):
        _batch(_build_field, PARAMS, _field_mg(PARAMS[0]))
    # one member does not vary; a declared reference is accepted
    _batch(_build_field, PARAMS[:1], _field_mg(PARAMS[0]))
    _, shared = _batch(_build_field, PARAMS, _field_mg(PARAMS[0], shared_in_batch=True))
    _, each = _batch(_build_field, PARAMS, per_solve(_field_mg(PARAMS[0], setup=False)))
    print(
        f"\n[frozen MG] CG per member {np.asarray(each.n_linear)}, shared MG of "
        f"the first {np.asarray(shared.n_linear)}"
    )
    assert (
        np.asarray(each.n_linear)[1:].max() * 3 < np.asarray(shared.n_linear)[1:].min()
    )


def bench_fas_solves_each_member_on_its_own_cycle():
    _jax_only()
    # (a, s) = (10, 50) diverges from zero, alone as in the batch: kept milder
    mus = scimba.xp.asarray([[1.0, 20.0], [3.0, 10.0], [0.5, 30.0]])
    template = _fas_template(mus[0])
    with pytest.raises(ValueError, match="FASSolver"):
        per_solve(template)
    with pytest.raises(ValueError, match="FAS multigrid"):
        FASSolver(_field_mg(PARAMS[0], setup=False))
    solver = FASSolver(template, tol=1e-9, max_cycles=200)
    others = scimba.xp.asarray([[5.0, 5.0], [2.0, 15.0], [0.2, 25.0]])
    _, cycles = _check_batch(
        EllipticFEscheme, _build_nonlinear, mus, others, solver, rtol=1e-8
    )
    # the solution of each member, against Newton's
    dofs, _ = EllipticFEscheme.solve_pure_batch(
        _build_nonlinear, None, mus, solver=solver
    )
    newton, _ = EllipticFEscheme.solve_pure_batch(
        _build_nonlinear, None, mus, solver=NewtonSolver(tol=1e-12, max_iter=30)
    )
    np.testing.assert_allclose(
        np.asarray(dofs).reshape(3, -1),
        np.asarray(newton).reshape(3, -1),
        rtol=1e-6,
        atol=1e-9,
    )
    # the cycles of the FAS built on each member's own schemes, solved alone
    alone = []
    for mu in mus:
        mg = _fas_template(mu, setup=True)
        _, n_cycles, _ = mg.solve(
            scimba.xp.zeros(mg.hierarchy.finest.n_dofs), tol=1e-9, max_cycles=200
        )
        alone.append(n_cycles)
    print(f"\n[FAS] cycles per member {cycles}, own FAS alone {alone}")
    assert np.all(np.abs(cycles - np.asarray(alone)) <= 1)


def bench_shifted_laplacian_set_up_on_each_member():
    _jax_only()
    # two members (three before; the last comparison is not probed at this size)
    mus = scimba.xp.asarray([[0.0, 0.5, 0.5], [3.0, 0.6, 0.6]])
    others = scimba.xp.asarray([[1.0, 0.5, 0.4], [2.0, 0.3, 0.6]])
    hierarchy = _csl(mus[0]).hierarchy
    bare = MG(hierarchy, DampedJacobiSmoother(0.5), own_operator=True, setup=False)
    with pytest.raises(ValueError, match="operator_of"):
        per_solve(bare)
    each = per_solve(_csl(mus[0]))
    assert isinstance(each, PerSolve)
    solver = _krylov(each, "bicgstab", 400)
    per_mu, _ = _check_batch(
        EllipticFEscheme, _build_helmholtz, mus, others, solver, rtol=1e-8
    )
    _, fixed = _batch(_build_helmholtz, mus, _csl(mus[0]), "bicgstab")
    alone = [
        int(
            np.asarray(
                _batch(_build_helmholtz, mu[None], _csl(mu), "bicgstab")[1].n_linear
            )[0]
        )
        for mu in mus
    ]
    print(
        f"\n[per-mu CSL] BiCGStab per member {per_mu}, own CSL alone {alone}, "
        f"CSL of the first medium {np.asarray(fixed.n_linear)}"
    )
    assert np.all(np.abs(per_mu - np.asarray(alone)) <= 1)
    assert per_mu.sum() < np.asarray(fixed.n_linear).sum()


def bench_block_inverses_rebuilt_on_each_stokes_scheme():
    _jax_only()
    hierarchy = build_hierarchy_structured(_velocity_scheme, (4, 4), 2)
    smoother = DampedJacobiSmoother(omega=2.0 / 3.0)
    reference = _build_stokes(None, STOKES_MUS[0])

    def sweep(velocity, pressure):
        return BlockSchurPreconditioner(
            [0, 1], {0: velocity, 1: pressure}, mode="jacobi"
        )

    component = MultigridInverse(MG(hierarchy, smoother, setup=False), component=0)
    scaled = ScaledInverse(ChebyshevInverse(_pressure_mass(), degree=8), _viscosity)
    rebuilt = ChebyshevInverse(_pressure_mass(), degree=8, scheme_of=_schur_mass_of)
    frozen_velocity = MultigridInverse.frozen_component(
        MG(hierarchy, smoother), reference, reference._initial_dofs(), 0
    )
    # a frozen component is rebuilt on the solved blocks by per_solve
    converted = per_solve(sweep(frozen_velocity, scaled))
    assert converted.inverses[0].follows_solved_scheme
    # an unscaled frozen mass is refused, by per_solve and inside a batch
    unscaled = ChebyshevInverse(_pressure_mass(), degree=8)
    with pytest.raises(ValueError, match="parameter_free"):
        per_solve(sweep(component, unscaled))
    with pytest.raises(ValueError, match="batch"):
        _batch(_build_stokes, STOKES_MUS, sweep(component, unscaled), "minres")

    solver = _krylov(per_solve(sweep(component, rebuilt)), "minres")
    per_mu, _ = _check_batch(
        EllipticSaddleScheme, _build_stokes, STOKES_MUS, STOKES_OTHERS, solver, 1e-8
    )
    _, by_scaling = _batch(
        _build_stokes, STOKES_MUS, per_solve(sweep(component, scaled)), "minres"
    )
    shared = MultigridInverse.frozen_component(
        MG(hierarchy, smoother),
        reference,
        reference._initial_dofs(),
        0,
        parameter_free=True,
    )
    _, fixed = _batch(
        _build_stokes,
        STOKES_MUS,
        sweep(
            shared,
            ScaledInverse(
                ChebyshevInverse(_pressure_mass(), degree=8, parameter_free=True), 1.0
            ),
        ),
        "minres",
    )
    print(
        f"\n[Stokes block inverses] MINRES Chebyshev on M_p/nu {per_mu}, "
        f"nu M_p^-1 {np.asarray(by_scaling.n_linear)}, blocks of nu_0 "
        f"{np.asarray(fixed.n_linear)}"
    )
    # Chebyshev with Jacobi is scale invariant: (M/nu)^-1 = nu M^-1
    assert np.all(np.abs(per_mu - np.asarray(by_scaling.n_linear)) <= 1)
    assert per_mu[1:].max() < 0.85 * np.asarray(fixed.n_linear)[1:].min()


@pytest.mark.parametrize("build", [_build_dg_blocks, _build_dg_jvp])
def bench_uniform_block_jacobi_with_a_field_coefficient_is_per_cell(build):
    _jax_only()
    params = scimba.xp.asarray([[0.5, 0.5, 0.0], [0.3, 0.6, 50.0]])
    others = scimba.xp.asarray([[0.4, 0.4, 10.0], [0.6, 0.6, 1.0]])
    solver = _krylov(BlockJacobiPreconditioner(), "bicgstab", 400)
    uniform, _ = _check_batch(EllipticDGscheme, build, params, others, solver, 1e-8)
    _, general = _batch(
        build,
        params,
        BlockJacobiPreconditioner(uniform_mesh=False),
        "bicgstab",
        EllipticDGscheme,
    )
    print(
        f"\n[block Jacobi, field coefficient, {build.__name__}] uniform_mesh=True "
        f"{uniform}, one block per cell {np.asarray(general.n_linear)}"
    )
    np.testing.assert_array_equal(uniform, np.asarray(general.n_linear))


def bench_a_dense_inverse_rebuilt_on_each_scheme_is_exact():
    _jax_only()
    exact = DenseInverse(_build_field(None, PARAMS[0]), scheme_of=_identity_scheme)
    sweep = BlockSchurPreconditioner([0], {0: exact}, mode="jacobi")
    assert per_solve(sweep) is sweep
    per_mu, _ = _check_batch(
        EllipticFEscheme, _build_field, PARAMS, OTHERS, _krylov(sweep)
    )
    frozen = DenseInverse(_build_field(None, PARAMS[0]))
    with pytest.raises(ValueError, match="scheme_of"):
        per_solve(BlockSchurPreconditioner([0], {0: frozen}, mode="jacobi"))
    with pytest.raises(ValueError, match="batch"):
        _batch(
            _build_field,
            PARAMS,
            BlockSchurPreconditioner([0], {0: frozen}, mode="jacobi"),
        )
    shared = DenseInverse(_build_field(None, PARAMS[0]), parameter_free=True)
    _, fixed = _batch(
        _build_field, PARAMS, BlockSchurPreconditioner([0], {0: shared}, mode="jacobi")
    )
    print(
        f"\n[DenseInverse] CG per member {per_mu} (exact: 1), the inverse of "
        f"the first member {np.asarray(fixed.n_linear)}"
    )
    assert np.all(per_mu <= 2)
    assert np.asarray(fixed.n_linear)[1:].min() > 5


def bench_a_dg_mass_inverse_is_parameter_free():
    space = VariablesDG(basis=_lagrange(4, 1), nb_variables=1)
    inverse = CellBlockInverse.mass_of(space)
    assert inverse.parameter_free and inverse.batch_refusal() is None
    copy_of = CellBlockInverse(None, inverse.inverse_blocks)
    assert "scheme_of" in copy_of.batch_refusal()


@pytest.mark.parametrize("name", list(SCHWARZ))
def bench_schwarz_sets_up_on_each_member(name):
    _jax_only()
    schwarz = SCHWARZ[name]()
    assert per_solve(schwarz) is schwarz
    solver = _krylov(schwarz, "bicgstab", 400)
    per_mu, _ = _check_batch(
        EllipticFEscheme, _build_field_16, PARAMS, OTHERS, solver, 1e-9
    )
    frozen = schwarz.freeze(_build_field_16(None, PARAMS[0]), shared_in_batch=True)
    _, fixed = _batch(_build_field_16, PARAMS, frozen, "bicgstab")
    print(
        f"\n[Schwarz {name}] BiCGStab per member {per_mu}, set up on the first "
        f"member {np.asarray(fixed.n_linear)}"
    )
    assert per_mu.sum() <= np.asarray(fixed.n_linear).sum()


def bench_a_first_jitted_batch_prepares_its_plan_outside_the_trace():
    _jax_only()
    # Fresh spaces, never prepared: the first batch prepares them in its trace.
    mesh = cartesian_mesh(n_cells=(6, 5), quad_order=4)
    velocity = VariablesFE(
        basis=_lagrange(6, 2, out_dim=2, basis_type="field", mesh=mesh), nb_variables=2
    )
    pressure = VariablesFE(basis=_lagrange(6, 1, mesh=mesh), nb_variables=1)

    def build(spaces, mu):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", StokesWeakForm(dim=2, f=_body, viscosity=mu[0]))
        model.add_boundary_condition("0/north", Dirichlet(_lid))
        model.add_boundary_condition("0/south", Dirichlet(_zero2))
        model.add_boundary_condition("0/west", Dirichlet(_zero2))
        model.add_boundary_condition("0/east", Neumann(_zero2))
        return EllipticSaddleScheme(model, list(spaces))

    solver = LinearKrylov(tol=1e-10, cg_solver="minres", max_iter_linear=2000)

    @scimba.jit
    def batch(mus):
        return EllipticSaddleScheme.solve_pure_batch(
            build, (velocity, pressure), mus, solver=solver
        )

    mus = scimba.xp.asarray([[1.0], [0.5]])
    (dofs, _), count = _compilations(lambda: batch(mus))
    print(f"\n[first jitted batch] {count} compilations")
    # Measured 10: the batch, the jitted space tables and the mesh's stored
    # geometry (its jitted tables, now out of the trace too). Prepared in the
    # trace op by op, the ROM Stokes channel compiled 191.
    assert count <= 15
    # nothing traced leaked into the shared mesh or the spaces
    one, _ = EllipticSaddleScheme.solve_pure(
        build((velocity, pressure), mus[1]), solver=solver
    )
    # two unpreconditioned MINRES to 1e-10: equal to 2e-7
    np.testing.assert_allclose(
        np.asarray(dofs[1]).reshape(-1),
        np.asarray(one).reshape(-1),
        rtol=1e-5,
        atol=1e-8,
    )
