"""Incompressible flow in time on several spaces: ``TimeDiscreteFEschemeMultiSpace``.

Navier-Stokes on Q2/Q1, Dirichlet data per side and moving in time, the pressure an
algebraic component (mass weight 0). The exact solution is in the space (no spatial
error) and satisfies the do-nothing condition on the east side.
"""

import copy
import dataclasses

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
    TimeDiscreteFEschemeMultiSpace,
    stage_coefficients,
)
from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (
    _ConstantFactory,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonKrylov, NewtonSolver
from scimba_jax.linear_approximation.solvers.multigrid import MG, FASSolver
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    CahouetChabatInverse,
    ChebyshevInverse,
    MultigridInverse,
    PCDInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
    vanka_star_patches,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
    build_hierarchy_structured,
    level_from_scheme,
)
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
    PressureConvectionDiffusionWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.time_discrete.abstract_time_discrete_linear_solver import (
    ExtrapolatedGuess,
    StepTransformContext,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_crank_nicolson_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
    build_rk4_tableau,
    build_tr_bdf2_tableau,
)

xp = scimba.xp
U, P = 0, 1
NU = 0.1
WALLS = ("west", "south", "north")
WEIGHTS = (1.0, 1.0, 0.0)


def _amplitudes(t):
    return xp.sin(2.0 * t) + 1.0, xp.cos(3.0 * t), xp.sin(3.0 * t) + t


def _velocity(x, t):
    a, b, _ = _amplitudes(t)
    return xp.stack([a * x[1] ** 2, b * x[0] * (2.0 - x[0])])


def _pressure(x, t):
    return xp.reshape(_amplitudes(t)[2] * (1.0 - x[0]), (1,))


def _force(x, t):
    a, b, p = _amplitudes(t)
    da, db = 2.0 * xp.cos(2.0 * t), -3.0 * xp.sin(3.0 * t)
    u = _velocity(x, t)
    return xp.stack(
        [
            da * x[1] ** 2 + u[1] * 2.0 * a * x[1] - NU * 2.0 * a - p,
            db * x[0] * (2.0 - x[0]) + u[0] * b * (2.0 - 2.0 * x[0]) + NU * 2.0 * b,
        ]
    )


def _form(t):
    t = xp.asarray(t, dtype=float)
    return NavierStokesWeakForm(dim=2, f=lambda x: _force(x, t), viscosity=NU)


def _data(t):
    t = xp.asarray(t, dtype=float)
    return {f"0/{side}": (lambda x: _velocity(x, t)) for side in WALLS}


def _spaces(mesh, dof_map=LagrangeDofMap):
    return [
        lagrange_space(mesh, 2, 2, "field", dof_map=dof_map),
        lagrange_space(mesh, 1, 1, "scalar", dof_map=dof_map),
    ]


def _exact(mesh, t):
    t = xp.asarray(t, dtype=float)
    velocity, pressure = _spaces(mesh)
    velocity.project_jit(scimba.vmap(lambda x: _velocity(x, t)))
    pressure.project_jit(scimba.vmap(lambda x: _pressure(x, t)))
    return velocity.dofsl, pressure.dofsl


def _flat(parts):
    return xp.concatenate([p.reshape(-1) for p in parts])


def _observe(record):
    return {
        "t": record.t,
        "reaction": record.scheme.reaction(record.dofsl, record.rate, record.t),
        "rate": record.rate,
        "iterations": sum(r.n_iter for r in record.reports),
    }


def _tr_bdf2_case():
    """Moving data per side, TR-BDF2 on the 2 x 2 mesh: the scheme, the exact
    end values, and ``run(n_chunks)`` (``n_chunks`` chunks of 4 steps to t = 0.4)."""
    mesh = cartesian_mesh((2, 2), quad_order=4)
    mesh.request_storage("volumes")
    scheme = TimeDiscreteFEschemeMultiSpace(
        _form,
        _spaces(mesh),
        build_tr_bdf2_tableau(),
        0.05,
        dirichlet_factory=_data,
        mass_weights=WEIGHTS,
        solver=NewtonSolver(tol=1e-11),
    )
    start = _flat(_exact(mesh, 0.0))
    u_end, p_end = _exact(mesh, 0.4)
    n_u = int(xp.size(u_end))

    def run(n_chunks):
        scheme.dt = xp.asarray(0.1 / n_chunks, dtype=float)
        dofs = start
        for k in range(n_chunks):
            dofs, out = scheme.solve(
                dofs, 0.4 * k / n_chunks, 4, no_tqdm=True, observe=_observe
            )
        scimba.block_until_ready(dofs)
        return dofs, out

    def errors(dofs):
        return (
            float(xp.abs(dofs[:n_u] - u_end.reshape(-1)).max()),
            float(xp.abs(dofs[n_u:] - p_end.reshape(-1)).max()),
        )

    return mesh, scheme, n_u, run, errors


def test_tr_bdf2_moves_the_data_per_side_and_gives_the_reaction():
    """Moving data per side, another dt on the same executable, and the
    reaction. The orders in time are in the benchmark time_discrete_multi_space."""
    mesh, scheme, n_u, run, errors = _tr_bdf2_case()
    dofs, out = run(1)
    assert scimba.count_compilations(lambda: run(2)) == 0  # another dt
    for e in errors(dofs):
        assert e < 3e-2

    # M d_t u + A(u) - l: zero on the free rows, the reaction on the others
    assert float(out["t"][-1]) == pytest.approx(0.4)
    assert int(out["iterations"][-1]) >= 2
    reaction = np.asarray(out["reaction"][-1])
    space = scheme.variables.spaces[U]
    held = np.unique(np.concatenate([space.boundary_dofs(side) for side in WALLS]))
    rows = np.zeros((n_u // 2, 2), bool)
    rows[held] = True
    free = np.concatenate([~rows.reshape(-1), np.ones(reaction.size - n_u, bool)])
    assert np.abs(reaction[free]).max() < 1e-8
    assert np.abs(reaction[~free]).max() > 1e-2
    t = xp.asarray(0.4)
    _, exact_rate = scimba.jvp(
        lambda s: _velocity(xp.asarray([0.5, 0.5]), s), (t,), (xp.ones_like(t),)
    )
    nodes = _spaces(mesh)[U]
    nodes.project_jit(scimba.vmap(lambda x: x))  # the DOFs of the coordinates
    centre = int(np.argmin(np.abs(np.asarray(nodes.dofsl) - 0.5).sum(axis=1)))
    rate = np.asarray(out["rate"][-1])[:n_u].reshape(-1, 2)[centre]
    assert np.abs(rate - np.asarray(exact_rate)).max() < 5e-2


def test_the_final_rate_weights_reproduce_the_last_stage_rate():
    for build in (
        build_implicit_euler_tableau,
        build_pareschi_russo_tableau,
        build_tr_bdf2_tableau,
    ):
        bt = build()
        # stages of u' = lambda u: u_n = 1, dt = 1, the rates k_i = lambda U_i
        lam, values = -0.7, [1.0]
        for stage in range(1, bt.n_stages + 1):
            known = sum(w * lam * values[j] for w, j, _ in bt.stage_terms(stage)[1])
            values.append((1.0 + known) / (1.0 - lam * bt.compute_a_imp_ii(stage)))
        weights = bt.final_rate_weights()
        rate = sum(w * (v - 1.0) for w, v in zip(weights, values[1:]))
        assert rate == pytest.approx(lam * values[-1], abs=1e-12)
    for bad in (build_crank_nicolson_tableau(), build_rk4_tableau()):
        with pytest.raises(ValueError):
            bad.final_rate_weights()


def test_dirichlet_data_per_side_on_one_space():
    """``{side: datum}`` on one space; the side left out stays natural."""
    space = lagrange_space(cartesian_mesh((3, 3), quad_order=3), 1)
    form = LaplacianWeakForm(dim=2, f=lambda x: xp.zeros(()))
    scheme = TimeDiscreteFEscheme(
        form,
        space,
        build_implicit_euler_tableau(),
        10.0,
        dirichlet={"west": _one, "south": _one},
        solver=NewtonKrylov(tol=1e-12),
    )
    dofs, _ = scheme.solve(xp.zeros_like(space.dofsl), 0.0, 6, no_tqdm=True)
    assert float(xp.abs(dofs - 1.0).max()) < 1e-5  # the steady state


def _one(x):
    return xp.ones(1)


# ── The stage solvers: block preconditioners and FAS in the compiled loop ────


def _zero(x):
    return xp.zeros(2)


def _inflow(x):
    profile = 4.0 * x[1] * (1.0 - x[1])
    return xp.stack([profile, xp.zeros_like(profile)])


def _channel(t):
    return {"0/west": _inflow, "0/south": _zero, "0/north": _zero}


def _coefficients(scheme):
    return stage_coefficients(scheme, "viscosity")


def _pcd_fields(scheme):
    step, viscosity = _coefficients(scheme)
    return {"viscosity": viscosity, "delta": 1.0 / step}


def _pcd_factor(scheme):
    return 1.0 / _coefficients(scheme)[0]


def _grid(cells):
    return cartesian_mesh(cells, quad_order=4)


def _jacobi_cycle(factory, **options):
    hierarchy = build_hierarchy_structured(factory, (4, 4), 2)
    return MG(hierarchy, DampedJacobiSmoother(omega=0.5), coarse="smoother", **options)


def _block_solver(velocity, pressure, schur):
    def velocity_scheme(cells):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", VectorLaplacianWeakForm(dim=2))
        for side in WALLS:
            model.add_boundary_condition(side, Dirichlet(_zero))
        return EllipticFEscheme(model, _spaces(_grid(cells))[U])

    def laplacian(cells):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", PressureConvectionDiffusionWeakForm(velocity))
        model.add_boundary_condition("east", Dirichlet(lambda x: xp.zeros(1)))
        return EllipticFEscheme(model, _spaces(_grid(cells))[P])

    laplace = MultigridInverse(
        _jacobi_cycle(laplacian), constant=True, parameter_free=True
    )
    model = AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2))
    mass = ChebyshevInverse(EllipticFEscheme(model, pressure), 4, parameter_free=True)
    if schur == "cahouet_chabat":
        inverse = CahouetChabatInverse(mass, laplace, _coefficients)
    else:
        form = PressureConvectionDiffusionWeakForm(
            velocity, xp.zeros_like(velocity.dofsl), delta=1.0
        )
        convection = EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(form), pressure
        )
        inverse = ScaledInverse(
            PCDInverse(mass, laplace, convection, fields_of=_pcd_fields), _pcd_factor
        )
    cycle = MultigridInverse(_jacobi_cycle(velocity_scheme), component=U)
    return NewtonKrylov(
        max_iter=8,
        tol=1e-10,
        cg_solver="fgmres:30",
        preconditioner=BlockSchurPreconditioner([P, U], {U: cycle, P: inverse}),
        max_iter_linear=60,
        rebuild_preconditioner=True,
    )


@pytest.mark.parametrize("schur", ["cahouet_chabat", "pcd"])
def test_a_batch_of_viscosities_is_the_loop_over_them(schur):
    """vmap over nu = each nu alone; another batch, and another dt, compile nothing."""
    velocity, pressure = _spaces(_grid((4, 4)))
    scheme = TimeDiscreteFEschemeMultiSpace(
        NavierStokesWeakForm(dim=2, viscosity=xp.asarray(1e-2)),
        [velocity, pressure],
        build_implicit_euler_tableau(),
        0.02,
        dirichlet_factory=_channel,
        mass_weights=WEIGHTS,
        solver=_block_solver(velocity, pressure, schur),
    )
    start = xp.zeros_like(scheme.variables.dofsl)
    scheme._before_solve(start, 0.0)

    def with_viscosity(scheme, nu):
        moved = copy.copy(scheme)
        moved.spatial_weak_form_factory = _ConstantFactory(
            NavierStokesWeakForm(dim=2, viscosity=nu)
        )
        return moved

    def one(scheme, nu):
        return with_viscosity(scheme, nu).step(start, 0.0)

    batched = scimba.jit(scimba.vmap(one, in_axes=(None, 0)))
    alone = scimba.jit(one)
    nus = xp.asarray([1e-2, 4e-2])
    out = batched(scheme, nus)
    for i in range(2):
        gap = xp.abs(out[i] - alone(scheme, nus[i])).max()
        assert float(gap) < 1e-7
    assert float(xp.abs(out[0] - out[1]).max()) > 1e-4
    other, other_nus = copy.copy(scheme), 2.0 * nus
    other.dt = xp.asarray(0.01, dtype=float)
    assert (
        scimba.count_compilations(
            lambda: scimba.block_until_ready(batched(other, other_nus))
        )
        == 0
    )


def test_the_l1_weights_do_not_amplify_a_convection():
    """A mass and a convection at a cell Courant number of 5: the sweep's radius."""
    mesh = _grid((4, 4))
    velocity, pressure = _spaces(mesh)
    w = scimba.at(xp.zeros_like(velocity.dofsl))[:, 0].set(20.0)
    form = PressureConvectionDiffusionWeakForm(velocity, w, viscosity=0.0, delta=16.0)
    model = AbstractPhysicalWeakModel.from_weak_form(form)
    level = level_from_scheme(EllipticFEscheme(model, pressure))
    matrix = level.csr().toarray()

    def radius(smoother):
        apply, inverse = smoother.build_inverse(
            level.scheme, level.dofsl_lin, matvec=level.matvec
        )
        del apply
        sweep = smoother.omega * np.asarray(inverse).reshape(-1, 1) * matrix
        return np.abs(np.linalg.eigvals(np.eye(len(matrix)) - sweep)).max()

    assert radius(DampedJacobiSmoother(omega=0.5)) > 1.05
    assert radius(DampedJacobiSmoother(omega=1.0, l1=True)) < 1.0 + 1e-12


def test_a_cycle_from_zero_skips_a_product_and_changes_nothing():
    factory = lambda cells: EllipticFEscheme(  # noqa: E731
        AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)),
        _spaces(_grid(cells))[P],
    )
    mg = _jacobi_cycle(factory)
    b = xp.asarray(np.random.default_rng(0).normal(size=mg.hierarchy.finest.n_dofs))
    gap = mg.cycle(None, b) - mg.cycle(xp.zeros_like(b), b)
    assert float(xp.abs(gap).max()) < 1e-14


def test_the_extrapolated_guess_is_exact_on_a_polynomial_in_time():
    def state(t):
        return xp.asarray([1.0 + 2.0 * t - 3.0 * t**2, t**2])

    past = tuple((node, state(node)) for node in (-1.0, -0.4, 0.0))
    ctx = StepTransformContext(
        t=0.0, dt=1.0, variables=None, pde=None, c=0.6, past=past
    )
    got = ExtrapolatedGuess(3)(state(0.0), ctx)
    assert float(xp.abs(got - state(0.6)).max()) < 1e-13
    # an algebraic DOF starts from the latest state
    mask = np.array([False, True])
    ctx = dataclasses.replace(ctx, algebraic=mask)
    got = ExtrapolatedGuess(3)(state(0.0), ctx)
    assert float(abs(got[1] - state(0.0)[1])) < 1e-13
    assert float(abs(got[0] - state(0.6)[0])) < 1e-13
    # copies of one state (no past yet): that state
    same = tuple((node, state(0.0)) for node in (-1.0, -0.4, 0.0))
    ctx = StepTransformContext(
        t=0.0, dt=1.0, variables=None, pde=None, c=0.6, past=same
    )
    assert float(xp.abs(ExtrapolatedGuess(3)(None, ctx) - state(0.0)).max()) < 1e-13


@pytest.mark.parametrize("variant", ["load", "chord"])
def test_kept_linearisations_and_extrapolated_starts_reach_the_same_states(variant):
    """The load in the form, or chord steps from an extrapolation: the same states."""
    velocity, pressure = _spaces(_grid((4, 4)))
    solver = _block_solver(velocity, pressure, "cahouet_chabat")
    chord = dataclasses.replace(
        solver, chord_steps=5, forcing="constant", eta_max=1e-2, max_iter=20
    )

    def run(solver, guess=None, separate=True):
        scheme = TimeDiscreteFEschemeMultiSpace(
            NavierStokesWeakForm(dim=2, viscosity=xp.asarray(1e-2)),
            [velocity, pressure],
            build_implicit_euler_tableau(),
            0.02,
            dirichlet_factory=_channel,
            mass_weights=WEIGHTS,
            solver=solver,
        )
        scheme.SEPARATE_LOAD = separate
        scheme.stage_initial_guess = guess
        start = xp.zeros_like(scheme.variables.dofsl)
        return scheme.solve(start, 0.0, 4, no_tqdm=True, observe=_converged)

    reference, ok = run(solver)
    assert bool(ok.all())
    if variant == "load":
        dofs, ok = run(solver, separate=False)
    else:
        dofs, ok = run(chord, ExtrapolatedGuess(3))
    assert bool(ok.all())
    assert float(xp.abs(dofs - reference).max()) < 1e-6


def _converged(record):
    return xp.stack([r.converged for r in record.reports]).all()


def _quads(n=2):
    """A ``2n x n`` mesh of quadrilaterals as an unstructured mesh, sides labelled."""
    nx, ny = 2 * n, n
    nodes = np.array(
        [[i / nx, j / ny] for i in range(nx + 1) for j in range(ny + 1)], float
    )
    cells = np.array(
        [
            [(i + a) * (ny + 1) + j + b for a in range(2) for b in range(2)]
            for i in range(nx)
            for j in range(ny)
        ]
    )
    mesh = UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=UnitSquareTensorized(dim=2, order=4), order=1
    )
    return mesh


def _label(mesh):
    for name, axis, value in (("west", 0, 0.0), ("south", 1, 0.0), ("north", 1, 1.0)):
        mesh.label_boundary(name, lambda p, a=axis, v=value: np.abs(p[:, a] - v) < 1e-9)
    return mesh


@pytest.mark.parametrize("freeze, linear_updates", [(False, False), (True, True)])
def test_fas_solves_the_stage_of_the_time_loop(freeze, linear_updates):
    """Nested unstructured Q2/Q1 levels, Vanka stars set up inside the solve or kept.

    ``linear_updates``: the Jacobian between the colours, and a coarse chord.
    """
    levels = unstructured_mesh_hierarchy(_quads(), 2)
    tableau = build_implicit_euler_tableau()

    def scheme_on(mesh, solver):
        return TimeDiscreteFEschemeMultiSpace(
            NavierStokesWeakForm(dim=2, viscosity=xp.asarray(1e-2)),
            _spaces(_label(mesh), UnstructuredNodalDofMap),
            tableau,
            0.02,
            dirichlet_factory=_channel,
            mass_weights=WEIGHTS,
            solver=solver,
        )

    hierarchy = build_hierarchy_nested(
        lambda mesh: scheme_on(mesh, NewtonSolver()).stage_probe(),
        levels,
        coarse_blocks="rediscretised",
    )
    template = MG(
        hierarchy,
        Schwarz(
            patches=vanka_star_patches, nonlinear=True, linear_updates=linear_updates
        ),
        nu_pre=1,
        nu_post=1,
        fas=True,
        setup=False,
        coarse_solver="chord"
        if linear_updates
        else NewtonSolver(max_iter=10, tol=1e-12),
    )
    start = xp.zeros(hierarchy.finest.n_dofs)
    if freeze:
        with pytest.raises(ValueError):
            template.on_model(hierarchy.finest.scheme)
        template = template.on_scheme(hierarchy.finest.scheme, start)
    solver = FASSolver(template, tol=1e-10, max_cycles=40, freeze=freeze)
    fas = scheme_on(levels.finest, solver)
    got, cycles = fas.solve(start, 0.0, 1, no_tqdm=True, observe=_cycles)
    assert int(cycles[0]) <= 15
    # the (only) stage of this step from rest is the probe's own equation
    stage = fas.stage_probe()
    residual = type(stage)._make_assembly_fn()(stage, got)
    assert float(xp.linalg.norm(residual)) < 1e-9
    assert float(xp.abs(got).max()) > 0.1


def _cycles(record):
    return sum(r.n_iter for r in record.reports)
