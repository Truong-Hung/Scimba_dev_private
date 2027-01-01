"""Interface check of the spline H1 space: the Lagrange API, only the space changes.

Each case is the Lagrange unit test named in its docstring with the
``VariablesFE`` built by ``spline_derham_space(mesh, "h1", p)`` (B-splines of
maximal smoothness, ``BSplineDofMap``) instead of ``local_lagrange_basis``:
the weak forms, boundary conditions, schemes and solvers are the same
objects. One refinement each, small sizes (unit tests, not convergence
studies; the examples next to the Lagrange ones show the solves at size).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Nitsche,
    Robin,
)

jax.config.update("jax_enable_x64", True)
xp = scimba.xp


def _spline_space(n: int, p: int = 2, out_dim: int = 1):
    mesh = cartesian_mesh((n, n), quad_order=p + 2)
    return spline_derham_space(mesh, "h1", p), mesh


def _max_error(scheme, mesh, exact):
    _, x = mesh.evaluate_mesh_weights_points()
    u_h = np.asarray(scheme.variables.evaluate_quad(x)).reshape(-1)
    u_ex = np.asarray(scimba.vmap(scimba.vmap(exact))(x)).reshape(-1)
    return float(np.max(np.abs(u_h - u_ex)))


# -- 4. face terms: Robin and Nitsche ------------------------------------------------

ALPHA, BETA = 0.5, 3.0


def _u_quadratic(x):
    return xp.reshape(x[..., 0] ** 2 + 0.5 * x[..., 1] + 1.0, (1,))


def _g_east(x):
    return ALPHA * 2.0 * x[..., 0:1] + BETA * _u_quadratic(x)


def _minus_two(x):
    return xp.reshape(-2.0 + 0.0 * x[..., 0], ())


def test_robin_and_strong_dirichlet_reproduce_a_quadratic():
    """``test_robin_one_convention.test_fem_robin_with_the_same_coefficients_
    recovers_the_solution`` (3 x 3 Q2) on 3 x 3 quadratic B-splines: the
    exact solution is in the space, Dirichlet by trace collocation on three
    sides and Robin on ``x = 1`` (measured 3e-14)."""
    space, mesh = _spline_space(3)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_minus_two))
    for side in ("west", "south", "north"):
        model.add_boundary_condition(side, Dirichlet(_u_quadratic))
    model.add_boundary_condition("east", Robin(BETA, _g_east, alpha=ALPHA))
    scheme = EllipticFEscheme.solve(
        EllipticFEscheme(model, space), solver=LinearSolve()
    )
    assert _max_error(scheme, mesh, _u_quadratic) < 1e-10


def test_nitsche_on_every_side_reproduces_a_quadratic():
    """``test_nitsche_anisotropic`` (Q1, all four sides by Nitsche) with the
    quadratic solution: in the spline space, so exact (measured 1e-13)."""
    space, mesh = _spline_space(3)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_minus_two))
    model.add_boundary_condition("boundary", Nitsche(_u_quadratic, sigma=20.0))
    scheme = EllipticFEscheme.solve(
        EllipticFEscheme(model, space), solver=LinearSolve()
    )
    assert _max_error(scheme, mesh, _u_quadratic) < 1e-10


# -- 5. vector H1 unknown: linear elasticity ------------------------------------------


def test_elasticity_cantilever_on_cubic_vector_splines_is_exact():
    """``test_linear_elasticity_fem`` (the Timoshenko-Goodier cantilever, a
    cubic, Q3 on 2 x 1 cells) solved on cubic C^2 vector B-splines (a
    ``"field"`` basis, ``spline_derham_space(..., out_dim=2)``): the cubic
    is in the space, so the solve is exact (measured 1e-11 relative)."""
    from test_jax.linear_approximation import test_linear_elasticity_fem as lagrange

    mesh = lagrange._scheme(3).variables.mesh  # the same beam, 2 x 1 cells
    space = spline_derham_space(mesh, "h1", 3, out_dim=2)
    scheme = EllipticFEscheme(lagrange._Cantilever(), space)
    scheme = EllipticFEscheme.solve(scheme, solver=LinearSolve())
    _, x = mesh.evaluate_mesh_weights_points()
    u_h = np.asarray(scheme.variables.evaluate_quad(x)).reshape(-1, 2)
    u_ex = np.asarray(scimba.vmap(scimba.vmap(lagrange.u_exact))(x)).reshape(-1, 2)
    assert np.abs(u_h - u_ex).max() < 1e-8 * np.abs(u_ex).max()


# -- 2. nonlinear Poisson with a cubic reaction, non-homogeneous Dirichlet -----------


def test_newton_on_a_cubic_reaction_with_lifted_dirichlet():
    """``test_multigrid._nonlinear_scheme`` (``NLEllipticWeakForm``, Newton
    from zero) with ``-Lap u + u^3 = f`` and ``u = g != 0`` on the boundary,
    imposed on the spline DOFs by trace collocation (the boundary DOFs are
    not point values): the quadratic solution is in the space, Newton
    converges to it (measured 2e-14 in 5 iterations)."""
    from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
        NLEllipticWeakForm,
    )

    def f(x):
        return -2.0 + _u_quadratic(x)[0] ** 3

    space, mesh = _spline_space(3)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        NLEllipticWeakForm(
            dim=2,
            A=lambda x, u: xp.eye(2),
            c=lambda x, u: u[0] ** 2,
            f=f,
        ),
    )
    model.add_boundary_condition("boundary", Dirichlet(_u_quadratic))
    scheme = EllipticFEscheme.solve(
        EllipticFEscheme(model, space), max_iter=20, tol=1e-12
    )
    assert _max_error(scheme, mesh, _u_quadratic) < 1e-10


# -- 6. gradient w.r.t. a coefficient, vmap over coefficients --------------------------


def _thermal_spline(n):
    from test_jax.linear_approximation import test_per_solve_preconditioners as lagrange

    space, _ = _spline_space(n)
    return lambda _shared, mu: lagrange._thermal(space, mu)


def test_vmap_over_coefficients_equals_the_loop_without_recompiling():
    """``test_per_solve_preconditioners.test_per_mu_multigrid_vmap_equals_loop_
    and_does_not_recompile`` (Q1, a per-member V-cycle) on quadratic splines,
    6 x 6 cells, the V-cycle on the spline hierarchy (3 x 3 coarse, Galerkin)."""
    if scimba.get_backend() != "jax":
        pytest.skip("compilations are counted on JAX")
    from test_jax.linear_approximation import test_per_solve_preconditioners as lagrange

    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    build = _thermal_spline(6)
    hierarchy = build_hierarchy_structured(
        lambda n: (
            build(None, lagrange.MUS[0])
            if n[0] == 6
            else _thermal_spline(3)(None, lagrange.MUS[0])
        ),
        (6, 6),
        2,
        coarse_blocks="galerkin",
    )
    solver = LinearKrylov(
        tol=1e-11, preconditioner=per_solve(MG(hierarchy, setup=False))
    )

    @scimba.jit
    def batch(mus):
        return EllipticFEscheme.solve_pure_batch(build, None, mus, solver=solver)

    dofs, report = batch(lagrange.MUS)
    for b, mu in enumerate(lagrange.MUS):
        one, single = EllipticFEscheme.solve_pure(build(None, mu), solver=solver)
        np.testing.assert_allclose(
            np.asarray(dofs[b]).reshape(-1), np.asarray(one).reshape(-1), rtol=1e-11
        )
        assert int(np.asarray(report.n_linear)[b]) == int(single.n_linear)
    assert int(np.asarray(report.n_linear).max()) < 20
    others = xp.asarray([[3.0, 0.2, 7.0], [0.5, 50.0, 1.0], [2.0, 2.0, 2.0]])
    (_, fresh), count = lagrange._compilations(lambda: batch(others))
    assert count == 0, f"{count} compilations for new parameter values"
    assert bool(np.all(np.asarray(fresh.converged)))


def test_gradient_through_the_spline_solve_matches_finite_differences():
    """``d/d mu`` of the mean of the solution, through ``solve_pure`` (its
    adjoint), against a central difference (measured 1e-9 relative)."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

    build = _thermal_spline(4)
    solver = LinearKrylov(tol=1e-13)

    def mean(mu):
        dofs, _ = EllipticFEscheme.solve_pure(build(None, mu), solver=solver)
        return xp.mean(dofs)

    mu = xp.asarray([1.0, 0.3, 4.0])
    grad = np.asarray(scimba.jit(scimba.grad(mean))(mu))
    step = 1e-5
    fd = np.array(
        [
            (
                float(mean(scimba.at(mu)[k].add(step)))
                - float(mean(scimba.at(mu)[k].add(-step)))
            )
            / (2 * step)
            for k in range(3)
        ]
    )
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


# -- 1. heat equation, time-dependent Dirichlet, explicit and implicit ----------------


def _u_heat(t):
    return lambda x: xp.reshape(
        x[..., 0] ** 2 + 0.5 * x[..., 1] + t * (x[0] + x[1]), (1,)
    )


def _f_heat(x):
    return xp.reshape(x[0] + x[1] - 2.0, ())


@pytest.mark.parametrize("tableau", ["implicit_euler", "rk4"])
def test_heat_with_a_moving_dirichlet_datum(tableau):
    """``test_time_discrete_fe_container`` (``dirichlet_factory``, the datum
    re-imposed at every stage time, ``initialize`` by constrained projection)
    on 4 x 4 quadratic splines. The solution is in the space and linear in
    ``t``: implicit Euler and RK4 are exact (measured 1e-12). Every stage
    solve (the mass for RK4, ``M + dt K`` for implicit Euler) is
    preconditioned by the exact fast diagonalisation of its Kronecker
    operator: one Krylov iteration per stage."""
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
        stage_scheme,
    )
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.smoothers import (
        FastDiagonalisationPreconditioner,
    )
    from scimba_jax.time_discrete.butcher_tableau import (
        build_implicit_euler_tableau,
        build_rk4_tableau,
    )

    space, mesh = _spline_space(4)
    form = LaplacianWeakForm(dim=2, f=_f_heat)
    dt, a_ii = (0.05, 1.0) if tableau == "implicit_euler" else (2e-3, 0.0)
    build = build_implicit_euler_tableau if a_ii else build_rk4_tableau
    reference = stage_scheme(form, space, a_ii, dt, dirichlet=_u_heat(0.0))
    solver = LinearKrylov(
        tol=1e-13, preconditioner=FastDiagonalisationPreconditioner(reference)
    )
    # the stage operator is a Kronecker sum: one preconditioned iteration
    _, report = EllipticFEscheme.solve_pure(reference, solver=solver)
    assert int(report.n_linear) <= 2
    scheme = TimeDiscreteFEscheme(
        form, space, build(), dt, dirichlet_factory=_u_heat, solver=solver
    )
    nt = 4
    dofs, _ = scheme.solve(scheme.initialize(_u_heat(0.0)), t0=0.0, nt=nt)
    scheme.variables.dofsl = dofs
    final = EllipticFEscheme(scheme._stage_model(form, None), scheme.variables)
    assert _max_error(final, mesh, _u_heat(nt * dt)) < 1e-9


# -- 3. saddle point: Stokes on the spline Taylor-Hood pair ---------------------------


def _stokes_spline(n, f):
    """``(S^{3,1})^2 x S^{2,1}`` (isogeometric Taylor-Hood, Bressan-Sangalli:
    the velocity one degree up at the same regularity) on ``n x n`` cells."""
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
        EllipticSaddleScheme,
    )
    from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
        StokesWeakForm,
    )

    mesh = cartesian_mesh((n, n), quad_order=5)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", StokesWeakForm(dim=2, f=f))
    model.add_boundary_condition("0/boundary", Dirichlet(lambda x: xp.zeros(2)))
    velocity = spline_derham_space(mesh, "h1", 3, regularity=1, out_dim=2)
    pressure = spline_derham_space(mesh, "h1", 2)
    return EllipticSaddleScheme(model, [velocity, pressure]), mesh


def test_spline_taylor_hood_is_inf_sup_stable():
    """The inf-sup constant of ``(S^{3,1})^2 x S^{2,1}`` with the velocity
    held on the whole boundary: ``lambda(M_p^-1 S)``, ``S = B A^-1 B^T`` on
    the free velocities (dense, 4 x 4 cells). Measured: the
    constants as only kernel, ``lambda_2`` = 0.214 at 8 x 8 and 0.208 at
    16 x 16, as Q2/Q1 (0.214, 0.207). The maximal-smoothness pair
    ``(S^{2,1})^2 x S^{1,0}`` is NOT stable: a second kernel mode peaked at
    the corners and ``lambda_3`` = 0.143, 0.071, 0.028 at 4, 8, 16 cells
    (spline plan, general API gaps)."""
    import scipy.linalg

    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        assemble_level_operator,
        level_from_scheme,
    )
    from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
        MassWeakForm,
    )

    betas = []
    for n in (4,):
        scheme, mesh = _stokes_spline(n, lambda x: xp.zeros(2))
        zeros = scheme._initial_dofs()
        jac = np.asarray(
            scimba.jacfwd(lambda d: type(scheme)._assembly_scheme_pure(scheme, d))(
                zeros
            )
        )
        n_u = int(scheme._dof_sizes[0])
        # the velocity DOFs not held by the Dirichlet condition (identity rows)
        a = jac[:n_u, :n_u]
        held = np.all(np.abs(a - np.eye(n_u)) < 1e-14, axis=1)
        free = ~held
        b = jac[n_u:, :n_u][:, free]
        schur = b @ np.linalg.solve(a[np.ix_(free, free)], b.T)
        mass_scheme = EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)),
            spline_derham_space(mesh, "h1", 2),
        )
        mass = np.asarray(assemble_level_operator(level_from_scheme(mass_scheme)))
        values = scipy.linalg.eigh(0.5 * (schur + schur.T), mass, eigvals_only=True)
        assert abs(values[0]) < 1e-10 * values[-1]  # the constants
        betas.append(float(np.sqrt(values[1])))
    # measured about 0.46 (lambda_2 = 0.214 at 8 x 8, 0.208 at 16 x 16)
    assert betas[0] > 0.4, betas


def test_stokes_block_schur_with_a_spline_velocity_multigrid():
    """``test_block_schur_spaces.test_preconditioned_stokes_iterations_are_flat_in_h``
    (block diagonal, MINRES, a velocity V-cycle and the pressure mass) on the
    spline Taylor-Hood pair at 8 x 8 cells; the velocity cycle runs on the
    vector spline hierarchy (Galerkin coarse level), the pressure mass is
    inverted by fast diagonalisation. Measured 45 MINRES iterations (34 at
    4 x 4; 46, 52, 55 at 8, 16, 32 cells in
    ``solve_stokes_splines_block_schur_2d.py``, where flatness in h is shown:
    a second size here would double the test's time)."""
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
        EllipticSaddleScheme,
    )
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schur import (
        BlockSchurPreconditioner,
        FastDiagonalisationInverse,
        MultigridInverse,
        ScaledInverse,
    )
    from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
        MassWeakForm,
    )
    from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
        VectorLaplacianWeakForm,
    )

    def velocity_scheme(n_cells):
        model = AbstractPhysicalWeakModel.from_weak_form(
            VectorLaplacianWeakForm(dim=2), dirichlet=lambda x: xp.zeros(2)
        )
        mesh = cartesian_mesh(tuple(int(n) for n in n_cells), quad_order=5)
        space = spline_derham_space(mesh, "h1", 3, regularity=1, out_dim=2)
        return EllipticFEscheme(model, space)

    counts = []
    for n in (8,):
        scheme, mesh = _stokes_spline(n, lambda x: xp.array([x[1], -x[0]]))
        mg = MG(
            build_hierarchy_structured(
                velocity_scheme, (n, n), 2, coarse_blocks="galerkin"
            ),
            DampedJacobiSmoother(omega=2.0 / 3.0),
        )
        zeros = scheme._initial_dofs()
        velocity = MultigridInverse.frozen_component(mg, scheme, zeros, 0)
        mass = FastDiagonalisationInverse(
            EllipticFEscheme(
                AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)),
                spline_derham_space(mesh, "h1", 2),
            )
        )
        pc = BlockSchurPreconditioner(
            sweep=[0, 1],
            inverses={0: velocity, 1: ScaledInverse(mass, 1.0)},
            mode="jacobi",
        )
        solver = LinearKrylov(
            tol=1e-8, cg_solver="minres", preconditioner=pc, max_iter_linear=500
        )
        _, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
        assert bool(report.converged)
        counts.append(int(report.n_linear))
    assert counts[0] <= 55, counts
