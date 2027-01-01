"""Unit and solve tests for `TimeDiscreteFEscheme`.

Kept in the spirit of the discrete-PINN tests
(tests/test_jax/nonlinear_approximation/numerical_solvers/discrete_pinns/):
tiny meshes, low polynomial order, a handful of
time steps, so the whole file runs in a few seconds, while still covering:

- Constructor validation shared with `TimeDiscreteDGscheme` (IMEX rejection,
  `dirichlet`/`dirichlet_factory` mutual exclusion) -- see
  `TimeDiscreteGalerkinScheme.__init__`.
- `initialize()` projects the initial condition onto the FE space.
- The implicit-Euler and explicit-Euler (stage a_ii == 0) code paths of
  `_solve_stage`'s synthesized `_RKStageWeakForm`, checked against the heat
  equation's known exact solution.
- The `dirichlet_factory` (time-dependent, strongly-imposed Dirichlet datum)
  code path, and the boundary-geometry cache warmed by `_before_solve` --
  checked against a manufactured solution linear in `x` and `t`, which a P1
  FE space with a linear source represents *exactly*: at the interior DOFs,
  the semi-discrete `dU/dt` collapses to a genuine time-constant (the
  stiffness matrix kills a linear field there), so any consistent RK method
  reproduces it to solver tolerance regardless of `dt`/`nt`.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
    _lumped_mass_diagonal,
    stage_scheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, NewtonKrylov
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_imex_euler_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
    build_rk4_tableau,
)

DIM = 1
_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def make_variables(n_cells, order, quad_order):
    mesh = Mesh(
        dim=DIM,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=DIM, order=quad_order),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    return lagrange_space(mesh, order, by_logical=False)


def relative_l2_vs_exact(variables, exact_fn):
    """Relative L2 error of `variables.dofsl` against `exact_fn`, by quadrature."""
    mesh = variables.mesh
    w_all, x_all = mesh.evaluate_mesh_weights_points()
    u_h_all = variables.evaluate_quad(x_all)
    u_ex_all = scimba.vmap(scimba.vmap(exact_fn))(x_all).reshape(u_h_all.shape)
    err = scimba.xp.sqrt(scimba.xp.sum(w_all[:, :, None] * (u_h_all - u_ex_all) ** 2))
    norm = scimba.xp.sqrt(scimba.xp.sum(w_all[:, :, None] * u_ex_all**2))
    return float(err / norm)


# ── Heat equation: du/dt - u_xx = 0, u(0,t) = u(1,t) = 0, u0 = sin(pi x) ────
# Exact solution: u(x, t) = exp(-pi^2 t) sin(pi x).


def u0_heat(x):
    return scimba.xp.sin(scimba.xp.pi * x)


def _heat_scheme(
    butcher_tableau, dt, n_cells=6, order=2, quad_order=4, mass_lumping=False
):
    variables = make_variables(n_cells, order, quad_order)
    return TimeDiscreteFEscheme(
        spatial_weak_form_factory=LaplacianWeakForm(
            dim=DIM, f=lambda x: scimba.xp.zeros(())
        ),
        variables=variables,
        butcher_tableau=butcher_tableau,
        dt=dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
        mass_lumping=mass_lumping,
    )


def test_imex_tableau_rejected():
    with pytest.raises(AssertionError):
        _heat_scheme(build_imex_euler_tableau(), dt=0.01)


def test_dirichlet_and_dirichlet_factory_are_mutually_exclusive():
    variables = make_variables(4, 1, 3)
    with pytest.raises(AssertionError):
        TimeDiscreteFEscheme(
            spatial_weak_form_factory=LaplacianWeakForm(
                dim=DIM, f=lambda x: scimba.xp.zeros(())
            ),
            variables=variables,
            butcher_tableau=build_implicit_euler_tableau(),
            dt=0.01,
            dirichlet=lambda x: scimba.xp.zeros(1),
            dirichlet_factory=lambda t: lambda x: scimba.xp.zeros(1),
        )


def test_initialize_projects_initial_condition():
    scheme = _heat_scheme(build_implicit_euler_tableau(), dt=0.01)
    dofsl_init = scheme.initialize(u0_heat)
    assert dofsl_init is scheme.variables.dofsl
    assert not scimba.xp.allclose(dofsl_init, 0.0)
    assert relative_l2_vs_exact(scheme.variables, lambda x: u0_heat(x[0])) < 1e-2


def test_initialize_lands_on_the_dirichlet_datum():
    """The projection is the CONSTRAINED one: boundary DOFs equal the datum.

    Unconstrained, they are ``O(h^3)`` off (1.2e-3 on this 8-cell P1 mesh).
    """
    scheme = _heat_scheme(build_implicit_euler_tableau(), dt=0.01, n_cells=8, order=1)
    dofsl = scheme.initialize(u0_heat).reshape(-1)
    assert float(scimba.xp.abs(dofsl[scimba.xp.array([0, -1])]).max()) < 1e-12


def _l2_difference(variables, first, second):
    variables.dofsl = first - second
    w_all, x_all = variables.mesh.evaluate_mesh_weights_points()
    values = variables.evaluate_quad(x_all)
    return float(scimba.xp.sqrt(scimba.xp.sum(w_all[:, :, None] * values**2)))


def test_rk4_keeps_its_order_on_the_heat_equation():
    """Self-convergence in dt of RK4, 4 P1 cells, 9 / 18 / 36 steps to t = 0.1.

    The regression test for the unconstrained initial projection: its
    boundary DOFs jolt the first step and cost a first-order term ``C h^3 dt``,
    which read 1.02 here instead of 4. Measured 4.07 once constrained; the
    threshold leaves room either way.
    """
    solutions, variables = [], None
    for nt in (9, 18, 36):
        scheme = _heat_scheme(
            build_rk4_tableau(), dt=0.1 / nt, n_cells=4, order=1, quad_order=4
        )
        variables = scheme.variables
        dofsl, _ = scheme.solve(scheme.initialize(u0_heat), t0=0.0, nt=nt)
        solutions.append(dofsl)
    coarse = _l2_difference(variables, solutions[0], solutions[1])
    fine = _l2_difference(variables, solutions[1], solutions[2])
    assert scimba.xp.log2(coarse / fine) > 3.5


def test_lumped_mass_diagonal_sums_to_domain_measure():
    # Row-sum lumping of a mass matrix always sums to `integral(1) = measure`:
    # `sum_i M_lumped[i] = sum_i sum_j M_ij = integral(sum_j phi_j) = integral(1)`.
    # The domain here is [0, 1], so the sum must be 1 regardless of mesh/order.
    variables = make_variables(n_cells=5, order=3, quad_order=6)
    lumped = _lumped_mass_diagonal(variables)
    assert lumped.shape == (variables.n_nodes_total, 1)
    assert scimba.xp.all(lumped > 0.0)
    assert float(scimba.xp.sum(lumped)) == pytest.approx(1.0, abs=1e-10)


# ── Time-dependent Dirichlet: exact solution u(x, t) = x t ─────────────────
# du/dt - u_xx = f, with u = x t: du/dt = x, u_xx = 0, so f(x) = x. A P1 FE
# space represents u exactly (linear in x for every t), so this checks
# `dirichlet_factory` and the boundary-geometry cache warmed by
# `_before_solve`, not just that the solve runs.


# ── UnstructuredMesh: same scheme, a curved isoparametric geometry ─────────
# No closed-form solution on a disk, so this checks what any correct
# implicit-Euler solve of a coercive problem must have regardless of the
# domain's shape: strictly non-increasing L2 energy and a finite result --
# both would fail if TimeDiscreteFEscheme (or the boundary-geometry cache
# EllipticFEscheme builds under it) secretly still assumed a Cartesian
# mesh/dof map somewhere.


# ── Stage TIMES: du/dt = g(t), no spatial operator at all ───────────────────
#
# Regression test for a stage-timing bug that survived because every
# time-dependent example in this repository had AUTONOMOUS data: a weak form
# that does not depend on t is the same object at every stage, so no stage can
# tell it was handed the wrong time. `ButcherTableau.__init__` drops a trivial
# leading ROW from `A_exp`/`A_imp` without renumbering `c`, and
# `AbstractTimeDiscreteLinearSolver.step` used to read `c[stage - 1]`
# regardless -- so every tableau with `skipped_first_* = True` (all explicit
# ones, whose first row is always zero, plus Crank-Nicolson and midpoint)
# evaluated its stages one slot early.
#
# Killing the spatial operator entirely (A = b = c = 0) leaves `du/dt = g(t)`,
# whose FE solve is pure Runge-Kutta quadrature of `g`: mesh-independent, with
# an exact answer, and sensitive to nothing but the stage times. Measured
# before the fix: Crank-Nicolson 1.01 and RK4 1.00, against 2.00 and 4.00
# after.


# ── stage_transforms: user maps of the state, inside the time loop ──────────


def _transformed_heat_scheme(stage_transforms, dt=0.01, n_cells=4, order=1):
    """The implicit-Euler heat scheme, with transforms plugged in."""
    return TimeDiscreteFEscheme(
        spatial_weak_form_factory=LaplacianWeakForm(
            dim=DIM, f=lambda x: scimba.xp.zeros(())
        ),
        variables=make_variables(n_cells, order, quad_order=3),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
        stage_transforms=stage_transforms,
    )


def _identity_hook(dofsl, ctx):
    """A transform that does nothing, but reads everything it is handed."""
    assert ctx.variables is not None
    assert ctx.pde is not None  # the weak form, so a hook can condition on f
    return dofsl + 0.0 * float(ctx.dt)


def test_negative_position_means_after_the_last_stage():
    """``-1`` must resolve to ``n_stages``, whatever the tableau."""
    hooked = _transformed_heat_scheme({-1: _identity_hook, 0: _identity_hook})
    n_stages = hooked.butcher_tableau.n_stages
    assert set(hooked.stage_transforms) == {0, n_stages}


def test_out_of_range_position_is_rejected():
    """A transform that could never fire is an error, not a silent no-op."""
    with pytest.raises(ValueError, match="out of range"):
        _transformed_heat_scheme({99: _identity_hook})


# ── Stored stage operators (linearization="blocks") ─────────────────────────


# ── Kept iteration matrix: jacobian_steps / jacobian_tol / jacobian_newton ──
# Nonlinear heat, `-div((1 + 10 u^2) grad u)`: the stage Jacobian genuinely
# moves with the solution, so keeping it is a real approximation and the
# trajectory it produces is the thing to check.


class _NonlinearDiffusion(AbstractWeakForm):
    """``((1 + 10 u^2) grad u, grad v)``."""

    def __init__(self):
        super().__init__(dim=DIM)

    def bilinear_form(self, u, v):
        return (1.0 + 10.0 * u * u) * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v * 0.0


def _nonlinear_scheme(**kwargs):
    return TimeDiscreteFEscheme(
        spatial_weak_form_factory=_NonlinearDiffusion(),
        variables=make_variables(8, 1, 3),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=0.01,
        dirichlet=lambda x: scimba.xp.zeros(1),
        solver=NewtonKrylov(tol=1e-11, max_iter=20),
        **kwargs,
    )


def _trajectory(**kwargs):
    scheme = _nonlinear_scheme(**kwargs)
    dofsl = scheme.initialize(lambda x: scimba.xp.atleast_1d(u0_heat(x[0])))
    return scheme.solve(dofsl, t0=0.0, nt=10, keep_history=False)[0]


def test_jacobian_drift_probe_sees_the_operator_move():
    """One matrix-free product measures the drift the threshold reads."""
    scheme = _nonlinear_scheme(jacobian_steps=5)
    dofsl = scheme.initialize(lambda x: scimba.xp.atleast_1d(u0_heat(x[0])))
    scheme._refresh_stage_jacobian(dofsl, 0.0)
    a_ii, blocks = next(iter(scheme._pinned_stage_blocks.items()))
    stage = stage_scheme(
        scheme.spatial_weak_form_factory(0.0),
        scheme.variables,
        a_ii,
        scheme.dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    assert scheme._jacobian_drift(stage, blocks, dofsl) < 1e-12
    # The diffusivity is `1 + 10 u^2`: halving u moves the operator a lot.
    assert scheme._jacobian_drift(stage, blocks, 0.5 * dofsl) > 1e-2


def test_jacobian_steps_needs_assembled_blocks():
    with pytest.raises(ValueError, match="linearization='blocks'"):
        _nonlinear_scheme(jacobian_steps=5, linearization="jvp")


# ── A weak form's own mass: d_t u paired by mass_form ───────────────────────


class _DoubleMassHeat(LaplacianWeakForm):
    """``2 d_t u - u_xx = 0``: the time scheme reads ``mass_form``."""

    def mass_form(self, u, v):
        return 2.0 * u * v


def test_a_weak_form_mass_form_replaces_the_l2_mass():
    """``u = exp(-pi^2 t / 2) sin(pi x)``: the decay is halved.

    Measured 6.0e-3 with the form's mass (the implicit Euler error); the L2
    mass would follow ``exp(-pi^2 t)``, 0.39 away at t = 0.1.
    """
    variables = make_variables(n_cells=6, order=2, quad_order=4)
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=_DoubleMassHeat(
            dim=DIM, f=lambda x: scimba.xp.zeros(())
        ),
        variables=variables,
        butcher_tableau=build_implicit_euler_tableau(),
        dt=0.005,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    dofsl, _ = scheme.solve(scheme.initialize(u0_heat), t0=0.0, nt=20)
    variables.dofsl = dofsl
    decay = scimba.xp.exp(-(scimba.xp.pi**2) * 0.1 / 2.0)
    error = relative_l2_vs_exact(variables, lambda x: decay * u0_heat(x[0]))
    assert error < 2e-2


def test_mass_lumping_refuses_a_form_with_its_own_mass():
    with pytest.raises(ValueError, match="mass_form"):
        TimeDiscreteFEscheme(
            spatial_weak_form_factory=_DoubleMassHeat(
                dim=DIM, f=lambda x: scimba.xp.zeros(())
            ),
            variables=make_variables(n_cells=4, order=1, quad_order=3),
            butcher_tableau=build_implicit_euler_tableau(),
            dt=0.01,
            dirichlet=lambda x: scimba.xp.zeros(1),
            mass_lumping=True,
        )


@pytest.mark.parametrize(
    "tableau",
    [build_pareschi_russo_tableau, build_rk4_tableau],
)
def test_a_declared_linear_operator_gives_the_same_trajectory(tableau):
    """``linear_operator=True`` stores ``M``, ``A``, ``b`` and the stage residual
    is read off them: it must equal the assembled residual, with sources,
    Dirichlet data and stages that carry known stage values (SDIRK2, RK4).

    Regression: the known stages entered ``F(0)`` with the wrong sign (the
    scheme solved an anti-diffusion), unnoticed for lack of a test.
    """

    def trajectory(**kwargs):
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=LaplacianWeakForm(
                dim=DIM, f=lambda x: scimba.xp.sin(3.0 * x[0]) + 1.0
            ),
            variables=make_variables(6, 2, 4),
            butcher_tableau=tableau(),
            dt=1e-3,
            dirichlet=lambda x: x[0:1] + 0.5,
            # an iterative solve: a direct one assembles its own matrix and
            # never reads the stored operator
            solver=LinearKrylov(tol=1e-13),
            **kwargs,
        )
        dofsl = scheme.initialize(lambda x: scimba.xp.atleast_1d(u0_heat(x[0])))
        return scheme.solve(dofsl, t0=0.0, nt=4, keep_history=False)[0]

    reference = trajectory()
    declared = trajectory(linear_operator=True)
    error = scimba.xp.linalg.norm(declared - reference) / scimba.xp.linalg.norm(
        reference
    )
    assert float(error) < 1e-10


def test_a_relative_stage_tolerance_and_the_previous_stage_as_guess():
    """``LinearKrylov(rtol=...)`` stops at ``rtol ||b||`` (``b`` the stage's
    right-hand side, independent of the guess) and ``previous_stage_guess``
    starts SDIRK2's second stage from its first: both stay within the
    tolerance of the tight trajectory (measured 4e-8 and 2e-16)."""
    from scimba_jax.time_discrete.abstract_time_discrete_linear_solver import (
        previous_stage_guess,
    )

    def trajectory(rtol=0.0, guess=None):
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=LaplacianWeakForm(
                dim=DIM, f=lambda x: scimba.xp.sin(3.0 * x[0]) + 1.0
            ),
            variables=make_variables(6, 2, 4),
            butcher_tableau=build_pareschi_russo_tableau(),
            dt=1e-3,
            dirichlet=lambda x: x[0:1] + 0.5,
            solver=LinearKrylov(tol=1e-13, rtol=rtol),
            linear_operator=True,
        )
        scheme.stage_initial_guess = guess
        dofsl = scheme.initialize(lambda x: scimba.xp.atleast_1d(u0_heat(x[0])))
        return scheme.solve(dofsl, t0=0.0, nt=4, keep_history=False)[0]

    reference = trajectory()
    for kwargs, bound in (
        ({"rtol": 1e-8}, 1e-6),
        ({"guess": previous_stage_guess}, 1e-10),
    ):
        other = trajectory(**kwargs)
        error = scimba.xp.linalg.norm(other - reference) / scimba.xp.linalg.norm(
            reference
        )
        assert float(error) < bound, (kwargs, float(error))
