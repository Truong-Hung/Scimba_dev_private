"""DG limiters (``PositivityLimiter``), the ``limiter=`` option, ``Transmissive``.

Tiny meshes (3 cells per side), P1/P2 Taylor bases, a handful of steps: every
property tested is local to a cell or a branch of the code.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.finite_volume.hyperbolic import EulerHLLCFlux
from scimba_jax.linear_approximation.galerkin.dg.flux import HyperbolicFluxDG
from scimba_jax.linear_approximation.galerkin.dg.limiters import (
    ComponentConstraint,
    ConcaveConstraint,
    PositivityLimiter,
    _quadratic_crossing,
)
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    ExplicitTimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    EulerPressure,
    EulerWeakForm,
    euler_conserved,
    euler_positivity_limiter,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Transmissive,
)
from scimba_jax.time_discrete.butcher_tableau import build_ssprk3_tableau
from scimba_jax.utils.scimba_pytree import ScimbaPytree

GAMMA = 1.4
EPS = 1e-13


def euler_space(dim, order, n_cells=3):
    mesh = cartesian_mesh([n_cells] * dim, quad_order=order + 2)
    out_dim = dim + 2

    def local_basis(y, i, mesh):
        return local_taylor_basis(y, i, mesh, order=order, out_dim=out_dim)

    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=local_basis,
        basis_type="vec",
    )
    return VariablesDG(basis=basis, nb_variables=out_dim)


def random_state(variables, seed, amplitude):
    """Admissible means (fluid at rest, rho = 1, E = 3), random higher modes."""
    rng = np.random.default_rng(seed)
    dofs = amplitude * rng.normal(size=variables.dofsl.shape)
    dofs[:, 0, :] = 0.0
    dofs[:, 0, 0] = 1.0
    dofs[:, 0, -1] = 3.0
    return scimba.xp.asarray(dofs)


CASES = [(1, 1), (1, 2), (2, 1), (2, 2)]


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}d-p{c[1]}")
def prepared(request):
    dim, order = request.param
    variables = euler_space(dim, order)
    return variables, euler_positivity_limiter(GAMMA, eps=EPS).prepare(variables)


def test_admissible_state_is_unchanged(prepared):
    variables, limiter = prepared
    dofs = random_state(variables, 0, 0.02)
    assert float(scimba.xp.min(limiter.thetas(dofs))) == 1.0
    assert bool(scimba.xp.all(limiter(dofs, None) == dofs))  # bit for bit


def test_negative_point_values_are_lifted_and_means_kept(prepared):
    variables, limiter = prepared
    dofs = random_state(variables, 1, 3.0)
    before = limiter.point_values(dofs)
    assert float(scimba.xp.min(before[..., 0])) < 0.0
    out = limiter(dofs, None)
    values = limiter.point_values(out)
    # Round-off of the state rebuilt from the scaled DOFs: ~1e-15 |u| (E ~ 3).
    floor = EPS - 1e-14
    assert float(scimba.xp.min(values[..., 0])) >= floor
    assert float(scimba.xp.min(EulerPressure(GAMMA)(values))) >= floor
    gap = scimba.xp.max(
        scimba.xp.abs(limiter.cell_means(out) - limiter.cell_means(dofs))
    )
    assert float(gap) < 1e-14  # measured <= 9e-16


def test_vmap_equals_the_loop_and_new_values_do_not_recompile(prepared):
    variables, limiter = prepared
    states = scimba.xp.stack([random_state(variables, s, 3.0) for s in (2, 3)])
    batched = scimba.vmap(lambda d: limiter(d, None))(states)
    for k in range(2):
        assert (
            float(scimba.xp.max(scimba.xp.abs(batched[k] - limiter(states[k], None))))
            < 1e-15
        )
    jitted = scimba.jit(lambda lim, d: lim(d, None))
    jitted(limiter, states[0])
    jitted(limiter, states[1])
    jitted(euler_positivity_limiter(GAMMA, eps=EPS).prepare(variables), states[0])
    assert jitted._cache_size() == 1


def test_closed_form_pressure_equals_the_bisection(prepared):
    """The quadratic root of rho (p - eps) against a 60-step bisection."""
    variables, limiter = prepared
    bisection = PositivityLimiter(
        [ComponentConstraint(0), ConcaveConstraint(EulerPressure(GAMMA))],
        eps=EPS,
        n_bisection=60,
    ).prepare(variables)
    dofs = random_state(variables, 4, 3.0)
    gap = scimba.xp.max(scimba.xp.abs(limiter.thetas(dofs) - bisection.thetas(dofs)))
    # The root is stepped back by 1e-10 (relative); measured <= 1.0e-10.
    assert float(gap) < 2e-10
    assert float(scimba.xp.min(limiter.thetas(dofs))) < 0.9  # the search ran


def test_closed_form_falls_back_where_its_check_fails():
    """A point of negative density: the root sits at rho = 0 and fails its check."""
    pressure = euler_positivity_limiter(GAMMA).constraints[1]
    mean = scimba.xp.asarray([[1.0, 0.0, 2.5]])
    current = scimba.xp.asarray([[[1.0, 0.0, -1.0], [-1.0, 0.0, 2.5]]])
    eps = scimba.xp.asarray([EPS])
    t, ok = _quadratic_crossing(pressure, mean, current, eps)
    assert bool(ok[0, 0]) and not bool(ok[0, 1])
    assert abs(float(t[0, 0]) - 1.0 / 1.4) < 1e-9  # p = 1 - 1.4 t, linear here


def test_mean_of_a_taylor_basis_is_not_mode_zero():
    """P2 Taylor: x^2 has a nonzero mean, which the limiter reads."""
    variables = euler_space(1, 2, n_cells=2)
    limiter = PositivityLimiter([ComponentConstraint(0)]).prepare(variables)
    dofs = np.zeros(variables.dofsl.shape)
    dofs[:, 0, 0] = 1.0
    dofs[:, 2, 0] = 1.0
    means = np.asarray(limiter.cell_means(scimba.xp.asarray(dofs)))[:, 0]
    assert np.all(np.abs(means - 1.0) > 1e-3)


def test_inadmissible_mean_gives_the_mean_and_no_nan():
    variables = euler_space(1, 1, n_cells=2)
    limiter = euler_positivity_limiter(GAMMA).prepare(variables)
    dofs = np.zeros(variables.dofsl.shape)
    dofs[:, 0, 0] = 1.0
    dofs[:, 1, 0] = 0.5
    dofs[:, 1, 1] = 0.5  # the pressure varies, below its (negative) mean somewhere
    dofs[:, 0, -1] = -1.0  # negative mean pressure
    out = np.asarray(limiter(scimba.xp.asarray(dofs), None))
    assert np.all(np.isfinite(out))
    assert np.all(out[:, 1, :] == 0.0)  # theta = 0: the cell mean


# ── The limiter= option of the DG time schemes ──────────────────────────────


def _euler_scheme(variables, dt=0.01, **options):
    dim = variables.mesh.dim
    return ExplicitTimeDiscreteDGscheme(
        spatial_weak_form_factory=EulerWeakForm(dim=dim, gamma=GAMMA),
        variables=variables,
        flux=HyperbolicFluxDG(EulerHLLCFlux(GAMMA), EulerPDE(dim=dim, gamma=GAMMA)),
        butcher_tableau=build_ssprk3_tableau(),
        dt=dt,
        **options,
    )


def _sod(x):
    inside = x[0] < 0.5
    left = euler_conserved(1.0, scimba.xp.zeros(1), 1.0, GAMMA)
    right = euler_conserved(0.125, scimba.xp.zeros(1), 0.1, GAMMA)
    return scimba.xp.where(inside, left, right)


class _Shift:
    """A user stage transform (value-equal), to check the composition order."""

    def __init__(self, amount):
        self.amount = amount

    def __call__(self, dofsl, ctx):
        return dofsl.at[:, 0, -1].add(self.amount)

    def __eq__(self, other):
        return isinstance(other, _Shift) and other.amount == self.amount

    def __hash__(self):
        return hash(self.amount)


class _Composed(ScimbaPytree):
    """A pytree hook: the prepared limiter inside carries arrays (children)."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def __call__(self, dofsl, ctx):
        return self.second(self.first(dofsl, ctx), ctx)


def test_limiter_option_equals_the_stage_transforms_by_hand():
    variables = euler_space(1, 1, n_cells=7)
    limiter = euler_positivity_limiter(GAMMA).prepare(variables)
    sugar = _euler_scheme(
        variables, limiter=limiter, boundary_conditions={"boundary": Dirichlet(_sod)}
    )
    initial = sugar.initialize(_sod)
    # The L2 projection of the jump has negative densities: limited at t0.
    assert float(scimba.xp.min(limiter.thetas(initial))) < 1.0
    out_sugar, _ = sugar.solve(initial, t0=0.0, nt=3, keep_history=False, no_tqdm=True)

    by_hand = _euler_scheme(
        variables,
        stage_transforms={1: limiter, 2: limiter, 3: limiter},
        dirichlet=_sod,
    )
    out_hand, _ = by_hand.solve(
        limiter(initial, None), t0=0.0, nt=3, keep_history=False, no_tqdm=True
    )
    assert float(scimba.xp.max(scimba.xp.abs(out_sugar - out_hand))) < 1e-14


def test_user_transform_runs_before_the_limiter():
    variables = euler_space(1, 1, n_cells=7)
    limiter = euler_positivity_limiter(GAMMA).prepare(variables)
    shift = _Shift(-50.0)  # makes every pressure negative before the limiter
    sugar = _euler_scheme(
        variables, limiter=limiter, stage_transforms={-1: shift}, dirichlet=_sod
    )
    initial = limiter(sugar.initialize(_sod), None)
    out, _ = sugar.solve(initial, t0=0.0, nt=1, keep_history=False, no_tqdm=True)
    composed = _euler_scheme(
        variables,
        stage_transforms={1: limiter, 2: limiter, 3: _Composed(shift, limiter)},
        dirichlet=_sod,
    )
    ref, _ = composed.solve(initial, t0=0.0, nt=1, keep_history=False, no_tqdm=True)
    assert float(scimba.xp.max(scimba.xp.abs(out - ref))) < 1e-14


def test_scheme_prepares_the_limiter_before_the_loop():
    variables = euler_space(1, 1, n_cells=7)
    scheme = _euler_scheme(
        variables, limiter=euler_positivity_limiter(GAMMA), dirichlet=_sod
    )
    assert not scheme.limiter.prepared
    initial = scheme.initialize(_sod)
    out, _ = scheme.solve(initial, t0=0.0, nt=2, keep_history=False, no_tqdm=True)
    assert scheme.limiter.prepared
    assert bool(scimba.xp.all(scimba.xp.isfinite(out)))


# ── Transmissive (zero-gradient) boundary ───────────────────────────────────


def _transmissive_scheme(n_cells, dim=1, dt=0.01):
    variables = euler_space(dim, 1, n_cells=n_cells)
    return _euler_scheme(
        variables, dt=dt, boundary_conditions={"boundary": Transmissive()}
    )


def test_constant_state_stays_constant_with_outflow_boundaries():
    """A uniform flow crossing the box (2D, Q1): unchanged to round-off."""
    scheme = _transmissive_scheme(3, dim=2)
    state = euler_conserved(1.0, scimba.xp.asarray([0.7, -0.4]), 1.0, GAMMA)
    initial = scheme.initialize(lambda x: state)
    out, _ = scheme.solve(initial, t0=0.0, nt=3, keep_history=False, no_tqdm=True)
    assert float(scimba.xp.max(scimba.xp.abs(out - initial))) < 1e-13


def test_a_density_pulse_leaves_without_reflection():
    """1D advected density bump (u = 1, p = 1 uniform: a pure contact wave).

    After it has left [0, 1], the state is the uniform background up to the
    scheme's dissipation; a reflecting or a Dirichlet-at-the-wrong-state
    boundary would leave a wave of the pulse's size behind.
    """
    n_cells, dt = 20, 0.01

    def pulse(x):
        bump = 0.5 * scimba.xp.exp(-(((x[0] - 0.7) / 0.08) ** 2))
        return euler_conserved(1.0 + bump, scimba.xp.ones(1), 1.0, GAMMA)

    scheme = _transmissive_scheme(n_cells, dt=dt)
    initial = scheme.initialize(pulse)
    out, _ = scheme.solve(initial, t0=0.0, nt=60, keep_history=False, no_tqdm=True)
    rho = np.asarray(out[:, 0, 0])
    # Measured max |rho - 1| ~ 1e-3 (bump amplitude 0.5).
    assert np.max(np.abs(rho - 1.0)) < 2e-2
    assert scheme.boundary_conditions["boundary"] == Transmissive()
