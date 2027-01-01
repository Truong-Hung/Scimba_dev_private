r"""Linear transport with a reaction source (the former ``1d_linear_advection.py``).

``u_t + c u_x = a u + b u^2`` on ``(0, 1)``, ``c = 1``, ``u(t, 0) = u0``, steady
solution ``u(x) = a u0 / ((a + b u0) exp(-a x) - b u0)``. The PINN prior is
trained over ``(a, b, u0) in [0.5, 1] x [0.5, 1] x [0.1, 0.2]`` and frozen at
``(0.75, 0.75, 0.15)``. Every constant is the former example's.

``study="steady"``: 40 cells, from the discrete steady state to ``T = 0.5``;
the error at ``T`` is the drift. ``study="convergence"``: the former example's
spatial-order check, periodic domain, a genuinely unsteady exact solution
built by characteristics, 10 / 20 / 40 / 80 cells; the error at 80 cells and
the observed order.
"""

from __future__ import annotations

import functools

import scimba
from benchmark_utils import common, prior_cache
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.galerkin.dg.enriched_approach.enriched_basis import (  # noqa: E501
    make_variables,
)
from scimba_jax.linear_approximation.galerkin.dg.enriched_approach.well_balanced_enrichment import (  # noqa: E501
    make_prior_fn,
    relative_l2_errors,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import LocalLaxFriedrichsFlux
from scimba_jax.linear_approximation.galerkin.dg.periodic_dg_scheme import (
    PeriodicEllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.classical_weakform.advection_reaction_weak_form import (  # noqa: E501
    AdvectionReactionWeakForm,
)
from scimba_jax.physical_models.temporal_pde.advection import SteadyAdvectionReactionND

X_MIN, X_MAX = 0.0, 1.0
A_MIN, A_MAX = 0.5, 1.0
B_MIN, B_MAX = 0.5, 1.0
U0_MIN, U0_MAX = 0.1, 0.2

SPEED = 1.0
REACTION_A, REACTION_B, LEFT_BC = 0.75, 0.75, 0.15
MU_DEFAULT = scimba.xp.array([REACTION_A, REACTION_B, LEFT_BC])

N_CELLS = 40
T_FINAL = 0.5
CONVERGENCE_N_CELLS = (10, 20, 40, 80)
N_PLOT = 400

HIDDEN_SIZES = (16, 16)
N_EPOCHS = 500
N_COLLOC = 2000

EXPERIMENTS = ("steady", "convergence")
CATEGORIES = ("no_prior", "with_prior_additive", "with_prior_multiplicative")


# ── Exact solutions ──────────────────────────────────────────────────────────


def steady_solution(x, a, b, u0):
    """Closed-form steady solution of ``u' = a u + b u^2``, ``u(0) = u0``."""
    return a * u0 / ((a + b * u0) * scimba.xp.exp(-a * x) - b * u0)


def steady_state(x):
    """The steady state at the default ``(a, b, u0)``: datum, initial state, prior."""
    return steady_solution(x, *MU_DEFAULT)


def unsteady_profile(x):
    """The periodic initial profile of the convergence study (not the steady state)."""
    return LEFT_BC * (1.0 + 0.3 * scimba.xp.sin(2.0 * scimba.xp.pi * x))


def unsteady_exact_solution(x, t):
    """Exact periodic solution by characteristics: the Riccati ODE along ``x - t``."""
    x0 = scimba.xp.mod(x - t, 1.0)
    return steady_solution(t, REACTION_A, REACTION_B, unsteady_profile(x0))


def unsteady_initial_state(x):
    """``unsteady_exact_solution`` at ``t = 0``."""
    return unsteady_exact_solution(x, 0.0)


# ── PINN prior ───────────────────────────────────────────────────────────────


def post_processing(inputs, x, mu):
    """``u0 + x NN(x, a, b, u0)``: hard-constrains ``u(0) = u0``."""
    return mu[2:3] + x * inputs


def _coefficient_a(x, mu):
    return mu[0:1]


def _coefficient_b(x, mu):
    return mu[1:2]


def pinn_reaction(u):
    """``a u + b u^2``, the coefficients read off ``mu`` (model type ``x_mu``)."""
    return u * _coefficient_a + (u * u) * _coefficient_b


def build_prior(key_mlp) -> Projector:
    """The untrained projector of the former ``train_prior``."""
    domain_x = Segment1D((X_MIN, X_MAX), is_main_domain=True)
    domain_mu = [(A_MIN, A_MAX), (B_MIN, B_MAX), (U0_MIN, U0_MAX)]
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)], bc=False
    )
    nn = MLP(
        in_size=4,
        out_size=1,
        hidden_sizes=list(HIDDEN_SIZES),
        activation="tanh",
        key=key_mlp,
    )
    space = ApproximationSpace(
        {"x": 1, "mu": 3},
        [(nn, "scalar", 1)],
        model_type="x_mu",
        post_processing=post_processing,
    )
    model = SteadyAdvectionReactionND(
        domain_x,
        time_domain=None,
        velocity=SPEED,
        reaction=pinn_reaction,
        model_type="x_mu",
        bc=None,
    )
    return Projector(
        model,
        space,
        sampler,
        optimizer="ENG",
        adaptive_matrix_regularization=True,
        linesearch="armijo",
    )


def prior(setting=None):
    """The trained prior (cached) and its training time."""
    key = dict(
        problem="linear_advection",
        version=1,
        domain=(X_MIN, X_MAX),
        mu_box=((A_MIN, A_MAX), (B_MIN, B_MAX), (U0_MIN, U0_MAX)),
        speed=SPEED,
        hidden_sizes=HIDDEN_SIZES,
        n_epochs=N_EPOCHS,
        n_colloc=N_COLLOC,
        optimizer="ENG",
        seed=0,
    )
    return prior_cache.cached_prior(key, build_prior, N_EPOCHS, N_COLLOC)


# ── DG ───────────────────────────────────────────────────────────────────────


def dg_reaction(u):
    """``a u + b u^2`` at the default coefficients, the DG side's reaction."""
    return REACTION_A * u + REACTION_B * (u * u)


def flux_fn(u):
    """``f(u) = c u``."""
    return SPEED * u


def dflux_fn(u):
    """``f'(u) = c``."""
    return SPEED * scimba.xp.ones_like(u)


FLUX = LocalLaxFriedrichsFlux(flux_fn, dflux_fn)


@functools.lru_cache(maxsize=None)
def _weak_form():
    return AdvectionReactionWeakForm(dim=1, speed=SPEED, reaction=dg_reaction)


def _scheme(variables, dt, integrator, periodic):
    tableau, krylov = common.tableau_and_krylov(integrator)
    extra = dict(scheme_cls=PeriodicEllipticDGscheme) if periodic else {}
    return TimeDiscreteDGscheme(
        spatial_weak_form_factory=_weak_form(),
        variables=variables,
        flux=FLUX,
        butcher_tableau=tableau,
        dt=dt,
        dirichlet=None if periodic else steady_state,
        solver=NewtonKrylov(tol=1e-13, cg_solver=krylov),
        **extra,
    )


def _variables(n_cells, order, prior_fn, category, basis):
    mesh = cartesian_mesh(n_cells=[n_cells], quad_order=order + 3)
    return make_variables(mesh, order, 1, prior_fn, category, base_basis=basis)


def _prior_fn(category, prior_fit, pinn):
    if category == "no_prior":
        return None
    if prior_fit == "exact":
        return steady_state
    return make_prior_fn(pinn, MU_DEFAULT)


def skip_reason(experiment, category, prior_fit, basis, integrator, order):
    """Why a row of this problem is not run, or ``None``."""
    if category not in CATEGORIES:
        return (
            "a scalar unknown: with_prior_mixed is a per-component choice and "
            "reduces to the additive or the multiplicative enrichment"
        )
    if experiment == "convergence" and integrator != "rk4":
        return (
            "the spatial-order check refines dt with h at the explicit CFL so "
            "that the time error never limits the observed rate"
        )
    return None


def run(experiment, category, prior_fit, basis, integrator, order, pinn, train_time):
    """One row: the steady drift at ``T``, or the spatial-order study."""
    prior_fn = _prior_fn(category, prior_fit, pinn)
    offline = train_time if (prior_fn is not None and prior_fit == "pinn") else 0.0
    x_plot = scimba.xp.linspace(X_MIN, X_MAX, N_PLOT)[:, None]

    if experiment == "steady":
        dt, nt = common.time_grid(
            1.0 / N_CELLS, order, SPEED, T_FINAL, integrator, snap_dt=False
        )
        variables = _variables(N_CELLS, order, prior_fn, category, basis)
        scheme = _scheme(variables, dt, integrator, periodic=False)
        dofsl_init, dofsl_final, seconds = common.timed_solve(scheme, steady_state, nt)
        (err_init,) = relative_l2_errors(variables, dofsl_init, steady_state, x_plot)
        (err,) = relative_l2_errors(variables, dofsl_final, steady_state, x_plot)
        return common.row(
            err,
            error_init=err_init,
            solve_time=seconds,
            prior_train_time=offline,
            n_dofs=scimba.xp.size(dofsl_final),
            nt=nt,
        )

    u_exact = scimba.vmap(unsteady_exact_solution, in_axes=(0, None))(
        x_plot[:, 0], T_FINAL
    )
    hs, errors, total = [], [], 0.0
    for n_cells in CONVERGENCE_N_CELLS:
        dt, nt = common.time_grid(
            1.0 / n_cells, order, SPEED, T_FINAL, integrator, snap_dt=False
        )
        variables = _variables(n_cells, order, prior_fn, category, basis)
        scheme = _scheme(variables, dt, integrator, periodic=True)
        _, dofsl_final, seconds = common.timed_solve(scheme, unsteady_initial_state, nt)
        total += seconds
        variables.dofsl = dofsl_final
        u_h = variables.evaluate(x_plot)[:, 0]
        errors.append(
            float(
                scimba.xp.sqrt(scimba.xp.mean((u_h - u_exact) ** 2))
                / scimba.xp.sqrt(scimba.xp.mean(u_exact**2))
            )
        )
        hs.append(1.0 / n_cells)
    return common.row(
        errors[-1],
        rate=common.observed_rate(hs, errors),
        solve_time=total,
        prior_train_time=offline,
        n_dofs=scimba.xp.size(dofsl_final),
        nt=nt,
    )
