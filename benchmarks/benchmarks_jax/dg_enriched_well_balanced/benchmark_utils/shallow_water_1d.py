r"""Shallow water over a Gaussian bump, moving steady state (``q = q0``).

``h_t + q_x = 0``, ``q_t + (q^2/h + g h^2/2)_x = -g h Z'(x)``, ``Z(x) = z_max
exp(-(x - 0.5)^2 / (2 sigma^2))`` on ``(0, 1)``. The steady state is
``q = q0 = 0.3`` and the subcritical root of ``q0^2/(2 h^2) + g (h + Z) = C``
(``C`` fixed by ``h = 1`` at ``x = 0``), found by Newton from ``h = 1``. The
PINN prior learns ``h(x; z_max, sigma)`` over ``[0.15, 0.25] x [0.08, 0.12]``
(``q``'s prior is the exact constant ``q0``) and is frozen at ``(0.2, 0.1)``.

Two sets of constants, each one former example's:

``constants``        g     cells  T     prior MLP   speed bound     RK4 step
``unit_gravity``     1     40     1.0   [16, 16]    1.5             kept
``earth_gravity``    9.81  16     0.1   [16]*3      1.5 sqrt(g)     snapped

(``1d_shallow_water.py`` and ``1d_shallow_water_bases_and_integrators.py``;
both train 1000 epochs of ENG on 2000 points.) Three experiments:
``steady`` (from the discrete steady state at the canonical bump; the error at
``T`` is the drift), ``perturbed`` (the steady state plus ``1e-3 exp(-(x -
0.5)^2 / (2 0.02^2))`` on ``h``, Dirichlet datum unperturbed; the error is the
deviation from the steady state, pulse included) and ``parametric`` (50 bumps
drawn uniformly in the prior's box, solved in one ``scimba.vmap``-ed program;
mean errors, solve time amortized per draw).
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
    relative_l2_errors_traced,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import LocalLaxFriedrichsFlux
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
from scimba_jax.physical_models.classical_weakform.shallow_water_weak_form import (
    ShallowWaterWeakForm1D,
    make_shallow_water_flux_fns,
)
from scimba_jax.physical_models.temporal_pde.shallow_water import SteadyShallowWater1D

X_MIN, X_MAX = 0.0, 1.0
H_UP = 1.0  # upstream depth, at x = X_MIN
Q0 = 0.3  # constant discharge of the moving steady state
X_C = 0.5  # bump center

Z_MAX_MIN, Z_MAX_MAX = 0.15, 0.25
SIGMA_MIN, SIGMA_MAX = 0.08, 0.12
Z_MAX_DEFAULT, SIGMA_DEFAULT = 0.2, 0.1
MU_DEFAULT = scimba.xp.array([Z_MAX_DEFAULT, SIGMA_DEFAULT])

PERT_AMPLITUDE = 1e-3
PERT_X0 = 0.5
PERT_WIDTH = 0.02

N_RUNS_PARAMETRIC = 50
N_PLOT = 400
N_EPOCHS = 1000
N_COLLOC = 2000

SETTINGS = {
    "unit_gravity": dict(
        gravity=1.0,
        n_cells=40,
        t_final=1.0,
        hidden_sizes=(16, 16),
        speed_scale=1.5,
        snap_dt=False,
    ),
    "earth_gravity": dict(
        gravity=9.81,
        n_cells=16,
        t_final=0.1,
        hidden_sizes=(16, 16, 16),
        speed_scale=1.5 * 9.81**0.5,
        snap_dt=True,
    ),
}
EXPERIMENTS = ("steady", "perturbed", "parametric")
CATEGORIES = ("no_prior", "with_prior_additive", "with_prior_multiplicative")


# ── Bathymetry and the exact steady state ────────────────────────────────────


def bathymetry(x, z_max, sigma):
    """Gaussian bump ``Z(x; z_max, sigma)``, elementwise on ``x``."""
    dx = x - X_C
    return z_max * scimba.xp.exp(-(dx * dx) / (2.0 * sigma * sigma))


def exact_steady_depth(x, z_max, sigma, gravity, n_iter=30):
    """The subcritical root of ``g h^3 + (g Z - C) h^2 + q0^2/2 = 0``.

    Newton from ``H_UP``: the two positive roots stay well separated over the
    parameter box (``Fr <= 0.51`` at the apex for ``g = 1``), so it never
    crosses into the supercritical root's basin.
    """
    z_upstream = bathymetry(scimba.xp.array([X_MIN]), z_max, sigma)[0]
    const = 0.5 * Q0 * Q0 / (H_UP * H_UP) + gravity * (H_UP + z_upstream)
    c = gravity * bathymetry(x, z_max, sigma) - const
    h = scimba.xp.full_like(x, H_UP)
    for _ in range(n_iter):
        h2 = h * h
        residual = gravity * h2 * h + c * h2 + 0.5 * Q0 * Q0
        residual_prime = 3.0 * gravity * h2 + 2.0 * c * h
        h = h - residual / residual_prime
    return h


def steady_state(x, z_max, sigma, gravity):
    """The exact steady state ``(h(x), q0)``."""
    return scimba.xp.concatenate(
        [exact_steady_depth(x, z_max, sigma, gravity), scimba.xp.array([Q0])]
    )


@functools.lru_cache(maxsize=None)
def steady_state_fn(gravity, z_max=Z_MAX_DEFAULT, sigma=SIGMA_DEFAULT):
    """``x -> steady_state(x)`` at a concrete bump: one object per value."""

    def fn(x):
        return steady_state(x, z_max, sigma, gravity)

    return fn


@functools.lru_cache(maxsize=None)
def perturbed_state_fn(gravity):
    """The canonical steady state plus the ``h`` pulse, the perturbed initial state."""
    steady = steady_state_fn(gravity)

    def fn(x):
        dx = x - PERT_X0
        pulse = PERT_AMPLITUDE * scimba.xp.exp(
            -(dx * dx) / (2.0 * PERT_WIDTH * PERT_WIDTH)
        )
        return scimba.at(steady(x))[0].add(pulse[0])

    return fn


# ── PINN prior for h (q's prior is the constant q0) ─────────────────────────


def post_processing(inputs, x, mu):
    """``H_UP exp(t (1 - t) NN)``: ``h = H_UP`` exactly at both ends, ``h > 0``."""
    t = (x[0] - X_MIN) / (X_MAX - X_MIN)
    return H_UP * scimba.xp.exp(t * (1.0 - t) * inputs)


def bathymetry_x_mu(x, mu):
    """``Z(x; z_max, sigma)`` for the PINN residual (model type ``x_mu``)."""
    return bathymetry(x, mu[0:1], mu[1:2])


def append_discharge(x, h):
    """``(h, q0)``: the exact constant discharge appended to the ``h`` prior."""
    return scimba.xp.concatenate([h, scimba.xp.array([Q0])])


def _build_prior(gravity, hidden_sizes, key_mlp) -> Projector:
    domain_x = Segment1D((X_MIN, X_MAX), is_main_domain=True)
    domain_mu = [(Z_MAX_MIN, Z_MAX_MAX), (SIGMA_MIN, SIGMA_MAX)]
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)], bc=False
    )
    nn = MLP(
        in_size=3,
        out_size=1,
        hidden_sizes=list(hidden_sizes),
        activation="tanh",
        key=key_mlp,
    )
    space = ApproximationSpace(
        {"x": 1, "mu": 2},
        [(nn, "scalar", 1)],
        model_type="x_mu",
        post_processing=post_processing,
    )
    model = SteadyShallowWater1D(
        domain_x,
        gravity=gravity,
        discharge=Q0,
        bathymetry=bathymetry_x_mu,
        model_type="x_mu",
    )
    return Projector(
        model,
        space,
        sampler,
        optimizer="ENG",
        adaptive_matrix_regularization=True,
        linesearch="armijo",
    )


def prior(setting):
    """The trained prior of a set of constants (cached) and its training time."""
    spec = SETTINGS[setting]
    key = dict(
        problem=f"shallow_water_1d_{setting}",
        version=1,
        domain=(X_MIN, X_MAX),
        mu_box=((Z_MAX_MIN, Z_MAX_MAX), (SIGMA_MIN, SIGMA_MAX)),
        gravity=spec["gravity"],
        h_up=H_UP,
        q0=Q0,
        x_c=X_C,
        hidden_sizes=spec["hidden_sizes"],
        n_epochs=N_EPOCHS,
        n_colloc=N_COLLOC,
        optimizer="ENG",
        seed=0,
    )
    build = functools.partial(_build_prior, spec["gravity"], spec["hidden_sizes"])
    return prior_cache.cached_prior(key, build, N_EPOCHS, N_COLLOC)


# ── DG ───────────────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def _flux(gravity):
    return LocalLaxFriedrichsFlux(*make_shallow_water_flux_fns(gravity))


def _scheme(variables, dt, mu, gravity, dirichlet, integrator):
    tableau, krylov = common.tableau_and_krylov(integrator)
    return TimeDiscreteDGscheme(
        spatial_weak_form_factory=ShallowWaterWeakForm1D(
            dim=1, gravity=gravity, bathymetry=bathymetry, args=(mu[0:1], mu[1:2])
        ),
        variables=variables,
        flux=_flux(gravity),
        butcher_tableau=tableau,
        dt=dt,
        dirichlet=dirichlet,
        solver=NewtonKrylov(tol=1e-13, cg_solver=krylov),
    )


def _variables(n_cells, order, prior_fn, category, basis):
    mesh = cartesian_mesh(n_cells=[n_cells], quad_order=order + 3)
    return make_variables(mesh, order, 2, prior_fn, category, base_basis=basis)


def _prior_fn(category, prior_fit, pinn, mu, exact):
    if category == "no_prior":
        return None
    if prior_fit == "exact":
        return exact
    return make_prior_fn(pinn, mu, postprocess=append_discharge)


def skip_reason(experiment, category, prior_fit, basis, integrator, order):
    """Why a row of this problem is not run, or ``None``."""
    if category not in CATEGORIES:
        return (
            "with_prior_mixed is the 2D files' category; the former 1D examples "
            "compared the uniform enrichments only (h and q both positive here)"
        )
    return None


def _sample_bumps(key, n_runs):
    """The former parametric study's draws, ``(n_runs, 2)``, from the prior's key."""
    _, key_mu = scimba.random.split(key)
    lo = scimba.xp.array([Z_MAX_MIN, SIGMA_MIN])
    hi = scimba.xp.array([Z_MAX_MAX, SIGMA_MAX])
    return scimba.random.uniform(key_mu, (n_runs, 2), minval=lo, maxval=hi)


def run(
    setting,
    experiment,
    category,
    prior_fit,
    basis,
    integrator,
    order,
    pinn,
    train_time,
):
    """One row: the steady drift, the perturbed deviation or the 50-bump study."""
    spec = SETTINGS[setting]
    gravity = spec["gravity"]
    uses_network = category != "no_prior" and prior_fit == "pinn"
    offline = train_time if uses_network else 0.0
    dt, nt = common.time_grid(
        1.0 / spec["n_cells"],
        order,
        spec["speed_scale"],
        spec["t_final"],
        integrator,
        spec["snap_dt"],
    )
    x_plot = scimba.xp.linspace(X_MIN, X_MAX, N_PLOT)[:, None]

    if experiment in ("steady", "perturbed"):
        steady = steady_state_fn(gravity)
        initial = steady if experiment == "steady" else perturbed_state_fn(gravity)
        prior_fn = _prior_fn(category, prior_fit, pinn, MU_DEFAULT, steady)
        variables = _variables(spec["n_cells"], order, prior_fn, category, basis)
        scheme = _scheme(variables, dt, MU_DEFAULT, gravity, steady, integrator)
        dofsl_init, dofsl_final, seconds = common.timed_solve(scheme, initial, nt)
        err_h0, _ = relative_l2_errors(variables, dofsl_init, steady, x_plot)
        err_h, err_q = relative_l2_errors(variables, dofsl_final, steady, x_plot)
        return common.row(
            err_h,
            error_init=err_h0,
            error_q=err_q,
            solve_time=seconds,
            prior_train_time=offline,
            n_dofs=scimba.xp.size(dofsl_final),
            nt=nt,
        )

    def solve_one(mu):
        # Traced once under ``scimba.vmap``: the closures over the traced ``mu``
        # are built once, not once per draw.
        def steady(x):
            return steady_state(x, mu[0], mu[1], gravity)

        prior_fn = _prior_fn(category, prior_fit, pinn, mu, steady)
        variables = _variables(spec["n_cells"], order, prior_fn, category, basis)
        scheme = _scheme(variables, dt, mu, gravity, steady, integrator)
        dofsl_init = scheme.initialize(steady)
        dofsl_final, _ = scheme.solve(dofsl_init, t0=0.0, nt=nt)
        return relative_l2_errors_traced(scheme.variables, dofsl_final, steady, x_plot)

    mu_batch = _sample_bumps(pinn.key, N_RUNS_PARAMETRIC)
    (err_h, err_q), seconds = common.timed_batch(scimba.vmap(solve_one), mu_batch)
    return common.row(
        scimba.xp.mean(err_h),
        error_q=scimba.xp.mean(err_q),
        solve_time=seconds / N_RUNS_PARAMETRIC,
        prior_train_time=offline,
        n_dofs=2 * spec["n_cells"] * (order + 1),
        nt=nt,
        n_runs=N_RUNS_PARAMETRIC,
    )
