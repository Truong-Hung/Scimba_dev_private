r"""2D shallow water over an axisymmetric bump, closed-form rotating vortex.

``Z(x; alpha, gamma, r0) = gamma exp(alpha (r0^2 - r^2))``; the steady state is
``h = 2 - Z - alpha Z^4 / (8 g)``, ``Q = (x2, -x1) h u``, ``u = alpha Z^2``.
The PINN predicts ``(h, u)`` over ``(alpha, gamma, r0) in [0.25, 0.75] x [0.1,
0.4] x [0.5, 1.25]``, hard-anchored to the closed form at ``r = 0`` and ``r =
L``; ``Q`` is reconstructed by the swirl ansatz. Frozen at ``(0.5, 0.25,
0.875)``. Every row runs RK4 with the Krylov solve of each stage capped at ONE
iteration (``MAX_ITER_LINEAR``), the former examples' setting.

``domain``  g     mesh                                 T     prior (ENG)
``square``  1     24 x 24 Cartesian on [-3, 3]^2       1.0   [16]*3, 1000 ep., 4000 pts
``disk``    9.81  Gmsh quads, r = 3, size 0.245, Q2    0.45  [20]*3, 400 ep., 8000 pts,
                                                             regularization 1e-4

(``2d_shallow_water.py`` and ``2d_shallow_water_disk.py``.) Experiments:
``steady`` (from the steady state; relative errors of ``h`` and of ``Q`` at
``T``), ``parametric`` (square only: 30 vortices drawn in the prior's box, one
``scimba.vmap``-ed program, mean errors) and ``perturbed`` (the steady state plus
``-0.04 exp(-|x|^2 / (2 0.15^2))`` on ``h``, Dirichlet datum unperturbed; the
error is the deviation from the steady state). On the square the errors are
taken on a 50 x 50 grid; on the disk each cell's own polynomial is sampled on
a 6 x 6 grid of its unit cell (no point location on curved cells), which is
how the former disk example measured ``rms(h - h_steady)``.
"""

from __future__ import annotations

import functools

import numpy as np

import scimba
from benchmark_utils import common, prior_cache
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D, Square2D
from scimba_jax.linear_approximation.galerkin.dg.enriched_approach.enriched_basis import (  # noqa: E501
    make_variables,
)
from scimba_jax.linear_approximation.galerkin.dg.enriched_approach.well_balanced_enrichment import (  # noqa: E501
    make_prior_fn,
    relative_l2_errors_traced,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import LocalLaxFriedrichsFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.mapping.macro_mesh import macro_mesh_from_curve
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
    ShallowWater2DWeakForm,
    make_shallow_water_flux_fns_2d,
)
from scimba_jax.physical_models.temporal_pde.shallow_water import SteadyShallowWater2D

H0 = 2.0  # background depth
L = 3.0  # half-side of the square, radius of the disk

ALPHA_MIN, ALPHA_MAX = 0.25, 0.75
GAMMA_MIN, GAMMA_MAX = 0.1, 0.4
R0_MIN, R0_MAX = 0.5, 1.25
ALPHA_DEFAULT, GAMMA_DEFAULT, R0_DEFAULT = 0.5, 0.25, 0.875
MU_DEFAULT = scimba.xp.array([ALPHA_DEFAULT, GAMMA_DEFAULT, R0_DEFAULT])

MAX_ITER_LINEAR = 1
N_RUNS_PARAMETRIC = 30
N_PER_AXIS = 50  # square error grid
N_SIDE = 6  # disk: samples per unit-cell side

PERTURBATION_SIZE = 0.04
PERTURBATION_CENTER = (0.0, 0.0)
PERTURBATION_WIDTH = 0.15

SETTINGS = {
    "square": dict(
        gravity=1.0,
        n_cells=(24, 24),
        t_final=1.0,
        hidden_sizes=(16, 16, 16),
        n_epochs=1000,
        n_colloc=4000,
        matrix_regularization=None,
    ),
    "disk": dict(
        gravity=9.81,
        mesh_size=0.245,
        mesh_order=2,
        t_final=0.45,
        hidden_sizes=(20, 20, 20),
        n_epochs=400,
        n_colloc=8000,
        matrix_regularization=1e-4,
    ),
}
EXPERIMENTS = ("steady", "parametric", "perturbed")
CATEGORIES = ("no_prior", "with_prior_mixed")


# ── Bathymetry and the steady state ──────────────────────────────────────────


def bathymetry(x, alpha, gamma, r0):
    """``Z(x) = gamma exp(alpha (r0^2 - r^2))``."""
    r2 = x[0] * x[0] + x[1] * x[1]
    return gamma * scimba.xp.exp(alpha * (r0 * r0 - r2))


def steady_h_and_u(x, alpha, gamma, r0, gravity):
    """The depth ``h`` and the swirl speed ``u`` (``Q = (x2, -x1) h u``)."""
    z = bathymetry(x, alpha, gamma, r0)
    z2 = z * z
    z4 = z2 * z2
    h = H0 - z - (alpha / (8.0 * gravity)) * z4
    u = alpha * z2
    return h, u


def steady_state(x, alpha, gamma, r0, gravity):
    """``(h, qx, qy)`` of the steady vortex."""
    h, u = steady_h_and_u(x, alpha, gamma, r0, gravity)
    return scimba.xp.array([h, h * u * x[1], -h * u * x[0]])


@functools.lru_cache(maxsize=None)
def steady_state_fn(gravity):
    """``x -> steady_state(x)`` at the default vortex: one object per ``g``."""

    def fn(x):
        return steady_state(x, *MU_DEFAULT, gravity)

    return fn


@functools.lru_cache(maxsize=None)
def perturbed_state_fn(gravity):
    """The steady state plus the (negative) Gaussian pulse on ``h``."""
    steady = steady_state_fn(gravity)

    def fn(x):
        d2 = (x[0] - PERTURBATION_CENTER[0]) ** 2 + (x[1] - PERTURBATION_CENTER[1]) ** 2
        bump = -PERTURBATION_SIZE * scimba.xp.exp(
            -d2 / (2.0 * PERTURBATION_WIDTH * PERTURBATION_WIDTH)
        )
        return scimba.at(steady(x))[0].add(bump)

    return fn


# ── PINN prior for (h, u) ────────────────────────────────────────────────────


def _post_processing(inputs, x, mu, gravity):
    """Exact anchors at ``r = 0`` and ``r = L``, a free correction in between.

    Linear interpolation in ``r^2`` between the two closed-form anchors, plus
    the network output times ``r2_0 r2_L`` (zero at both); ``u`` is corrected
    in log space so that it stays positive.
    """
    alpha, gamma, r0 = mu[0], mu[1], mu[2]
    h_bc, u_bc = steady_h_and_u(
        scimba.xp.full_like(x, L / (2.0**0.5)), alpha, gamma, r0, gravity
    )
    h_center, u_center = steady_h_and_u(
        scimba.xp.full_like(x, 0.0), alpha, gamma, r0, gravity
    )
    r2 = x[0] * x[0] + x[1] * x[1]
    r2_L = 1.0 - r2 / (L * L)
    r2_0 = r2 / (L * L)
    h_interp = r2_L * h_center + r2_0 * h_bc
    log_u_interp = r2_L * scimba.xp.log(u_center) + r2_0 * scimba.xp.log(u_bc)
    bump = r2_0 * r2_L
    h = h_interp + bump * inputs[0]
    u = scimba.xp.exp(log_u_interp + bump * inputs[1])
    return scimba.xp.array([h, u])


def post_processing_unit_gravity(inputs, x, mu):
    """:func:`_post_processing` at ``g = 1`` (the square)."""
    return _post_processing(inputs, x, mu, 1.0)


def post_processing_earth_gravity(inputs, x, mu):
    """:func:`_post_processing` at ``g = 9.81`` (the disk)."""
    return _post_processing(inputs, x, mu, 9.81)


_POST_PROCESSING = {
    "square": post_processing_unit_gravity,
    "disk": post_processing_earth_gravity,
}


def bathymetry_x_mu(x, mu):
    """``Z(x; alpha, gamma, r0)`` for the PINN residual (model type ``x_mu``)."""
    return bathymetry(x, mu[0], mu[1], mu[2])


def _x_coordinate(x):
    return x[0]


def _y_coordinate(x):
    return x[1]


def swirl_components(h, u):
    """``(h, u) -> (h, qx, qy)`` by the swirl ansatz, for the PINN residual."""
    return h, h * u * _y_coordinate, -h * u * _x_coordinate


def swirl_postprocess(x, h_u):
    """``(h, u) -> (h, qx, qy)`` at a point, for the DG prior."""
    h, u = h_u
    return scimba.xp.array([h, h * u * x[1], -h * u * x[0]])


def _build_prior(domain, key_mlp) -> Projector:
    spec = SETTINGS[domain]
    if domain == "square":
        domain_x = Square2D([(-L, L), (-L, L)], is_main_domain=True)
    else:
        domain_x = Disk2D((0.0, 0.0), L, is_main_domain=True)
    domain_mu = [(ALPHA_MIN, ALPHA_MAX), (GAMMA_MIN, GAMMA_MAX), (R0_MIN, R0_MAX)]
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)], bc=False
    )
    nn = MLP(
        in_size=5,
        out_size=2,
        hidden_sizes=list(spec["hidden_sizes"]),
        activation="tanh",
        key=key_mlp,
    )
    space = ApproximationSpace(
        {"x": 2, "mu": 3},
        [(nn, "vec", 2)],
        model_type="x_mu",
        post_processing=_POST_PROCESSING[domain],
    )
    model = SteadyShallowWater2D(
        domain_x,
        gravity=spec["gravity"],
        bathymetry=bathymetry_x_mu,
        components=swirl_components,
        model_type="x_mu",
    )
    extra = {}
    if spec["matrix_regularization"] is not None:
        extra["matrix_regularization"] = spec["matrix_regularization"]
    return Projector(
        model,
        space,
        sampler,
        optimizer="ENG",
        adaptive_matrix_regularization=True,
        linesearch="armijo",
        **extra,
    )


def prior(domain):
    """The trained prior of a domain (cached) and its training time."""
    spec = SETTINGS[domain]
    key = dict(
        problem=f"shallow_water_2d_{domain}",
        version=1,
        half_width=L,
        h0=H0,
        mu_box=((ALPHA_MIN, ALPHA_MAX), (GAMMA_MIN, GAMMA_MAX), (R0_MIN, R0_MAX)),
        gravity=spec["gravity"],
        hidden_sizes=spec["hidden_sizes"],
        n_epochs=spec["n_epochs"],
        n_colloc=spec["n_colloc"],
        matrix_regularization=spec["matrix_regularization"],
        optimizer="ENG",
        seed=0,
    )
    build = functools.partial(_build_prior, domain)
    return prior_cache.cached_prior(key, build, spec["n_epochs"], spec["n_colloc"])


# ── DG ───────────────────────────────────────────────────────────────────────


def _disk_boundary(t):
    """The circle of radius ``L``, ``t in [0, 1)``."""
    return L * np.cos(2.0 * np.pi * t), L * np.sin(2.0 * np.pi * t)


@functools.lru_cache(maxsize=None)
def disk_mesh(quad_order):
    """Gmsh's recombined-quad fill of the disk, curved Q2 cells.

    647 cells at size 0.245 (measured 2026-09-25; the former example's comment
    said ~560 at size 0.25).
    """
    spec = SETTINGS["disk"]
    macro = macro_mesh_from_curve(
        _disk_boundary, order=spec["mesh_order"], mesh_size=spec["mesh_size"]
    )
    return UnstructuredMesh(
        nodes=macro.nodes,
        cells=macro.cells,
        ref_quad=UnitSquareTensorized(dim=2, order=quad_order),
        order=spec["mesh_order"],
    )


def _mesh(domain, order):
    if domain == "square":
        return cartesian_mesh(
            n_cells=list(SETTINGS["square"]["n_cells"]),
            quad_order=order + 3,
            bounds=((-L, L), (-L, L)),
        )
    return disk_mesh(order + 3)


def _h_min(domain, mesh):
    if domain == "square":
        return 2.0 * L / min(SETTINGS["square"]["n_cells"])
    extents = scimba.vmap(mesh.cell_extent)(scimba.xp.arange(mesh.n_cells_total))
    return float(scimba.xp.min(extents))


@functools.lru_cache(maxsize=None)
def _flux(gravity):
    return LocalLaxFriedrichsFlux(*make_shallow_water_flux_fns_2d(gravity))


def _scheme(variables, dt, mu, gravity, dirichlet, integrator):
    tableau, krylov = common.tableau_and_krylov(integrator)
    return TimeDiscreteDGscheme(
        spatial_weak_form_factory=ShallowWater2DWeakForm(
            dim=2, gravity=gravity, bathymetry=bathymetry, args=(mu[0], mu[1], mu[2])
        ),
        variables=variables,
        flux=_flux(gravity),
        butcher_tableau=tableau,
        dt=dt,
        dirichlet=dirichlet,
        solver=NewtonKrylov(
            tol=1e-13, cg_solver=krylov, max_iter_linear=MAX_ITER_LINEAR
        ),
    )


def _prior_fn(category, prior_fit, pinn, mu, exact):
    if category == "no_prior":
        return None
    if prior_fit == "exact":
        return exact
    return make_prior_fn(pinn, mu, postprocess=swirl_postprocess)


def _square_grid():
    grid = scimba.xp.linspace(-L, L, N_PER_AXIS)
    xx, yy = scimba.xp.meshgrid(grid, grid, indexing="ij")
    return scimba.xp.stack([xx.ravel(), yy.ravel()], axis=1)


def _per_cell_errors(variables, dofsl, steady):
    """Relative errors of ``h`` and ``Q``, each cell's polynomial on its own grid.

    No point location: each cell evaluates its own basis at the images of a
    ``N_SIDE x N_SIDE`` unit-cell grid (the former disk example's sampling).
    """
    mesh = variables.mesh
    unit = scimba.xp.stack(
        scimba.xp.meshgrid(
            scimba.xp.linspace(0.0, 1.0, N_SIDE),
            scimba.xp.linspace(0.0, 1.0, N_SIDE),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 2)

    def one_cell(cell):
        points = mesh._unit_hypercube_to_cell(cell, unit)
        theta = dofsl[cell]

        def value_at(p):
            b = variables.trial_basis(cell, p[scimba.xp.newaxis, :])[0]
            return scimba.xp.einsum("iv,iv->v", theta, b)

        return scimba.vmap(value_at)(points), scimba.vmap(steady)(points)

    w_h, w_ex = scimba.vmap(one_cell)(scimba.xp.arange(mesh.n_cells_total))
    w_h = w_h.reshape(-1, 3)
    w_ex = w_ex.reshape(-1, 3)

    def rel(cols):
        diff2 = scimba.xp.sum((w_h[:, cols] - w_ex[:, cols]) ** 2, axis=1)
        norm2 = scimba.xp.sum(w_ex[:, cols] ** 2, axis=1)
        return float(
            scimba.xp.sqrt(scimba.xp.mean(diff2))
            / scimba.xp.sqrt(scimba.xp.mean(norm2))
        )

    return rel(np.array([0])), rel(np.array([1, 2]))


def _errors(domain, variables, dofsl, steady):
    if domain == "disk":
        return _per_cell_errors(variables, dofsl, steady)
    err_h, err_q = relative_l2_errors_traced(
        variables, dofsl, steady, _square_grid(), groups=((0,), (1, 2))
    )
    return float(err_h), float(err_q)


def skip_reason(domain, experiment, category, prior_fit, basis, integrator, order):
    """Why a row of this problem is not run, or ``None``."""
    if category == "with_prior_multiplicative":
        return (
            "qx and qy cross zero on the vortex's symmetry axes: a multiplicative "
            "prior collapses their local basis there (rank-deficient mass matrix; "
            "the former 2D example's uncapped CG ran ~40 s per stage and drifted)"
        )
    if category not in CATEGORIES:
        return (
            "the former 2D examples compared no_prior and with_prior_mixed "
            "(multiplicative on h, additive on qx, qy) only"
        )
    if basis != "taylor":
        return "the former 2D examples enrich the Taylor basis only"
    if integrator != "rk4":
        return (
            "MAX_ITER_LINEAR = 1 (one warm-started Krylov iteration per explicit "
            "stage, the former 2D setting): an implicit stage needs a converged solve"
        )
    if domain == "disk" and experiment == "parametric":
        return (
            "30 vmapped solves on the curved disk mesh: not a row of the former "
            "examples (the disk ran the perturbed experiment only)"
        )
    return None


def _sample_vortices(key, n_runs):
    """The former parametric study's draws, ``(n_runs, 3)``, from the prior's key."""
    _, key_mu = scimba.random.split(key)
    lo = scimba.xp.array([ALPHA_MIN, GAMMA_MIN, R0_MIN])
    hi = scimba.xp.array([ALPHA_MAX, GAMMA_MAX, R0_MAX])
    return scimba.random.uniform(key_mu, (n_runs, 3), minval=lo, maxval=hi)


def run(
    domain,
    experiment,
    category,
    prior_fit,
    basis,
    integrator,
    order,
    pinn,
    train_time,
):
    """One row: the steady drift, the perturbed deviation or the 30-vortex study."""
    spec = SETTINGS[domain]
    gravity = spec["gravity"]
    uses_network = category != "no_prior" and prior_fit == "pinn"
    offline = train_time if uses_network else 0.0
    mesh = _mesh(domain, order)
    dt, nt = common.time_grid(
        _h_min(domain, mesh),
        order,
        1.1 * gravity**0.5,
        spec["t_final"],
        integrator,
        snap_dt=False,
    )

    if experiment in ("steady", "perturbed"):
        steady = steady_state_fn(gravity)
        initial = steady if experiment == "steady" else perturbed_state_fn(gravity)
        prior_fn = _prior_fn(category, prior_fit, pinn, MU_DEFAULT, steady)
        variables = make_variables(
            mesh, order, 3, prior_fn, category, multiplicative_indices=(0,)
        )
        scheme = _scheme(variables, dt, MU_DEFAULT, gravity, steady, integrator)
        dofsl_init, dofsl_final, seconds = common.timed_solve(scheme, initial, nt)
        err_h0, _ = _errors(domain, variables, dofsl_init, steady)
        err_h, err_q = _errors(domain, variables, dofsl_final, steady)
        return common.row(
            err_h,
            error_init=err_h0,
            error_q=err_q,
            solve_time=seconds,
            prior_train_time=offline,
            n_dofs=scimba.xp.size(dofsl_final),
            nt=nt,
        )

    x_grid = _square_grid()

    def solve_one(mu):
        # Traced once under ``scimba.vmap``.
        def steady(x):
            return steady_state(x, mu[0], mu[1], mu[2], gravity)

        prior_fn = _prior_fn(category, prior_fit, pinn, mu, steady)
        variables = make_variables(
            mesh, order, 3, prior_fn, category, multiplicative_indices=(0,)
        )
        scheme = _scheme(variables, dt, mu, gravity, steady, integrator)
        dofsl_init = scheme.initialize(steady)
        dofsl_final, _ = scheme.solve(dofsl_init, t0=0.0, nt=nt)
        return relative_l2_errors_traced(
            scheme.variables, dofsl_final, steady, x_grid, groups=((0,), (1, 2))
        )

    mu_batch = _sample_vortices(pinn.key, N_RUNS_PARAMETRIC)
    (err_h, err_q), seconds = common.timed_batch(scimba.vmap(solve_one), mu_batch)
    return common.row(
        scimba.xp.mean(err_h),
        error_q=scimba.xp.mean(err_q),
        solve_time=seconds / N_RUNS_PARAMETRIC,
        prior_train_time=offline,
        n_dofs=3 * mesh.n_cells_total * (order + 1) ** 2,
        nt=nt,
        n_runs=N_RUNS_PARAMETRIC,
    )
