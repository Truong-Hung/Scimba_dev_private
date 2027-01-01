r"""Solves the 2D compressible Euler equations with a discrete PINN.

Test case: an advected isentropic vortex (Shu's vortex, with a nonzero
background velocity so it genuinely moves instead of being a steady state).
The conserved variables are W = (rho, m_x, m_y, E), see
:mod:`scimba_jax.physical_models.temporal_pde.euler` for the PDE and flux.

The domain is a disk, centered on the vortex, large enough that the
perturbation is negligible at the boundary for every ``t`` in ``DOM_T``; the
boundary condition is a weak Dirichlet condition targeting the constant
freestream state, which is exact given that margin.

Unlike ``1d_viscous_burgers_with_source_compare_order.py``, this does not
sweep ``nt`` to fit an order of convergence. This one instead
compares every scheme -- explicit and implicit alike -- each at a fixed
``nt`` chosen per kind (large enough to keep every explicit scheme stable;
much smaller for the unconditionally-stable implicit schemes, to stay
affordable), and records only the resulting errors and wall-clock times.

Results are compared against a JSON reference file of the same name: the
errors are machine-independent, so a single shared reference is used for
them; wall-clock time depends on the machine, so it is stored one entry per
machine (keyed by hostname, OS and JAX device). Either part is recorded as a
new reference the first time it is missing, instead of being compared.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_pinns import (
    DiscretePINN,
)
from scimba_jax.physical_models.temporal_pde.euler import SteadyEuler
from scimba_jax.plots.plots_nd import plot_abstract_approx_spaces
from scimba_jax.regression_testing.convergence_reference import (
    compare_and_update_single_nt_reference,
    compute_error_norms,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_alexander_tableau,
    build_crank_nicolson_tableau,
    build_crouzeix_tableau,
    build_dirk_3_4_tableau,
    build_dirk_4_5_tableau,
    build_explicit_euler_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
    build_qin_zhang_tableau,
    build_rk2_tableau,
    build_rk4_38_tableau,
    build_rk4_tableau,
    build_ssprk3_tableau,
)

# ── reproducibility ─────────────────────────────────────────────────────────
SEED = 0

# ── problem parameters ────────────────────────────────────────────────────────
GAMMA = 1.4
EPSILON = 5.0  # vortex strength
X0, Y0 = 0.0, 0.0  # vortex center at t=0
U_INF, V_INF = 1.0, 0.5  # background velocity: makes the vortex unsteady
R = 8.0  # disk radius; the vortex stays well clear of the boundary for all t

# ── numerical parameters ─────────────────────────────────────────────────────
N_COLLOC = 1500
N_EPOCHS_INIT = 800
N_EPOCHS = 30
NT_EXPLICIT = 60  # large enough that every explicit scheme stays stable
NT_IMPLICIT = 10  # implicit schemes are unconditionally stable

ERROR_RTOL = 1e-3
ERROR_ATOL = 1e-10
# wall-clock time is inherently noisy: timing discrepancies are only
# reported as warnings, never as failures
TIME_WARN_RATIO = 1.1

DOM_X = Disk2D((0.0, 0.0), R, is_main_domain=True)
DOM_T = (0.0, 1.0)
SAMPLER = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")


def exact_sol(t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Shu's isentropic vortex, advected at (U_INF, V_INF) -- exact for all t."""
    xi = x[..., 0:1] - (X0 + U_INF * t)
    eta = x[..., 1:2] - (Y0 + V_INF * t)
    r2 = xi**2 + eta**2

    dT = -(GAMMA - 1.0) * EPSILON**2 / (8.0 * GAMMA * jnp.pi**2) * jnp.exp(1.0 - r2)
    factor = EPSILON / (2.0 * jnp.pi) * jnp.exp(0.5 * (1.0 - r2))
    u = U_INF - factor * eta
    v = V_INF + factor * xi

    T = 1.0 + dT
    rho = T ** (1.0 / (GAMMA - 1.0))  # from p = rho^gamma and T = rho^(gamma-1)
    p = rho**GAMMA

    m_x = rho * u
    m_y = rho * v
    E = p / (GAMMA - 1.0) + 0.5 * rho * (u**2 + v**2)

    return jnp.concatenate([rho, m_x, m_y, E], axis=-1)


def f_init(x: jnp.ndarray) -> jnp.ndarray:
    """Initial condition W(t=0, x)."""
    return exact_sol(jnp.zeros_like(x[..., :1]), x)


W_INF = jnp.array(
    [1.0, U_INF, V_INF, 1.0 / (GAMMA - 1.0) + 0.5 * (U_INF**2 + V_INF**2)]
)


def f_bc_rhs(x: jnp.ndarray, n: jnp.ndarray) -> jnp.ndarray:
    """Far-field Dirichlet target: the constant freestream state.

    Exact to floating-point precision given that R is chosen large enough
    that the vortex perturbation (which decays like exp(-r^2)) is negligible
    at the boundary for every t in DOM_T.
    """
    return W_INF


# ── create the discrete PINN parameters ──────────────────────────────────────

# a fresh SteadyEuler instance is built for every scheme below, so none is
# shared. Every scheme is solved once, at its own nt (NT_EXPLICIT/NT_IMPLICIT
# above, chosen per kind).
SCHEMES = {
    "explicit_euler": (build_explicit_euler_tableau, "explicit"),
    "rk2": (build_rk2_tableau, "explicit"),
    "ssprk3": (build_ssprk3_tableau, "explicit"),
    "rk4": (build_rk4_tableau, "explicit"),
    "rk4_38": (build_rk4_38_tableau, "explicit"),
    "implicit_euler": (build_implicit_euler_tableau, "implicit"),
    "crank_nicolson": (build_crank_nicolson_tableau, "implicit"),
    "qin_zhang": (build_qin_zhang_tableau, "implicit"),
    "pareschi_russo": (build_pareschi_russo_tableau, "implicit"),
    "crouzeix": (build_crouzeix_tableau, "implicit"),
    "alexander": (build_alexander_tableau, "implicit"),
    "dirk_3_4": (build_dirk_3_4_tableau, "implicit"),
    "dirk_4_5": (build_dirk_4_5_tableau, "implicit"),
}

params = {}
for method, (build_tableau, kind) in SCHEMES.items():
    pde = SteadyEuler(
        main_domain=DOM_X, time_domain=DOM_T, gamma=GAMMA, f_bc_rhs=f_bc_rhs
    )
    params[method] = {
        "tableau": build_tableau(),
        "explicit_pde": pde if kind == "explicit" else None,
        "implicit_pde": pde if kind == "implicit" else None,
        "nt": NT_EXPLICIT if kind == "explicit" else NT_IMPLICIT,
    }

in_size = 2
out_size = 4

# ── train the initial condition once; every method below starts from it ─────

key = jax.random.key(SEED)
nn = MLP(in_size=in_size, out_size=out_size, hidden_sizes=[12, 12], key=key)
init_space = ApproximationSpace({"x": 2}, [(nn, "vec", out_size)], model_type="x")

first_method, first_param = next(iter(params.items()))

init_discrete_pinn = DiscretePINN(
    DOM_X,
    DOM_T,
    SAMPLER,
    out_size,
    first_param["nt"],
    first_param["tableau"],
    first_param["explicit_pde"],
    first_param["implicit_pde"],
)

print("Initializing the discrete PINN...")
key, init_discrete_pinn = init_discrete_pinn.initialize(
    key,
    init_space,
    f_init,
    N_EPOCHS_INIT,
    N_COLLOC,
    linesearch="strong-wolfe",
    adaptive_matrix_regularization=True,
    matrix_regularization=1e-2,
)
init_space = init_discrete_pinn.space
print("Initializing the discrete PINN... Done\n")


def run_solve(method: str, param: dict):
    """Solves the advected vortex with a given scheme, at its own nt."""
    key = jax.random.key(SEED)
    discrete_pinn = DiscretePINN(
        DOM_X,
        DOM_T,
        SAMPLER,
        out_size,
        param["nt"],
        param["tableau"],
        param["explicit_pde"],
        param["implicit_pde"],
    )
    print(f"\nSolving with the {method} method...")
    start = time.perf_counter()
    _, discrete_pinn = discrete_pinn.solve(
        key,
        init_space,
        N_EPOCHS,
        N_COLLOC,
        linesearch="strong-wolfe",
        adaptive_matrix_regularization=True,
        matrix_regularization=1e-6,
    )
    jax.block_until_ready(discrete_pinn.space)
    elapsed = time.perf_counter() - start
    print(f"Solving with the {method} method... Done in {elapsed:.2f}s\n")
    return discrete_pinn.space, elapsed


# ── run every scheme once, each at its own nt ────────────────────────────────

t_final = DOM_T[-1]
# results[method] = {"l1": ..., "l2": ..., "linf": ..., "time_seconds": ...}
results: dict[str, dict[str, float]] = {}
spaces_by_method: dict[str, object] = {}

for method, param in params.items():
    space, elapsed = run_solve(method, param)
    key, errors = compute_error_norms(key, space, SAMPLER, exact_sol, t_final)
    results[method] = {**errors, "time_seconds": elapsed}
    spaces_by_method[method] = space

# ── plot: initial condition + final solution of each scheme, single PNG ─────

spaces = [init_space] + [spaces_by_method[method] for method in params]
solutions = [f_init] + [
    (lambda x, t=t_final: exact_sol(jnp.ones((x.shape[0], 1)) * t, x)) for _ in params
]
titles = ["initial condition"] + [
    f"{method} (nt={params[method]['nt']})" for method in params
]

plot_abstract_approx_spaces(
    spaces,
    DOM_X,
    solution=solutions,
    error=solutions,
    title=f"2D advected isentropic vortex, every scheme — t=0 and t={t_final}",
    titles=titles,
)

png_path = Path(__file__).with_suffix(".png")
plt.savefig(png_path)
print(f"\nSaved plot to {png_path}")

# ── reference file: compare against, or record, the results for this machine

json_path = Path(__file__).with_suffix(".json")
nts = {method: param["nt"] for method, param in params.items()}

error_mismatches, timing_warnings = compare_and_update_single_nt_reference(
    json_path,
    list(params),
    nts,
    results,
    SEED,
    error_rtol=ERROR_RTOL,
    error_atol=ERROR_ATOL,
    time_warn_ratio=TIME_WARN_RATIO,
)

if error_mismatches:
    raise AssertionError(
        "Regression test failed:\n"
        + "\n".join(f"  - {msg}" for msg in error_mismatches)
    )

print("\nAll checks passed.")
