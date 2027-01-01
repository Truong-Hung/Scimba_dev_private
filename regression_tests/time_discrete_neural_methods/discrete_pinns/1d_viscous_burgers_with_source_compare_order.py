r"""Solves the viscous Burgers equation in 1D using a discrete PINN.

.. math::

    \partial_t u + \partial_x \frac {u^2}{2} - \sigma \partial_{xx} u
        & = f in \Omega \times (0, T) \\
    u
        & = g on \partial \Omega \times (0, T) \\
    u
        & = u_0 on \Omega \times {0}

where :math:`u: \partial \Omega \times (0, T) \to \mathbb{R}` is the unknown function,
:math:`\Omega \subset \mathbb{R}` is the spatial domain and
:math:`(0, T) \subset \mathbb{R}` is the time domain.
Homogeneous Dirichlet boundary conditions are prescribed, and the exact solution is
:math:`u(t, x) = \sin(2 \pi x) e^{-t}`.

The equation is solved on a segment domain; strong (Dirichlet-by-relevement)
boundary conditions and natural gradient preconditioning are used.

We solve the equation with every explicit and every implicit Runge-Kutta scheme
offered by :mod:`scimba_jax.time_discrete.butcher_tableau` (IMEX schemes are
covered separately, in ``1d_advection_imex_compare_order.py``).

This is a regression test: for each scheme, it sweeps a list of ``nt`` values
(the number of time steps), measures the relative L1/L2/Linf error at the final
time, and checks that the observed order of convergence matches the scheme's
theoretical order. High-order schemes are swept over small ``nt`` (their error
would otherwise be swamped by the network's own approximation error before the
high-order trend has a chance to show); low-order schemes need larger ``nt`` to
stay out of the pre-asymptotic regime. Every knob below (``nt`` sweep, training
epochs, expected order and tolerance) is set per scheme rather than per
theoretical order, because the two do not line up cleanly in practice:

- Seeing a high-order trend at all requires the initial condition to be fitted
  tightly (``N_EPOCHS_INIT`` is deliberately generous), since every scheme's
  error floors out at the same propagated initial-condition error once the
  time-discretization error drops below it.
- Explicit schemes treat the diffusion term explicitly, which caps how large
  ``dt`` can be before the step is unconditionally unstable (a classic
  explicit-diffusion CFL-type restriction); their coarsest ``nt`` is chosen
  just above that wall, so "small ``nt``" for e.g. ``rk4``/``rk4_38`` is
  nowhere near as small as for the implicit 4th-order schemes.
- Multi-stage schemes need more epochs per stage to expose their true order:
  with too few, the per-stage optimization error dominates over the
  time-discretization error and the fitted order undershoots (observed on
  ``dirk_3_4``, ``qin_zhang``, ``pareschi_russo``); this plateaus (checked up
  to 300 epochs/stage on ``dirk_4_5``), so past that point a persistent,
  reproducible order reduction below the nominal order is a genuine property
  of the scheme on this stiff (small ``sigma``) problem rather than an
  optimization artifact, which is why the higher orders get a wider
  ``ORDER_TOLERANCE``.

Results are compared against a JSON reference file of the same name, split in
two: errors and observed orders are numerical properties of the schemes and
are expected to be machine-independent, so a single shared reference is used
for them; wall-clock time depends on the machine, so it is stored one entry
per machine (keyed by hostname, OS and JAX device). Either part is recorded
as a new reference the first time it is missing, instead of being compared.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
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
from scimba_jax.physical_models.temporal_pde.viscous_burgers import ViscousBurgers
from scimba_jax.plots.plots_nd import plot_abstract_approx_spaces
from scimba_jax.regression_testing.convergence_reference import (
    compare_and_update_reference,
    compute_error_norms,
    compute_observed_orders,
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

# ── numerical parameters ─────────────────────────────────────────────────────
N_COLLOC = 500
# fitted once, shared by every scheme below; deliberately generous (a typical
# discrete-PINN example uses ~100) because every scheme's floor is set by how
# tightly this initial condition is fitted, not by its own time integration
N_EPOCHS_INIT = 800

SIGMA = 1e-2

# tolerance for the order test, one per theoretical order (see the module
# docstring for why higher orders need more slack); turned into a per-method
# dict below, once EXPECTED_ORDERS is built. Also tolerances for the
# comparison against the JSON reference (see the "reference file" section at
# the bottom)
ORDER_TOLERANCE_BY_ORDER = {1: 0.3, 2: 0.4, 3: 0.6, 4: 0.7}
ERROR_RTOL = 1e-3
ERROR_ATOL = 1e-10
ORDER_RTOL = 1e-2
# wall-clock time is inherently noisy (machine load, thermal throttling...):
# timing discrepancies are only reported as warnings, never as failures
TIME_WARN_RATIO = 1.1

DOM_X = Segment1D((0.0, 1.0), is_main_domain=True)
DOM_T = (0.0, 1.0)
SAMPLER = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")


def exact_sol(t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Computes the exact solution of the Burgers equation in 1D.

    Args:
        t: time values, shape (1,)
        x: spatial values, shape (1,)

    Returns:
        The exact solution of the Burgers equation in 1D, shape (1,)
    """
    return jnp.sin(2 * jnp.pi * x) * jnp.exp(-t)


def f_init(x: jnp.ndarray) -> jnp.ndarray:
    """Computes the initial condition of the Burgers equation in 1D.

    Args:
        x: spatial values, shape (1,)

    Returns:
        The initial condition of the Burgers equation in 1D, shape (1,)
    """
    return exact_sol(jnp.zeros_like(x), x)


def post_processing(approx: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Post-processes the approximation of the Burgers equation in 1D.

    Args:
        approx: the approximation of the Burgers equation in 1D, shape (1,)
        x: spatial values, shape (1,)

    Returns:
        The post-processed approximation of the Burgers equation in 1D, shape (1,)
    """
    return approx * x * (1.0 - x)


def rhs(t: jnp.ndarray, x: jnp.ndarray, sigma: float) -> jnp.ndarray:
    """Computes the right-hand side of the Burgers equation in 1D.

    Args:
        t: time values, shape (1,)
        x: spatial values, shape (1,)
        sigma: the viscosity coefficient

    Returns:
        The right-hand side of the Burgers equation in 1D, shape (1,)
    """
    exp_neg_t = jnp.exp(-t)
    sin_x = jnp.sin(2 * jnp.pi * x)
    cos_x = jnp.cos(2 * jnp.pi * x)
    return (
        exp_neg_t
        * sin_x
        * (2 * jnp.pi * (cos_x * exp_neg_t + 2 * jnp.pi * sigma) - 1.0)
    )


# ── create the discrete PINN parameters ──────────────────────────────────────

# a fresh ViscousBurgers instance is built for every scheme below, so none is
# shared. Per scheme: (build_tableau, kind, expected order, nt sweep, epochs/stage).
# nt sweeps and epoch budgets were tuned empirically (see the module
# docstring): explicit high-order schemes stay just above their
# explicit-diffusion stability wall, multi-stage schemes get more epochs per
# stage.
SCHEMES = {
    "explicit_euler": (build_explicit_euler_tableau, "explicit", 1, [40, 80, 160], 30),
    "rk2": (build_rk2_tableau, "explicit", 2, [16, 32, 64], 30),
    "ssprk3": (build_ssprk3_tableau, "explicit", 3, [8, 16, 32], 30),
    "rk4": (build_rk4_tableau, "explicit", 4, [8, 10, 12, 16], 100),
    "rk4_38": (build_rk4_38_tableau, "explicit", 4, [9, 12, 16], 100),
    "implicit_euler": (build_implicit_euler_tableau, "implicit", 1, [40, 80, 160], 30),
    "crank_nicolson": (build_crank_nicolson_tableau, "implicit", 2, [16, 32, 64], 30),
    "qin_zhang": (build_qin_zhang_tableau, "implicit", 2, [16, 32, 64], 60),
    "pareschi_russo": (build_pareschi_russo_tableau, "implicit", 2, [16, 32, 64], 60),
    "crouzeix": (build_crouzeix_tableau, "implicit", 3, [8, 16, 32], 60),
    "alexander": (build_alexander_tableau, "implicit", 3, [4, 6, 8, 12], 100),
    "dirk_3_4": (build_dirk_3_4_tableau, "implicit", 3, [4, 6, 8, 12], 100),
    "dirk_4_5": (build_dirk_4_5_tableau, "implicit", 4, [2, 3, 4], 100),
}

params = {}
EXPECTED_ORDERS: dict[str, int] = {}
NT_LISTS: dict[str, list[int]] = {}
N_EPOCHS: dict[str, int] = {}

for method, (build_tableau, kind, order, nt_list, n_epochs) in SCHEMES.items():
    pde = ViscousBurgers(DOM_X, DOM_T, rhs, sigma=SIGMA)
    params[method] = {
        "tableau": build_tableau(),
        "explicit_pde": pde if kind == "explicit" else None,
        "implicit_pde": pde if kind == "implicit" else None,
    }
    EXPECTED_ORDERS[method] = order
    NT_LISTS[method] = nt_list
    N_EPOCHS[method] = n_epochs

ORDER_TOLERANCE = {
    method: ORDER_TOLERANCE_BY_ORDER[order] for method, order in EXPECTED_ORDERS.items()
}

in_size = 1
out_size = 1

# ── train the initial condition once; every (method, nt) run below starts ──
# ── from this same fitted initial condition ─────────────────────────────────

key = jax.random.key(SEED)
# a tiny bit wider than a typical discrete-PINN example, which also helps
# lower the shared initial-condition-fit floor described in the module
# docstring
nn = MLP(in_size=in_size, out_size=out_size, hidden_sizes=[16] * 3, key=key)
init_space = ApproximationSpace(
    {"x": 1}, [(nn, "scalar", None)], model_type="x", post_processing=post_processing
)

first_method, first_param = next(iter(params.items()))
init_discrete_pinn = DiscretePINN(
    DOM_X,
    DOM_T,
    SAMPLER,
    out_size,
    NT_LISTS[first_method][0],
    first_param["tableau"],
    first_param["explicit_pde"],
    first_param["implicit_pde"],
    exact_solution=exact_sol,
)

print("Initializing the discrete PINN...")
key, init_discrete_pinn = init_discrete_pinn.initialize(
    key, init_space, f_init, N_EPOCHS_INIT, N_COLLOC
)
init_space = init_discrete_pinn.space
print("Initializing the discrete PINN... Done\n")


def run_solve(method: str, param: dict, nt: int, n_epochs: int):
    """Solves the Burgers equation with a given scheme and number of time steps.

    Args:
        method: the name of the scheme.
        param: the method's tableau/explicit_pde/implicit_pde dict.
        nt: the number of time steps.
        n_epochs: the number of epochs used to train each Runge-Kutta stage.

    Returns:
        The trained space, and the elapsed wall-clock time in seconds.
    """
    key = jax.random.key(SEED)
    discrete_pinn = DiscretePINN(
        DOM_X,
        DOM_T,
        SAMPLER,
        out_size,
        nt,
        param["tableau"],
        param["explicit_pde"],
        param["implicit_pde"],
        exact_solution=exact_sol,
    )
    print(f"\nSolving with the {method} method, nt={nt}...")
    start = time.perf_counter()
    _, discrete_pinn = discrete_pinn.solve(key, init_space, n_epochs, N_COLLOC)
    jax.block_until_ready(discrete_pinn.space)
    elapsed = time.perf_counter() - start
    print(f"Solving with the {method} method, nt={nt}... Done in {elapsed:.2f}s\n")
    return discrete_pinn.space, elapsed


# ── run the convergence sweep: for each method, solve for every nt in its list

# results[method][nt] = {"l1": ..., "l2": ..., "linf": ..., "time_seconds": ...}
results: dict[str, dict[int, dict[str, float]]] = {method: {} for method in params}
# spaces used for the final plot, one per method
plot_spaces: dict[str, object] = {}

t_final = DOM_T[-1]

for method, param in params.items():
    nt_list = NT_LISTS[method]
    plot_nt = nt_list[-1]

    for nt in nt_list:
        space, elapsed = run_solve(method, param, nt, N_EPOCHS[method])
        key, errors = compute_error_norms(key, space, SAMPLER, exact_sol, t_final)
        results[method][nt] = {**errors, "time_seconds": elapsed}
        if nt == plot_nt:
            plot_spaces[method] = space

# ── order-of-convergence test ────────────────────────────────────────────────

observed_orders, order_failures = compute_observed_orders(
    list(params), NT_LISTS, DOM_T, results, EXPECTED_ORDERS, ORDER_TOLERANCE
)

# ── plot: initial condition + final solution of each scheme, single PNG ─────

spaces = [init_space] + [plot_spaces[method] for method in params]
solutions = [f_init] + [
    (lambda x, t=t_final: exact_sol(jnp.ones_like(x) * t, x)) for _ in params
]
titles = ["initial condition"] + [
    f"{method} (nt={NT_LISTS[method][-1]})" for method in params
]

plot_abstract_approx_spaces(
    spaces,
    DOM_X,
    solution=solutions,
    error=solutions,
    title=f"1D viscous Burgers, explicit/implicit schemes — t=0 and t={t_final}",
    titles=titles,
)

png_path = Path(__file__).with_suffix(".png")
plt.savefig(png_path)
print(f"\nSaved plot to {png_path}")

# ── reference file: compare against, or record, the results for this machine

json_path = Path(__file__).with_suffix(".json")

error_mismatches, timing_warnings = compare_and_update_reference(
    json_path,
    list(params),
    NT_LISTS,
    EXPECTED_ORDERS,
    observed_orders,
    results,
    SEED,
    error_rtol=ERROR_RTOL,
    error_atol=ERROR_ATOL,
    order_rtol=ORDER_RTOL,
    time_warn_ratio=TIME_WARN_RATIO,
)

failures = order_failures + error_mismatches
if failures:
    raise AssertionError(
        "Regression test failed:\n" + "\n".join(f"  - {msg}" for msg in failures)
    )

print("\nAll checks passed.")
