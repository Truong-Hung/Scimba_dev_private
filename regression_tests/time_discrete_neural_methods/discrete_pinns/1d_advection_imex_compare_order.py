r"""Solves the advection equation in 1D using a discrete PINN.

.. math::

    \partial_t u + c \partial_{x} u & = f in \Omega \times (0, T) \\
    \partial_x u & = g on \partial \Omega \times (0, T) \\
    u & = u_0 on \Omega \times {0}

where :math:`u: \partial \Omega \times (0, T) \to \mathbb{R}` is the unknown function,
:math:`\Omega \subset \mathbb{R}` is the spatial domain and
:math:`(0, T) \subset \mathbb{R}` is the time domain.

The equation is solved on a segment domain; weak (homogeneous Dirichlet)
boundary conditions and natural gradient preconditioning are used.

We solve the equation using IMEX methods,
where c is split into a slow and a fast component,
the former treated explicitly and the latter implicitly.

This is a regression test: for each IMEX scheme, it sweeps a list of ``nt``
values (the number of time steps), measures the relative L1/L2/Linf error at
the final time, and checks that the observed order of convergence matches the
scheme's theoretical order.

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
from scimba_jax.physical_models.temporal_pde.advection import SteadyAdvectionND
from scimba_jax.plots.plots_nd import plot_abstract_approx_spaces
from scimba_jax.regression_testing.convergence_reference import (
    compare_and_update_reference,
    compute_error_norms,
    compute_observed_orders,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_ars222_tableau,
    build_imex_euler_tableau,
    build_midpoint_tableau,
)

# ── reproducibility ─────────────────────────────────────────────────────────
SEED = 0

# ── numerical parameters ─────────────────────────────────────────────────────
N_COLLOC = 1000
N_BC_COLLOC = 200
N_EPOCHS_INIT = 150
N_EPOCHS = 25

# number of time steps swept for the order-of-convergence study,
# one list per method
NT_LISTS = {
    "imex_euler": [80, 160, 320],
    "midpoint": [10, 20, 40],
    "ars222": [10, 20, 40],
}
# the solution plot uses each method's own finest nt (NT_LISTS[method][-1]),
# so no extra solve is needed beyond the convergence sweep

# tolerances for the order test and for the comparison against the JSON
# reference (see the "reference file" section at the bottom of the script)
ORDER_TOLERANCE = 0.3
ERROR_RTOL = 1e-3
ERROR_ATOL = 1e-10
ORDER_RTOL = 1e-2
# wall-clock time is inherently noisy (machine load, thermal throttling...):
# timing discrepancies are only reported as warnings, never as failures
TIME_WARN_RATIO = 1.1

DOM_X = Segment1D((0.0, 1.0), is_main_domain=True)
DOM_T = (0.0, 0.5)
SAMPLER = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")

SLOW_VELOCITY = 0.1
FAST_VELOCITY = 0.9
VELOCITY = SLOW_VELOCITY + FAST_VELOCITY

EXPECTED_ORDERS = {"imex_euler": 1, "midpoint": 2, "ars222": 2}


def exact_sol(t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Computes the exact solution of the advection equation in 1D.

    Args:
        t: time values, shape (1,)
        x: spatial values, shape (1,)

    Returns:
        The exact solution of the advection equation in 1D, shape (1,)
    """
    return jnp.exp(-((x - (0.25 + VELOCITY * t)) ** 2) * 150)


def f_init(x: jnp.ndarray) -> jnp.ndarray:
    """Computes the initial condition of the advection equation in 1D.

    Args:
        x: spatial values, shape (1,)

    Returns:
        The initial condition of the advection equation in 1D, shape (1,)
    """
    t = jnp.zeros_like(x)
    return exact_sol(t, x)


# ── create the discrete PINN parameters ──────────────────────────────────────

params = {
    "imex_euler": {
        "tableau": build_imex_euler_tableau(),
        "explicit_pde": SteadyAdvectionND(DOM_X, DOM_T, SLOW_VELOCITY),
        "implicit_pde": SteadyAdvectionND(DOM_X, DOM_T, FAST_VELOCITY),
    },
    "midpoint": {
        "tableau": build_midpoint_tableau(),
        "explicit_pde": SteadyAdvectionND(DOM_X, DOM_T, SLOW_VELOCITY),
        "implicit_pde": SteadyAdvectionND(DOM_X, DOM_T, FAST_VELOCITY),
    },
    "ars222": {
        "tableau": build_ars222_tableau(),
        "explicit_pde": SteadyAdvectionND(DOM_X, DOM_T, SLOW_VELOCITY),
        "implicit_pde": SteadyAdvectionND(DOM_X, DOM_T, FAST_VELOCITY),
    },
}

in_size = 1
out_size = 1

# ── train the initial condition once; every (method, nt) run below starts ──
# ── from this same fitted initial condition ─────────────────────────────────

key = jax.random.key(SEED)
nn = MLP(in_size=in_size, out_size=out_size, hidden_sizes=[12] * 2, key=key)
init_space = ApproximationSpace({"x": 1}, [(nn, "scalar", None)], model_type="x")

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
    key, init_space, f_init, N_EPOCHS_INIT, N_COLLOC, n_bc_colloc=N_BC_COLLOC
)
init_space = init_discrete_pinn.space
print("Initializing the discrete PINN... Done\n")


def run_solve(method: str, param: dict, nt: int):
    """Solves the advection equation with a given method and number of time steps.

    Args:
        method: the name of the IMEX method.
        param: the method's tableau/explicit_pde/implicit_pde dict.
        nt: the number of time steps.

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
    _, discrete_pinn = discrete_pinn.solve(
        key, init_space, N_EPOCHS, N_COLLOC, n_bc_colloc=N_BC_COLLOC
    )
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
        space, elapsed = run_solve(method, param, nt)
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
    title=f"1D advection, IMEX schemes — t=0 and t={t_final}",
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
