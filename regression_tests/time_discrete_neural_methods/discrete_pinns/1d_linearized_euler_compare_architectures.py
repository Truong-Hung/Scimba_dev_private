r"""Solves the linearized Euler equations in 1D using a discrete PINN.

.. math::

    \partial_t p + \partial_x u & = 0 in \Omega \times (0, T) \\
    \partial_t u + \partial_x p & = 0 in \Omega \times (0, T)

where :math:`(p, u): \Omega \times (0, T) \to \mathbb{R}^2` is the unknown field,
:math:`\Omega \subset \mathbb{R}` is the spatial domain and
:math:`(0, T) \subset \mathbb{R}` is the time domain.
Periodic boundary conditions are prescribed through a periodic embedding in
the neural network architecture.

The equation is discretized in time with Runge-Kutta one-step methods and
solved stage-by-stage with PINNs. This is a regression test: for each of
three architectures (MLP, ResNet, PirateNet -- sized to have close to the
same number of degrees of freedom, ~525) and four time-integration schemes
(RK2, RK4,
Pareschi-Russo, DIRK(4,5)), it trains once at a single fixed ``nt`` (chosen
per kind: large enough to keep every explicit scheme stable; much smaller for
the unconditionally-stable implicit schemes, to stay affordable) and records
the resulting relative L1/L2/Linf errors and wall-clock times.

The three networks are sized to have close to the same number of degrees of
freedom (~525): a ResNet block (MLP-of-2-layers) and a PirateNet block
(3 dense layers + U/V gates) each pack more parameters per block than a
plain MLP layer, so matching "width" and "depth" alone does not match
parameter counts -- their hidden sizes/block counts are tuned accordingly.
:class:`ResNet` supports the same periodic embedding as :class:`MLP` and
:class:`PirateNet` -- without it, the ResNet baseline would not respect the
periodic boundary condition at all.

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

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.pirate_net import PirateNet
from scimba_jax.nonlinear_approximation.networks.resnet_mlp import ResNet
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_pinns import (
    DiscretePINN,
)
from scimba_jax.physical_models.temporal_pde.linearized_euler import (
    SteadyLinearizedEuler,
)
from scimba_jax.plots.plots_nd import plot_abstract_approx_spaces
from scimba_jax.regression_testing.convergence_reference import (
    compare_and_update_single_nt_reference,
    compute_error_norms,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_dirk_4_5_tableau,
    build_pareschi_russo_tableau,
    build_rk2_tableau,
    build_rk4_tableau,
)

# ── reproducibility ─────────────────────────────────────────────────────────
SEED = 0

# ── numerical parameters ─────────────────────────────────────────────────────
N_COLLOC = 400
N_EPOCHS_INIT = 400
N_EPOCHS = 10
NT_EXPLICIT = 80
NT_IMPLICIT = 40

ERROR_RTOL = 1e-3
ERROR_ATOL = 1e-10
# wall-clock time is inherently noisy: timing discrepancies are only
# reported as warnings, never as failures
TIME_WARN_RATIO = 1.1

DOM_X = Segment1D((0.0, 2.0), is_main_domain=True)
DOM_T = (0.0, 1.75)
SAMPLER = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")


def exact_sol(t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Computes the exact solution of the linearized Euler equations in 1D.

    Args:
        t: time values, shape (1,)
        x: spatial values, shape (1,)

    Returns:
        The exact solution of the linearized Euler equations in 1D, shape (2,)
    """
    sigma = 0.02
    coeff = 1.0 / jnp.sqrt(4.0 * jnp.pi * sigma)
    x2_plus = ((x - t) % 2.0 - 1.0) ** 2
    x2_minus = ((x + t) % 2.0 - 1.0) ** 2
    p_plus_u = coeff * jnp.exp(-x2_plus / (4.0 * sigma))
    p_minus_u = coeff * jnp.exp(-x2_minus / (4.0 * sigma))
    pressure = 0.5 * (p_plus_u + p_minus_u)
    velocity = 0.5 * (p_plus_u - p_minus_u)
    return jnp.concatenate((pressure, velocity), axis=-1)


def f_init(x: jnp.ndarray) -> jnp.ndarray:
    """Computes the initial condition of the linearized Euler equations in 1D.

    Args:
        x: spatial values, shape (1,)

    Returns:
        The initial condition of the linearized Euler equations in 1D, shape (2,)
    """
    t = jnp.zeros_like(x)
    return exact_sol(t, x)


# ── architectures, sized to have close to the same number of dofs (~525) ────

architectures = {
    "MLP": lambda key: MLP(
        in_size=1,
        out_size=2,
        hidden_sizes=[20, 20],
        key=key,
        embedding="periodic",
        periods=[2.0],
    ),
    "ResNet": lambda key: ResNet(
        in_size=1,
        out_size=2,
        block_class=MLP,
        block_kwargs={
            "in_size": 6,
            "out_size": 6,
            "hidden_sizes": [6],
            "activation": "tanh",
        },
        n_blocks=6,
        key=key,
        embedding="periodic",
        periods=[2.0],
    ),
    "PirateNet": lambda key: PirateNet(
        in_size=1,
        out_size=2,
        hidden_size=7,
        n_blocks=5,
        key=key,
        embedding="periodic",
        periods=[2.0],
    ),
}

# ── time-integration schemes: a fresh SteadyLinearizedEuler is built for
# every (architecture, scheme) combination below, so none is shared ─────────

SCHEMES = {
    "rk2": (build_rk2_tableau, "explicit"),
    "rk4": (build_rk4_tableau, "explicit"),
    "pareschi_russo": (build_pareschi_russo_tableau, "implicit"),
    "dirk_4_5": (build_dirk_4_5_tableau, "implicit"),
}

in_size = 1
out_size = 2

regularization_args = {
    "matrix_regularization": 1e-3,
    "adaptive_matrix_regularization": True,
    "linesearch": "strong-wolfe",
}


def combo_name(arch_name: str, method_name: str) -> str:
    """Combined (architecture, scheme) key used everywhere below."""
    return f"{arch_name}__{method_name}"


def run_solve(
    init_space: object, tableau: object, kind: str, nt: int
) -> tuple[object, float]:
    """Solves the linearized Euler equations with a given scheme, from init_space."""
    pde = SteadyLinearizedEuler(main_domain=DOM_X, time_domain=DOM_T, bc="strong")
    discrete_pinn = DiscretePINN(
        DOM_X,
        DOM_T,
        SAMPLER,
        out_size,
        nt,
        tableau,
        pde if kind == "explicit" else None,
        pde if kind == "implicit" else None,
    )
    key = jax.random.key(SEED)
    start = time.perf_counter()
    _, discrete_pinn = discrete_pinn.solve(
        key, init_space, N_EPOCHS, N_COLLOC, **regularization_args
    )
    jax.block_until_ready(discrete_pinn.space)
    elapsed = time.perf_counter() - start
    return discrete_pinn.space, elapsed


# ── train the initial condition once per architecture; every scheme below
# starts from it ──────────────────────────────────────────────────────────

t_final = DOM_T[-1]
first_tableau_builder, first_kind = next(iter(SCHEMES.values()))
first_nt = NT_EXPLICIT if first_kind == "explicit" else NT_IMPLICIT

# results[combo_name] = {"l1": ..., "l2": ..., "linf": ..., "time_seconds": ...}
results: dict[str, dict[str, float]] = {}
nts: dict[str, int] = {}
spaces_by_combo: dict[str, object] = {}
init_spaces_by_arch: dict[str, object] = {}

key = jax.random.key(SEED)
for arch_name, build_nn in architectures.items():
    key, subkey = jax.random.split(key)
    nn = build_nn(subkey)
    space = ApproximationSpace({"x": in_size}, [(nn, "vec", out_size)], model_type="x")

    init_pde = SteadyLinearizedEuler(main_domain=DOM_X, time_domain=DOM_T, bc="strong")
    init_discrete_pinn = DiscretePINN(
        DOM_X,
        DOM_T,
        SAMPLER,
        out_size,
        first_nt,
        first_tableau_builder(),
        init_pde if first_kind == "explicit" else None,
        init_pde if first_kind == "implicit" else None,
        exact_solution=exact_sol,
    )

    print(f"Initializing the discrete PINN ({arch_name})...")
    key, init_discrete_pinn = init_discrete_pinn.initialize(
        key, space, f_init, N_EPOCHS_INIT, N_COLLOC, **regularization_args
    )
    init_spaces_by_arch[arch_name] = init_discrete_pinn.space
    print(f"Initializing the discrete PINN ({arch_name})... Done\n")

for arch_name, init_space in init_spaces_by_arch.items():
    for method_name, (build_tableau, kind) in SCHEMES.items():
        combo = combo_name(arch_name, method_name)
        nt = NT_EXPLICIT if kind == "explicit" else NT_IMPLICIT
        nts[combo] = nt

        print(f"\nSolving with {arch_name} - {method_name} (nt={nt})...")
        space, elapsed = run_solve(init_space, build_tableau(), kind, nt)
        key, errors = compute_error_norms(key, space, SAMPLER, exact_sol, t_final)
        results[combo] = {**errors, "time_seconds": elapsed}
        spaces_by_combo[combo] = space
        print(f"Solving with {arch_name} - {method_name}... Done in {elapsed:.2f}s\n")

# ── plot: initial condition + final solution of each combo, single PNG ──────

combos = list(spaces_by_combo)
spaces = list(init_spaces_by_arch.values()) + [spaces_by_combo[c] for c in combos]
solutions = [f_init for _ in init_spaces_by_arch] + [
    (lambda x, t=t_final: exact_sol(jnp.ones_like(x[..., :1]) * t, x)) for _ in combos
]
titles = [f"{arch_name} (initial condition)" for arch_name in init_spaces_by_arch] + [
    f"{combo} (nt={nts[combo]})" for combo in combos
]

plot_abstract_approx_spaces(
    spaces,
    DOM_X,
    components=[{"pressure": 0}, {"velocity": 1}],
    solution=solutions,
    error=solutions,
    title=f"1D linearized Euler, every architecture x scheme — t=0 and t={t_final}",
    titles=titles,
)

png_path = Path(__file__).with_suffix(".png")
plt.savefig(png_path)
print(f"\nSaved plot to {png_path}")

# ── reference file: compare against, or record, the results for this machine

json_path = Path(__file__).with_suffix(".json")

error_mismatches, timing_warnings = compare_and_update_single_nt_reference(
    json_path,
    combos,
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
