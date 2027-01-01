r"""Compares the ENG linesearches and Gram solvers on a classic 2D Poisson PDE.

.. math::

    -\delta u & = f in \Omega

where :math:`x = (x_1, x_2) \in \Omega = (-1, 1) \times (-1, 1)` and :math:`f`
such that :math:`u(x_1, x_2) = \sin(\pi x_1) \sin(\pi x_2)`, with homogeneous
Dirichlet boundary conditions enforced strongly.

The same network (same initialization, same key) is trained several times with
the Energy Natural Gradient optimizer, changing one option at a time.

First comparison — the linesearch:

* ``"logarithmic_grid"`` — fixed grid of ``nb_max_steps`` steps in (0, 1],
  all evaluated in one vmapped pass (default);
* ``"armijo"``           — backtracking until the Armijo condition holds;
* ``"strong-wolfe"``     — bracketing + bisection zoom until the strong
  Wolfe conditions (Armijo + curvature) hold, one ``value_and_grad`` of the
  loss per candidate step.

Second comparison — the dense solver for the natural-gradient system
``G @ d = grad`` (the regularized Gram matrix is SPD):

* ``"cholesky"`` — O(P^3/3) flops (default);
* ``"lu"``       — O(2 P^3/3) flops;
* ``"qr"``       — O(4 P^3/3) flops (historical behavior).

Third comparison — the Gram assembly ``sum_i (w_i/N) J_i^T J_i``:

* ``"vmap"`` — one matmul per residual component, then weighted sum
  (default, historical);
* ``"gemm"`` — single dense GEMM on the ``sqrt(w_i/N)``-scaled flattened
  Jacobian (same result up to round-off).

Fourth comparison — combined configurations, from the historical setup to
the fully optimized one:

* ``qr + log-grid + vmap``       (historical defaults);
* ``cholesky + armijo + vmap``;
* ``cholesky + armijo + gemm``.

The script prints, for each run, the best loss reached and the wall time of
``project()`` (compile included).
"""

import timeit

import jax
import jax.numpy as jnp

from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

N_COLLOC = 1000
N_EPOCHS = 200

LINESEARCHES = ["logarithmic_grid", "armijo", "strong-wolfe"]
GRAM_SOLVERS = ["cholesky", "lu", "qr"]
GRAM_ASSEMBLIES = ["vmap", "gemm"]
CONFIGS = {
    "qr + log-grid + vmap": {
        "gram_solver": "qr",
        "linesearch": "logarithmic_grid",
        "gram_assembly": "vmap",
    },
    "cholesky + armijo + vmap": {
        "gram_solver": "cholesky",
        "linesearch": "armijo",
        "gram_assembly": "vmap",
    },
    "cholesky + armijo + gemm": {
        "gram_solver": "cholesky",
        "linesearch": "armijo",
        "gram_assembly": "gemm",
    },
}

key = jax.random.key(0)


def f_rhs(xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return 2 * jnp.pi**2 * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def post_processing(approx: jnp.ndarray, xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return approx * (x + 1.0) * (1.0 - x) * (y + 1.0) * (1.0 - y)


domain_x = [(-1.0, 1.0), (-1.0, 1.0)]

dx = Square2D(domain_x, is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], bc=False)

model = LaplacianDirichletND(
    dx, lambda *args: f_rhs(*args), bc="strong", model_type="x"
)


def train_once(**projector_kwargs) -> tuple[float, float]:
    """Train the same network/init with the given ENG options.

    Args:
        **projector_kwargs: options forwarded to the Projector
            (e.g. ``linesearch=...``, ``gram_solver=...``).

    Returns:
        The best total loss and the wall time of ``project()`` in seconds.
    """
    # same network / same key for every run
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[24, 24, 24], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
        post_processing=post_processing,
    )

    pinn = Projector(model, space, sampler, **projector_kwargs)

    key_run = jax.random.key(0)
    start = timeit.default_timer()
    key_run, pinn = pinn.project(key_run, space, N_EPOCHS, N_COLLOC)
    end = timeit.default_timer()

    return float(pinn.best_loss["total"]), end - start


def print_results(title: str, results: dict[str, tuple[float, float]]) -> None:
    print("\n")
    print(f"=== {title} ({N_EPOCHS} epochs, N={N_COLLOC}) ===")
    for name, (best_loss, elapsed) in results.items():
        print(
            f"{name:26s}  best loss: {best_loss:.6e}"
            f"   time: {elapsed:7.2f} s  ({elapsed / N_EPOCHS * 1e3:6.1f} ms/epoch)"
        )


# ── comparison 1: linesearches (default solver: cholesky) ────────────────────

results_ls = {}
for linesearch in LINESEARCHES:
    print("\n")
    print(f"@@@@@@@@@@@@@@@ ENG with linesearch = {linesearch} @@@@@@@@@@@@@@@@@@@@@")
    results_ls[linesearch] = train_once(linesearch=linesearch)

# ── comparison 2: Gram solvers (default linesearch: logarithmic_grid) ────────

results_solver = {}
for gram_solver in GRAM_SOLVERS:
    print("\n")
    print(f"@@@@@@@@@@@@@@@ ENG with gram_solver = {gram_solver} @@@@@@@@@@@@@@@@@@@@")
    results_solver[gram_solver] = train_once(gram_solver=gram_solver)

# ── comparison 3: Gram assembly (default linesearch + solver) ────────────────

results_assembly = {}
for gram_assembly in GRAM_ASSEMBLIES:
    print("\n")
    print(f"@@@@@@@@@@@@@@@ ENG with gram_assembly = {gram_assembly} @@@@@@@@@@@@@@@@@")
    results_assembly[gram_assembly] = train_once(gram_assembly=gram_assembly)

# ── comparison 4: combined configurations ────────────────────────────────────

results_config = {}
for name, config in CONFIGS.items():
    print("\n")
    print(f"@@@@@@@@@@@@@@@ ENG with {name} @@@@@@@@@@@@@@@@@")
    results_config[name] = train_once(**config)

print_results("ENG linesearch comparison", results_ls)
print_results("ENG Gram-solver comparison", results_solver)
print_results("ENG Gram-assembly comparison", results_assembly)
print_results("ENG combined-config comparison", results_config)
