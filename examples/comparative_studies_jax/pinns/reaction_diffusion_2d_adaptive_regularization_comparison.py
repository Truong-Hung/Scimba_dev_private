r"""Compares fixed vs. adaptive ENG matrix regularization on a reaction-diffusion PDE.

.. math::

    -\delta u + u & = f in \Omega

where :math:`x = (x_1, x_2) \in \Omega = (0, 1) \times (0, 1)` and :math:`f`
such that :math:`u(x_1, x_2) = \sin(\pi x_1) \sin(\pi x_2)`, with homogeneous
Dirichlet boundary conditions enforced strongly. This is the JAX port of the
Levenberg-Marquardt-style ``adaptive_matrix_regularization`` option of the
torch ``EnergyNaturalGradientPreconditioner``
(``examples/examples_torch/pinns/stationary_pdes/elliptic_pdes/reaction_diffusion_2d_square_parametric.py``
is the torch example that turns it on).

With a *fixed* ``matrix_regularization``, the Energy Natural Gradient
optimizer's Gram-matrix damping has to be hand-tuned: too large and the
natural-gradient step degenerates into a tiny, slow gradient step; too small
and the (near-singular, early in training) Gram matrix produces a huge,
unstable step that the linesearch keeps rejecting. With
``adaptive_matrix_regularization=True`` the damping is adjusted every epoch
à la Levenberg-Marquardt: relaxed when the linesearch accepts the full step
immediately, tightened when it fails outright.

``adaptive_matrix_regularization`` supports two linesearches, each exposing
a different "was the undamped step trustworthy?" signal: with
``linesearch="armijo"``, zero backtracking steps; with
``linesearch="strong-wolfe"``, zero bisection ("zoom") evaluations past the
initial trial step ``alpha=1``. The script compares all four combinations of
{fixed, adaptive} regularization x {Armijo, strong-Wolfe} linesearch.

The same network (same initialization, same key) is trained several times
from a range of initial ``matrix_regularization`` values, once per
combination above. The script prints the best loss reached for each run and
plots the loss histories in a 2x2 grid: the fixed-regularization runs should
show a strong dependency on the initial value (for either linesearch), while
the adaptive runs should converge similarly regardless of where they
started, whichever linesearch drives the adaptation.
"""

# %%

import timeit

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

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
from scimba_jax.physical_models.elliptic_pde.general_elliptic import GeneralElliptic

N_COLLOC = 2000
N_EPOCHS = 500

# a deliberately wide range: a good default, a much-too-large value (heavy
# damping), and much-too-small values (near-singular, undamped Gram matrix)
INITIAL_MATRIX_REGULARIZATIONS = [1e-6, 1e0, 1e-10]

key = jax.random.key(0)


def f_rhs(xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return (2 * jnp.pi**2 + 1.0) * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def exact_sol(xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[:, 0:1], xy[:, 1:2]
    return jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def post_processing(approx: jnp.ndarray, xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return approx * x * (1.0 - x) * y * (1.0 - y)


domain_x = [(0.0, 1.0), (0.0, 1.0)]

dx = Square2D(domain_x, is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], bc=False)

# -div(grad(u)) + u = f, i.e. A = I, b = None, c = 1
model = GeneralElliptic(
    dx,
    model_type="x",
    f_rhs=lambda *args: f_rhs(*args),
    bc="strong",
    A=jnp.eye(2),
    c=1.0,
)


def train_once(
    linesearch: str = "armijo", **projector_kwargs
) -> tuple[float, jnp.ndarray, float]:
    """Train the same network/init with the given ENG regularization options.

    Args:
        linesearch: the linesearch to use, ``"armijo"`` or ``"strong-wolfe"``.
        **projector_kwargs: options forwarded to the Projector (e.g.
            ``matrix_regularization=...``, ``adaptive_matrix_regularization=...``).

    Returns:
        The best total loss, the loss history, and the wall time of
        ``project()`` in seconds.
    """
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
        post_processing=post_processing,
    )

    pinn = Projector(model, space, sampler, linesearch=linesearch, **projector_kwargs)

    key_run = jax.random.key(0)
    start = timeit.default_timer()
    key_run, pinn = pinn.project(key_run, space, N_EPOCHS, N_COLLOC)
    end = timeit.default_timer()

    return (
        float(pinn.best_loss["total"]),
        pinn.losses.losses_history["total"],
        end - start,
    )


# (linesearch, adaptive) -> {reg: (best_loss, history, wall_time)}
results: dict[tuple[str, bool], dict[float, tuple[float, jnp.ndarray, float]]] = {
    ("armijo", False): {},
    ("armijo", True): {},
    ("strong-wolfe", False): {},
    ("strong-wolfe", True): {},
}

for reg in INITIAL_MATRIX_REGULARIZATIONS:
    for linesearch, adaptive in results:
        print(
            f"\n@@@@@@@@@@@@@@@ {linesearch}, "
            f"{'adaptive' if adaptive else 'fixed'} matrix_regularization "
            f"(start = {reg:.0e}) @@@@@@@@@@@@@@@@"
        )
        results[(linesearch, adaptive)][reg] = train_once(
            linesearch=linesearch,
            matrix_regularization=reg,
            adaptive_matrix_regularization=adaptive,
        )

print(
    f"\n\n=== fixed vs. adaptive regularization, armijo vs. strong-wolfe "
    f"({N_EPOCHS} epochs, N={N_COLLOC}) ==="
)
print(
    f"{'initial reg.':>14s}  {'fixed (armijo)':>16s}  {'adaptive (armijo)':>19s}  "
    f"{'fixed (wolfe)':>16s}  {'adaptive (wolfe)':>18s}"
)
for reg in INITIAL_MATRIX_REGULARIZATIONS:
    best_fixed_armijo, _, _ = results[("armijo", False)][reg]
    best_adaptive_armijo, _, _ = results[("armijo", True)][reg]
    best_fixed_wolfe, _, _ = results[("strong-wolfe", False)][reg]
    best_adaptive_wolfe, _, _ = results[("strong-wolfe", True)][reg]
    print(
        f"{reg:14.0e}  {best_fixed_armijo:16.3e}  {best_adaptive_armijo:19.3e}  "
        f"{best_fixed_wolfe:16.3e}  {best_adaptive_wolfe:18.3e}"
    )

fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharey=True, sharex=True)

for ax, (linesearch, adaptive) in zip(axes.flat, results, strict=True):
    label_prefix = "start" if adaptive else "reg"
    for reg in INITIAL_MATRIX_REGULARIZATIONS:
        _, history, _ = results[(linesearch, adaptive)][reg]
        ax.semilogy(history, label=f"{label_prefix} = {reg:.0e}")
    kind = "adaptive" if adaptive else "fixed"
    ax.set_title(f"{kind} matrix_regularization ({linesearch})")
    ax.legend()

for ax in axes[-1, :]:
    ax.set_xlabel("epoch")
for ax in axes[:, 0]:
    ax.set_ylabel("total loss")

plt.tight_layout()
plt.show()

# %%
