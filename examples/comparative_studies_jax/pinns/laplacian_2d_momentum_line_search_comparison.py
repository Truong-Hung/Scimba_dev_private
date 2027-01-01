r"""Compares Momentum with and without a Lyapunov line search on a 2D Poisson PDE.

.. math::

    -\delta u & = f in \Omega

where :math:`x = (x_1, x_2) \in \Omega = (-1, 1) \times (-1, 1)` and :math:`f`
such that :math:`u(x_1, x_2) = \sin(\pi x_1) \sin(\pi x_2)`, with homogeneous
Dirichlet boundary conditions enforced strongly.

The same network (same initialization, same key) is trained with:

* ``"Adam"``, with its defaults, for ``N_EPOCHS`` and for ``3 * N_EPOCHS``
  epochs (about the wall time of the line searches);
* ``"Momentum"``, the constant-step rule ``v <- b1 v + eta grad R``,
  ``theta <- theta - eta v``, with its default ``eta = 1`` and with
  ``eta = 0.0316``;
* ``"LC-Momentum"`` and ``"LCD-Momentum"``, the same update with ``eta``
  chosen at every epoch by the Lyapunov line searches of
  [Bensaid Poette Turpault 2024], with their defaults.

Each configuration runs twice: with new collocation points at every epoch
(the default) and with one set of points drawn before the first epoch
(``resample=False``).

The script prints, for each run, the best loss, the relative L2 error,
the wall time of ``project()`` (compilation included) and,
for the line searches, the average number of trials per epoch. It then plots
the loss histories and the step size accepted at each epoch.
"""

import timeit

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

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
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    ScimbaLcdMomentum,
    ScimbaLcMomentum,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

N_COLLOC = 1000
N_EPOCHS = 1000

# (label, optimizer name or line-search class, optimizer kwargs, epochs)
RUNS = [
    ("Adam", "Adam", {}, N_EPOCHS),
    ("Adam, 3x epochs", "Adam", {}, 3 * N_EPOCHS),
    ("Momentum, eta 1", "Momentum", {}, N_EPOCHS),
    ("Momentum, eta 0.0316", "Momentum", {"learning_rate": 0.0316}, N_EPOCHS),
    ("LC-Momentum", ScimbaLcMomentum, {}, N_EPOCHS),
    ("LCD-Momentum", ScimbaLcdMomentum, {}, N_EPOCHS),
]


def f_rhs(xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return 2 * jnp.pi**2 * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def exact_sol(xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[:, 0:1], xy[:, 1:2]
    return jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def post_processing(approx: jnp.ndarray, xy: jnp.ndarray) -> jnp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return approx * (x + 1.0) * (1.0 - x) * (y + 1.0) * (1.0 - y)


def recorded(base: type, n_epochs: int) -> type:
    """``base``, also storing the step accepted at each epoch in its state.

    Only for the plots: the optimizers themselves keep the last step and the
    total number of trials, not their history.

    Args:
        base: a line-search class, ``ScimbaLcMomentum`` or ``ScimbaLcdMomentum``.
        n_epochs: the length of the history.

    Returns:
        The recording subclass.
    """

    class Recorded(base):
        def _init_state(self, theta):
            state = super()._init_state(theta)
            state["eta_history"] = jnp.zeros(n_epochs, dtype=theta.dtype)
            return state

        def _rule(self, theta, gradient, state, unravel, value_and_grad_fn):
            core = {k: v for k, v in state.items() if k != "eta_history"}
            updates, new = super()._rule(
                theta, gradient, core, unravel, value_and_grad_fn
            )
            new["eta_history"] = state["eta_history"].at[state["count"]].set(new["eta"])
            return updates, new

    return Recorded


domain_x = [(-1.0, 1.0), (-1.0, 1.0)]
dx = Square2D(domain_x, is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], bc=False)
model = LaplacianDirichletND(
    dx, lambda *args: f_rhs(*args), bc="strong", model_type="x"
)

grid_1d = np.linspace(-1.0, 1.0, 101)
grid_x, grid_y = np.meshgrid(grid_1d, grid_1d)
grid = jnp.asarray(np.stack([grid_x.ravel(), grid_y.ravel()], axis=1))
u_ref = exact_sol(grid)


def train_once(optimizer, optimizer_kwargs: dict, n_epochs: int, resample: bool):
    """Train the same network/init with one optimizer.

    Args:
        optimizer: an optimizer name, or a line-search class.
        optimizer_kwargs: its hyper-parameters.
        n_epochs: the number of epochs.
        resample: whether to draw new collocation points at every epoch.

    Returns:
        The trained projector and the wall time of ``project()`` in seconds.
    """
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[32, 32], key=jax.random.key(0))
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
        post_processing=post_processing,
    )
    if isinstance(optimizer, str):
        pinn = Projector(model, space, sampler, optimizer=optimizer, **optimizer_kwargs)
    else:
        # A line-search class, wrapped to record its steps: build it on the
        # projector's own loss and partition, then hand it over.
        reference = Projector(model, space, sampler, optimizer="Adam")
        instance = recorded(optimizer, n_epochs)(
            space,
            reference.losses_function,
            reference.partition,
            reference.combine,
            **optimizer_kwargs,
        )
        pinn = Projector(model, space, sampler, optimizer=instance)

    start = timeit.default_timer()
    _, pinn = pinn.project(
        jax.random.key(0), space, n_epochs, N_COLLOC, resample=resample
    )
    return pinn, timeit.default_timer() - start


results = {}
for resample in (True, False):
    mode = "resampled" if resample else "fixed points"
    print(f"\n=== {mode} ({N_COLLOC} collocation points) ===")
    for label, optimizer, optimizer_kwargs, n_epochs in RUNS:
        pinn, elapsed = train_once(optimizer, optimizer_kwargs, n_epochs, resample)
        u = pinn.evaluate(grid).reshape(u_ref.shape)
        rel_l2 = float(jnp.linalg.norm(u - u_ref) / jnp.linalg.norm(u_ref))
        line = (
            f"{label:22s} epochs {n_epochs:5d}  best loss {float(pinn.best_loss['total']):.3e}"
            f"  rel. L2 {rel_l2:.3e}  time {elapsed:6.1f} s"
        )
        state = pinn.optimizer.state
        if "n_trials" in state:
            line += f"  trials/epoch {float(state['n_trials'] / state['count']):.2f}"
        print(line)
        results[mode, label] = pinn

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, mode in zip(axes[:2], ("resampled", "fixed points")):
    for label, _, _, n_epochs in RUNS:
        if n_epochs != N_EPOCHS or label == "Momentum, eta 1":
            continue
        history = np.asarray(results[mode, label].losses.losses_history["total"])
        ax.semilogy(history, label=label, linewidth=1)
    ax.set_title(f"training loss, {mode}")
    ax.set_xlabel("epoch")
    ax.legend()
for mode in ("resampled", "fixed points"):
    for label in ("LC-Momentum", "LCD-Momentum"):
        eta = np.asarray(results[mode, label].optimizer.state["eta_history"])
        axes[2].semilogy(eta, label=f"{label}, {mode}", linewidth=1)
axes[2].set_title("accepted step size")
axes[2].set_xlabel("epoch")
axes[2].legend()
plt.tight_layout()
plt.show()
