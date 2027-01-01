r"""Poisson on the unit disk with a localized source: PINN vs three FBPINN decompositions.

.. math::

    -\Delta u = f \text{ in } \Omega, \qquad u = 0 \text{ on } \partial\Omega

where :math:`\Omega` is the unit disk, :math:`f` manufactured from
:math:`u = (1 - q) (x^2 - y^2) e^{-16 q}` (:math:`q = x^2 + y^2`, a
centre-localized two-lobed blob), and the Dirichlet condition enforced
strongly (:math:`u = (1 - q) \tilde u`).

Four dof-matched approximations (1 185 to 1 348 parameters each): a PINN
``[32, 32]``, and three FBPINN decompositions with one MLP per subdomain --
4 quadrants of the bounding box (``[16, 16]`` each), a central disk of
radius 0.5 plus its ring (``[22, 22]`` each), and that disk plus the ring
split into four quadrant cells (``[14, 14]`` each).
"""

# %%
import timeit

import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (
    FiniteBasisApproximationSpace,
    make_cartesian_window_function,
    make_ring_window_function,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_spaces,
)

N_COLLOC = 1000

DECAY = 16.0
MATRIX_REGULARIZATION = 1e-8

# ── per-method epochs, sized for under 20 s of training on CPU each ──────────
EPOCHS = {
    "PINN": 800,
    "FBPINN, 4 quadrants": 1000,
    "FBPINN, centre + ring": 1300,
    "FBPINN, centre + 4 ring quadrants": 900,
}

# ── dof-matched network sizes: 1 185 / 1 348 / 1 190 / 1 335 parameters ──────
HIDDEN_PINN = [32, 32]
HIDDEN_QUAD = [16, 16]
HIDDEN_RING2 = [22, 22]
HIDDEN_RING5 = [14, 14]


def f_rhs(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``-div(grad u)`` of the manufactured solution, hand-derived and
    checked against autodiff."""
    x, y = xy[0:1], xy[1:2]
    q = x**2 + y**2
    n = x**2 - y**2
    return (
        4.0
        * n
        * scimba.xp.exp(-DECAY * q)
        * (DECAY**2 * q**2 - DECAY * (DECAY + 5.0) * q + 3.0 * (DECAY + 1.0))
    )


def exact_sol(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[:, 0:1], xy[:, 1:2]
    q = x**2 + y**2
    return (1.0 - q) * (x**2 - y**2) * scimba.xp.exp(-DECAY * q)


def post_processing(approx: scimba.xp.ndarray, xy: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return approx * (1.0 - x**2 - y**2)


dx = Disk2D([0.0, 0.0], 1.0, is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], model_type="x", bc=False)

# ── the three FBPINN decompositions ─────────────────────────────────────────
window_quad, n_quad = make_cartesian_window_function(
    [(-1.0, 1.0), (-1.0, 1.0)], 2
)  # 4 quadrant boxes of the bounding box
window_ring2, n_ring2 = make_ring_window_function(
    [0.0, 0.5, 1.0], [False, False]
)  # central disk + ring
window_ring5, n_ring5 = make_ring_window_function(
    [0.0, 0.5, 1.0], [False, True]
)  # central disk + 4 quadrant ring cells

# %%
# ── window functions ─────────────────────────────────────────────────────────

n_grid = 200
coords = scimba.xp.linspace(-1.0, 1.0, n_grid)
xx, yy = scimba.xp.meshgrid(coords, coords, indexing="ij")
grid_pts = scimba.xp.stack([xx.ravel(), yy.ravel()], axis=-1)
outside = scimba.xp.asarray(xx.ravel() ** 2 + yy.ravel() ** 2 > 1.0)

fig, axes = plt.subplots(3, 6, figsize=(24, 12), subplot_kw={"aspect": "equal"})
for ax in axes.ravel():
    ax.set_axis_off()
for row, (name, window, n_sub) in enumerate(
    [
        ("4 quadrants", window_quad, n_quad),
        ("centre + ring", window_ring2, n_ring2),
        ("centre + 4 ring quadrants", window_ring5, n_ring5),
    ]
):
    all_windows = scimba.vmap(lambda p: window.all(p))(grid_pts)
    titles = ["sum of windows"] + [f"window {i}" for i in range(n_sub)]
    for col in range(n_sub + 1):
        field = all_windows.sum(-1) if col == 0 else all_windows[:, col - 1]
        im = axes[row, col].contourf(
            xx,
            yy,
            scimba.xp.where(outside, scimba.xp.nan, field).reshape(n_grid, n_grid),
            levels=20,
        )
        axes[row, col].set_axis_on()
        axes[row, col].set_title(titles[col])
        plt.colorbar(im, ax=axes[row, col])
    axes[row, 0].set_ylabel(name)
fig.suptitle("FBPINN window functions on the disk (overlap 1.5)")
fig.tight_layout()
plt.show()

# %%
# ── the four approximations ─────────────────────────────────────────────────


def make_space(window_function, n_subdomains, hidden_sizes):
    if window_function is None:
        nn = MLP(in_size=2, out_size=1, hidden_sizes=hidden_sizes, key=key)
        return ApproximationSpace(
            {"x": 2},
            [(nn, "scalar", None)],
            model_type="x",
            post_processing=post_processing,
        )
    nets = [
        MLP(in_size=2, out_size=1, hidden_sizes=hidden_sizes, key=key)
        for _ in range(n_subdomains)
    ]
    return FiniteBasisApproximationSpace(
        {"x": 2},
        [(nets, "scalar", None)],
        window_function=window_function,
        model_type="x",
        post_processing=post_processing,
    )


RUNS = {
    "PINN": (None, 1, HIDDEN_PINN),
    "FBPINN, 4 quadrants": (window_quad, n_quad, HIDDEN_QUAD),
    "FBPINN, centre + ring": (window_ring2, n_ring2, HIDDEN_RING2),
    "FBPINN, centre + 4 ring quadrants": (window_ring5, n_ring5, HIDDEN_RING5),
}

# %%
# ── training ─────────────────────────────────────────────────────────────────

results = {}
for label, (window, n_sub, hidden) in RUNS.items():
    n_epochs = EPOCHS[label]
    model = LaplacianDirichletND(
        dx, lambda *args: f_rhs(*args), model_type="x", bc="strong"
    )
    key = scimba.random.key(0)
    space = make_space(window, n_sub, hidden)
    pinn = Projector(model, space, sampler, matrix_regularization=MATRIX_REGULARIZATION)

    start = timeit.default_timer()
    key, pinn = pinn.project(key, space, n_epochs, N_COLLOC)
    end = timeit.default_timer()

    # relative L2 error against the manufactured solution, on a grid
    together = ParamVecFunction.cat(pinn.space.create_variables())
    evaluate = together.vmap_on_physical_variables()
    approx = scimba.xp.asarray(evaluate(pinn.space, grid_pts))[:, 0]
    exact = scimba.xp.asarray(exact_sol(grid_pts))[:, 0]
    gap = scimba.xp.where(outside, 0.0, (approx - exact) ** 2)
    mass = scimba.xp.where(outside, 0.0, exact**2)
    l2_err = float(scimba.xp.sqrt(gap.sum() / mass.sum()))

    results[label] = pinn
    print(
        f"{label:36s} {space.compute_ndof():5d} params, "
        f"{end - start:6.1f} s for {n_epochs} epochs, "
        f"relative L2 error {l2_err:.2e}, "
        f"best loss {float(pinn.best_loss['total']):.2e}"
    )

# %%
# ── comparison panel ─────────────────────────────────────────────────────────

plot_abstract_approx_spaces(
    tuple(pinn.space for pinn in results.values()),
    dx,
    loss=tuple(pinn.losses for pinn in results.values()),
    residual=tuple(pinn.model for pinn in results.values()),
    error=exact_sol,
    title="learning a localized Poisson solution on the disk",
    titles=tuple(results.keys()),
    draw_contours=True,
    n_drawn_contours=20,
)
plt.show()
