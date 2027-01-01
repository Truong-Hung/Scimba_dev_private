r"""2D Poisson on :math:`(0,1)^2` solved with a classical PINN, an FBPINN
and a Fuse-PINN (FEM-NN): :math:`-\Delta u = f` with :math:`f` manufactured
from :math:`u = \sin(k\pi x_1) \sin(k\pi x_2)` and :math:`k =` ``FREQ``, and
the homogeneous Dirichlet condition enforced strongly by
:math:`u = \varphi \tilde u`, :math:`\varphi = x_1(1-x_1)x_2(1-x_2)`.
The three spaces are dof-matched and trained for the same epochs.
"""

# %%
import timeit

import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (  # noqa: E501
    FiniteBasisApproximationSpace,
    make_cartesian_window_function,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.nodal_overlap_windows import (
    make_unit_square_overlap_windows,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_spaces,
)

N_COLLOC = 2000
N_EPOCHS = 300

BOUNDS = ((0.0, 1.0), (0.0, 1.0))
HIDDEN_PINN = [28, 28]
HIDDEN_NODAL = [4, 4]
N_SUBDOMAINS_PER_AXIS = 5
# 4 x 4 cells split in two triangles each -> 5 x 5 = 25 nodes.
N_CELLS = 4
FREQ = 1


def f_rhs(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * (FREQ * scimba.xp.pi) ** 2
        * scimba.xp.sin(FREQ * scimba.xp.pi * x)
        * scimba.xp.sin(FREQ * scimba.xp.pi * y)
    )


def exact_sol(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[:, 0:1], xy[:, 1:2]
    return scimba.xp.sin(FREQ * scimba.xp.pi * x) * scimba.xp.sin(
        FREQ * scimba.xp.pi * y
    )


def post_processing(
    approx: scimba.xp.ndarray, xy: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return approx * x * (1.0 - x) * y * (1.0 - y)


def net_inventory(n_nets: int) -> list:
    return [
        MLP(in_size=2, out_size=1, hidden_sizes=HIDDEN_NODAL, key=k)
        for k in scimba.random.split(scimba.random.key(0), n_nets)
    ]


dx = Square2D([BOUNDS[0], BOUNDS[1]], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], model_type="x", bc=False)
model = LaplacianDirichletND(
    dx, lambda *args: f_rhs(*args), model_type="x", bc="strong"
)

# %%

print("\n\n")
print("@@@@@@@@@@@@@@@ training a classic PINN @@@@@@@@@@@@@@@@@@@@@@")

key = scimba.random.key(0)

nn = MLP(in_size=2, out_size=1, hidden_sizes=HIDDEN_PINN, key=key)
space = ApproximationSpace(
    {"x": 2}, [(nn, "scalar", None)], model_type="x", post_processing=post_processing
)

print(f"classic PINN: {space.compute_ndof()} dofs in one network")
pinn = Projector(
    model,
    space,
    sampler,
    linesearch="armijo",
)
start = timeit.default_timer()
key, pinn = pinn.project_scan(key, space, N_EPOCHS, N_COLLOC)
end = timeit.default_timer()
print(f"time for {N_EPOCHS} epochs: {end - start:.2f} seconds")
print(f"final loss: {float(pinn.losses.losses_history['total'][-1]):.3e}")

# %%

print("\n\n")
print("@@@@@@@@@@@@@@@ training an FBPINN (5 x 5 Cartesian) @@@@@@@@@@")

window_function_fb, n_fb = make_cartesian_window_function(
    [BOUNDS[0], BOUNDS[1]], N_SUBDOMAINS_PER_AXIS
)
space_fb = FiniteBasisApproximationSpace(
    {"x": 2},
    [(net_inventory(n_fb), "scalar", None)],
    window_function=window_function_fb,
    model_type="x",
    post_processing=post_processing,
)
print(f"FBPINN: {n_fb} networks, {space_fb.compute_ndof()} dofs in total")

fbpinn = Projector(
    model,
    space_fb,
    sampler,
    linesearch="armijo",
    block_diagonal_preconditioning=True,
    n_subdomains=n_fb,
)
start = timeit.default_timer()
key, fbpinn = fbpinn.project_scan(key, space_fb, N_EPOCHS, N_COLLOC)
end = timeit.default_timer()
print(f"time for {N_EPOCHS} epochs: {end - start:.2f} seconds")
print(f"final loss: {float(fbpinn.losses.losses_history['total'][-1]):.3e}")

# %%

print("\n\n")
print("@@@@@@@@@@@@@@@ building the nodal overlap windows @@@@@@@@@@@@")

window_function, n_nodes = make_unit_square_overlap_windows(BOUNDS, (N_CELLS, N_CELLS))
print(f"{n_nodes} FEM-NN nodes, hidden overlaps in the {2 * N_CELLS**2} triangles")

if plot_window_functions := True:
    n_grid = 100
    xs = scimba.xp.linspace(*BOUNDS[0], n_grid)
    ys = scimba.xp.linspace(*BOUNDS[1], n_grid)
    xx, yy = scimba.xp.meshgrid(xs, ys, indexing="ij")
    pts = scimba.xp.stack([xx.ravel(), yy.ravel()], axis=-1)

    # Corner node, centre node, last node.
    interior = (N_CELLS // 2) * (N_CELLS + 1) + (N_CELLS // 2)
    shown = [0, interior, n_nodes - 1]
    count = sum(
        scimba.xp.asarray(
            scimba.vmap(lambda p: window_function(p, j))(pts) > 1e-30
        ).astype(float)
        for j in range(n_nodes)
    )
    fig, axes = plt.subplots(1, len(shown) + 1, figsize=(4 * (len(shown) + 1), 4))
    for ax, i in zip(axes[:-1], shown):
        w = scimba.vmap(lambda p: window_function(p, i))(pts)
        ax.contourf(xx, yy, w.reshape(n_grid, n_grid), levels=20)
        ax.set_title(f"window of node {i}")
        ax.set_aspect("equal")
    im = axes[-1].contourf(xx, yy, count.reshape(n_grid, n_grid), levels=6)
    axes[-1].set_title("number of active windows (flat saturation)")
    axes[-1].set_aspect("equal")
    plt.colorbar(im, ax=axes[-1])
    plt.tight_layout()
    plt.show()

# %%

print("\n\n")
print("@@@@@@@@@@@@@@@ training the Fuse-PINN (FEM-NN) @@@@@@@@@@@@@@")

fuse_space = FiniteBasisApproximationSpace(
    {"x": 2},
    [(net_inventory(n_nodes), "scalar", None)],
    window_function=window_function,
    model_type="x",
    post_processing=post_processing,
)

print(f"Fuse-PINN: {n_nodes} networks, {fuse_space.compute_ndof()} dofs in total")

fuse_pinn = Projector(
    model,
    fuse_space,
    sampler,
    linesearch="armijo",
    block_diagonal_preconditioning=True,
    n_subdomains=n_nodes,
)
start = timeit.default_timer()
key, fuse_pinn = fuse_pinn.project_scan(key, fuse_space, N_EPOCHS, N_COLLOC)
end = timeit.default_timer()
print(f"time for {N_EPOCHS} epochs: {end - start:.2f} seconds")
print(f"final loss: {float(fuse_pinn.losses.losses_history['total'][-1]):.3e}")

# %%

plot_abstract_approx_spaces(
    (pinn.space, fbpinn.space, fuse_pinn.space),
    dx,
    loss=(pinn.losses, fbpinn.losses, fuse_pinn.losses),
    residual=(pinn.model, fbpinn.model, fuse_pinn.model),
    error=exact_sol,
    title="2D laplacian: PINN vs FBPINN vs Fuse-PINN (FEM-NN)",
    titles=("with PINN", "with FBPINN", "with Fuse-PINN"),
    draw_contours=True,
    n_drawn_contours=20,
)
plt.show()

fbpinn.plot_gram_matrix()
fuse_pinn.plot_gram_matrix()
