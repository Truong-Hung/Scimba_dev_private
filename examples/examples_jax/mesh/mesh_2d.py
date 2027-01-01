"""
Example: using a 2D Mesh with simple and learnable mappings

This script shows what the 2D mesh can do:
1. Building a 2D mesh with fixed (analytic) mappings
2. Building a 2D mesh with learnable mappings (parameters to learn)
3. Learning the mapping parameters to approximate a target mapping
4. Plotting how the mesh evolves during training
"""

import time

import matplotlib.pyplot as plt

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

# =============================================================================
# PART 1: definition of a learnable 2D model
# =============================================================================


class LearnableQuadratic2D(ScimbaPytree):
    """2D quadratic mapping f(x, y) = (alpha * x^2, beta * y^2).

    ``alpha`` and ``beta`` are declared ``trainable(True)``: the default is
    FROZEN, so a field is optimised only because someone said so (see
    ``mesh_1d.py``).
    """

    alpha = trainable(True)
    beta = trainable(True)

    def __init__(self, key=None, alpha_init=1.0, beta_init=1.0):
        self.alpha = scimba.xp.array(alpha_init)
        self.beta = scimba.xp.array(beta_init)

    def __call__(self, x):
        return scimba.xp.array([self.alpha * x[0] ** 2, self.beta * x[1] ** 2])

    def inverse(self, y):
        return scimba.xp.array(
            [scimba.xp.sqrt(y[0] / self.alpha), scimba.xp.sqrt(y[1] / self.beta)]
        )

    def backward(self, y):
        return self.inverse(y)


# =============================================================================
# PART 2: plotting helper for a 2D mesh
# =============================================================================


def plot_mesh_2d(mesh, ax, title="2D mesh", xlim=None, ylim=None):
    """Plot the edges and the quadrature points of a 2D mesh.

    Args:
        mesh: Mesh instance with dim=2
        ax: matplotlib Axes to draw on
        title: Title of the panel
        xlim: Tuple (xmin, xmax) to zoom on a region (optional)
        ylim: Tuple (ymin, ymax) to zoom on a region (optional)
    """
    n_cells = [int(n) for n in mesh.n_cells]

    # Physical nodes from the reference grid [0,1]^2
    grids = [scimba.xp.linspace(0, 1, n + 1) for n in n_cells]
    mesh_grids = scimba.xp.meshgrid(*grids, indexing="ij")
    nodes_ref = scimba.xp.stack([g.ravel() for g in mesh_grids], axis=-1)
    nodes_phys = mesh.mapping.local_mapping(nodes_ref)
    nodes = nodes_phys.reshape(*(n + 1 for n in n_cells), 2)

    # Vertical edges (x=const)
    for i in range(n_cells[0] + 1):
        for j in range(n_cells[1]):
            p1 = nodes[i, j]
            p2 = nodes[i, j + 1]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "b-", lw=0.8, alpha=0.6)

    # Horizontal edges (y=const)
    for i in range(n_cells[0]):
        for j in range(n_cells[1] + 1):
            p1 = nodes[i, j]
            p2 = nodes[i + 1, j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "r-", lw=0.8, alpha=0.6)

    # Quadrature points of every cell
    x_all = mesh.evaluate_mesh_points()  # (n_cells_total, n_gauss, 2)
    pts = x_all.reshape(-1, 2)
    ax.scatter(pts[:, 0], pts[:, 1], s=6, c="black", zorder=5, alpha=0.7)

    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.2)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


# =============================================================================
# PART 3: mesh test with fixed analytic mappings
# =============================================================================

# 2D mappings:
# - identity     : f(x, y) = (x, y),           inverse: (x, y)
# - x^2 componentwise: f(x, y) = (x^2, y^2), inverse: (sqrt(x), sqrt(y))
mapping_id = InvertibleFunction(lambda x: x, lambda y: y)
mapping_x2_2d = InvertibleFunction(lambda x: x**2, lambda y: scimba.xp.sqrt(y))

print("\n\n@@@@@@@@@@@@@@@@ Test 1: 2D mesh with a fixed x^2 mapping @@@@@@@@@@@@@@@")
# A 2D mesh with (10, 10) cells and 4 quadrature points per direction
# The composed mapping is identity, then x^2 componentwise
m = Mesh(
    dim=2,
    n_cells=(10, 10),
    ref_quad=UnitSquareTensorized(dim=2, order=4),
    mapping=Mapping(mappings=[mapping_id, mapping_x2_2d]),
)

# Compile (JIT) and evaluate the mesh
evaluate_jit = scimba.jit(m.evaluate_mesh_points)

# First run (compilation)
start = time.perf_counter()
y = evaluate_jit()
scimba.block_until_ready(y)
end = time.perf_counter()
print(f"First evaluation (compilation): {end - start:.6f} s, shape: {y.shape}")

# Second run (already compiled, faster)
start = time.perf_counter()
y = evaluate_jit()
scimba.block_until_ready(y)
end = time.perf_counter()
print(f"Second evaluation (compiled): {end - start:.6f} s, shape: {y.shape}")

w_all, x_all = m.evaluate_mesh_weights_points()
print("w_all shape:", w_all.shape)
print("x_all shape:", x_all.shape)

print("\n\n@@@@@@@@@@@@@@@@ Test 2: 2D mesh with a learnable mapping @@@@@@@@@@@@@@@")

# A learnable model with alpha=2.0, beta=1.5
model = LearnableQuadratic2D(alpha_init=2.0, beta_init=1.5)

m2 = Mesh(
    dim=2,
    n_cells=(20, 20),
    ref_quad=UnitSquareTensorized(dim=2, order=4),
    mapping=Mapping(mappings=[mapping_id, model]),
)

evaluate_jit = scimba.jit(m2.evaluate_mesh_points)

start = time.perf_counter()
y = evaluate_jit()
scimba.block_until_ready(y)
end = time.perf_counter()
print(f"First evaluation (20x20 cells): {end - start:.6f} s, shape: {y.shape}")

start = time.perf_counter()
y = evaluate_jit()
scimba.block_until_ready(y)
end = time.perf_counter()
print(f"Second evaluation (compiled): {end - start:.6f} s, shape: {y.shape}")

# =============================================================================
# PART 4: training a learnable 2D mapping
# =============================================================================

print(
    "\n\n@@@@@@@@@@@@@@@@ Test 3: learning the parameters alpha and beta @@@@@@@@@@@@@@@"
)
print(
    "Goal: learn a mapping (alpha*x^2, beta*y^2) "
    "that approximates the target mapping (alpha=3.0, beta=2.5)"
)

# Initial model (to learn)
model_test = LearnableQuadratic2D(alpha_init=2.0, beta_init=1.5)
print(f"Initial alpha: {model_test.alpha}, initial beta: {model_test.beta}")

# Target model (to approximate)
model_target = LearnableQuadratic2D(alpha_init=3.0, beta_init=2.5)

# The corresponding meshes
mapping_learnable = Mapping(mappings=[mapping_id, model_test])
mapping_target = Mapping(mappings=[mapping_id, model_target])

mesh_learnable = Mesh(
    dim=2,
    n_cells=(10, 10),
    ref_quad=UnitSquareTensorized(dim=2, order=4),
    mapping=mapping_learnable,
)

mesh_target = Mesh(
    dim=2,
    n_cells=(10, 10),
    ref_quad=UnitSquareTensorized(dim=2, order=4),
    mapping=mapping_target,
)

# Points of the target mesh (data to approximate)
y_target_mesh = mesh_target.evaluate_mesh_points()
print(f"Target mesh points: {y_target_mesh.shape}")


def loss_fn_mesh(model_param):
    """Loss on the points of the 2D mesh.

    A temporary mesh is built with the current model, its points are evaluated
    and compared with the target points (mean squared error).
    """
    mapping_current = Mapping(mappings=[mapping_id, model_param])
    mesh_current = Mesh(
        dim=2,
        n_cells=(10, 10),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=mapping_current,
    )
    y_pred = mesh_current.evaluate_mesh_points()
    return scimba.xp.mean((y_pred - y_target_mesh) ** 2)


# The gradient function
grad_fn = scimba.grad(loss_fn_mesh)
learning_rate = 0.5

# Store the history of the parameters and of the loss
models = [model_test]
alphas = [float(model_test.alpha)]
betas = [float(model_test.beta)]
losses = [float(loss_fn_mesh(model_test))]

print(f"Initial loss: {losses[-1]:.6f}")

# Training loop: gradient descent steps
current_model = model_test
for step in range(30):
    # Gradient of the loss with respect to the model parameters
    grads = grad_fn(current_model)

    # Update alpha and beta together
    current_model = scimba.tree_util.tree_map(
        lambda p, g: p - learning_rate * g, current_model, grads
    )

    # Store and evaluate
    models.append(current_model)
    alphas.append(float(current_model.alpha))
    betas.append(float(current_model.beta))
    losses.append(float(loss_fn_mesh(current_model)))

    print(
        f"Step {step + 1}: α = {current_model.alpha:.4f}, β = {current_model.beta:.4f}, "
        f"loss = {losses[-1]:.8f}, "
        f"grad_α = {grads.alpha:.6f}, grad_β = {grads.beta:.6f}"
    )

print(f"\nHistory of alpha: {[f'{a:.4f}' for a in alphas]}")
print(f"History of beta:  {[f'{b:.4f}' for b in betas]}")
print("Target alpha: 3.0000, target beta: 2.5000")

# =============================================================================
# PART 5: plots
# =============================================================================

print("\n\n@@@@@@@@@@@@@@@@ Plots @@@@@@@@@@@@@@@")

fig = plt.figure(figsize=(18, 10))

# Common zoom: lower-left corner, where the quadratic compression shows most
zoom_xlim = (0.0, 0.2)
zoom_ylim = (0.0, 0.2)

# ---- Row 1: initial, final and target meshes ----
ax1 = fig.add_subplot(2, 3, 1)
mesh_initial = Mesh(
    dim=2,
    n_cells=(10, 10),
    ref_quad=UnitSquareTensorized(dim=2, order=4),
    mapping=Mapping(mappings=[mapping_id, models[0]]),
)
plot_mesh_2d(
    mesh_initial,
    ax1,
    title=f"Initial: α={alphas[0]:.2f}, β={betas[0]:.2f}",
    xlim=zoom_xlim,
    ylim=zoom_ylim,
)

ax2 = fig.add_subplot(2, 3, 2)
mesh_final = Mesh(
    dim=2,
    n_cells=(10, 10),
    ref_quad=UnitSquareTensorized(dim=2, order=4),
    mapping=Mapping(mappings=[mapping_id, models[-1]]),
)
plot_mesh_2d(
    mesh_final,
    ax2,
    title=f"Final: α={alphas[-1]:.4f}, β={betas[-1]:.4f}",
    xlim=zoom_xlim,
    ylim=zoom_ylim,
)

ax3 = fig.add_subplot(2, 3, 3)
plot_mesh_2d(
    mesh_target, ax3, title="Target: α=3.00, β=2.50", xlim=zoom_xlim, ylim=zoom_ylim
)

# ---- Row 2: history of the parameters and of the loss ----
ax4 = fig.add_subplot(2, 3, 4)
steps = range(len(alphas))
ax4.plot(steps, alphas, "bo-", linewidth=2, markersize=8, label="α")
ax4.axhline(
    y=3.0, color="b", linestyle="--", linewidth=1.5, label="Target α=3.0", alpha=0.5
)
ax4.plot(steps, betas, "rs-", linewidth=2, markersize=8, label="β")
ax4.axhline(
    y=2.5, color="r", linestyle="--", linewidth=1.5, label="Target β=2.5", alpha=0.5
)
ax4.set_xlabel("Step", fontsize=12)
ax4.set_ylabel("Parameter value", fontsize=12)
ax4.set_title("History of α and β", fontsize=13)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

ax5 = fig.add_subplot(2, 3, 5)
ax5.semilogy(steps, losses, "go-", linewidth=2, markersize=8)
ax5.set_xlabel("Step", fontsize=12)
ax5.set_ylabel("Loss (MSE)", fontsize=12)
ax5.set_title("Loss convergence", fontsize=13)
ax5.grid(True, alpha=0.3)

# ---- Reference mesh with the fixed x^2 mapping ----
ax6 = fig.add_subplot(2, 3, 6)
plot_mesh_2d(m, ax6, title="Fixed x² mapping (10×10 cells)")

plt.tight_layout()
plt.show()
