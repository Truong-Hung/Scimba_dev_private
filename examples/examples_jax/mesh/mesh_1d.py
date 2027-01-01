"""
Example: using Mesh1D with simple and learnable mappings

This script shows what the 1D mesh can do:
1. Building a mesh with fixed (analytic) mappings
2. Building a mesh with learnable mappings (neural networks)
3. Learning the mapping parameters to approximate a target mapping
4. Plotting how the mesh evolves during training
"""

import time

import matplotlib.pyplot as plt

import scimba

# from scimba_jax.linear_approximation.meshes.mesh_1d import Mesh1D
from scimba_jax.linear_approximation.meshes.mesh import Mesh as Mesh1D
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

# =============================================================================
# PART 1: definition of a learnable model
# =============================================================================


class LearnableQuadratic(ScimbaPytree):
    """Quadratic mapping f(x) = alpha * x^2 with a learnable alpha.

    ``alpha`` is declared ``trainable(True)``: the default is FROZEN, so a
    field is optimised only because someone said so. Here the descent is a
    direct ``scimba.grad`` on the model, which would differentiate with
    respect to every child of the pytree anyway; the declaration states the
    intent where it is read, and it is what counts as soon as this mapping
    goes through a projector.
    """

    alpha = trainable(True)

    def __init__(self, key=None, init_value=1.0):
        self.alpha = scimba.xp.array(init_value)

    def __call__(self, x):
        return self.alpha * x**2

    def inverse(self, y):
        return scimba.xp.sqrt(y / self.alpha)


# =============================================================================
# PART 2: mesh test with fixed analytic mappings
# =============================================================================

# Two simple mappings:
# - identity: f(x) = x, inverse f^{-1}(y) = y  (no deformation)
# - x^2     : f(x) = x^2, inverse f^{-1}(y) = sqrt(y)  (compression towards zero)
mapping_id = InvertibleFunction(lambda x: x, lambda y: y)
mapping_x2 = InvertibleFunction(lambda x: x**2, lambda y: scimba.xp.sqrt(y))

print("\n\n@@@@@@@@@@@@@@@@ Test 1: mesh with a fixed x^2 mapping @@@@@@@@@@@@@@@")
# A mesh with 20 cells and 4 quadrature points per cell (order=4)
# The mapping composes identity (on x) and x^2 (on the deformation)
m = Mesh1D(
    dim=1,
    n_cells=(20,),
    ref_quad=UnitSquareTensorized(dim=1, order=4),
    mapping=Mapping(mappings=[mapping_id, mapping_x2]),
)

# Compile (JIT) and evaluate the mesh for performance
key = scimba.random.key(0)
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

print("\n\n@@@@@@@@@@@@@@@@ Test 2: mesh with a learnable mapping @@@@@@@@@@@@@@@")

# A learnable model with initial alpha = 2.0
model = LearnableQuadratic(init_value=2.0)

# A mesh using this learnable model
m2 = Mesh1D(
    dim=1,
    n_cells=(200,),
    ref_quad=UnitSquareTensorized(dim=1, order=4),
    mapping=Mapping(mappings=[mapping_id, model]),
)

# Compile and evaluate
key = scimba.random.key(0)
evaluate_jit = scimba.jit(m2.evaluate_mesh_points)


start = time.perf_counter()
y = evaluate_jit()
scimba.block_until_ready(y)
end = time.perf_counter()
print(f"First evaluation (200 cells): {end - start:.6f} s, shape: {y.shape}")

start = time.perf_counter()
y = evaluate_jit()
scimba.block_until_ready(y)
end = time.perf_counter()
print(f"Second evaluation (compiled): {end - start:.6f} s, shape: {y.shape}")

# =============================================================================
# PART 3: training a learnable mapping
# =============================================================================

print("\n\n@@@@@@@@@@@@@@@@ Test 3: learning the parameter alpha @@@@@@@@@@@@@@@")
print(
    "Goal: learn a mapping alpha*x^2 that approximates the target mapping (alpha=3.0)"
)

# Initial model with alpha = 2.0 (the one to learn)
model_test = LearnableQuadratic(init_value=2.0)
print(f"Initial alpha: {model_test.alpha}")

# Target model with alpha = 3.0 (the one to approximate)
model_target = LearnableQuadratic(init_value=3.0)

# The corresponding meshes
mapping_learnable = Mapping(mappings=[mapping_id, model_test])
mapping_target = Mapping(mappings=[mapping_id, model_target])

mesh_learnable = Mesh1D(
    dim=1,
    n_cells=(20,),
    ref_quad=UnitSquareTensorized(dim=1, order=4),
    mapping=mapping_learnable,
)

mesh_target = Mesh1D(
    dim=1,
    n_cells=(20,),
    ref_quad=UnitSquareTensorized(dim=1, order=4),
    mapping=mapping_target,
)

# Points of the target mesh (target data to approximate)
y_target_mesh = mesh_target.evaluate_mesh_points()
print(f"Target mesh points: {y_target_mesh.shape}")


# Loss function: mean squared error between the approximate and target points
def loss_fn_mesh(model_param):
    """Loss on the mesh points.

    A temporary mesh is built with the current model, its points are evaluated
    and compared with the target points.
    """
    mapping_current = Mapping(mappings=[mapping_id, model_param])
    mesh_current = Mesh1D(
        dim=1,
        n_cells=(20,),
        ref_quad=UnitSquareTensorized(dim=1, order=4),
        mapping=mapping_current,
    )
    y_pred = mesh_current.evaluate_mesh_points()
    return scimba.xp.mean((y_pred - y_target_mesh) ** 2)


# The gradient function
grad_fn = scimba.grad(loss_fn_mesh)
learning_rate = 0.5

# Store the history of the model, the parameters and the losses
models = [model_test]
alphas = [float(model_test.alpha)]
losses = [float(loss_fn_mesh(model_test))]

print(f"Initial loss: {losses[-1]:.6f}")

# Training loop: 4 gradient descent steps
current_model = model_test
for step in range(4):
    # Gradient of the loss with respect to the model parameters
    grads = grad_fn(current_model)

    # Update alpha: alpha_new = alpha_old - lr * grad_alpha
    current_model = scimba.tree_util.tree_map(
        lambda p, g: p - learning_rate * g, current_model, grads
    )

    # Store the model and evaluate
    models.append(current_model)
    alphas.append(float(current_model.alpha))
    losses.append(float(loss_fn_mesh(current_model)))

    print(
        f"Step {step + 1}: α = {current_model.alpha:.4f}, loss = {losses[-1]:.6f}, grad = {grads.alpha:.6f}"
    )

print(f"\nHistory of alpha: {[f'{a:.4f}' for a in alphas]}")
print("Target alpha: 3.0000")

# =============================================================================
# PART 4: plotting the training
# =============================================================================

print("\n\n@@@@@@@@@@@@@@@@ Plotting the training @@@@@@@@@@@@@@@")

# A figure with two panels: mesh and convergence
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# ==== Panel 1: mesh points during training ====
# Mesh points at every training step
mesh_points = []
for model_i in models:
    mapping_i = Mapping(mappings=[mapping_id, model_i])
    mesh_i = Mesh1D(
        dim=1,
        n_cells=(20,),
        ref_quad=UnitSquareTensorized(dim=1, order=4),
        mapping=mapping_i,
    )
    # Flatten the points for an easier plot
    points_i = mesh_i.evaluate_mesh_points().flatten()
    mesh_points.append(points_i)

# Target data
y_target_flat = y_target_mesh.flatten()

# Sort the points by value for a clearer plot (rather than by cell index)
sort_idx_target = scimba.xp.argsort(mesh_target.evaluate_mesh_points().flatten())
x_ref = scimba.xp.linspace(0, 1, len(sort_idx_target))

# Plot the target
ax1.plot(
    x_ref,
    y_target_flat[sort_idx_target],
    "g-",
    linewidth=3,
    label="Target (α=3.0)",
    marker="o",
    markersize=3,
)

# Plot the mesh at every step
colors = ["b", "orange", "purple", "brown", "r"]
for i, (points_i, alpha_i) in enumerate(zip(mesh_points, alphas)):
    sort_idx_i = scimba.xp.argsort(points_i)
    # Dashed for the intermediate steps, solid for the last one
    linestyle = "--" if i < len(models) - 1 else "-"
    linewidth = 1.5 if i < len(models) - 1 else 2.5
    label = f"Step {i}: α={alpha_i:.4f}" if i > 0 else f"Initial: α={alpha_i:.4f}"
    ax1.plot(
        x_ref,
        points_i[sort_idx_i],
        linestyle=linestyle,
        color=colors[i],
        linewidth=linewidth,
        label=label,
        marker="x",
        markersize=4,
    )

ax1.set_xlabel("Point index (normalised)", fontsize=12)
ax1.set_ylabel("Value after mapping", fontsize=12)
ax1.set_title("Mesh points after mapping: learning α", fontsize=14)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# ==== Panel 2: history of alpha and of the loss ====
# Left axis: α (model parameter)
ax2.plot(range(len(alphas)), alphas, "bo-", linewidth=2, markersize=8, label="α")
# Target line for alpha = 3.0
ax2.axhline(y=3.0, color="g", linestyle="--", linewidth=2, label="Target α=3.0")
ax2.set_xlabel("Step", fontsize=12)
ax2.set_ylabel("α", fontsize=12, color="b")
ax2.tick_params(axis="y", labelcolor="b")
ax2.set_title("History of α and loss", fontsize=14)
ax2.grid(True, alpha=0.3)

# Right axis: loss (mean squared error)
ax2_twin = ax2.twinx()
ax2_twin.plot(
    range(len(losses)), losses, "rs-", linewidth=2, markersize=8, label="Loss"
)
ax2_twin.set_ylabel("Loss (MSE)", fontsize=12, color="r")
ax2_twin.tick_params(axis="y", labelcolor="r")

# Merge the legends of the two axes
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper right")

plt.tight_layout()
plt.show()
