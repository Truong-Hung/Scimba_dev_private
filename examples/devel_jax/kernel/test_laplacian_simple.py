"""Test Laplacian with kernel-based collocation to verify setup.

The PDE is: -Δu = f  in Ω = [0,1]²
Manufactured solution: u(x,y) = sin(π*x) * sin(π*y)
Then f is computed from the PDE.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

N_COLLOC = 100
N_BC_COLLOC = 30

key = jax.random.key(0)


# Exact solution: u(x,y) = sin(π*x) * sin(π*y)
def u_exact(xy: jnp.ndarray, mu=None) -> jnp.ndarray:
    """Exact solution for batch of points (shape (n, 2))"""
    x, y = xy[:, 0:1], xy[:, 1:2]
    return jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


# For -Δu = f, with u = sin(πx)sin(πy), we have Δu = -2π²u
# So f = 2π²u = 2π² sin(πx) sin(πy)
def f_rhs(xy: jnp.ndarray, mu) -> jnp.ndarray:
    """RHS for Laplacian: f = 2π² sin(πx) sin(πy)"""
    x, y = xy[0:1], xy[1:2]
    return 2.0 * jnp.pi**2 * jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)


def f_bc(xy: jnp.ndarray, n, mu) -> jnp.ndarray:
    """Dirichlet BC: u = 0 on boundary (homogeneous)"""
    x, y = xy[0:1], xy[1:2]  # noqa F841
    return jnp.zeros_like(x)


# Domain
domain_x = [(0.0, 1.0), (0.0, 1.0)]
dx = Square2D(domain_x, is_main_domain=True)

# Sampling
sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

x_centers = sample_dict["interior"][0]
x_centers_bc = sample_dict["boundary"][0]

# PDE
pde = LaplacianDirichletND(
    dx, lambda *args: f_rhs(*args), bc="weak", f_bc_rhs=lambda *args: f_bc(*args)
)

# Basis
basis = KernelBasis(
    dim=2,
    output_dim=1,
    kernel_function=GaussianKernel(sigma=0.5),
    centers=x_centers,
    learnable_center_bool=False,
    basis_type="scalar",
)

variables = CollocationVariables(basis=basis, nb_variables=1)

# Scheme
scheme = EllipticCollocationScheme(
    pde=pde,
    variables=variables,
    collocation_points=x_centers,
    bc_collocation_points=x_centers_bc,
)

# Assemble and solve
print("Assembling system...")
A = scheme.assembly_scheme()
print(f"Assembly matrix shape: {A.shape}")

print("Solving...")
scheme = EllipticCollocationScheme.solve(scheme)
print("Done!")

# Evaluate
n_eval = 15
x_eval = jnp.linspace(0.01, 0.99, n_eval)
y_eval = jnp.linspace(0.01, 0.99, n_eval)
xx, yy = jnp.meshgrid(x_eval, y_eval)
xy_eval = jnp.stack([xx.flatten(), yy.flatten()], axis=1)

u_exact_eval = u_exact(xy_eval, None).reshape(n_eval, n_eval)
u_computed = jax.vmap(lambda x: scheme.variables.evaluate(x))(xy_eval).reshape(
    n_eval, n_eval
)

error_l2 = jnp.linalg.norm(u_computed - u_exact_eval) / jnp.linalg.norm(u_exact_eval)
print(f"\nRelative L2 error: {error_l2:.4e}")
print(f"Max pointwise error: {jnp.max(jnp.abs(u_computed - u_exact_eval)):.4e}")

# Plot

fig = plt.figure(figsize=(15, 5))

ax1 = fig.add_subplot(131, projection="3d")
ax1.plot_surface(xx, yy, u_exact_eval, cmap="viridis", alpha=0.9)
ax1.set_title("Exact Solution")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_zlabel("u")

ax2 = fig.add_subplot(132, projection="3d")
ax2.plot_surface(xx, yy, u_computed, cmap="viridis", alpha=0.9)
ax2.set_title("Computed Solution")
ax2.set_xlabel("x")
ax2.set_ylabel("y")
ax2.set_zlabel("u")

ax3 = fig.add_subplot(133, projection="3d")
error = u_computed - u_exact_eval
ax3.plot_surface(xx, yy, error, cmap="RdBu_r", alpha=0.9)
ax3.set_title(f"Error (L2: {error_l2:.2e})")
ax3.set_xlabel("x")
ax3.set_ylabel("y")
ax3.set_zlabel("error")

plt.tight_layout()
plt.savefig("/tmp/laplacian_solution.png", dpi=150)
print("\nPlot saved to /tmp/laplacian_solution.png")
plt.show()
