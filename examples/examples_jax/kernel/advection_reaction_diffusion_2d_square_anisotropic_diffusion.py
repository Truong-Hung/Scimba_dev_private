"""Solve a 2D advection-diffusion-reaction (ADR) equation with anisotropic diffusion using kernel-based collocation.

The PDE is given by:
    -∇·(d∇u) + b·∇u + c*u = f  in Ω = [-1,1]²
    u = g on ∂Ω

Manufactured solution: u(x,y) = sin(π*x)*sin(π*y)
with coefficients:
    d = (1+x)I (anisotropic diffusion)
    b = (1, 0) (advection in x direction)
    c = 1 (reaction)
    g = 0 (homogeneous Dirichlet BC)

RHS f is computed from the PDE: f = -∇·(d∇u) + b·∇u + c*u

For anisotropic diffusion d(x,y) = (1+x)I:
-∇·(d∇u) = -∂/∂x[(1+x)∂u/∂x] - ∂/∂y[(1+x)∂u/∂y]
          = -∂u/∂x - (1+x)∂²u/∂x² - (1+x)∂²u/∂y²
"""

import matplotlib.pyplot as plt

import scimba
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
from scimba_jax.physical_models.elliptic_pde.general_elliptic import GeneralElliptic

N_COLLOC = 1_000
N_BC_COLLOC = 200

key = scimba.random.key(0)


# ============================================================================
# Manufactured Solution and Problem Definition
# ============================================================================


def u_exact(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """Exact solution: u(x,y) = sin(π*x)*sin(π*y)"""
    x_coord, y_coord = x[0:1], x[1:2]
    return (
        scimba.xp.sin(scimba.xp.pi * x_coord) * scimba.xp.sin(scimba.xp.pi * y_coord)
    ).squeeze()


def d_fn(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """Anisotropic diffusion coefficient: d(x,y) = (1+x)I"""
    x_coord, y_coord = x[0:1], x[1:2]  # noqa F841
    coeff = scimba.xp.squeeze(1.0 + x_coord)  # Squeeze to scalar
    # Create diagonal matrix with (1+x) on diagonal
    return coeff * scimba.xp.eye(2)


def b_fn(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """Advection velocity: b = (1, 0)"""
    return scimba.xp.array([1.0, 0.0])


def c_fn(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """Reaction coefficient: c = 1"""
    return 1.0


def f_rhs(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """
    RHS for: -∇·(d∇u) + b·∇u + c*u = f

    With u = sin(π*x)*sin(π*y) and d(x,y) = (1+x)I:

    ∂u/∂x = π*cos(π*x)*sin(π*y)
    ∂u/∂y = π*sin(π*x)*cos(π*y)
    ∂²u/∂x² = -π²*sin(π*x)*sin(π*y)
    ∂²u/∂y² = -π²*sin(π*x)*sin(π*y)

    -∇·(d∇u) = -∂/∂x[(1+x)∂u/∂x] - ∂/∂y[(1+x)∂u/∂y]
             = -[∂u/∂x + (1+x)∂²u/∂x²] - [(1+x)∂²u/∂y²]
             = -π*cos(π*x)*sin(π*y) + π²(1+x)sin(π*x)*sin(π*y) + π²(1+x)sin(π*x)*sin(π*y)
             = -π*cos(π*x)*sin(π*y) + 2π²(1+x)sin(π*x)*sin(π*y)

    f = -∇·(d∇u) + b·∇u + c*u
      = -π*cos(π*x)*sin(π*y) + 2π²(1+x)sin(π*x)*sin(π*y) + π*cos(π*x)*sin(π*y) + sin(π*x)*sin(π*y)
      = 2π²(1+x)sin(π*x)*sin(π*y) + sin(π*x)*sin(π*y)
    """
    x_coord, y_coord = x[0:1], x[1:2]

    u = scimba.xp.sin(scimba.xp.pi * x_coord) * scimba.xp.sin(scimba.xp.pi * y_coord)
    du_dx = (
        scimba.xp.pi
        * scimba.xp.cos(scimba.xp.pi * x_coord)
        * scimba.xp.sin(scimba.xp.pi * y_coord)
    )
    du_dy = (  # noqa F841
        scimba.xp.pi
        * scimba.xp.sin(scimba.xp.pi * x_coord)
        * scimba.xp.cos(scimba.xp.pi * y_coord)
    )
    d2u_dx2 = (
        -(scimba.xp.pi**2)
        * scimba.xp.sin(scimba.xp.pi * x_coord)
        * scimba.xp.sin(scimba.xp.pi * y_coord)
    )
    d2u_dy2 = (
        -(scimba.xp.pi**2)
        * scimba.xp.sin(scimba.xp.pi * x_coord)
        * scimba.xp.sin(scimba.xp.pi * y_coord)
    )

    # Anisotropic diffusion term: -∇·(d∇u)
    diff_term = -(du_dx + (1.0 + x_coord) * (d2u_dx2 + d2u_dy2))

    # Advection term: b·∇u with b = (1, 0)
    adv_term = du_dx

    # Reaction term: c*u with c = 1
    react_term = u

    f = diff_term + adv_term + react_term
    return f


def f_bc(x: scimba.xp.ndarray, n, mu=None) -> scimba.xp.ndarray:
    """Boundary condition: u = 0 (homogeneous Dirichlet)"""
    x_coord, _ = x[0:1], x[1:2]
    return scimba.xp.zeros_like(x_coord)


# ============================================================================
# Verify Manufactured Solution
# ============================================================================

print("Verifying manufactured solution (2D ADR with anisotropic diffusion)...")
# Test at a single point
xy_test = scimba.xp.array([0.3, 0.5])

# Compute exact solution and its derivatives
u_val = u_exact(xy_test)
print(f"u(0.3, 0.5) = {u_val:.6f}")

# Compute derivatives manually
x, y = 0.3, 0.5
u_exact_val = scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)
du_dx_exact = (
    scimba.xp.pi * scimba.xp.cos(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)
)
du_dy_exact = (
    scimba.xp.pi * scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.cos(scimba.xp.pi * y)
)
d2u_dx2_exact = (
    -(scimba.xp.pi**2)
    * scimba.xp.sin(scimba.xp.pi * x)
    * scimba.xp.sin(scimba.xp.pi * y)
)
d2u_dy2_exact = (
    -(scimba.xp.pi**2)
    * scimba.xp.sin(scimba.xp.pi * x)
    * scimba.xp.sin(scimba.xp.pi * y)
)

# Anisotropic diffusion with d = (1+x)I
diff_term_exact = -(du_dx_exact + (1.0 + x) * (d2u_dx2_exact + d2u_dy2_exact))
adv_term_exact = du_dx_exact
react_term_exact = u_exact_val
residual_val = diff_term_exact + adv_term_exact + react_term_exact

f_val_raw = f_rhs(xy_test)
f_val = float(scimba.xp.squeeze(f_val_raw))
print(f"Residual error (should be 0): {abs(f_val - residual_val):.6e}")

# ============================================================================
# Setup Domain and Sampling
# ============================================================================

print("\nSetting up 2D domain and sampling...")

domain_xy = [(-1.0, 1.0), (-1.0, 1.0)]
dx = Square2D(domain_xy, is_main_domain=True)

sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

xy_centers = sample_dict["interior"][0]
xy_centers_bc = sample_dict["boundary"][0]
xy_normals_bc = sample_dict["boundary"][1]

print(f"Interior collocation points: {xy_centers.shape}")
print(f"Boundary collocation points: {xy_centers_bc.shape}")

# ============================================================================
# Setup Basis and Variables
# ============================================================================

basis = KernelBasis(
    dim=2,
    output_dim=1,
    kernel_function=GaussianKernel(sigma=0.5),
    centers=xy_centers,
    learnable_center_bool=False,
    basis_type="scalar",
)

variables = CollocationVariables(
    basis=basis,
    nb_variables=1,
)

# ============================================================================
# Create ADR PDE model
# ============================================================================
#
# -∇·(d∇u) + b·∇u + c*u = f with weak Dirichlet BC is exactly what
# GeneralElliptic already implements (alpha=0, beta=1 reduces its Robin BC to
# Dirichlet) -- no need to redefine it here. Weak Dirichlet needs a real
# boundary normal even though it never uses one mathematically (RobinResidual
# always reads it, alpha=0 just zeroes its contribution), so it is passed
# through as `bc_normals` below -- TensorizedSampler(bc=True) already
# computes it, it was simply unused before.

pde = GeneralElliptic(
    main_domain=dx,
    model_type="x_mu",  # Use "x_mu" for 2D
    f_rhs=f_rhs,
    bc="weak",
    f_bc_rhs=f_bc,
    A=d_fn,
    b=b_fn,
    c=c_fn,
    alpha=0.0,
    beta=1.0,
)

scheme = EllipticCollocationScheme(
    pde=pde,
    variables=variables,
    collocation_points=xy_centers,
    bc_collocation_points=xy_centers_bc,
    bc_normals=xy_normals_bc,
)

# ============================================================================
# Solve
# ============================================================================
scheme.variables.use_scan = True  # Enable scan-based evaluation for better performance on large collocation sets

print("\nAssembling system (GeneralEllipticResidual 2D with anisotropic diffusion)...")
A_mat = scheme.assembly_scheme()
print(f"Assembly matrix shape: {A_mat.shape}")

print("Solving system (GeneralEllipticResidual 2D with anisotropic diffusion)...")
scheme = EllipticCollocationScheme.solve(scheme, max_iter=2)
print("Done!")

# ============================================================================
# Evaluate and Compare
# ============================================================================

n_eval = 50  # 50x50 evaluation grid
x_eval = scimba.xp.linspace(-1, 1, n_eval)
y_eval = scimba.xp.linspace(-1, 1, n_eval)
xx, yy = scimba.xp.meshgrid(x_eval, y_eval)
xy_eval = scimba.xp.stack([xx.flatten(), yy.flatten()], axis=-1)

print(f"\nEvaluating solutions on {n_eval}x{n_eval} grid...")
u_exact_eval = scimba.vmap(u_exact)(xy_eval)

# Vmap over evaluation points
u_adr_list = scimba.vmap(lambda xy: scheme.variables.evaluate(xy))(xy_eval)
u_adr = u_adr_list.squeeze(-1)

error_adr = scimba.xp.linalg.norm(u_adr - u_exact_eval) / scimba.xp.linalg.norm(
    u_exact_eval
)

print(
    "\nGeneralEllipticResidual (2D with anisotropic diffusion: -∇·((1+x)I∇u) + b·∇u + c*u = f):"
)
print(f"  Relative L2 error: {error_adr:.4e}")
print(
    f"  Max pointwise error: {scimba.xp.max(scimba.xp.abs(u_adr - u_exact_eval)):.4e}"
)
print(f"  Computed range: [{scimba.xp.min(u_adr):.4f}, {scimba.xp.max(u_adr):.4f}]")
print(
    f"  Exact range: [{scimba.xp.min(u_exact_eval):.4f}, {scimba.xp.max(u_exact_eval):.4f}]"
)

# ============================================================================
# Plotting
# ============================================================================


fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: Exact solution
ax = axes[0, 0]
cf = ax.contourf(xx, yy, u_exact_eval.reshape(xx.shape), levels=30, cmap="turbo")
plt.colorbar(cf, ax=ax)
ax.set_title("Exact Solution")
ax.set_xlabel("x")
ax.set_ylabel("y")

# Plot 2: Computed solution
ax = axes[0, 1]
cf = ax.contourf(xx, yy, u_adr.reshape(xx.shape), levels=30, cmap="turbo")
plt.colorbar(cf, ax=ax)
ax.set_title("Computed Solution")
ax.set_xlabel("x")
ax.set_ylabel("y")

# Plot 3: Pointwise error
ax = axes[1, 0]
error_map = u_adr - u_exact_eval
cf = ax.contourf(xx, yy, error_map.reshape(xx.shape), levels=30, cmap="turbo")
plt.colorbar(cf, ax=ax)
ax.set_title(f"Pointwise Error (L2: {error_adr:.2e})")
ax.set_xlabel("x")
ax.set_ylabel("y")

# Plot 4: Collocation points
ax = axes[1, 1]
ax.scatter(xy_centers[:, 0], xy_centers[:, 1], s=5, alpha=0.5, label="Interior")
ax.scatter(
    xy_centers_bc[:, 0],
    xy_centers_bc[:, 1],
    s=5,
    alpha=0.5,
    color="red",
    label="Boundary",
)
ax.set_title("Collocation Points")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax.set_aspect("equal")

plt.tight_layout()
plt.savefig("/tmp/adr_2d_solution_anisotropic_diffusion.png", dpi=150)
print("\nPlot saved to /tmp/adr_2d_solution_anisotropic_diffusion.png")
