"""Benchmark : Classical RBF method vs Learnable RBF method.

Problem : The PDE is: -Δu - k^2u = 1  in Ω = [0,1]² with homogeneous Dirichlet BCs.
No exact solution known.

Method 1 (Classical RBF) : Gaussian RBF with fixed centers and width, collocation method.
Method 2 (Learnable RBF) : Gaussian RBF with dynamic centers and width, trained via PINN approach.

We compare the two methods in terms of pde residual.
We also visualize the solutions and residuals.
"""

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from bessel_functions import bessel_j0

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.kernel_basis import (
    KernelBasis,
    KernelFunction,
)
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.collocation_approximation_spaces import (
    CollocationEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import (
    DirichletResidual,
)

jax.config.update("jax_enable_x64", True)

# ── Helmholtz parameters ─────────────────────────────────────────────────────
FREQUENCY = 20.0


# ── Learnable Kernel ─────────────────────────────────────────────────────────
class LearnableKernel(KernelFunction):
    """
    Stationary Gabor-like kernel for Helmholtz.

    K(x, c) = exp(-Σᵢ exp(wᵢ)(xᵢ-cᵢ)²) cos(k cos(theta_1) (x_1-c_1))cos(k sin(theta_2) (x_2-c_2))

    Learnable parameters:
    - theta : wave direction angle; ||k_vec|| = k is hard-constrained via angle param
    - w     : log-scale anisotropic Gaussian widths (shape 2)
    k (wave number magnitude) is fixed in aux_data.
    """

    theta: jnp.ndarray
    w: jnp.ndarray

    def __init__(self, k: float, nb_centers: int):
        self.theta = jnp.full(
            (nb_centers,), jnp.pi / 4
        )  # 45° — balanced x-y initial direction
        # self.w = jnp.log(1 / (2 * 0.3**2)) * jnp.ones(2)
        self.w = jnp.full(
            (nb_centers, 2), jnp.log(1 / (2 * 0.3**2))
        )  # Same initial width for all centers
        self.k = float(k)
        self.n_centers = nb_centers

    def __call__(self, x: jnp.ndarray, y: jnp.ndarray, i: int) -> jnp.ndarray:
        delta = x - y
        w_i = self.w[i]  # shape (2,)
        theta_i = self.theta[i]  # scalar

        distance_sq = jnp.sum(jnp.exp(w_i) * delta**2)
        cos_x = jnp.cos(self.k * jnp.cos(theta_i) * delta[0])
        cos_y = jnp.cos(self.k * jnp.sin(theta_i) * delta[1])

        return jnp.exp(-distance_sq) * cos_x * cos_y

    def tree_flatten(self):
        children = [self.theta, self.w]
        aux_data = {"k": self.k, "n_centers": self.n_centers}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        theta, w = children
        obj = object.__new__(cls)
        obj.theta = theta
        obj.w = w
        obj.k = aux_data["k"]
        obj.n_centers = aux_data["n_centers"]
        return obj


class HybridBessel_IMQKernel(KernelFunction):  # noqa: N801
    r"""Hybrid Bessel-IMQ dynamic RBF for Helmholtz equation.

    \phi(r) = J_0(kr) * \frac{1}{\sqrt{r^2 + c^2}}

    where :
    -   J_0 is the Bessel function of the first kind, order 0,
    (which satisfies -ΔJ_0(kr) - k^2 J_0(kr) = 0).
    -   k is the wave number (fixed)
    -   c>0 is a dynamic shape parameter controlling the IMQ part.

    """

    c: jnp.ndarray
    k: float

    def __init__(self, k: float, nb_centers: int):
        self.c = jnp.full((nb_centers,), 0.3)  # Initial shape parameter for IMQ part
        self.k = float(k)
        self.n_centers = nb_centers

    def __call__(self, x: jnp.ndarray, y: jnp.ndarray, i: int) -> jnp.ndarray:
        c = self.c[i]  # Get the dynamic shape parameter for the i-th center
        r_sq = jnp.sum((x - y) ** 2)
        r = jnp.sqrt(
            r_sq + 1e-12
        )  # Euclidean distance, eps avoids NaN in Hessian at r=0
        return jnp.sqrt(r_sq + c**2)
        return bessel_j0(self.k * r) * 1.0 / jnp.sqrt(r_sq + c**2)

    def tree_flatten(self):
        # Implement flattening of dynamic parameters if needed
        return [self.c], {"k": self.k, "n_centers": self.n_centers}

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (c,) = children
        obj = object.__new__(cls)
        obj.c = c
        obj.k = aux_data["k"]
        obj.n_centers = aux_data["n_centers"]
        return obj


# ── Helmholtz Residual ────────────────────────────────────────────────────────


class HelmholtzResidual(InteriorResidual):
    """Custom residual for the Helmholtz equation: -Δu - k^2 u = f."""

    def __init__(
        self,
        domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x_mu",
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        lap = rho.laplacian("x")
        return -lap - FREQUENCY**2 * rho


class HelmholtzDirichlet(AbstractPhysicalModel):
    """Helmholtz equationwith strong Dirichlet BC
    for non-linear approximation spaces.

    Uses ``model_type='x_dofsl'`` throughout so it works with spaces such as
    ``DGEllipticApproximationSpace``.  Boundary conditions are enforced
    strongly (no boundary residual terms added to the model).

    Args:
        main_domain: The spatial domain.
        f_rhs: RHS function with signature ``f(x) -> jnp.ndarray`` (no mu).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x_mu",
    ):
        super().__init__(main_domain=main_domain)

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): HelmholtzResidual(
                domain=main_domain,
                f_rhs=f_rhs,
                model_type=model_type,
            ),
        }
        if bc == "weak":
            for boundary in self.boundaries:
                self.physical_residuals[boundary] = DirichletResidual(
                    domain=self.boundaries[boundary],
                    model_type=model_type,
                    f_rhs=f_bc_rhs,
                )


# ── Paramètres communs ────────────────────────────────────────────────────────
physical_dim = 2
k = FREQUENCY
out_dim = 1
seed = 1
newton_kwargs = {"max_iter": 5, "tol": 1e-12}


# --- PDE definition and manufactured solution ---
def f_rhs(xy: jnp.ndarray, mu=None) -> jnp.ndarray:
    """RHS for Helmholtz: f = 1"""
    x, y = xy[0:1], xy[1:2]  # noqa F841
    return jnp.ones_like(x)


def dirichlet_bc(xy: jnp.ndarray, n, mu=None) -> jnp.ndarray:
    x, y = xy[0:1], xy[1:2]  # noqa F841
    return jnp.zeros_like(x)


# Domain
domain_x = [(0.0, 1.0), (0.0, 1.0)]
dx = Square2D(domain_x, is_main_domain=True)

# ── Classical Kernel method parameters ───────────────────────────────────────────────────

nb_centers = 10

# ── Learnable Kernel method parameters ──────────────────────────────────────────────────

N_COLLOC = 500
N_BC_COLLOC = 300
N_EPOCHS = 80

# ═══════════════════════════════════════════════════════════════════════════════
# PARTIE 1 — Classical Kernel method (RBF with fixed centers and width)
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("PART 1 — Classical Kernel method")
print("=" * 60)

# Create classical kernel basis with fixed centers and width
# centers are uniformly spaced in the domain, and sigma is fixed (not dynamic)
x_centers = jnp.linspace(0.0, 1.0, nb_centers)[:, jnp.newaxis]
y_centers = jnp.linspace(0.0, 1.0, nb_centers)[:, jnp.newaxis]
xy_centers = jnp.meshgrid(x_centers[:, 0], y_centers[:, 0])
xy_centers = jnp.stack(xy_centers, axis=-1).reshape(-1, 2)  # Shape (nb_centers^2, 2)

fixed_kernel = GaussianKernel(sigma=0.3, learnable_sigma=False)
classical_basis = KernelBasis(
    dim=2,
    output_dim=1,
    kernel_function=fixed_kernel,
    centers=xy_centers,
    learnable_center_bool=False,
    basis_type="scalar",
)

variables_classical = CollocationVariables(basis=classical_basis)
pde_ref = HelmholtzDirichlet(
    dx,
    lambda *args: f_rhs(*args),
    bc="weak",
    f_bc_rhs=lambda *args: dirichlet_bc(*args),
)

# Sampling
key = jax.random.key(0)
sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

x_centers = sample_dict["interior"][0]
x_centers_bc = sample_dict["boundary"][0]

assembler_classical = EllipticCollocationScheme(
    pde_ref, variables_classical, x_centers, x_centers_bc
)

# solve the classical kernel method
t0 = time.perf_counter()
solved_classical = EllipticCollocationScheme.solve(assembler_classical, **newton_kwargs)
solved_classical.variables.dofsl.block_until_ready()
t_classical = time.perf_counter() - t0

# ═══════════════════════════════════════════════════════════════════════════════
# PARTIE 2 — RBF apprenable (Kernel optimisée par PINN)
# ═══════════════════════════════════════════════════════════════════════════════

print()
print("=" * 60)
print("PARTIE 2 — RBF apprenable (Kernel + PINN)")
print("=" * 60)

learnable_kernel = GaussianKernel(sigma=0.3, learnable_sigma=True)
learnable_kernel = HybridBessel_IMQKernel(k=FREQUENCY, nb_centers=nb_centers**2)
# learnable_kernel = LearnableKernel(k=FREQUENCY, nb_centers=81)

learnable_basis = KernelBasis(
    dim=2,
    output_dim=1,
    kernel_function=learnable_kernel,
    centers=xy_centers,
    learnable_center_bool=True,
    learnable_kernel_bool=True,
    basis_type="scalar",
)

learnable_variables = CollocationVariables(basis=learnable_basis)


key = jax.random.key(seed)
key, subkey = jax.random.split(key)

pde_learn = pde_ref  # Same PDE
assembler_learn = EllipticCollocationScheme(
    pde_learn, learnable_variables, x_centers, x_centers_bc
)

space = CollocationEllipticApproximationSpace(
    dims={"x": physical_dim, "dofsl": 1},
    list_assemblers=[assembler_learn],
    model_type="x_dofsl",
    newton_kwargs=newton_kwargs,
)

model = HelmholtzDirichlet(
    main_domain=dx, f_rhs=f_rhs, bc="weak", f_bc_rhs=dirichlet_bc, model_type="x_dofsl"
)
sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
key, sample_dict = sampler.sample(key, N_COLLOC)
pinn = Projector(model, space, sampler)

loss0 = pinn.evaluate_loss(space, sample_dict)
print(f"Loss initiale : {loss0:.6e}")
print(f"Entraînement ({N_EPOCHS} époques) …")

t0 = time.perf_counter()
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC)
new_loss = pinn.best_loss
nspace = pinn.space
loss_history = pinn.losses.losses_history
jax.block_until_ready(jax.tree_util.tree_leaves(new_loss))
t_learnable = time.perf_counter() - t0

pinn.losses.loss_history = loss_history
print(f"Loss finale   : {new_loss['total']:.6e}")
print(f"Temps entraînement (JIT inclus) : {t_learnable:.2f} s")

# ── Evaluation of the residuals ─────────────────────────────────────────────────────

n_eval = 50
x_plot = jnp.linspace(0.0, 1.0, n_eval)[:, jnp.newaxis]
y_plot = jnp.linspace(0.0, 1.0, n_eval)[:, jnp.newaxis]
xy_plot = jnp.meshgrid(x_plot[:, 0], y_plot[:, 0])
xy_plot = jnp.stack(xy_plot, axis=-1).reshape(-1, 2)  # Shape (n_eval^2, 2)
# u_ref = u_exact(xy_plot)[:, 0]

u_classical = jax.vmap(lambda x: solved_classical.variables.evaluate(x))(xy_plot)[:, 0]

# Get initial DOFs BEFORE training (from the initial space)
# get_intermediate_values() returns tuple with (stacked_dofsl,)
# where stacked_dofsl has shape (n_assemblers, n_centers, n_vars)
dofsl_list_init = space.get_intermediate_values()
dofsl_list_final = nspace.get_intermediate_values()

# Extract first (and only) assembler's DOFs: shape changes from (1, 10, 1) to (10, 1)
dofsl_init = dofsl_list_init[0][0]
dofsl_final = dofsl_list_final[0][0]

(u_fn,) = space.create_variables()

# For vmapped evaluation, we need to pass the stacked version to maintain compatibility
# with the pre-processing functions that expect the assembler-stacked structure
dofsl_init_stacked = dofsl_list_init[0]  # Shape: (1, 10, 1)
dofsl_final_stacked = dofsl_list_final[0]

u_learn_init = jax.vmap(u_fn, in_axes=(None, 0, None))(
    space, xy_plot, dofsl_init_stacked
)[:, 0]
print(f"\nu_learn_init shape: {u_learn_init.shape}")
print(
    f"u_learn_init min/max/mean: {jnp.min(u_learn_init):.4e} / {jnp.max(u_learn_init):.4e} / {jnp.mean(jnp.abs(u_learn_init)):.4e}"
)
u_learn_final = jax.vmap(u_fn, in_axes=(None, 0, None))(
    nspace, xy_plot, dofsl_final_stacked
)[:, 0]


# ── Résidu PINN ───────────────────────────────────────────────────────────────
def u_scalar(sp, x_test, dofsl):
    return u_fn(sp, x_test, dofsl)[0]


def pinn_res(sp, x_test, dofsl):
    u_val = u_scalar(sp, x_test, dofsl)
    H = jax.hessian(lambda x_: u_scalar(sp, x_, dofsl))(x_test)
    lap = H[0, 0] + H[1, 1]  # Full 2D Laplacian = ∂²u/∂x² + ∂²u/∂y²
    return (-lap - FREQUENCY**2 * u_val - f_rhs(x_test)[0]) ** 2.0


def classical_u_scalar(x_test):
    return solved_classical.variables.evaluate(x_test)[0]


def classical_res(x_test):
    u_val = classical_u_scalar(x_test)
    H = jax.hessian(classical_u_scalar)(x_test)
    lap = H[0, 0] + H[1, 1]
    return (-lap - FREQUENCY**2 * u_val - f_rhs(x_test)[0]) ** 2.0


res_classical = jax.vmap(classical_res)(xy_plot)
res_final = jax.vmap(lambda x: pinn_res(nspace, x, dofsl_final_stacked))(xy_plot)

print("\nResidue values:")
print(
    f"  res_classical min/max/mean: {jnp.min(res_classical):.4e} / {jnp.max(res_classical):.4e} / {jnp.mean(res_classical):.4e}"
)
print(
    f"  res_final min/max/mean: {jnp.min(res_final):.4e} / {jnp.max(res_final):.4e} / {jnp.mean(res_final):.4e}"
)


# ── Plots ─────────────────────────────────────────────────────────────────────

# Plot 1: visualize the solutions and pde residuals
X, Y = jnp.meshgrid(x_plot[:, 0], y_plot[:, 0])

fig, axs = plt.subplots(2, 3, figsize=(18, 10))
axs = axs.flatten()

# c0 = axs[0].contourf(X, Y, u_ref.reshape(n_eval, n_eval), levels=50, cmap="turbo")
# fig.colorbar(c0, ax=axs[0])
# axs[0].set_title("Exact Solution")
# axs[0].set_xlabel("x")
# axs[0].set_ylabel("y")

c1 = axs[1].contourf(X, Y, u_classical.reshape(n_eval, n_eval), levels=50, cmap="turbo")
fig.colorbar(c1, ax=axs[1])
axs[1].set_title(f"Classical (L2={jnp.mean(res_classical):.2e})")
axs[1].set_xlabel("x")
axs[1].set_ylabel("y")

c2 = axs[2].contourf(
    X, Y, u_learn_final.reshape(n_eval, n_eval), levels=50, cmap="turbo"
)
fig.colorbar(c2, ax=axs[2])
axs[2].set_title(f"Learnable (L2={jnp.mean(res_final):.2e})")
axs[2].set_xlabel("x")
axs[2].set_ylabel("y")

c3 = axs[3].contourf(
    X, Y, res_classical.reshape(n_eval, n_eval), levels=50, cmap="turbo"
)
fig.colorbar(c3, ax=axs[3])
axs[3].set_title("PDE Residual Classical")
axs[3].set_xlabel("x")
axs[3].set_ylabel("y")

c4 = axs[4].contourf(X, Y, res_final.reshape(n_eval, n_eval), levels=50, cmap="turbo")
fig.colorbar(c4, ax=axs[4])
axs[4].set_title("PDE Residual Learnable")
axs[4].set_xlabel("x")
axs[4].set_ylabel("y")

loss_total = jnp.asarray(loss_history["total"]).reshape(-1)
axs[5].semilogy(loss_total, "o-", markersize=3)
axs[5].set_xlabel("Epoch")
axs[5].set_ylabel("Loss PINN")
axs[5].set_title(f"Loss History ({N_EPOCHS} epochs)")
axs[5].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# plot 2: Compare learned solution with FEM solution
fem_path = "/Users/italiano/Desktop/scimba/examples/examples_jax/kernel/solution_helmholtz_2D.npz"
fem_data = jnp.load(fem_path)
xy_fem = fem_data["centers"]  # Shape (n_fem_points, 2)
u_fem = fem_data["u_center"][0, :]  # Shape (n_fem_points,)
# Interpolate learned solution at FEM points
u_learn_fem = jax.vmap(lambda x: u_scalar(nspace, x, dofsl_final_stacked))(xy_fem)
error_fem = jnp.linalg.norm(u_learn_fem - u_fem) / jnp.linalg.norm(u_fem)
print(f"\nRelative L2 error of learned solution vs FEM: {error_fem:.2e}")
plt.figure(figsize=(6, 5))
plt.scatter(
    xy_fem[:, 0],
    xy_fem[:, 1],
    c=u_fem,
    cmap="turbo",
    marker="o",
    label="FEM Solution",
    s=50,
)
plt.scatter(
    xy_fem[:, 0],
    xy_fem[:, 1],
    c=u_learn_fem,
    cmap="turbo",
    marker="x",
    label="Learned Solution",
    s=50,
)
plt.colorbar(label="u value")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Comparison of Learned Solution with FEM")
plt.legend()
plt.grid(True)
plt.show()

# export learned solution to npz file
output_path = "learned_solution_helmholtz_2D.npz"
jnp.savez(output_path, centers=xy_fem, u_learn=u_learn_fem)
print(f"Learned solution saved to {output_path}")

# Plot 3: Show learned centers
initial_centers = space.assemblers[0].variables.basis.centers
learned_centers = nspace.assemblers[0].variables.basis.centers

plt.figure(figsize=(6, 6))
plt.scatter(
    initial_centers[:, 0], initial_centers[:, 1], color="red", label="Initial Centers"
)
plt.scatter(
    learned_centers[:, 0],
    learned_centers[:, 1],
    color="blue",
    label="Learned Centers",
    alpha=0.6,
)
plt.xlabel("x")
plt.ylabel("y")
plt.title("RBF Centers: Initial vs Learned")
plt.legend()
plt.grid(True)
plt.show()

initial_sigma = space.assemblers[0].variables.basis.kernel_function.c
learned_sigma = nspace.assemblers[0].variables.basis.kernel_function.c
print(f"Sigma initial : {float(initial_sigma):.4f}")
print(f"Sigma appris  : {float(learned_sigma):.4f}")
