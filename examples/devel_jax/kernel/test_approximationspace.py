"""Benchmark : Classical RBF method vs Learnable RBF method.

Problème : -Δu = f sur [0, 1] avec CL Dirichlet homogènes.
Solution exacte : u(x) = sin(4πx)
"""

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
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
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import (
    LaplacianDirichletDG,
    LaplacianDirichletND,
)


class GreenKernel(KernelFunction):
    """
    k(x, y) = x*(1-y) if x < y, else y*(1-x).

    true green's function for -d^2/dx^2 on (0,1) with Dirichlet BCs

    Parameters
    ----------
    """

    def __init__(self):
        pass

    def __call__(self, x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        x_val = x[0]
        y_val = y[0]
        return jnp.where(x_val < y_val, x_val * (1 - y_val), y_val * (1 - x_val))

    def tree_flatten(self):
        pass

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        pass


# ── Paramètres communs ────────────────────────────────────────────────────────

physical_dim = 1
out_dim = 1
seed = 1
newton_kwargs = {"max_iter": 3, "tol": 1e-12}


def f_rhs(x: jnp.ndarray, mu=None) -> jnp.ndarray:
    # Handle both scalar (for verification) and array (for vmapped assembly)
    if x.ndim == 0:
        x_val = x
    else:
        x_val = x[0:1]
    return (4 * jnp.pi**2.0) * jnp.sin(2.0 * jnp.pi * x_val)


def u_exact(x: jnp.ndarray, mu=None) -> jnp.ndarray:
    if x.ndim == 0:
        x = x[None]
    return jnp.sin(2.0 * jnp.pi * x)


def dirichlet_bc(x: jnp.ndarray, n, mu=None) -> jnp.ndarray:
    if x.ndim == 0:
        return jnp.zeros_like(x)
    else:
        x_val = x[0:1]  # Keep dimension like in kernel_example
        return jnp.zeros_like(x_val)  # Return shape (1,)


# Paramères domaine
dx = Segment1D((0.0, 1.0), is_main_domain=True)

# ── Classical Kernel method parameters ───────────────────────────────────────────────────

nb_centers = 10

# ── Learnable Kernel method parameters ──────────────────────────────────────────────────

N_COLLOC = 20
N_BC_COLLOC = 4
N_EPOCHS = 80


# ═══════════════════════════════════════════════════════════════════════════════
# PARTIE 1 — Classical Kernel method (RBF with fixed centers and width)
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("PART 1 — Classical Kernel method")
print("=" * 60)

# Create classical kernel basis with fixed centers and width
y_centers = jnp.linspace(0.0, 1.0, nb_centers)[:, jnp.newaxis]
fixed_kernel = GaussianKernel(sigma=0.2, learnable_sigma=False)
classical_basis = KernelBasis(
    dim=1,
    output_dim=1,
    kernel_function=fixed_kernel,
    centers=y_centers,
    learnable_center_bool=False,
    basis_type="scalar",
)

variables_classical = CollocationVariables(basis=classical_basis)
pde_ref = LaplacianDirichletND(
    dx,
    lambda *args: f_rhs(*args),
    bc="weak",
    f_bc_rhs=lambda *args: dirichlet_bc(*args),
)

N_COLLOC = 20
N_BC_COLLOC = 4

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

learnable_kernel = GaussianKernel(sigma=0.2, learnable_sigma=True)
learnable_basis = KernelBasis(
    dim=1,
    output_dim=1,
    kernel_function=learnable_kernel,
    centers=y_centers,
    learnable_center_bool=False,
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

dx = Segment1D((0.0, 1.0), is_main_domain=True)
model = LaplacianDirichletDG(main_domain=dx, f_rhs=f_rhs, bc="weak")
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

# ── Évaluation et erreurs ─────────────────────────────────────────────────────

x_plot = jnp.linspace(0.0, 1.0, 300)[:, jnp.newaxis]
u_ref = jax.vmap(u_exact)(x_plot)[:, 0]

u_classical = jax.vmap(lambda x: solved_classical.variables.evaluate(x))(x_plot)[:, 0]

# Get initial DOFs BEFORE training (from the initial space)
# get_intermediate_values() returns tuple with (stacked_dofsl,)
# where stacked_dofsl has shape (n_assemblers, n_centers, n_vars)
dofsl_list_init = space.get_intermediate_values()
dofsl_list_final = nspace.get_intermediate_values()

# Extract first (and only) assembler's DOFs: shape changes from (1, 10, 1) to (10, 1)
dofsl_init = dofsl_list_init[0][0]
dofsl_final = dofsl_list_final[0][0]

(u_fn,) = space.create_variables()

print("\nDOF shapes after extraction:")
print(f"  dofsl_init shape: {dofsl_init.shape}")
print(
    f"  dofsl_init min/max/mean: {jnp.min(dofsl_init):.4e} / {jnp.max(dofsl_init):.4e} / {jnp.mean(jnp.abs(dofsl_init)):.4e}"
)
print(f"  dofsl_final shape: {dofsl_final.shape}")
print(
    f"  dofsl_final min/max/mean: {jnp.min(dofsl_final):.4e} / {jnp.max(dofsl_final):.4e} / {jnp.mean(jnp.abs(dofsl_final)):.4e}"
)

# For vmapped evaluation, we need to pass the stacked version to maintain compatibility
# with the pre-processing functions that expect the assembler-stacked structure
dofsl_init_stacked = dofsl_list_init[0]  # Shape: (1, 10, 1)
dofsl_final_stacked = dofsl_list_final[0]

u_learn_init = jax.vmap(u_fn, in_axes=(None, 0, None))(
    space, x_plot, dofsl_init_stacked
)[:, 0]
print(f"\nu_learn_init shape: {u_learn_init.shape}")
print(
    f"u_learn_init min/max/mean: {jnp.min(u_learn_init):.4e} / {jnp.max(u_learn_init):.4e} / {jnp.mean(jnp.abs(u_learn_init)):.4e}"
)
u_learn_final = jax.vmap(u_fn, in_axes=(None, 0, None))(
    nspace, x_plot, dofsl_final_stacked
)[:, 0]

l2_classical = float(jnp.sqrt(jnp.mean((u_classical - u_ref) ** 2)))
l2_learnable = float(jnp.sqrt(jnp.mean((u_learn_final - u_ref) ** 2)))

print()
print(f"{'':20s} {'Erreur L2':>12s}  {'Temps (s)':>10s}  {'DOFs':>6s}")


# ── Résidu PINN ───────────────────────────────────────────────────────────────
def u_scalar(sp, x_1d, dofsl):
    return u_fn(sp, x_1d, dofsl)[0]


def pinn_res(sp, x_1d, dofsl):
    d2u = jax.hessian(lambda x_: u_scalar(sp, x_, dofsl))(x_1d)[0, 0]
    return (-d2u - f_rhs(x_1d)[0]) ** 2.0


res_init = jax.vmap(lambda x: pinn_res(space, x, dofsl_init_stacked))(x_plot)
res_final = jax.vmap(lambda x: pinn_res(nspace, x, dofsl_final_stacked))(x_plot)

print("\nResidue values:")
print(
    f"  res_init min/max/mean: {jnp.min(res_init):.4e} / {jnp.max(res_init):.4e} / {jnp.mean(res_init):.4e}"
)
print(
    f"  res_final min/max/mean: {jnp.min(res_final):.4e} / {jnp.max(res_final):.4e} / {jnp.mean(res_final):.4e}"
)


# ── Plots ─────────────────────────────────────────────────────────────────────

err_classical = jnp.abs(u_classical - u_ref)
err_learn_final = jnp.abs(u_learn_final - u_ref)

fig, axs = plt.subplots(2, 3, figsize=(18, 10))
axs = axs.flatten()

# Panel 1 : solutions
axs[0].plot(x_plot, u_ref, "k-", linewidth=3, label="exacte", alpha=0.7)
axs[0].plot(
    x_plot[:, 0],
    u_classical,
    "r--",
    linewidth=2,
    label=f"DG classique  (L2={l2_classical:.2e})",
)
# axs[0].plot(x_plot[:, 0], u_learn_init, "g-", linewidth=2.5, label="DG appr. (init)")
axs[0].plot(
    x_plot[:, 0],
    u_learn_final,
    "b--",
    linewidth=2,
    label=f"DG apprenable (L2={l2_learnable:.2e})",
)
axs[0].set_xlabel("x")
axs[0].set_ylabel("u(x)")
axs[0].set_title("Solution DG vs exacte")
axs[0].legend(fontsize=8)
axs[0].grid(True, alpha=0.3)

# Panel 2 : historique de loss
loss_total = jnp.asarray(loss_history["total"]).reshape(-1)
axs[1].semilogy(loss_total, "o-", markersize=3)
axs[1].set_xlabel("Époque")
axs[1].set_ylabel("Loss PINN")
axs[1].set_title(f"Historique ({N_EPOCHS} époques)")
axs[1].grid(True, alpha=0.3)

# Panel 3 : temps de calcul (JIT inclus)
labels = [
    f"DG classique\n{t_classical:.4f} s",
    f"DG apprenable\n{t_learnable:.2f} s",
]
axs[2].bar(labels, [t_classical, t_learnable], color=["steelblue", "darkorange"])
axs[2].set_ylabel("Temps (s, JIT inclus)")
axs[2].set_title("Temps de calcul")
axs[2].set_yscale("log")
axs[2].grid(True, alpha=0.3, axis="y")

# Panel 4 : résidu PINN
axs[3].plot(x_plot[:, 0], res_init, "--", label="initial")
axs[3].plot(x_plot[:, 0], res_final, label="final")
axs[3].axhline(0.0, color="k", linewidth=0.8, linestyle=":")
axs[3].set_yscale("log")
axs[3].set_xlabel("x")
axs[3].set_ylabel(r"$(-\Delta u_{DG} - f)^2$")
axs[3].set_title("Résidu PINN")
axs[3].legend()
axs[3].grid(True, alpha=0.3)

# Panel 5 : Basis functions BEFORE and AFTER learning on same plot
x_basis = jnp.linspace(-2, 3.0, 200)[:, jnp.newaxis]
basis_before = space.assemblers[0].variables.basis
y_centers_before = space.assemblers[0].variables.basis.centers
sigma_before = space.assemblers[0].variables.basis.kernel_function.sigma

basis_after = nspace.assemblers[0].variables.basis
y_centers_after = nspace.assemblers[0].variables.basis.centers
sigma_after = nspace.assemblers[0].variables.basis.kernel_function.sigma

# Plot basis functions before learning (blue)
for i in range(len(y_centers_before)):
    val_before = jax.vmap(lambda x_: basis_before(i, x_))(x_basis)
    if i == 0:
        axs[4].plot(
            x_basis[:, 0],
            val_before,
            color="steelblue",
            alpha=0.5,
            linewidth=1.5,
            label=f"Before (σ={sigma_before:.4f})",
        )
    else:
        axs[4].plot(
            x_basis[:, 0], val_before, color="steelblue", alpha=0.5, linewidth=1.5
        )

# Plot basis functions after learning (orange)
for i in range(len(y_centers_after)):
    val_after = jax.vmap(lambda x_: basis_after(i, x_))(x_basis)
    if i == 0:
        axs[4].plot(
            x_basis[:, 0],
            val_after,
            color="darkorange",
            alpha=0.7,
            linewidth=1.5,
            label=f"After (σ={sigma_after:.4f})",
        )
    else:
        axs[4].plot(
            x_basis[:, 0], val_after, color="darkorange", alpha=0.7, linewidth=1.5
        )

# Plot centers before learning (blue dots)
axs[4].scatter(
    y_centers_before[:, 0],
    jnp.zeros_like(y_centers_before[:, 0]),
    color="steelblue",
    s=50,
    zorder=5,
    marker="o",
    edgecolors="black",
    linewidths=1,
)

# Plot centers after learning (orange stars)
axs[4].scatter(
    y_centers_after[:, 0],
    jnp.zeros_like(y_centers_after[:, 0]),
    color="darkorange",
    s=80,
    zorder=5,
    marker="*",
    edgecolors="black",
    linewidths=1,
)

axs[4].set_xlabel("x")
axs[4].set_ylabel("Basis functions")
axs[4].set_title("Kernel basis functions before & after learning")
axs[4].set_ylim(top=1.25)
axs[4].legend(fontsize=9)
axs[4].grid(True, alpha=0.3)

# Panel 6 : erreur ponctuelle
axs[5].semilogy(
    x_plot[:, 0], err_classical, label=f"DG classique  (L2={l2_classical:.2e})"
)
axs[5].semilogy(
    x_plot[:, 0], err_learn_final, label=f"DG apprenable (L2={l2_learnable:.2e})"
)
axs[5].set_xlabel("x")
axs[5].set_ylabel(r"$|u_{DG} - u_{exact}|$")
axs[5].set_title("Erreur ponctuelle")
axs[5].legend(fontsize=8)
axs[5].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# check what was learned about the kernel parameters (sigma and y_centers) etc
learned_sigma = nspace.assemblers[0].variables.basis.kernel_function.sigma
learned_y_centers = nspace.assemblers[0].variables.basis.centers
print(
    f"Sigma appris : {nspace.assemblers[0].variables.basis.kernel_function.sigma:.4f}"
)
print(
    f"Sigma initial : {space.assemblers[0].variables.basis.kernel_function.sigma:.4f}"
)
print(f"y_centers appris : {nspace.assemblers[0].variables.basis.centers}")
print(f"y_centers initial : {space.assemblers[0].variables.basis.centers}")
