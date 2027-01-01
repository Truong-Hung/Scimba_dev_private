"""phi-FEM Dirichlet solver on a circular domain: convergence study.

Exact solution:  u(x,y) = phi(x,y) * exp(x) * sin(2*pi*y)
Level-set:       phi(x,y) = (x-0.5)^2 + (y-0.5)^2 - R^2  (R = sqrt(2)/4)

The implicit Dirichlet BC u = 0 on Gamma is encoded automatically via
u_h = phi_h * w_h.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.phi_fem.phifem_scheme import PhiFEMscheme
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

# ── Problem setup ──────────────────────────────────────────────────────────────

R = 2 ** (1 / 2) / 4
cx, cy = 0.5, 0.5


def phi(x):
    return (x[0] - cx) ** 2 + (x[1] - cy) ** 2 - R**2


def u_exact(x):
    return phi(x) * scimba.xp.exp(x[0]) * scimba.xp.sin(2 * scimba.xp.pi * x[1])


def f_source(x):
    H = scimba.hessian(u_exact)(x)
    return -scimba.xp.trace(H)


# ── Parameters ─────────────────────────────────────────────────────────────────

dim = 2
quad_order = 3
out_dim = 1
mapping_id = InvertibleFunction(lambda x: x, lambda y: y)

# ── Convergence study ──────────────────────────────────────────────────────────

n_cells_list = [10]
basis_order = 1

# fig_conv, axes = plt.subplots(1, 3, figsize=(15, 4))
# ax_l2, ax_h1, ax_linf = axes


def make_solver(b=basis_order):
    def solver(n_cells):
        mesh = Mesh(
            dim=dim,
            n_cells=[n_cells, n_cells],
            ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
            mapping=Mapping(mappings=[mapping_id]),
        )
        variables = lagrange_space(mesh, b, out_dim, by_logical=False)
        pde = LaplacianWeakForm(dim=dim, f=f_source)
        scheme = PhiFEMscheme(pde, variables, phi, sigma_D=1.0)
        solver = LinearKrylov(tol=1e-12, cg_solver="bicgstab", max_iter_linear=5000)
        scheme.variables.dofsl = PhiFEMscheme.solve_pure(scheme, solver=solver)[0]
        return scheme

    return solver


# print(f"\nConvergence study phi-FEM p={basis_order}:")
# plot_convergence(
#     solver=make_solver(),
#     u_exact_fn=u_exact,
#     n_cells_list=n_cells_list,
#     label=f"p={basis_order}",
#     ax_l2=ax_l2,
#     ax_h1=ax_h1,
#     ax_linf=ax_linf,
#     relative=True,
# )

# plt.suptitle("phi-FEM convergence: circular domain")
# plt.tight_layout()
# plt.show()


# ── Solution plot (last mesh) ──────────────────────────────────────────────────

n_cells = n_cells_list[-1]
t0 = time.perf_counter()
scheme = make_solver(b=basis_order)(n_cells)
print(f"[example] make_solver (n={n_cells}): {time.perf_counter() - t0:.3f}s")

n_eval = 50
xs = np.linspace(0.0, 1.0, n_eval)
ys = np.linspace(0.0, 1.0, n_eval)
XX, YY = np.meshgrid(xs, ys)
pts = scimba.xp.array(np.stack([XX.ravel(), YY.ravel()], axis=-1))

# Mask: point belongs to an active cell (interior or cut)
# Cell ordering: cell (i, j) -> index i * n_cells + j
#   i = x-direction index, j = y-direction index
ci = np.minimum((XX * n_cells).astype(int), n_cells - 1)
cj = np.minimum((YY * n_cells).astype(int), n_cells - 1)
cell_idx_grid = ci * n_cells + cj
active_mask = (np.asarray(scheme.cell_weights)[cell_idx_grid] > 0).ravel()

pts_active = pts[active_mask]
u_h_vals = np.array(scheme.evaluate_u(pts_active))
u_ex_vals = np.array(scimba.xp.vectorize(u_exact, signature="(n)->()")(pts_active))
# linf_err = float(scheme.linf_error(u_exact))
l2_err = float(scheme.l2_error(u_exact, relative=True))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

U_h = np.full(XX.shape, np.nan)
U_ex = np.full(XX.shape, np.nan)
U_err = np.full(XX.shape, np.nan)
U_h.ravel()[active_mask] = u_h_vals
U_ex.ravel()[active_mask] = u_ex_vals
U_err.ravel()[active_mask] = np.abs(u_h_vals - u_ex_vals)

im0 = axes[0].contourf(XX, YY, U_h, levels=20, cmap="RdBu_r")
axes[0].set_title("$u_h = \\varphi_h w_h$ (phi-FEM)")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].contourf(XX, YY, U_ex, levels=20, cmap="RdBu_r")
axes[1].set_title("$u_{exact}$")
plt.colorbar(im1, ax=axes[1])

im2 = axes[2].contourf(XX, YY, U_err, levels=20, cmap="Reds")
axes[2].set_title(f"|u_h - u_exact|  (L² = {l2_err:.2e})")
plt.colorbar(im2, ax=axes[2])

for ax in axes:
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(cx + R * np.cos(theta), cy + R * np.sin(theta), "k--", lw=1)
    ax.set_aspect("equal")

plt.suptitle("phi-FEM P1: 20×20 mesh")
plt.tight_layout()
plt.show()
