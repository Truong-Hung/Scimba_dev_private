"""pROM on a 1D parametric diffusion-advection problem.

PDE: -µ u''(x) + u'(x) = f(x)  on [0, 1],  u(0) = u(1) = 0
Parameter: µ ∈ [0.01, 1.0]  (diffusion coefficient)
Source:    f(x) = sin(π x)

Offline phase:
  - Solve with FEM P1 (EllipticFEscheme) for all µ_train values at once
    (``ParametricProblem.snapshots``, one batched solve; µ is a leaf of the
    weak form), with the dense Jacobian (``matrix_free=False``); every solve
    is checked to converge
  - Build the POD basis (``rom.POD``) in the lumped L2 inner product
  - Build the linear ROM (``rom.linear.LinearROM``): the operator is affine
    in µ (1 term), the reduced terms are projected once

Online phase:
  - For each µ_test (out-of-sample): the ``LinearROM`` solve (cost
    independent of the mesh), checked against the Galerkin reduced solve on
    the scheme's own residual (``rom.reduced_galerkin_solve``).

Validation (PASS/FAIL lines):
  - every FOM solve converges, and is close to the exact solution
  - W-norm projection error vs Nr  (measures offline basis quality)
  - ROM vs HF error vs Nr          (measures online solve quality)
  - LinearROM = reduced_galerkin_solve, ROM error close to the projection
  - Visual comparison of profiles (saved to prom_1d_results.png)

The default matrix-free Newton-Krylov solve (CG) does not converge on this
non-symmetric advection-dominated system for µ = 0.01 and 0.05 (relative L2
errors 9.7e+32 and 2.0e+05 against the exact solution, ``converged=False``
without raising); the dense Jacobian solves it in one Newton step.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (
    EllipticWeakForm,
)
from scimba_jax.physical_models.pre_computation import with_dofs
from scimba_jax.rom.basis import POD
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.reduced_solve import reduced_galerkin_solve
from scimba_jax.utils.scimba_pytree import ScimbaPytree

# ── Parameters ────────────────────────────────────────────────────────────────

physical_dim = 1
out_dim = 1
basis_order = 1  # FEM P1
quad_order = 3

n_cells = 100  # → 101 nodes
n_nodes = n_cells + 1
h = 1.0 / n_cells

mu_train = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
mu_test = [0.03, 0.07, 0.3]

Nr_values = list(range(1, len(mu_train) + 1))  # test Nr = 1 … Ns

CHECKS = []


def check(name, ok, detail):
    """Print and record one validation line."""
    CHECKS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def u_exact(x, mu):
    """Exact solution for -µ u'' + u' = sin(πx), u(0)=u(1)=0.

    General solution: u = A + B·e^{x/µ} + C_sin·sin(πx) + C_cos·cos(πx)
    where C_sin, C_cos come from the particular solution and A, B from the BCs.
    """
    denom = jnp.pi**2 * mu**2 + 1.0

    C_sin = mu / denom
    C_cos = -1.0 / (jnp.pi * denom)

    B = -2.0 / (jnp.pi * denom * (jnp.exp(1.0 / mu) - 1.0))
    A = -C_cos - B

    return (
        A
        + B * jnp.exp(1.0 / mu * x)
        + C_sin * jnp.sin(jnp.pi * x)
        + C_cos * jnp.cos(jnp.pi * x)
    )


def dirichlet_bc(_x):
    return jnp.zeros(out_dim)


# ── Mesh and basis (shared across all µ values) ───────────────────────────────

mapping_id = InvertibleFunction(lambda x: x, lambda y: y)
mesh = Mesh(
    dim=physical_dim,
    n_cells=[n_cells],
    ref_quad=UnitSquareTensorized(dim=physical_dim, order=quad_order),
    mapping=Mapping(mappings=[mapping_id]),
)


# ── PDE (parametric in µ) ─────────────────────────────────────────────


class Diffusion(ScimbaPytree):
    """``A(x) = µ I``, with µ a leaf: the batch of schemes is traced once."""

    def __init__(self, mu):
        self.mu = jnp.asarray(mu)

    def __call__(self, x):
        return self.mu * jnp.eye(physical_dim)


def advection(x):
    return jnp.ones(physical_dim)


def reaction(x):
    return jnp.zeros(())


def source(x):
    return jnp.sin(jnp.pi * x[0])


def make_pde(mu) -> EllipticWeakForm:
    """-µ u'' + u' = sin(πx)  →  A=µI, b=[1], c=0, f=sin(πx)."""
    return EllipticWeakForm(
        dim=physical_dim, A=Diffusion(mu), b=advection, c=reaction, f=source
    )


variables = lagrange_space(mesh, basis_order, out_dim, by_logical=False)


def build(space, mu) -> EllipticFEscheme:
    """Return an UNRESOLVED assembler for parameter µ on ``space``.

    The only scheme constructor of the script: the FOM solves go through the
    ``ParametricProblem`` (``shared=variables``), and the error against the
    exact solution rebuilds the scheme on a copy of the variables holding the
    DOFs (``with_dofs``).
    """
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(make_pde(mu), dirichlet=dirichlet_bc),
        space,
    )


# ── Offline phase: snapshots + POD ────────────────────────────────────────────

print("=== Offline phase ===")
print(f"Solving HF problem for µ_train = {mu_train} ...")

# The dense Jacobian (direct solve): the matrix-free Newton-Krylov default
# does not converge for µ = 0.01 and 0.05 (see the docstring).
problem = ParametricProblem(build, shared=variables, matrix_free=False)
_, report = problem.solve_batch(jnp.asarray(mu_train))
# The test solutions (references of the online phase): one batched solve too.
U_test, report_test = problem.solve_batch(jnp.asarray(mu_test))  # (n_test, n_nodes)
converged = np.concatenate(
    [np.asarray(report.converged), np.asarray(report_test.converged)]
)
residuals = np.concatenate(
    [np.asarray(report.residual), np.asarray(report_test.residual)]
)
check(
    "every FOM solve converges (training and test)",
    bool(np.all(converged)),
    f"residuals {np.array2string(residuals, precision=1)}",
)
snaps = problem.snapshots(jnp.asarray(mu_train))  # one batched FOM solve
S = snaps.full()  # (n_nodes, Ns); the lifting is zero here (u = 0 on the boundary)
exact_errors = []
for k, mu in enumerate(mu_train):
    solution = with_dofs(variables, S[:, k].reshape(variables.dofsl.shape))
    error = l2_error(build(solution, mu), lambda x: u_exact(x, mu), relative=True)
    exact_errors.append(float(error))
    print(f"  µ = {mu:.3f}  relative L2 error = {error:.2e}")
check(
    "FOM close to the exact solution",
    max(exact_errors) < 1e-2,
    f"relative L2 error at most {max(exact_errors):.1e} (µ = 0.01, h = 0.01)",
)

assert S.shape[0] == n_nodes, f"Expected S to have {n_nodes} rows, got {S.shape[0]}"
assert S.shape[1] == len(mu_train), (
    f"Expected S to have {len(mu_train)} columns, got {S.shape[1]}"
)
# Lumped (row-sum) L2 mass: h inside, h/2 at the two ends.
inner = InnerProduct.l2(variables, lumped=True)
W_diag = inner.diagonal_values()

print(f"\nSnapshot matrix S: {S.shape}")
print(f"Weight vector W: sum = {jnp.sum(W_diag):.4f}  (should be ≈ 1.0)")
assert jnp.isclose(jnp.sum(W_diag), 1.0, atol=1e-4), (
    f"Expected sum of W_diag to be ≈ 1.0, got {jnp.sum(W_diag)}"
)

# Full POD basis up to rank Ns
Nr_max = len(mu_train)
pod_full = POD(r=Nr_max, inner_product=inner, space=variables).build(snaps)
sigma = pod_full.singular_values
RIC = jnp.cumsum(sigma * sigma) / jnp.sum(sigma * sigma)

print(f"\nSingular values: {np.array(sigma[:Nr_max])}")
print(f"RIC:             {np.array(RIC[:Nr_max])}")

# Verify W-orthonormality: Φ^T W Φ = I
ortho_error = jnp.linalg.norm(pod_full.gram() - jnp.eye(Nr_max))
assert ortho_error < 1e-10, (
    f"Expected W-orthonormality error to be small, got {ortho_error}"
)
print(f"\nOrthonormality check ||Φ^T W Φ - I||_F = {ortho_error:.2e}  (should be ≈ 0)")

# ── Online phase ──────────────────────────────────────────────────────────────

print("\n=== Online phase ===")

# For each Nr, truncate the POD basis and test
rel_proj_Werrors = [[] for _ in mu_test]
online_Werrors = [[] for _ in mu_test]
gap_to_galerkin = 0.0
mu_test_array = jnp.asarray(mu_test)

for Nr in Nr_values:
    basis = pod_full.truncate(Nr)
    # The linear ROM: offline terms from the training parameters, no FOM solve
    rom = LinearROM.build(problem, basis, jnp.asarray(mu_train))
    u_roms = rom.field(rom.solve_batch(mu_test_array), mu_test_array).dofs()

    for m, mu in enumerate(mu_test):
        u_hf = U_test[m]

        # Projection error (best possible with this basis)
        rel_e_proj = basis.projection_error(u_hf, relative=True)
        rel_proj_Werrors[m].append(rel_e_proj)

        # Online ROM solve (LinearROM), checked against the Galerkin
        # projection of the scheme's own residual
        u_rom = u_roms[m]
        u_gal = reduced_galerkin_solve(basis, problem.scheme(mu)).dofs()
        gap_to_galerkin = max(
            gap_to_galerkin, float(inner.norm(u_rom - u_gal) / inner.norm(u_gal))
        )

        # Relative W-norm error: ||u_ROM - u_HF||_W / ||u_HF||_W
        e_rom = float(inner.norm(u_rom - u_hf) / inner.norm(u_hf))
        online_Werrors[m].append(e_rom)

        if online_Werrors[m][-1] < rel_proj_Werrors[m][-1]:
            print(
                f"Warning: ROM error {e_rom:.2e} is smaller than projection error {rel_e_proj:.2e} for µ={mu:.2f}, Nr={Nr}"
            )
    print(
        f"Nr={Nr:2d}  |  "
        + "  ".join(
            f"µ={mu:.2f}: proj={rel_proj_Werrors[m][-1]:.2e}  rom={online_Werrors[m][-1]:.2e}"
            for m, mu in enumerate(mu_test)
        )
    )


check(
    "LinearROM equals the Galerkin reduced solve",
    gap_to_galerkin < 1e-10,
    f"largest relative gap {gap_to_galerkin:.1e}",
)
ratio = max(
    max(np.asarray(online_Werrors[m]) / np.asarray(rel_proj_Werrors[m]))
    for m in range(len(mu_test))
)
# The Galerkin constant of this non-symmetric operator grows like 1 / µ
# (µ_test >= 0.03): measured at most 9.8 (µ = 0.03), threshold 20.
check(
    "ROM error close to the projection error",
    ratio < 20.0,
    f"ratio ROM / projection at most {ratio:.2f}",
)
last = max(online_Werrors[m][-1] for m in range(len(mu_test)))
first = min(online_Werrors[m][0] for m in range(len(mu_test)))
check(
    "ROM error decreases with Nr",
    last < 0.1 * first,
    f"Nr=1: at least {first:.1e}; Nr={Nr_max}: at most {last:.1e}",
)

# ── Plots ─────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# --- Plot 1: RIC curve ---
ax = axes[0]
ax.semilogy(range(1, Nr_max + 1), 1.0 - np.array(RIC[:Nr_max]), "o-", color="steelblue")
ax.set_xlabel("Nr (number of modes)")
ax.set_title("1 - RIC (Relative Information Content)")
ax.grid(True, which="both", alpha=0.3)

# --- Plot 2: Projection and ROM error vs Nr ---
# Remark 2.2 "The pROM cannot outperform the projection."
ax = axes[1]
colors = plt.cm.tab10(np.linspace(0, 0.5, len(mu_test)))
for i, mu in enumerate(mu_test):
    ax.semilogy(
        Nr_values, rel_proj_Werrors[i], "o--", color=colors[i], label=f"proj µ={mu}"
    )
    ax.semilogy(
        Nr_values, online_Werrors[i], "s-", color=colors[i], label=f"ROM µ={mu}"
    )
ax.set_xlabel("Nr (number of modes)")
ax.set_ylabel("Relative W-norm error")
ax.set_title("Projection vs ROM error")
ax.legend(fontsize=8)
ax.set_xticks(Nr_values)
ax.grid(True, which="both", alpha=0.3)

# --- Plot 3: Profile comparison for several Nr values (µ = mu_test[1]) ---
ax = axes[2]
n_test = 1  # index for µ_test[1]
mu_vis = mu_test[n_test]
u_hf_vis = U_test[n_test]
x_nodes = jnp.linspace(0.0, 1.0, n_nodes)

Nr_vis_list = sorted(set([1, 2, 3, Nr_max]))
nr_colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(Nr_vis_list)))

ax.plot(x_nodes, u_hf_vis, "k-", lw=2, label="HF (FEM)")
for Nr_vis, c in zip(Nr_vis_list, nr_colors):
    rom_vis = pod_full.truncate(Nr_vis)
    u_rom_vis = reduced_galerkin_solve(rom_vis, problem.scheme(mu_vis)).dofs()
    ax.plot(x_nodes, u_rom_vis, "--", color=c, lw=1.5, label=f"ROM Nr={Nr_vis}")

ax.set_xlabel("x")
ax.set_ylabel("u(x)")
ax.set_title(f"Solution comparison (µ = {mu_vis})")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.suptitle("pROM: 1D diffusion-advection,  -µ u'' + u' = sin(πx)")
plt.tight_layout()
plt.savefig("prom_1d_results.png", dpi=120, bbox_inches="tight")
print("\nFigure saved to prom_1d_results.png")
print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
if not all(CHECKS):
    raise SystemExit(1)
