"""Reduced model of plane linear elasticity with a shared basis.

    -div sigma(u) = f, sigma = 2 mu_L eps(u) + lambda_L tr(eps(u)) I,
    u = 0 on the west side, sigma n = (0.2, -1) on the east side,
    sigma n = 0 on the south and north sides, f = (0, -0.5),

with Young's modulus E in [1, 10] and Poisson's ratio nu in [0.05, 0.45].
The space is a vector one: by default the reduced basis is shared, one
scalar basis Phi for both components (u_c = Phi a_c). The validation of this
case (shared against monolithic bases) is ``validation/elasticity.py``. The
figure ``elasticity.png`` (saved next to this script) shows one test parameter.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
)
from scimba_jax.physical_models.pre_computation import with_dofs
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.rom.basis import POD
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem


# 1. The PDE: mu = (E, nu) enters the Lame coefficients (jnp leaves).
def zero(x):
    return scimba.xp.zeros(2)


def traction(x):
    return scimba.xp.array([0.2, -1.0])


def gravity(x):
    return scimba.xp.array([0.0, -0.5])


def build(space, mu):
    """The (unsolved) elasticity scheme of ``mu = (E, nu)``."""
    young, nu = mu[0], mu[1]
    form = LinearElasticityWeakForm(
        dim=2,
        f=gravity,
        mu=young / (2.0 * (1.0 + nu)),
        lam=young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("interior", form)
    model.add_boundary_condition("west", Dirichlet(zero))
    model.add_boundary_condition("east", Neumann(traction))
    model.add_boundary_condition("south", Neumann(zero))
    model.add_boundary_condition("north", Neumann(zero))
    return EllipticFEscheme(model, space)


# 2. The space: a Q1 vector field ("field" basis, 2 components) on 20x20 cells.
def q1_space(n_cells):
    """Q1 vector Lagrange on ``n_cells``."""
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=3)
    return lagrange_space(mesh, 1, 2, basis_type="field", by_logical=False)


space = q1_space((20, 20))
# The FOM solver: matrix-free CG preconditioned by a multigrid V-cycle
# (20x20, 10x10, 5x5) set up in each solve on that parameter's scheme
# (per_solve); the hierarchy is built once, for its structure.
reference = scimba.xp.asarray([5.0, 0.25])
hierarchy = build_hierarchy_structured(
    lambda n: build(space if n == (20, 20) else q1_space(n), reference), (20, 20), 3
)
solver = LinearKrylov(tol=1e-12, preconditioner=per_solve(MG(hierarchy, setup=False)))
problem = ParametricProblem(build, shared=space, solver=solver)

# 3. The snapshot matrix S: one batched FOM solve over the training parameters.
rng = np.random.default_rng(0)
train_mus = scimba.xp.asarray(rng.uniform([1.0, 0.05], [10.0, 0.45], (20, 2)))
S = problem.snapshots(train_mus)

# 4. A shared POD basis of 4 scalar modes (8 reduced unknowns) and the ROM.
# POD(r=8, space=space, structure="monolithic") gives 8 vector modes instead.
basis = POD(r=4, space=space).build(S)
rom = LinearROM.build(problem, basis, train_mus)

# 5. Batched reduced solve over new parameters, compared with the FOM.
test_mus = scimba.xp.asarray(rng.uniform([1.0, 0.05], [10.0, 0.45], (10, 2)))
field = rom.field(rom.solve_batch(test_mus), test_mus)
u_rom = field.dofs()
u_fom, report = problem.solve_batch(test_mus)
assert bool(report.converged.all()), "a FOM solve did not converge"
l2 = basis.full_inner_product()
error = l2.norm((u_rom - u_fom).T) / l2.norm(u_fom.T)
print(f"ROM solutions {tuple(u_rom.shape)}, max relative L2 error {error.max():.2e}")

# Figure of the first test parameter: FOM and ROM on the deformed domain
# (displacement scaled), coloured by |u|, and the pointwise error |u - u_r|.
x = np.linspace(1e-6, 1 - 1e-6, 60)
xx, yy = np.meshgrid(x, x)
points = scimba.xp.asarray(np.stack([xx.ravel(), yy.ravel()], axis=-1))
fom_values = with_dofs(space, u_fom[0].reshape(space.dofsl.shape)).evaluate(points)
rom_values = np.asarray(field.evaluate(points)[0])  # the ReducedField at points
scale = 0.2 / np.abs(fom_values).max()
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (title, u) in zip(axes, {"FOM": fom_values, "ROM": rom_values}.items()):
    ux, uy = (np.asarray(u[:, c]).reshape(xx.shape) for c in range(2))
    im = ax.pcolormesh(xx + scale * ux, yy + scale * uy, np.hypot(ux, uy))
    fig.colorbar(im, ax=ax)
    ax.set_title(f"{title} $|u|$, deformed (x{scale:.2f})")
error = np.linalg.norm(np.asarray(fom_values - rom_values), axis=1)
im = axes[2].pcolormesh(xx, yy, error.reshape(xx.shape), shading="auto")
fig.colorbar(im, ax=axes[2])
axes[2].set_title("$|u - u_r|$")
for ax in axes:
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("elasticity.png"), dpi=100)
