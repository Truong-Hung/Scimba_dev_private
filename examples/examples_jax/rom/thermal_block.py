"""Reduced model of the thermal block (Galerkin): the minimal workflow.

    -div(mu_b grad u) = 0 in Omega = (0, 1)^2, mu_b on block b of a 3x3 grid,
    mu grad u . n = 1 on the south side, u = 0 on the north side,
    mu grad u . n = 0 on the east and west sides,

with the 9 conductivities mu_b in [0.1, 10]. The mesh is large enough
(Q2 on 20x20 cells, 1681 DOFs) for the reduced solve to be faster than the
FOM one. The figure ``thermal_block.png`` (saved next to this script) shows
one test parameter. The validation of this case (error against r, energy
optimality, weak greedy) is ``validation/thermal_block.py``.
"""

import time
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
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.pre_computation import with_dofs
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.rom.basis import POD
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: mu is a leaf of the conductivity, so a batch of mu is one program.
class BlockConductivity(ScimbaPytree):
    """``mu_b I`` on the block ``b`` of the 3x3 partition."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        b = scimba.xp.clip(scimba.xp.floor(3 * x), 0, 2).astype(int)
        return self.mu[b[0] + 3 * b[1]] * scimba.xp.eye(2)


# Data as module-level functions: the same objects in every scheme.
def zero(x):
    return scimba.xp.zeros(1)


def one(x):
    return scimba.xp.ones(1)


def no_source(x):
    return scimba.xp.zeros(())


def build(space, mu):
    """The (unsolved) scheme of one parameter."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", EllipticWeakForm(dim=2, A=BlockConductivity(mu), f=no_source)
    )
    model.add_boundary_condition("north", Dirichlet(zero))
    model.add_boundary_condition("south", Neumann(one))
    model.add_boundary_condition("east", Neumann(zero))
    model.add_boundary_condition("west", Neumann(zero))
    return EllipticFEscheme(model, space)


# 2. The space: Q2 Lagrange on 20x20 cells.
def q2_space(n_cells):
    """Q2 Lagrange on ``n_cells``."""
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=5)
    return lagrange_space(mesh, 2, by_logical=False)


space = q2_space((20, 20))
# The FOM solver: matrix-free CG preconditioned by a multigrid V-cycle
# (20x20, 10x10, 5x5, Galerkin coarse operators) set up in each solve on that
# parameter's scheme (per_solve): every mu of a batch gets its own coarse
# operators and smoother. The hierarchy is built once, for its structure.
hierarchy = build_hierarchy_structured(
    lambda n: build(space if n == (20, 20) else q2_space(n), scimba.xp.ones(9)),
    (20, 20),
    3,
)
solver = LinearKrylov(tol=1e-12, preconditioner=per_solve(MG(hierarchy, setup=False)))
problem = ParametricProblem(build, shared=space, solver=solver)

# 3. The snapshot matrix S: one batched FOM solve over the training parameters.
rng = np.random.default_rng(0)
train_mus = scimba.xp.asarray(10.0 ** rng.uniform(-1, 1, (60, 9)))
S = problem.snapshots(train_mus)

# 4. A POD basis of 16 modes (orthonormal in the L2 mass) and the Galerkin ROM.
basis = POD(r=16, space=space).build(S)
rom = LinearROM.build(problem, basis, train_mus)

# 5. Batched reduced solve over new parameters, compared with the FOM.
test_mus = scimba.xp.asarray(10.0 ** rng.uniform(-1, 1, (20, 9)))
field = rom.field(rom.solve_batch(test_mus), test_mus)
u_rom = field.dofs()
u_fom, report = problem.solve_batch(test_mus)
assert bool(report.converged.all()), "a FOM solve did not converge"
l2 = basis.full_inner_product()
error = l2.norm((u_rom - u_fom).T) / l2.norm(u_fom.T)
print(f"ROM solutions {tuple(u_rom.shape)}, max relative L2 error {error.max():.2e}")

# Online time: batched FOM (jitted vmap of the solves) against batched ROM,
# after a warm-up call (compilation excluded).
fom_batch = scimba.jit(lambda p, mus: p.solve_batch(mus)[0])
fom_batch(problem, test_mus).block_until_ready()
rom.solve_batch(test_mus).block_until_ready()
start = time.perf_counter()
fom_batch(problem, test_mus).block_until_ready()
t_fom = time.perf_counter() - start
start = time.perf_counter()
rom.solve_batch(test_mus).block_until_ready()
t_rom = time.perf_counter() - start
print(f"20 solves: FOM {1e3 * t_fom:.1f} ms, ROM {1e3 * t_rom:.2f} ms")

# Figure of the first test parameter: conductivity, FOM, ROM, pointwise error.
x = np.linspace(1e-6, 1 - 1e-6, 120)
xx, yy = np.meshgrid(x, x)
points = scimba.xp.asarray(np.stack([xx.ravel(), yy.ravel()], axis=-1))
fom_values = with_dofs(space, u_fom[0].reshape(space.dofsl.shape)).evaluate(points)
rom_values = field.evaluate(points)[0]  # the ReducedField at points
conductivity = scimba.vmap(lambda p: BlockConductivity(test_mus[0])(p)[0, 0])(points)
panels = {
    "conductivity $\\mu_b$": conductivity,
    "FOM $u$": fom_values,
    "ROM $u_r$": rom_values,
    "$|u - u_r|$": np.abs(fom_values - rom_values),
}
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, (title, values) in zip(axes, panels.items()):
    im = ax.pcolormesh(xx, yy, np.asarray(values).reshape(xx.shape), shading="auto")
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("thermal_block.png"), dpi=100)
