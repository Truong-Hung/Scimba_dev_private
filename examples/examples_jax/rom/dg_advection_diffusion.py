"""Reduced model of a DG advection-diffusion problem (LSPG projection).

    -div(0.05 grad u) + b . grad u = 1 in Omega = (0, 1)^2, u = 0 weakly on
    the boundary, b = s (cos theta, sin theta),

with theta in [0, pi] and s in [0.2, 1]. The LSPG model minimises the
residual norm ||R(Phi a)||_{M^{-1}} (M the L2 mass) over the reduced space.
The validation (Galerkin against LSPG, residual norms) is
``validation/dg_advection_diffusion.py``.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    SIPGFlux,
    SumFlux,
    UpwindFlux,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import BlockJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: mu = (theta, s) is a leaf of the velocity field.
class Velocity(ScimbaPytree):
    """``s (cos theta, sin theta)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        theta, s = self.mu[0], self.mu[1]
        return s * scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)])


def diffusion(x):
    return 0.05 * scimba.xp.eye(2)


def source(x):
    return scimba.xp.ones(())


def zero(x):
    return scimba.xp.zeros(1)


FLUX = SumFlux([SIPGFlux(sigma=6.0), UpwindFlux()])


def build(space, mu):
    """The (unsolved) DG scheme of ``mu = (theta, s)``."""
    form = EllipticWeakForm(dim=2, A=diffusion, b=Velocity(mu), f=source)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero)
    return EllipticDGscheme(model, space, FLUX)


# 2. The space: DG P1 on 20x20 cells.
def p1_space(n_cells):
    """DG P1 on ``n_cells``."""
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=3)
    return VariablesDG(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


space = p1_space((20, 20))
# The FOM solver: matrix-free BiCGStab (nonsymmetric) preconditioned by a DG
# multigrid V-cycle (20x20, 10x10, 5x5, rediscretised coarse levels, cell
# block-Jacobi smoother) set up in each solve on that mu's scheme
# (per_solve): the coarse levels discretise that mu's velocity.
reference = scimba.xp.asarray([0.5 * np.pi, 0.6])
hierarchy = build_hierarchy_structured(
    lambda n: build(space if n == (20, 20) else p1_space(n), reference),
    (20, 20),
    3,
    coarse_blocks="rediscretised",
)
solver = LinearKrylov(
    tol=1e-12,
    cg_solver="bicgstab",
    preconditioner=per_solve(MG(hierarchy, BlockJacobiSmoother(), setup=False)),
)
problem = ParametricProblem(build, shared=space, solver=solver)

# 3. The snapshot matrix S: one batched FOM solve over the training parameters.
rng = np.random.default_rng(0)
train_mus = scimba.xp.asarray(rng.uniform([0.0, 0.2], [np.pi, 1.0], (32, 2)))
S = problem.snapshots(train_mus)

# 4. A POD basis of 12 modes and the LSPG ROM.
basis = POD(r=12, space=space).build(S)
rom = LinearROM.build(problem, basis, train_mus, projection="lspg")

# 5. Batched reduced solve over new parameters, compared with the FOM.
test_mus = scimba.xp.asarray(rng.uniform([0.0, 0.2], [np.pi, 1.0], (10, 2)))
u_rom = rom.field(rom.solve_batch(test_mus), test_mus).dofs()
u_fom, report = problem.solve_batch(test_mus)
assert bool(report.converged.all()), "a FOM solve did not converge"
l2 = basis.full_inner_product()
error = l2.norm((u_rom - u_fom).T) / l2.norm(u_fom.T)
print(f"ROM solutions {tuple(u_rom.shape)}, max relative L2 error {error.max():.2e}")
