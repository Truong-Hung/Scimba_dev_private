"""Reduced model of a Stokes channel, stabilised by supremizers.

    -nu Delta u + grad p = f, div u = 0 in Omega = (0, 1)^2,
    u = (U 4 y (1 - y), 0) on the west side, u = 0 on the south and north
    sides, (nu grad u - p I) n = 0 on the east side,
    f = (0, 5 exp(-((x - c)^2 + (y - 1/2)^2) / 0.02)),

with mu = (nu, U, c) in [0.5, 2] x [0.5, 2] x [0.2, 0.8]. One POD basis per
space (velocity, pressure); the velocity basis is enriched with the
supremizers of the pressure modes so that the reduced pair is inf-sup
stable. The validation (inf-sup constants, plain against enriched bases) is
``validation/stokes_supremizers.py``.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    ChebyshevInverse,
    MultigridInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.rom.basis import POD
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.supremizer import supremizer_enrichment
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: the inflow amplitude U and the bump centre c are leaves.
class Inflow(ScimbaPytree):
    """``(U 4 y (1 - y), 0)``."""

    def __init__(self, amplitude):
        self.amplitude = scimba.xp.asarray(amplitude)

    def __call__(self, x):
        return scimba.xp.array([self.amplitude * 4.0 * x[1] * (1.0 - x[1]), 0.0])


class Bump(ScimbaPytree):
    """An upward body force centred at ``(c, 1/2)``."""

    def __init__(self, centre):
        self.centre = scimba.xp.asarray(centre)

    def __call__(self, x):
        d0, d1 = x[0] - self.centre, x[1] - 0.5
        return scimba.xp.array([0.0, 5.0 * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.02)])


def zero(x):
    return scimba.xp.zeros(2)


def build(spaces, mu):
    """The (unsolved) Stokes scheme of ``mu = (nu, U, c)``."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", StokesWeakForm(dim=2, f=Bump(mu[2]), viscosity=mu[0]))
    model.add_boundary_condition("0/west", Dirichlet(Inflow(mu[1])))
    model.add_boundary_condition("0/south", Dirichlet(zero))
    model.add_boundary_condition("0/north", Dirichlet(zero))
    model.add_boundary_condition("0/east", Neumann(zero))
    return EllipticSaddleScheme(model, list(spaces))


# 2. The spaces: Taylor-Hood Q2 (velocity) / Q1 (pressure) on 20x10 cells.
mesh = cartesian_mesh(n_cells=(20, 10), quad_order=4)
velocity = lagrange_space(mesh, 2, 2, "field", by_logical=False)
pressure = lagrange_space(mesh, 1, by_logical=False)
spaces = (velocity, pressure)


# The FOM solver: matrix-free MINRES (symmetric indefinite saddle point),
# preconditioned by diag(K_nu^-1, nu M_p^-1) set up in each solve (per_solve):
# a multigrid V-cycle on that mu's velocity block (read off the solved
# operator, Galerkin coarse levels) and the pressure mass scaled by that mu's
# viscosity. The multigrid structure is a velocity-only scheme with the same
# Dirichlet sides.
def velocity_scheme(n_cells):
    """The velocity block alone (its structure: space, Dirichlet sides)."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", VectorLaplacianWeakForm(dim=2, viscosity=1.0))
    for side in ("west", "south", "north"):
        model.add_boundary_condition(side, Dirichlet(zero))
    model.add_boundary_condition("east", Neumann(zero))
    coarse = cartesian_mesh(n_cells=n_cells, quad_order=4)
    space = lagrange_space(coarse, 2, 2, "field", by_logical=False)
    return EllipticFEscheme(model, space)


def viscosity(scheme):
    return scheme.pde.weak_forms["main"].viscosity


hierarchy = build_hierarchy_structured(velocity_scheme, (20, 10), 2)
cycle = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), setup=False)
mass = AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2))
blocks = {
    0: MultigridInverse(cycle, component=0),
    1: ScaledInverse(ChebyshevInverse(EllipticFEscheme(mass, pressure)), viscosity),
}
solver = LinearKrylov(
    tol=1e-12,
    cg_solver="minres",
    max_iter_linear=20000,
    preconditioner=per_solve(BlockSchurPreconditioner([0, 1], blocks, mode="jacobi")),
)
problem = ParametricProblem(build, shared=spaces, solver=solver)

# 3. The snapshot matrix S: one batched FOM solve over the training parameters.
low, high = [0.5, 0.5, 0.2], [2.0, 2.0, 0.8]
rng = np.random.default_rng(0)
train_mus = scimba.xp.asarray(rng.uniform(low, high, (24, 3)))
S = problem.snapshots(train_mus)

# 4. POD of 6 velocity and 6 pressure modes, plus the supremizers (computed
# with the energy product of the velocity block), and the Galerkin ROM.
basis = POD(r=(6, 6), space=list(spaces)).build(S)
energy = InnerProduct.energy(problem.scheme(train_mus[0]), space=0)
basis = supremizer_enrichment(problem, basis, train_mus[:1], inner_product=energy)
rom = LinearROM.build(problem, basis, train_mus)

# 5. Batched reduced solve over new parameters, compared with the FOM.
test_mus = scimba.xp.asarray(rng.uniform(low, high, (8, 3)))
field = rom.field(rom.solve_batch(test_mus), test_mus)
fom = problem.snapshots(test_mus).blocks(full=True)  # [velocity, pressure]
errors = []
for i in range(2):
    l2 = basis.block(i).full_inner_product()
    diff = field.dofs(space=i).T - fom[i]
    errors.append(float((l2.norm(diff) / l2.norm(fom[i])).max()))
print(
    f"ROM solutions {tuple(field.dofs().shape)}, max relative L2 error "
    f"velocity {errors[0]:.2e}, pressure {errors[1]:.2e}"
)
