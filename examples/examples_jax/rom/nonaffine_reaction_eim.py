"""Reduced model with a non-affine coefficient (operator EIM with m terms).

    -div((1 + 0.3 y) grad u) + c(x; mu) u = 1 in Omega = (0, 1)^2,
    u = 0 on the boundary, c(x; mu) = 1 / sqrt((x - mu_0)^2 + (y - mu_1)^2),

with mu in [-1, -0.01]^2. The reaction is not affine in mu: the pointwise
tangent of the cells is interpolated with m terms (POD of the training
tangents, DEIM points), read online at m cells
(``hyper_reduction=OperatorEIM(m=16)``). The validation (error against r and
m, and the empirical quadrature ``EmpiricalQuadrature``) is
``validation/nonaffine_reaction_eim.py``.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import OperatorEIM
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: mu is a leaf of the reaction coefficient.
class SingularReaction(ScimbaPytree):
    """``1 / |x - mu|``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d0, d1 = x[0] - self.mu[0], x[1] - self.mu[1]
        return 1.0 / scimba.xp.sqrt(d0 * d0 + d1 * d1)


def diffusion(x):
    return scimba.xp.eye(2) * (1.0 + 0.3 * x[1])


def source(x):
    return scimba.xp.ones(())


def zero(x):
    return scimba.xp.zeros(1)


def build(space, mu):
    """The (unsolved) scheme of one parameter."""
    form = EllipticWeakForm(dim=2, A=diffusion, c=SingularReaction(mu), f=source)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero)
    return EllipticFEscheme(model, space)


# 2. The space: Q1 Lagrange on 20x20 cells.
mesh = cartesian_mesh(n_cells=(20, 20), quad_order=3)
space = lagrange_space(mesh, 1, by_logical=False)
# The FOM solver: matrix-free CG, Jacobi-preconditioned (diagonal of one scheme).
solver = LinearKrylov(
    tol=1e-12,
    preconditioner=coloured_jacobi(build(space, scimba.xp.asarray([-0.5, -0.5]))),
)
problem = ParametricProblem(build, shared=space, solver=solver)

# 3. The snapshot matrix S: one batched FOM solve over the training parameters.
rng = np.random.default_rng(0)
train_mus = scimba.xp.asarray(rng.uniform(-1.0, -0.01, (40, 2)))
S = problem.snapshots(train_mus)

# 4. A POD basis of 8 modes and the ROM; the hyper-reduction is an input: the
# cells' tangent interpolated with m = 16 terms (the same training parameters
# serve the interpolation).
basis = POD(r=8, space=space).build(S)
rom = LinearROM.build(problem, basis, train_mus, hyper_reduction=OperatorEIM(m=16))

# 5. Batched reduced solve over new parameters, compared with the FOM.
test_mus = scimba.xp.asarray(rng.uniform(-1.0, -0.01, (10, 2)))
u_rom = rom.field(rom.solve_batch(test_mus), test_mus).dofs()
u_fom, report = problem.solve_batch(test_mus)
assert bool(report.converged.all()), "a FOM solve did not converge"
l2 = basis.full_inner_product()
error = l2.norm((u_rom - u_fom).T) / l2.norm(u_fom.T)
print(f"ROM solutions {tuple(u_rom.shape)}, max relative L2 error {error.max():.2e}")
