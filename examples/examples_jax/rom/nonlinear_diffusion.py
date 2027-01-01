"""Hyper-reduced model of a nonlinear diffusion (``NonlinearROM``).

    -div((1 + mu_0 u^2) grad u) = 10 mu_1 exp(-|x - (0.6, 0.4)|^2 / 0.1)
    in Omega = (0, 1)^2, u = mu_2 y (west), u = 0 (east), insulated elsewhere,

with mu in [0.5, 5] x [0.5, 2] x [0, 1]. The conductivity depends on u, so
the reduced Newton iteration needs the residual and its Jacobian at every
iterate: a hyper-reduction evaluates them on a few cells only (the closure
state: the rows of Phi and the Dirichlet data at those cells), so that the
online cost does not depend on the mesh. Two hyper-reductions are compared:
the empirical quadrature (ECSW, nonnegative weights on cells, NNLS) and the
DEIM of the residual at magic DOFs. The validation (error against r and the
sample size, online time against N, LSPG, Q-DEIM, learned weights) is
``validation/nonlinear_diffusion.py``.
"""

import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature, ResidualDEIM
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: mu is a leaf of the conductivity, the source and the wall data.
class Conductivity(ScimbaPytree):
    """``(1 + mu_0 u^2) I``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return (1.0 + self.mu[0] * u[0] * u[0]) * scimba.xp.eye(2)


class Source(ScimbaPytree):
    """``10 mu_1 exp(-|x - (0.6, 0.4)|^2 / 0.1)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d0, d1 = x[0] - 0.6, x[1] - 0.4
        return 10.0 * self.mu[1] * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.1)


class Wall(ScimbaPytree):
    """``mu_2 y``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return scimba.xp.array([self.mu[2] * x[1]])


def zero(x):
    return scimba.xp.zeros(1)


def build(space, mu):
    """The (unsolved) scheme of one parameter."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", NLEllipticWeakForm(dim=2, A=Conductivity(mu), f=Source(mu))
    )
    model.add_boundary_condition("west", Dirichlet(Wall(mu)))
    model.add_boundary_condition("east", Dirichlet(zero))
    return EllipticFEscheme(model, space)


# 2. The space: Q1 Lagrange on 20x20 cells (441 DOFs). The FOM: Newton with
# matrix-free BiCGStab steps (the Jacobian is not symmetric: d/du of the
# conductivity), preconditioned by a multigrid V-cycle (20x20, 10x10, 5x5,
# Galerkin coarse operators) set up on each parameter's scheme (per_solve)
# and rebuilt at every Newton iterate, the Jacobian moving with u.
def q1_space(n):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=3)
    return lagrange_space(mesh, 1, by_logical=False)


space = q1_space(20)
hierarchy = build_hierarchy_structured(
    lambda n: build(space if n == (20, 20) else q1_space(n[0]), scimba.xp.ones(3)),
    (20, 20),
    3,
)
solver = NewtonKrylov(
    max_iter=30,
    tol=1e-11,
    cg_solver="bicgstab",
    preconditioner=per_solve(MG(hierarchy, setup=False)),
    rebuild_preconditioner=True,
)
problem = ParametricProblem(build, shared=space, solver=solver)

# 3. The snapshot matrix S: one batched FOM solve over the training parameters.
rng = np.random.default_rng(0)
low, high = [0.5, 0.5, 0.0], [5.0, 2.0, 1.0]
train_mus = scimba.xp.asarray(rng.uniform(low, high, (32, 3)))
S = problem.snapshots(train_mus)

# 4. A POD basis of 8 modes and two hyper-reduced models: ECSW with at most 48
# cells, DEIM of the residual at 24 magic DOFs (3 r: with 2 r the Galerkin
# DEIM system has spurious roots for some parameters, see the validation).
# The training states are the projected snapshots and the first reduced
# Newton iterates.
basis = POD(r=8, space=space).build(S)
roms = {
    "ECSW": NonlinearROM.build(
        problem,
        basis,
        train_mus,
        snapshots=S,
        hyper_reduction=EmpiricalQuadrature(n_entities=48),
    ),
    "DEIM": NonlinearROM.build(
        problem, basis, train_mus, snapshots=S, hyper_reduction=ResidualDEIM(m=24)
    ),
}

# 5. Batched reduced solves over new parameters, compared with the FOM.
test_mus = scimba.xp.asarray(rng.uniform(low, high, (20, 3)))
u_fom, report = problem.solve_batch(test_mus)
assert bool(report.converged.all()), "a FOM solve did not converge"
print(
    f"FOM: Newton iterations max {int(report.n_iter.max())}, BiCGStab "
    f"iterations per solve mean {float(report.n_linear.mean()):.0f}"
)
l2 = basis.full_inner_product()
for name, rom in roms.items():
    a, rom_report = rom.solve_batch(test_mus, return_report=True)
    u_rom = rom.field(a, test_mus).dofs()
    error = l2.norm((u_rom - u_fom).T) / l2.norm(u_fom.T)
    cells = rom.hyper_reduction.n_entity_programs()
    print(
        f"{name}: ROM solutions {tuple(u_rom.shape)}, {cells} cells, "
        f"max Newton iterations {int(rom_report.n_iter.max())}, "
        f"max relative L2 error {error.max():.2e}"
    )

# Online time of a batch of 20 (compiled, best of 5), FOM against ROM.
times = {}
for name, fn in [("FOM", lambda: problem.solve_batch(test_mus)[0])] + [
    (n, lambda r=r: r.solve_batch(test_mus)) for n, r in roms.items()
]:
    fn()
    best = np.inf
    for _ in range(5):
        start = time.perf_counter()
        scimba.block_until_ready(fn())
        best = min(best, time.perf_counter() - start)
    times[name] = best * 1e3
print("20 solves: " + ", ".join(f"{k} {v:.2f} ms" for k, v in times.items()))
