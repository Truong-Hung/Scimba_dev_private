"""Validation of the Allen-Cahn gradient-flow ROM (phase T2).

The problem is that of ``../allen_cahn_gradient_flow.py``. Checks (PASS / FAIL
lines, exit code 1 on a failure):

1. the error on unseen mu falls with r (r = 2 ... 8, RK4 on both sides);
2. the reduced energy decreases at every step (explicit Euler and RK4);
3. one batched program over mu equals the loop over mu (1e-12);
4. a new mu, dt, t0 or new ECSW weights trigger no compilation.
"""

import sys

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.ode_approx.basic_discrete_ode_nets import ExplicitEulerFlow, Rk4Flow
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeProblem, TimeSnapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: the diffusion eps^2 I and the reaction (u^2 - 1) u of the weak form.
class EpsSquared(ScimbaPytree):
    """``eps^2 I`` (``eps = mu[0]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return self.mu[0] ** 2 * scimba.xp.eye(2)


def double_well(x, u):
    """``u^2 - 1``: with the term ``c u v``, the reaction ``(u^3 - u) v``."""
    return u[0] * u[0] - 1.0


def zero(x):
    return scimba.xp.zeros(1)


def build(space, mu, t):
    form = NLEllipticWeakForm(dim=2, A=EpsSquared(mu), c=double_well)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )


def initial_state(space, mu):
    """``a sin(pi x) sin(pi y)`` at the DOFs."""
    x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))
    return mu[1] * scimba.xp.asarray(np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]))


# 2. The space (Q1 on 8x8 cells), the FOM trajectories (RK4, 60 steps of 0.005)
# of 6 training and 3 unseen parameters.
mesh = cartesian_mesh(n_cells=(8, 8), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = TimeProblem(build, initial_state, space)


failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
    if not ok:
        failures.append(name)


DT, STEPS = 0.005, 60
low, high = [0.1, 0.6], [0.3, 1.2]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (6, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (3, 2)))
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT, STEPS, flow=Rk4Flow)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS, flow=Rk4Flow)
ref = np.asarray(test.full())


def build_rom(r):
    basis = TimePOD(r=r, space=space).build(train)
    return ReducedModel.build(
        problem, basis, train, structure="gradient_flow", time_stride=2
    )


def relative_error(rom, z):
    u = np.asarray(rom.decode_states(z, test_mus))
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


# 1. Error against r.
RS = (2, 3, 4, 5, 6, 7, 8)
errors = []
for r in RS:
    rom = build_rom(r)
    z = rom.trajectories(
        rom.flow(Rk4Flow, DT, structured=True), test_mus, 0.0, DT, STEPS
    )
    errors.append(relative_error(rom, z))
print("r      " + "".join(f"{r:>9d}" for r in RS))
print("error  " + "".join(f"{e:>9.1e}" for e in errors))
check(
    "error falls with r (r = 2, 4, 6, 8)", errors[0] > errors[2] > errors[4] > errors[6]
)

# 2. The energy decreases at every step.
rom = build_rom(6)
times = scimba.xp.asarray(DT * np.arange(STEPS + 1))


@jax.jit
def energies(model, z, mus, times):
    def one(traj, mu):
        return jax.vmap(lambda t, s: model.energy(t[None], s, mu)[0])(times, traj)

    return jax.vmap(one)(z, mus)


for flow_cls in (ExplicitEulerFlow, Rk4Flow):
    z = rom.trajectories(
        rom.flow(flow_cls, DT, structured=True), test_mus, 0.0, DT, STEPS
    )
    largest = np.diff(np.asarray(energies(rom, z, test_mus, times))).max()
    check(
        f"energy decreases at every step ({flow_cls.__name__})",
        largest < 0.0,
        f"(largest increment {largest:.1e})",
    )

# 3. vmap = loop.
flow = rom.flow(Rk4Flow, DT, structured=True)
batch = np.asarray(rom.trajectories(flow, test_mus, 0.0, DT, 20))
loop = np.stack(
    [
        np.asarray(rom.trajectories(flow, test_mus[j : j + 1], 0.0, DT, 20))[0]
        for j in range(3)
    ]
)
gap = np.abs(batch - loop).max()
check("vmap = loop", gap < 1e-12, f"({gap:.1e})")

# 4. No recompilation for a new mu, dt, t0 or new weights (same sizes).
rom.trajectories(flow, test_mus, 0.0, DT, 10)  # warm up
new_mus = scimba.xp.asarray(np.random.default_rng(7).uniform(low, high, (3, 2)))
half = rom.flow(Rk4Flow, 0.5 * DT, structured=True)
hr = rom.field.hyper_reduction
hr.weights = tuple(scimba.xp.asarray(w) * 1.01 for w in hr.weights)
flow_w = rom.flow(Rk4Flow, DT, structured=True)


def again():
    rom.trajectories(flow, new_mus, 0.0, DT, 10)
    rom.trajectories(half, test_mus, 0.0, 0.5 * DT, 10)
    rom.trajectories(flow, test_mus, 0.1, DT, 10)
    rom.trajectories(flow_w, test_mus, 0.0, DT, 10)  # the new weights


count = scimba.count_compilations(again)
check("0 compilation for a new mu, dt, t0, weights", count == 0, f"({count})")
sys.exit(1 if failures else 0)
