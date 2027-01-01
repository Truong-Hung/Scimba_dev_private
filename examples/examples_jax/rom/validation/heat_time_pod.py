"""Validation of the time ROM of the parametric heat equation (phase T1).

The problem is that of ``../heat_time_pod.py``. Checks (PASS / FAIL lines, exit
code 1 on a failure):

1. the error on unseen mu falls with r (r = 1 ... 10, two time bases) and the
   ROM error is that of the projection of the FOM trajectories;
2. one batched program over mu equals the loop over mu (1e-12);
3. a new mu, dt or t0 triggers no compilation (same program).
"""

import sys

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.time_bases import PODGreedy, TimePOD
from scimba_jax.rom.time_snapshots import TimeProblem, TimeSnapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: mu = (kappa, s) is a leaf of the diffusion and of the source.
class Kappa(ScimbaPytree):
    """``kappa I`` (``kappa = mu[0]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[0] * scimba.xp.eye(2)


class Source(ScimbaPytree):
    """``10 s exp(-|x - 0.6|^2 / 0.1)`` (``s = mu[1]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d = x - 0.6
        return 10.0 * self.mu[1] * scimba.xp.exp(-(d @ d) / 0.1)


def zero(x):
    return scimba.xp.zeros(1)


def build(space, mu, t):
    """The (unsolved) scheme of one parameter at time t: the residual of the FOM."""
    form = EllipticWeakForm(dim=2, A=Kappa(mu), f=Source(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )


def initial_state(space, mu):
    """``(1 + x/2) sin(pi x) sin(pi y)`` at the DOFs."""
    x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))
    return scimba.xp.asarray(
        (1.0 + 0.5 * x[:, 0]) * np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])
    )


# 2. The space (Q1 on 8x8 cells, 81 DOFs), the time problem, and the training /
# test FOM trajectories (implicit Euler, 30 steps of 0.01): 8 training and 3
# unseen parameters.
mesh = cartesian_mesh(n_cells=(8, 8), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = TimeProblem(build, initial_state, space)


failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
    if not ok:
        failures.append(name)


DT, STEPS = 0.01, 30
low, high = [0.05, 0.5], [0.2, 2.0]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (8, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (3, 2)))
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT, STEPS)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS)
ref = np.asarray(test.full())
values = test.states.reshape(-1, test.states.shape[-1]).T


def relative_error(rom, z):
    u = np.asarray(rom.decode_states(z, test_mus))
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


# 1. Error against r.
RS = tuple(range(1, 11))
print("r          " + "".join(f"{r:>9d}" for r in RS))
table = {}
for kind, cls in {"TimePOD": TimePOD, "PODGreedy": PODGreedy}.items():
    table[kind] = []
    for r in RS:
        rom = ReducedModel.build(problem, cls(r=r, space=space).build(train), train)
        z = rom.trajectories(rom.flow(ImplicitEulerFlow, DT), test_mus, 0.0, DT, STEPS)
        table[kind].append(relative_error(rom, z))
    print(f"{kind:10s} " + "".join(f"{e:>9.1e}" for e in table[kind]))
proj = []
for r in RS:
    basis = TimePOD(r=r, space=space).build(train)
    proj.append(
        float(
            np.linalg.norm(np.asarray(basis.project(values)) - np.asarray(values))
            / np.linalg.norm(ref.reshape(-1, values.shape[0]))
        )
    )
print(f"{'projection':10s} " + "".join(f"{e:>9.1e}" for e in proj))
e = table["TimePOD"]
check("error falls with r", e[9] < e[5] < e[1] < e[0])
check(
    "ROM error <= 3 x projection (r >= 3)",
    all(a < 3 * b for a, b in zip(e[2:], proj[2:])),
)

# 2. vmap = loop.
rom = ReducedModel.build(problem, TimePOD(r=6, space=space).build(train), train)
flow = rom.flow(ImplicitEulerFlow, DT)
batch = np.asarray(rom.trajectories(flow, test_mus, 0.0, DT, STEPS))
loop = np.stack(
    [
        np.asarray(rom.trajectories(flow, test_mus[j : j + 1], 0.0, DT, STEPS))[0]
        for j in range(3)
    ]
)
gap = np.abs(batch - loop).max()
check("vmap = loop", gap < 1e-12, f"({gap:.1e})")

# 3. No recompilation for a new mu, dt, t0 (same sizes).
new_mus = scimba.xp.asarray(np.random.default_rng(7).uniform(low, high, (3, 2)))
half = rom.flow(ImplicitEulerFlow, 0.5 * DT)


def again():
    rom.trajectories(flow, new_mus, 0.0, DT, STEPS)
    rom.trajectories(half, test_mus, 0.0, 0.5 * DT, STEPS)
    rom.trajectories(flow, test_mus, 0.1, DT, STEPS)


count = scimba.count_compilations(again)
check("0 compilation for a new mu, dt, t0", count == 0, f"({count})")
sys.exit(1 if failures else 0)
