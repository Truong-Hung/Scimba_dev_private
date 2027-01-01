"""Time-dependent reduced model of a parametric heat equation (phase T1).

    u_t - kappa laplace u = 10 s exp(-|x - 0.6|^2 / 0.1)   in (0, 1)^2,
    u = 0 on the boundary, u(0) = (1 + x/2) sin(pi x) sin(pi y),

with mu = (kappa, s) in [0.05, 0.2] x [0.5, 2]. Time is one more entry of the
parameter: the snapshots are the FOM trajectories (a batched program, the FOM
being stepped by an ``ode_approx`` flow), the reduced field ``z' = f(t, z, mu)``
is a ``ReducedModel`` and is stepped by the same flows. Shown:

- the error on unseen parameters against r for the three time bases ``TimePOD``,
  ``PODGreedy`` (nested, one trajectory at a time) and ``NestedPOD``;
- the ROM error against the projection error of the FOM (the reduction adds
  nothing to the projection);
- one batched program over mu equals the loop over mu, and a new mu / dt / t0
  triggers no compilation.

The validation (finer sweep in r, compile counts) is
``validation/heat_time_pod.py``.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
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
from scimba_jax.rom.time_bases import NestedPOD, PODGreedy, TimePOD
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

DT, STEPS = 0.01, 30
rng = np.random.default_rng(0)
low, high = [0.05, 0.5], [0.2, 2.0]
train_mus = scimba.xp.asarray(rng.uniform(low, high, (8, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (3, 2)))
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT, STEPS)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS)
print(f"training trajectories {train.states.shape} (parameters, times, DOFs)")


# 3. Three time bases built from the training trajectories, and the ROM error
# against r on the unseen parameters (the ROM is stepped by the same implicit
# Euler flow as the FOM: the error is the reduction's).
def make_basis(kind, r):
    builder = {
        "TimePOD": lambda: TimePOD(r=r, space=space),
        "PODGreedy": lambda: PODGreedy(r=r, space=space),
        "NestedPOD": lambda: NestedPOD(r=r, r_time=4, space=space),
    }[kind]()
    return builder.build(train)


def relative_error(rom, z):
    """The largest relative L2 error over the test trajectories."""
    u = np.asarray(rom.decode_states(z, test_mus))
    ref = np.asarray(test.full())
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


RS = (2, 4, 6, 8)
errors = {}
for kind in ("TimePOD", "PODGreedy", "NestedPOD"):
    errors[kind] = []
    for r in RS:
        rom = ReducedModel.build(problem, make_basis(kind, r), train)
        flow = rom.flow(ImplicitEulerFlow, DT)
        z = rom.trajectories(flow, test_mus, 0.0, DT, STEPS)
        errors[kind].append(relative_error(rom, z))

print("\nrelative L2 error on unseen mu (implicit Euler on both sides)")
print(f"{'basis':10s}" + "".join(f"   r={r:<5d}" for r in RS))
for kind, values in errors.items():
    print(f"{kind:10s}" + "".join(f"  {e:.2e}" for e in values))

# 4. The ROM error is the projection error of the FOM test trajectories.
basis = make_basis("TimePOD", 6)
rom = ReducedModel.build(problem, basis, train)
flow = rom.flow(ImplicitEulerFlow, DT)
values = test.states.reshape(-1, test.states.shape[-1]).T
projection = float(
    np.linalg.norm(np.asarray(basis.project(values)) - np.asarray(values))
    / np.linalg.norm(np.asarray(test.full().reshape(-1, values.shape[0])))
)
z_batch = rom.trajectories(flow, test_mus, 0.0, DT, STEPS)
print(f"\nr = 6: ROM {relative_error(rom, z_batch):.2e}, projection {projection:.2e}")

# 5. One batched program over mu equals the loop over mu.
z_loop = np.stack(
    [
        np.asarray(rom.trajectories(flow, test_mus[j : j + 1], 0.0, DT, STEPS))[0]
        for j in range(test_mus.shape[0])
    ]
)
print(
    f"vmap against the loop over mu: {np.abs(np.asarray(z_batch) - z_loop).max():.1e}"
)

t0 = time.perf_counter()
rom.trajectories(flow, test_mus, 0.0, DT, STEPS).block_until_ready()
print(
    f"online: {test_mus.shape[0]} trajectories of {STEPS} steps in "
    f"{1e3 * (time.perf_counter() - t0):.1f} ms (compiled)"
)

# 6. Figure: error against r, and the first test trajectory (FOM and ROM) at
# the node nearest the source.
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for kind, values_ in errors.items():
    ax[0].semilogy(RS, values_, "o-", label=kind)
ax[0].set_xlabel("r")
ax[0].set_ylabel("relative L2 error (unseen mu)")
ax[0].legend()
ax[0].grid(alpha=0.3)
nodes = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))
k = int(np.argmin(np.linalg.norm(nodes - 0.6, axis=1)))
times = np.asarray(test.times)
u_rom = np.asarray(rom.decode_states(z_batch, test_mus))
u_fom = np.asarray(test.full())
for j in range(test_mus.shape[0]):
    ax[1].plot(times, u_fom[j, :, k], "-", color=f"C{j}", label=f"FOM {j}")
    ax[1].plot(times, u_rom[j, :, k], "--", color=f"C{j}")
ax[1].set_xlabel("t")
ax[1].set_ylabel("u at the node nearest (0.6, 0.6)")
ax[1].set_title("FOM (solid) and ROM r = 6 (dashed)")
ax[1].legend()
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("heat_time_pod.png"), dpi=100)
