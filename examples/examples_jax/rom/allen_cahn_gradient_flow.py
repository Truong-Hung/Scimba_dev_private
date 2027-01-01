"""Gradient-flow reduced model of the Allen-Cahn equation (phase T2).

    u_t = eps^2 laplace u - (u^3 - u)   in (0, 1)^2,  u = 0 on the boundary,
    u(0) = a sin(pi x) sin(pi y),

with mu = (eps, a) in [0.1, 0.3] x [0.6, 1.2]. It is the gradient flow of the
energy ``E(u) = int eps^2/2 |grad u|^2 + (u^2 - 1)^2 / 4``. With
``structure="gradient_flow"`` the reduced model carries a reduced energy
``E_r(z)``, the potential of the hyper-reduced (ECSW, nonnegative weights)
Galerkin residual, and the reduced field is ``-grad E_r`` stepped by an
``ode_approx`` flow: nothing is re-implemented. Shown:

- the reduced energy decreases at every step of the explicit Euler and RK4 flows;
- the error on unseen parameters against r (RK4 on the FOM and on the ROM);
- the reduced field of the energy equals the Galerkin field.

The validation (finer sweep in r, compile counts, vmap) is
``validation/allen_cahn_gradient_flow.py``.
"""

import sys
from pathlib import Path

import jax
import matplotlib.pyplot as plt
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

DT, STEPS = 0.005, 60
low, high = [0.1, 0.6], [0.3, 1.2]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (6, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (3, 2)))
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT, STEPS, flow=Rk4Flow)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS, flow=Rk4Flow)


# 3. The gradient-flow ROM: a time POD of r modes and the ECSW of the residual
# (the only hyper-reduction that keeps a potential).
def build_rom(r):
    basis = TimePOD(r=r, space=space).build(train)
    return ReducedModel.build(
        problem,
        basis,
        train,
        structure="gradient_flow",
        time_stride=2,
        return_report=True,
    )


def relative_error(rom, z):
    u = np.asarray(rom.decode_states(z, test_mus))
    ref = np.asarray(test.full())
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


RS = (2, 4, 6)
errors, entities = [], []
for r in RS:
    rom, report = build_rom(r)
    flow = rom.flow(Rk4Flow, DT, structured=True)
    z = rom.trajectories(flow, test_mus, 0.0, DT, STEPS)
    errors.append(relative_error(rom, z))
    entities.append(report["entity_programs"])
print("error on unseen mu (RK4 on both sides)")
print("  r        " + "".join(f"{r:>10d}" for r in RS))
print("  error    " + "".join(f"{e:>10.2e}" for e in errors))
print("  entities " + "".join(f"{n:>10d}" for n in entities))

# 4. The reduced energy along the trajectories of the r = 6 model: it decreases
# at every step, for two flows.
rom, _ = build_rom(6)
times = DT * np.arange(STEPS + 1)


@jax.jit
def energies(model, z, mus, times):
    def one(traj, mu):
        return jax.vmap(lambda t, s: model.energy(t[None], s, mu)[0])(times, traj)

    return jax.vmap(one)(z, mus)


curves = {}
for flow_cls in (ExplicitEulerFlow, Rk4Flow):
    flow = rom.flow(flow_cls, DT, structured=True)
    z = rom.trajectories(flow, test_mus, 0.0, DT, STEPS)
    energy = np.asarray(energies(rom, z, test_mus, scimba.xp.asarray(times)))
    curves[flow_cls.__name__] = energy
    print(
        f"{flow_cls.__name__:17s} E_r: {energy[:, 0].round(4)} -> "
        f"{energy[:, -1].round(4)}, largest increment {np.diff(energy).max():.2e} "
        f"(< 0: decreases at every step)"
    )

# 5. The field of the energy is the Galerkin field.
vf_space = rom.vector_field_space()
field = vf_space.create_variables()[0]
z0 = scimba.xp.asarray(0.5 * np.random.default_rng(0).standard_normal(rom.n_reduced))
t = scimba.xp.asarray([0.02])
mu = test_mus[0]
structured = np.asarray(field(vf_space, t, z0, mu))
galerkin = np.asarray(rom.field(t, z0, mu))
print(
    "-grad E_r against the Galerkin field: "
    f"{np.abs(structured - galerkin).max() / np.abs(galerkin).max():.1e}"
)

# 6. Figure: the reduced energy per step, and the error against r.
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for j in range(test_mus.shape[0]):
    ax[0].plot(times, curves["Rk4Flow"][j], color=f"C{j}", label=f"mu {j} (RK4)")
    ax[0].plot(
        times,
        curves["ExplicitEulerFlow"][j],
        "--",
        color=f"C{j}",
        label=f"mu {j} (Euler)",
    )
ax[0].set_xlabel("t")
ax[0].set_ylabel("reduced energy $E_r(z_k) - E_r(0)$")
ax[0].legend(fontsize=7, ncol=2)
ax[0].grid(alpha=0.3)
ax[1].semilogy(RS, errors, "o-")
ax[1].set_xlabel("r")
ax[1].set_ylabel("relative L2 error (unseen mu)")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("allen_cahn_gradient_flow.png"), dpi=100)

# 7. Optional figure: python allen_cahn_gradient_flow.py --plot
# Snapshots of u on an unseen parameter: full-order model (top) against the
# gradient-flow ROM with r = 6 (middle), then the error and the reduced energy.
if "--plot" in sys.argv:
    nodes = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))
    j = 0  # the first unseen parameter
    u_rom = np.asarray(rom.decode_states(z, test_mus))[j, :, :]  # z: r = 6, RK4
    u_fom = np.asarray(test.full())[j]
    snapshots = (0, STEPS // 2, STEPS)
    fig = plt.figure(figsize=(13, 6.8))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25], hspace=0.4, wspace=0.35)
    levels = np.linspace(
        min(u_fom.min(), u_rom.min()), max(u_fom.max(), u_rom.max()), 21
    )
    for row, (u, name) in enumerate(
        ((u_fom, "full order"), (u_rom, "gradient-flow ROM"))
    ):
        for col, k in enumerate(snapshots):
            ax = fig.add_subplot(grid[row, col])
            image = ax.tricontourf(
                nodes[:, 0], nodes[:, 1], u[k], levels=levels, cmap="RdBu_r"
            )
            ax.set_aspect("equal")
            ax.set_title(f"{name}, t = {DT * k:.2f}", fontsize=9)
    fig.colorbar(image, ax=fig.axes[:6], shrink=0.8, pad=0.02, format="%.2f")
    error = np.linalg.norm(u_rom - u_fom, axis=1) / np.linalg.norm(u_fom, axis=1)
    ax = fig.add_subplot(grid[0, 3])
    ax.semilogy(times, error + 1e-16)
    ax.set_xlabel("t")
    ax.set_title("relative error ROM / full order", fontsize=9)
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(grid[1, 3])
    ax.plot(times, curves["Rk4Flow"][j] - curves["Rk4Flow"][j][0])
    ax.set_xlabel("t")
    ax.set_title("reduced energy $E_r - E_r(0)$ (decreases)", fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig("allen_cahn_gradient_flow_fields.png", dpi=110, bbox_inches="tight")
