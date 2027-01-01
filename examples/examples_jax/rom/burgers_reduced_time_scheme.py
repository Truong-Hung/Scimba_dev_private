"""Reduced time scheme and LSPG on the viscous Burgers equation (phase T2).

    u_t + u u_x - nu u_xx = 0   in (0, 1),  u = 0 at the ends,  u(0) = a sin(pi x),

with mu = (a, nu) in [0.5, 1.5] x [0.02, 0.08]. Two ways of advancing the
reduced model in time are compared:

- the continuous ROM ``z' = f(t, z, mu)`` stepped by the ``ImplicitEulerFlow`` of
  ``ode_approx`` (ECSW hyper-reduction);
- ``ReducedTimeScheme``: the implicit Euler residual projected on the reduced
  space, solved by Newton (Galerkin) or Gauss-Newton (LSPG, the residual being
  measured in a hyper-reduced ``X^-1`` norm: ``ResidualDEIM``).

Shown: the Galerkin scheme equals the continuous ROM with implicit Euler (same
Newton count: 1e-16); the LSPG and Galerkin errors on unseen parameters against r;
one batched program over mu equals the loop. The FOM is advanced by implicit
Euler too, so the errors are the reduction's.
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
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import ResidualDEIM
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeProblem, TimeSnapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE: the viscosity nu I (nu = mu[1]) and the transport b = u.
class Viscosity(ScimbaPytree):
    """``nu I`` in 1D (``nu = mu[1]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return self.mu[1] * scimba.xp.eye(1)


def velocity(x, u):
    """The Burgers transport ``b = u``."""
    return u


def zero(x):
    return scimba.xp.zeros(1)


def build(space, mu, t):
    form = NLEllipticWeakForm(dim=1, A=Viscosity(mu), b=velocity)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), space
    )


def initial_state(space, mu):
    """``a sin(pi x)`` at the DOFs (``a = mu[0]``)."""
    x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))
    return mu[0] * scimba.xp.asarray(np.sin(np.pi * x[:, 0]))


# 2. The space (P1 on 32 cells), the FOM trajectories (implicit Euler, 100 steps
# of 0.002) of 8 training and 3 unseen parameters.
mesh = cartesian_mesh(n_cells=(32,), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = TimeProblem(build, initial_state, space)

DT, STEPS = 0.002, 100
low, high = [0.5, 0.02], [1.5, 0.08]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (8, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (3, 2)))
train = TimeSnapshots.compute(
    problem, train_mus, 0.0, DT, STEPS, flow=ImplicitEulerFlow
)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS, flow=ImplicitEulerFlow)


def build_rom(r, projection="galerkin", hyper=None):
    basis = TimePOD(r=r, space=space).build(train)
    return ReducedModel.build(
        problem,
        basis,
        train,
        time_stride=2,
        projection=projection,
        hyper_reduction=hyper,
    )


def relative_error(rom, z):
    u = np.asarray(rom.decode_states(z, test_mus))
    ref = np.asarray(test.full())
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


# 3. Galerkin: the reduced time scheme is the continuous ROM stepped by the
# implicit Euler flow (the same Newton, 1 or 5 iterations).
rom = build_rom(6, hyper="ecsw")
print("Galerkin ReducedTimeScheme against the continuous ROM + ImplicitEulerFlow")
for n_iter in (1, 5):
    scheme = ReducedTimeScheme(rom, DT, "galerkin", n_iter)
    flow = rom.flow(ImplicitEulerFlow, DT, newton_iter=n_iter)
    z_scheme = np.asarray(scheme.trajectories(test_mus, 0.0, STEPS))
    z_flow = np.asarray(rom.trajectories(flow, test_mus, 0.0, DT, STEPS))
    print(f"  {n_iter} Newton iteration(s): gap {np.abs(z_scheme - z_flow).max():.1e}")

# 4. LSPG against Galerkin: error on unseen mu against r (LSPG: one
# Gauss-Newton iteration per step, ResidualDEIM with oversampling 2).
RS = (3, 6, 9)
lspg, galerkin = [], []
for r in RS:
    rom_l = build_rom(r, "lspg", ResidualDEIM(oversampling=2.0))
    z = ReducedTimeScheme(rom_l, DT, "lspg", 1).trajectories(test_mus, 0.0, STEPS)
    lspg.append(relative_error(rom_l, z))
    rom_g = build_rom(r, hyper="ecsw")
    z = ReducedTimeScheme(rom_g, DT, "galerkin", 3).trajectories(test_mus, 0.0, STEPS)
    galerkin.append(relative_error(rom_g, z))
print("\nerror on unseen mu")
print("  r              " + "".join(f"{r:>10d}" for r in RS))
print("  LSPG (1 GN)    " + "".join(f"{e:>10.2e}" for e in lspg))
print("  Galerkin ECSW  " + "".join(f"{e:>10.2e}" for e in galerkin))

# 5. One batched program over mu equals the loop over mu.
scheme = ReducedTimeScheme(rom_l, DT, "lspg", 1)
batch = np.asarray(scheme.trajectories(test_mus, 0.0, 20))
loop = np.stack(
    [np.asarray(scheme.trajectories(test_mus[j : j + 1], 0.0, 20))[0] for j in range(3)]
)
print(f"\nvmap against the loop over mu (LSPG): {np.abs(batch - loop).max():.1e}")
t0 = time.perf_counter()
scheme.trajectories(test_mus, 0.0, STEPS).block_until_ready()
print(
    f"online LSPG: {len(test_mus)} trajectories of {STEPS} steps in "
    f"{1e3 * (time.perf_counter() - t0):.1f} ms (compiled)"
)

# 6. Figure: errors against r, and the last state of the first test trajectory.
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].semilogy(RS, lspg, "o-", label="LSPG (1 Gauss-Newton)")
ax[0].semilogy(RS, galerkin, "s--", label="Galerkin, ECSW")
ax[0].set_xlabel("r")
ax[0].set_ylabel("relative L2 error (unseen mu)")
ax[0].legend()
ax[0].grid(alpha=0.3)
x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))[:, 0]
u_fom = np.asarray(test.full())[0]
u_lspg = np.asarray(
    rom_l.decode_states(scheme.trajectories(test_mus, 0.0, STEPS), test_mus)
)[0]
for k, ls in ((0, ":"), (STEPS // 2, "--"), (STEPS, "-")):
    ax[1].plot(x, u_fom[k], ls, color="k", label=f"FOM t={k * DT:.2f}")
    ax[1].plot(x, u_lspg[k], ls, color="C3")
ax[1].set_xlabel("x")
ax[1].set_ylabel("u")
ax[1].set_title(f"FOM (black) and LSPG r = {RS[-1]} (red)")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("burgers_reduced_time_scheme.png"), dpi=100)
