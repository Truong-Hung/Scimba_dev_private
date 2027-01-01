"""Hamiltonian reduced model of a nonlinear wave: symplectic basis (phase T2).

    q_t = p,   p_t = c^2 q_xx - q^3   in (0, 1),  q = p = 0 at the ends,
    q(0) = a (sin pi x + sin(2 pi x)/2 + 0.3 sin(3 pi x) + 0.2 sin(4 pi x)), p(0) = 0,

with mu = (c, a) in [0.8, 1.2] x [0.5, 1.0], the Hamiltonian system of
``H = int p^2/2 + c^2 q_x^2/2 + q^4/4``. The FE space has two components
``(q, p)``. Shown:

- a symplectic basis (``SymplecticPOD``, cotangent lift) and the Hamiltonian ROM
  ``structure="hamiltonian"`` (a reduced Hamiltonian ``H_r``, the potential of the
  ECSW residual), stepped by the Verlet flow of ``ode_approx``: the energy drift
  stays bounded over T = 10;
- the same flow family on a plain POD basis (RK4): the drift grows, far larger;
- ``structure="noncanonical"`` with the canonical vector potential gives the
  trajectories of the Hamiltonian ROM (gap 0);
- the error against r on unseen parameters.
"""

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
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow
from scimba_jax.ode_approx.symplec_discrete_ode_nets import VerletFlowSep
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature
from scimba_jax.rom.symplectic import SymplecticPOD, symplectic_defect
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeProblem, TimeSnapshots
from scimba_jax.rom.time_structures import CanonicalVectorPotential
from scimba_jax.utils.scimba_pytree import ScimbaPytree


# 1. The PDE in first-order form, u = (q, p): a(u, v) = -p v_q + c^2 q_x v_p,x + q^3 v_p.
class SpeedSquared(ScimbaPytree):
    """``c^2`` (``c = mu[0]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[0] ** 2


class WaveWeakForm(AbstractWeakForm):
    """``M q' - M p = 0`` and ``M p' + c^2 K q + q^3 = 0``."""

    def __init__(self, dim, c2):
        super().__init__(dim=dim)
        self.c2 = c2

    def bilinear_form(self, u, v):
        q, p = u.components()
        vq, vp = v.components()
        c2 = self.get_fields()["c2"]
        return ParamVecFunction.cat(
            [-(p * vq), c2 * q.gradient("x").dot(vp.gradient("x")) + q * q * q * vp]
        )

    def linear_form(self, v):
        return ParamVecFunction.cat([c * 0.0 for c in v.components()])


def zero2(x):
    return scimba.xp.zeros(2)


def build(space, mu, t):
    form = WaveWeakForm(dim=1, c2=SpeedSquared(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero2), space
    )


def initial_state(space, mu):
    """``(q, p) = (a shape(x), 0)`` node by node (four modes: a rank-4 start)."""
    x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))
    shape = sum(
        w * np.sin(k * np.pi * x[:, 0])
        for k, w in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.2))
    )
    q = mu[1] * scimba.xp.asarray(shape)
    return scimba.xp.stack([q, 0.0 * q], axis=1).reshape(-1)


# 2. The space (P1 on 32 cells, two components), the FOM trajectories (RK4,
# 200 steps of 0.01) of 4 training and 2 unseen parameters.
N_CELLS = 32
mesh = cartesian_mesh(n_cells=(N_CELLS,), quad_order=4)
basis_fe = lagrange_basis(mesh, 1, out_dim=2, basis_type="vec", by_logical=False)
space = VariablesFE(basis=basis_fe, nb_variables=2)
problem = TimeProblem(build, initial_state, space)

DT, STEPS = 0.01, 200
low, high = [0.8, 0.5], [1.2, 1.0]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (4, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (2, 2)))
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT, STEPS, flow=Rk4Flow)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS, flow=Rk4Flow)


@jax.jit
def fom_energies(problem, u, mus):
    """``H`` of full DOF states ``(B, T, N)``: the FOM energy of the problem."""

    def one(traj, mu):
        return jax.vmap(lambda x: problem.energy(mu, 0.0, x, "hamiltonian")[0])(traj)

    return jax.vmap(one)(u, mus)


def hamiltonians(rom, z, mus):
    """``H`` of the decoded states, ``(B, T)``."""
    return np.asarray(fom_energies(problem, rom.decode_states(z, mus), mus))


def relative_error(rom, z):
    u = np.asarray(rom.decode_states(z, test_mus))
    ref = np.asarray(test.full())
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


# 3. A symplectic basis of 2r = 8 vectors (cotangent lift), and the Hamiltonian
# ROM with the ECSW of the residual (24 entities).
def hamiltonian_rom(r, structure="hamiltonian", **kw):
    basis = SymplecticPOD(r=r, method="cotangent_lift", space=space).build(train)
    return ReducedModel.build(
        problem,
        basis,
        train,
        structure=structure,
        time_stride=4,
        hyper_reduction=EmpiricalQuadrature(n_entities=24, tol=1e-8),
        **kw,
    )


ham = hamiltonian_rom(4)
print(f"symplectic basis: Phi^T J Phi - J_r = {symplectic_defect(ham.basis):.1e}")

# 4. A plain (monolithic) POD basis of the same size: not symplectic, and the
# generic ROM (no Hamiltonian structure) built on it.
mono = TimePOD(r=8, space=space, structure="monolithic").build(train)
print(f"plain POD basis:  Phi^T J Phi - J_r = {symplectic_defect(mono):.1e}")
pod = ReducedModel.build(
    problem,
    mono,
    train,
    time_stride=4,
    hyper_reduction=EmpiricalQuadrature(n_entities=24, tol=1e-8),
)

# 5. Energy drift over T = 10 (1000 steps, every 10th state kept):
# max |H - H0| / H0 over the first and the last quarter of the window.
N_LONG, KEEP = 1000, 10
runs = {
    "symplectic basis, Verlet": (ham, ham.flow(VerletFlowSep, DT)),
    "symplectic basis, RK4": (ham, ham.flow(Rk4Flow, DT)),
    "plain POD basis, RK4": (pod, pod.flow(Rk4Flow, DT)),
}
drift, curves = {}, {}
for name, (rom, flow) in runs.items():
    z = rom.trajectories(flow, test_mus, 0.0, DT, N_LONG, keep=KEEP)
    h = hamiltonians(rom, z, test_mus)
    d = np.abs(h - h[:, :1]) / h[:, :1]
    q = d.shape[1] // 4
    drift[name] = (d[:, :q].max(), d[:, -q:].max())
    curves[name] = d.max(axis=0)
print("\nenergy drift max|H - H0|/H0 over T = 10")
print(f"{'':27s}{'first quarter':>15s}{'last quarter':>15s}")
for name, (early, late) in drift.items():
    print(f"{name:27s}{early:>15.2e}{late:>15.2e}")
ratio = drift["plain POD basis, RK4"][1] / drift["symplectic basis, RK4"][1]
print(f"plain POD / symplectic basis (same RK4 flow), last quarter: x{ratio:.0f}")

# 6. Non-canonical model with the canonical vector potential: the trajectories
# are those of the Hamiltonian ROM.
nc = hamiltonian_rom(4, "noncanonical", theta=CanonicalVectorPotential(0.3))
z_h = ham.trajectories(ham.flow(Rk4Flow, DT, structured=True), test_mus, 0.0, DT, STEPS)
z_n = nc.trajectories(nc.flow(Rk4Flow, DT, structured=True), test_mus, 0.0, DT, STEPS)
print(
    f"\nnon-canonical (canonical potential) vs Hamiltonian ROM: "
    f"{np.abs(np.asarray(z_h - z_n)).max():.1e}"
)

# 7. Error against r on unseen mu (RK4 on both sides).
RS = (2, 4, 6)
errors = []
for r in RS:
    rom = hamiltonian_rom(r)
    errors.append(
        relative_error(
            rom,
            rom.trajectories(
                rom.flow(Rk4Flow, DT, structured=True), test_mus, 0.0, DT, STEPS
            ),
        )
    )
print("error against r:", "  ".join(f"r={r}: {e:.2e}" for r, e in zip(RS, errors)))

# 8. Figure.
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
t_axis = DT * KEEP * np.arange(curves["plain POD basis, RK4"].shape[0])
for name, d in curves.items():
    ax[0].semilogy(t_axis, d + 1e-16, label=name)
ax[0].set_xlabel("t")
ax[0].set_ylabel("max over mu of $|H - H_0| / H_0$")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
ax[1].semilogy(RS, errors, "o-")
ax[1].set_xlabel("r (symplectic basis of 2r vectors)")
ax[1].set_ylabel("relative L2 error (unseen mu)")
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("wave_symplectic.png"), dpi=100)
