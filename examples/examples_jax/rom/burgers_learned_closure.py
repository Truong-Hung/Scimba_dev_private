"""A learned closure of a POD-Galerkin ROM, fitted offline then end to end (Burgers 1D).

    u_t + u u_x - nu u_xx = 0   in (0, 1),  u = 0 at the ends,  u(0) = a sin(pi x),

with mu = (a, nu) in [0.5, 1.5] x [0.003, 0.01]: a steepening front, a POD of
r = 4 modes, and a Galerkin ROM whose error is about four times the projection
error of the basis (the truncated modes act on the kept ones). The reduced
dynamics gets a learned closure, as an FEM closure would:

    dz/dt = F_r(z, mu) + c_theta(z, mu),

with ``F_r`` the projected (Galerkin, ECSW) field, frozen, and ``c_theta`` an
MLP (``LearnedClosure``). The FOM is advanced by implicit Euler with a step of
0.005, the ROM by implicit Euler (``ImplicitEulerFlow``, 3 Newton iterations)
with a step four times larger (0.02, the spacing of the stored snapshots).

- Stage 1, offline: ``c_theta`` is fitted on reduced data of the full-order
  snapshots, the projected missing term ``E(F(u_j)) - F_r(E(u_j))``
  (``"derivative"`` loss of ``learned_rom_data``, the FOM right-hand sides
  stored with the snapshots), by the ``Projector`` (ENG). No time integration:
  this closes the continuous reduced dynamics, and leaves the error of the
  large reduced time step.
- Stage 2, end to end: the closed ROM is wrapped as a neural operator
  (``ReducedPhysicNO``, encoder = FOM initial state then POD encode,
  propagator = the closed reduced flow, decoder = POD decode), the
  propagator slot open, and trained by the ``DiscreteBatchedProjector`` over
  the training simulations: the loss is the error of the decoded ROM
  trajectory against the FOM trajectory (``discrete_operator(keep="all")``),
  through the implicit Euler steps of the ROM.

Shown: the relative L2 error over the trajectories (worst parameter) of plain
POD-Galerkin, of the offline closure and of the fine-tuned closure, on the
training and on held-out parameters; the figure gives the error against time.
``--quick`` runs a smaller case (fewer epochs and parameters).
"""

import argparse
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
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
    DiscreteBatchedProjector,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.learned_dynamics import (
    LearnedClosure,
    LearnedReducedField,
    encode_trajectories,
    learned_rom_data,
    learned_rom_projector,
    project_learned,
)
from scimba_jax.rom.physic_no import ReducedPhysicNO
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeProblem, TimeSnapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--quick", action="store_true", help="a smaller, faster run")
args = parser.parse_args()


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


def mu_of(pde):
    """The parameter of a problem (the encoder of the NO reads nothing else)."""
    return pde.mu


# 2. The FOM: P1 on 128 cells, implicit Euler, 160 steps of 0.005, every
# STRIDE-th state stored (the ROM step is STRIDE times the FOM step); training
# trajectories with their right-hand sides (stage 1 reads them), held-out ones.
N_CELLS, DT_FOM, STRIDE, R = 128, 0.005, 4, 4
DT, STEPS = STRIDE * DT_FOM, 160 // STRIDE
N_TRAIN, N_TEST, EPOCHS_1, EPOCHS_2 = (
    (6, 3, 100, 40) if args.quick else (10, 4, 200, 100)
)
mesh = cartesian_mesh(n_cells=(N_CELLS,), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = TimeProblem(build, initial_state, space)
low, high = [0.5, 0.003], [1.5, 0.01]
rng = np.random.default_rng(0)
train_mus = scimba.xp.asarray(rng.uniform(low, high, (N_TRAIN, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (N_TEST, 2)))
t_start = time.perf_counter()
train = TimeSnapshots.compute(
    problem, train_mus, 0.0, DT_FOM, 160, keep=STRIDE, store_rhs=True
)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT_FOM, 160, keep=STRIDE)
print(f"FOM: {N_TRAIN} + {N_TEST} trajectories, {time.perf_counter() - t_start:.1f} s")

# 3. The POD-Galerkin ROM (r = 4, ECSW), and the same model as a neural operator.
basis = TimePOD(r=R, space=space).build(train)
rom = ReducedModel.build(problem, basis, train, time_stride=2)
flow_options = {"newton_iter": 3}
galerkin = ReducedPhysicNO(
    rom, ImplicitEulerFlow, DT, STEPS, mu_of, flow_options=flow_options
)

# 4. Stage 1, offline: the closure fitted on the projected missing term of the
# FOM snapshots (``"derivative"`` loss: F_r(E(u)) + c(E(u)) against E(F(u))).
closure = LearnedReducedField(
    MLP(R + 2, R, [32], activation="tanh", key=scimba.random.key(0)), R, 2
)
offline = rom.learned(
    LearnedClosure(rom.field, closure), DT, ImplicitEulerFlow, **flow_options
)
data = learned_rom_data(offline, train, losses=("derivative",))
t_start = time.perf_counter()
offline, projector = project_learned(learned_rom_projector(offline, data), EPOCHS_1)
history_1 = np.asarray(projector.losses.losses_history["total"])
print(
    f"stage 1 (offline, {projector.space.ndof} weights): {EPOCHS_1} ENG epochs, "
    f"loss {history_1[0]:.2e} -> {history_1.min():.2e}, "
    f"{time.perf_counter() - t_start:.1f} s"
)

# 5. Stage 2, end to end: the closed ROM as a neural operator, the propagator
# open; the loss is the decoded trajectory (every step) against the FOM.
no = ReducedPhysicNO(offline, None, DT, STEPS, mu_of, trainable={"propagator": True})
operator = no.discrete_operator(keep="all")
u0 = train.full()[:, 0]
targets = train.full()[:, 1:]
projector = DiscreteBatchedProjector(operator, (u0, train_mus, targets), "ENG")
t_start = time.perf_counter()
_, projector = projector.project(scimba.random.key(0), operator, EPOCHS_2)
history_2 = np.asarray(projector.losses.losses_history["total"])
print(
    f"stage 2 (end to end, {no.ndof()} weights): {EPOCHS_2} ENG epochs, loss "
    f"{history_2[0]:.2e} -> {history_2.min():.2e}, "
    f"{time.perf_counter() - t_start:.1f} s"
)
fine_tuned = projector.operator.no.rom

# 6. Errors: the decoded trajectories of the three models (every step).
models = {
    "POD-Galerkin": galerkin,
    "offline closure": ReducedPhysicNO(offline, None, DT, STEPS, mu_of),
    "fine-tuned closure": ReducedPhysicNO(fine_tuned, None, DT, STEPS, mu_of),
}


def trajectories(no, snaps):
    """The decoded ROM trajectory of every parameter of ``snaps``, ``(B, T, N)``."""
    full = snaps.full()
    out = scimba.vmap(no.discrete_operator(keep="all"))(full[:, 0], snaps.mus)
    return np.concatenate([np.asarray(full[:, :1]), np.asarray(out)], axis=1)


def relative_error(u, ref):
    """Worst relative L2 error over the trajectory, and the error against time."""
    over_time = np.linalg.norm(u - ref, axis=2) / np.linalg.norm(ref, axis=2)
    total = np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
    return float(total.max()), over_time.max(axis=0)


reference = {"train": np.asarray(train.full()), "held-out": np.asarray(test.full())}
results = {}
print(f"\nrelative L2 error over the trajectories (worst mu), r = {R}")
print(f"  {'':<20}{'train':>12}{'held-out':>12}")
for name, model in models.items():
    row = {}
    for split, snaps in (("train", train), ("held-out", test)):
        u = trajectories(model, snaps)
        row[split] = (*relative_error(u, reference[split]), u)
    results[name] = row
    print(f"  {name:<20}{row['train'][0]:>12.2e}{row['held-out'][0]:>12.2e}")
projection = {
    split: relative_error(
        np.asarray(rom.decode_states(encode_trajectories(rom, snaps), snaps.mus)),
        reference[split],
    )
    for split, snaps in (("train", train), ("held-out", test))
}
print(
    f"  {'POD projection':<20}{projection['train'][0]:>12.2e}"
    f"{projection['held-out'][0]:>12.2e}"
)

# 7. Figure: error against time (held-out), the losses, and the last state.
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
times = DT * np.arange(STEPS + 1)
for name in models:
    ax[0].semilogy(times[1:], results[name]["held-out"][1][1:], label=name)
ax[0].semilogy(times[1:], projection["held-out"][1][1:], "k:", label="POD projection")
ax[0].set_xlabel("t")
ax[0].set_ylabel("relative L2 error (held-out, worst mu)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
ax[1].semilogy(history_1, label="stage 1 (projected missing term)")
ax[1].semilogy(history_2, label="stage 2 (decoded trajectories)")
ax[1].set_xlabel("ENG epoch")
ax[1].set_ylabel("loss")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))[:, 0]
ax[2].plot(x, reference["held-out"][0, -1], "k", label="FOM")
for name, style in zip(models, ("--", "-.", ":")):
    ax[2].plot(x, results[name]["held-out"][2][0, -1], style, label=name)
ax[2].set_xlabel("x")
ax[2].set_title(f"t = {STEPS * DT:.1f}, first held-out mu")
ax[2].legend(fontsize=8)
ax[2].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("burgers_learned_closure.png"), dpi=100)
