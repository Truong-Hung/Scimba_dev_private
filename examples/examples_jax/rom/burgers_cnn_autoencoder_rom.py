"""A convolutional autoencoder ROM with a learned latent propagator, in three stages.

    u_t + u u_x - nu u_xx = 0   in (0, 1),  u = 0 at the ends,  u(0) = a sin(pi x),

with mu = (a, nu) in [0.5, 1.5] x [0.003, 0.01] (the problem of
``burgers_learned_closure.py``): a steepening front, whose solution set has
three coordinates (a, nu, t). The reduced model is nonlinear in both space and
time:

    u = D_theta(z),  z = E_theta(u),  dz/dt = F_theta(z, mu),

``E_theta`` / ``D_theta`` a strided / transposed convolutional encoder and
decoder on the 129 nodes of the P1 space (``conv_autoencoder``, r = 3), and
``F_theta`` an MLP latent field advanced by RK4 (``LearnedReducedField``,
``Rk4Flow``). The ROM is a neural operator
(``ReducedPhysicNO`` on a ``LearnedReducedModel``): encoder = FOM initial state
then ``E_theta``, propagator = the latent flow, decoder = ``D_theta`` then the
FE space. Three stages, each one a scimba projector:

- Stage 1, the autoencoder in the NO, identity propagator
  (``use_propagator=False``, slots ``encoder`` and ``decoder`` open):
  ``D(E(u)) = u`` on the states of every training simulation
  (``DiscreteBatchedProjector``, Adam).
- Stage 2, the propagator outside the NO, coders frozen
  (``LearnedReducedModel.gated(propagator=True)``): ``F_theta`` fitted on the
  encoded trajectories, ``k``-step latent rollouts with ``k`` = 4, 10 then 20
  (``learned_rom_projector``, ENG, each window started from the previous fit).
- Stage 3, end to end: the stage-2 propagator plugged into the NO, all slots
  open, the loss the decoded trajectory against the FOM trajectory
  (``discrete_operator(keep="all")``, ``DiscreteBatchedProjector``, Adam).

Shown: the reconstruction error of the autoencoder, the latent rollout error
after stage 2 (and its decoded error), the decoded rollout error after stage 3,
on the training and on held-out parameters; the figure shows snapshots of the
FOM and of the ROM rollout and the error against time. ``--quick`` runs fewer
epochs.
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
from scimba_jax.nonlinear_approximation.optimizers.schedules import CosineDecay
from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.learned_dynamics import (
    LearnedReducedField,
    LearnedReducedModel,
    ManifoldCoders,
    encode_trajectories,
    learned_rom_data,
    learned_rom_projector,
    project_learned,
)
from scimba_jax.rom.manifold.conv_autoencoder import conv_autoencoder
from scimba_jax.rom.physic_no import ReducedPhysicNO
from scimba_jax.rom.time_snapshots import TimeProblem, TimeSnapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--quick", action="store_true", help="fewer epochs")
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


# 2. The FOM: P1 on 128 cells, implicit Euler, 160 steps of 0.005, every 4th
# state stored (the latent step is 0.02); 10 training and 4 held-out mu.
N_CELLS, DT_FOM, STRIDE, R = 128, 0.005, 4, 3
DT, STEPS = STRIDE * DT_FOM, 160 // STRIDE
EPOCHS_1, EPOCHS_2, EPOCHS_3 = (1000, 50, 300) if args.quick else (8000, 100, 3000)
ROLLOUTS = (4, 10) if args.quick else (4, 10, 20)
mesh = cartesian_mesh(n_cells=(N_CELLS,), quad_order=3)
space = VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)
problem = TimeProblem(build, initial_state, space)
low, high = [0.5, 0.003], [1.5, 0.01]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (10, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (4, 2)))
t_start = time.perf_counter()
train = TimeSnapshots.compute(problem, train_mus, 0.0, DT_FOM, 160, keep=STRIDE)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT_FOM, 160, keep=STRIDE)
print(f"FOM: 10 + 4 trajectories, {time.perf_counter() - t_start:.1f} s")

# 3. The model: a convolutional autoencoder (3 levels on the 129 nodes, zero on
# the Dirichlet DOFs) and an MLP latent field (RK4), as a LearnedReducedModel.
manifold = conv_autoencoder(
    space,
    R,
    scimba.random.key(0),
    levels=3,
    base_channels=4,
    free=problem.free(train_mus[0]),
)
field = LearnedReducedField(
    MLP(R + 2, R, [32, 32], activation="tanh", key=scimba.random.key(1)), R, 2
)
model = LearnedReducedModel(ManifoldCoders(problem, manifold, 2), field, DT, Rk4Flow)

# 4. Stage 1: the autoencoder inside the NO, identity propagator: the operator
# is u -> D(E(u)), fitted on the states of all the training simulations.
autoencoder = ReducedPhysicNO(
    model,
    None,
    DT,
    STEPS,
    mu_of,
    use_propagator=False,
    trainable={"encoder": True, "decoder": True},
)
operator = autoencoder.discrete_operator()
states = train.full().reshape(-1, train.full().shape[-1])
state_mus = scimba.xp.repeat(train_mus, train.full().shape[1], axis=0)
projector = DiscreteBatchedProjector(
    operator,
    (states, state_mus, states),
    "Adam",
    learning_rate=2e-3,
    schedule=CosineDecay(EPOCHS_1, 0.05),
)
t_start = time.perf_counter()
_, projector = projector.project(scimba.random.key(0), operator, EPOCHS_1)
history_1 = np.asarray(projector.losses.losses_history["total"])
print(
    f"stage 1 (autoencoder, {autoencoder.ndof()} weights): {EPOCHS_1} Adam epochs, "
    f"loss {history_1[0]:.2e} -> {history_1.min():.2e}, "
    f"{time.perf_counter() - t_start:.1f} s"
)
trained = projector.operator.no.rom.coders.manifold
coders = ManifoldCoders(problem, trained, 2)

# 5. Stage 2: the latent propagator outside the NO, coders frozen, fitted on
# k-step rollouts of the encoded training trajectories, k growing.
latent = LearnedReducedModel(coders, field, DT, Rk4Flow).gated(propagator=True)
t_start = time.perf_counter()
for rollout in ROLLOUTS:
    data = learned_rom_data(latent, train, rollout=rollout, losses=("latent",))
    projector = learned_rom_projector(latent, data, rollout=rollout)
    latent, projector = project_learned(projector, EPOCHS_2)
    history_2 = np.asarray(projector.losses.losses_history["total"])
    print(
        f"stage 2 (latent field, {projector.space.ndof} weights, k = {rollout}): "
        f"{EPOCHS_2} ENG epochs, loss {history_2[0]:.2e} -> {history_2.min():.2e}"
    )
print(f"stage 2: {time.perf_counter() - t_start:.1f} s")

# 6. Stage 3: end to end, the stage-2 propagator plugged into the NO, every
# slot open; the loss is the decoded trajectory against the FOM trajectory.
stage3 = ReducedPhysicNO(
    LearnedReducedModel(coders, latent.propagator, DT, Rk4Flow),
    None,
    DT,
    STEPS,
    mu_of,
    trainable={"encoder": True, "propagator": True, "decoder": True},
)
operator = stage3.discrete_operator(keep="all")
u0, targets = train.full()[:, 0], train.full()[:, 1:]
projector = DiscreteBatchedProjector(
    operator,
    (u0, train_mus, targets),
    "Adam",
    learning_rate=1e-4,
    schedule=CosineDecay(EPOCHS_3, 0.1),
)
t_start = time.perf_counter()
_, projector = projector.project(scimba.random.key(0), operator, EPOCHS_3)
history_3 = np.asarray(projector.losses.losses_history["total"])
print(
    f"stage 3 (end to end, {stage3.ndof()} weights): {EPOCHS_3} Adam epochs, loss "
    f"{history_3[0]:.2e} -> {history_3.min():.2e}, "
    f"{time.perf_counter() - t_start:.1f} s"
)
final = projector.operator.no.rom


# 7. Errors, train and held-out (relative L2 over the trajectories, worst mu).
def relative(u, ref, axis=(1, 2)):
    return np.linalg.norm(u - ref, axis=axis) / np.linalg.norm(ref, axis=axis)


def decoded_rollout(rom, snaps):
    """The decoded ROM trajectory of every parameter of ``snaps``, ``(B, T, N)``."""
    no = ReducedPhysicNO(rom, None, DT, STEPS, mu_of)
    full = snaps.full()
    out = scimba.vmap(no.discrete_operator(keep="all"))(full[:, 0], snaps.mus)
    return np.concatenate([np.asarray(full[:, :1]), np.asarray(out)], axis=1)


rows, curves = {}, {}
for split, snaps in (("train", train), ("held-out", test)):
    ref = np.asarray(snaps.full())
    mus = scimba.xp.asarray(snaps.mus)
    z_data = encode_trajectories(coders, snaps)
    recon = np.asarray(latent.decode_states(z_data, mus))
    z_roll = np.asarray(latent.trajectories(mus, 0.0, STEPS))
    latent_err = np.linalg.norm(z_roll - z_data, axis=(1, 2)) / np.linalg.norm(
        z_data, axis=(1, 2)
    )
    stage2 = np.asarray(latent.decode_states(scimba.xp.asarray(z_roll), mus))
    stage3_u = decoded_rollout(final, snaps)
    rows[split] = {
        "autoencoder reconstruction": relative(recon, ref).max(),
        "stage 2 latent rollout": latent_err.max(),
        "stage 2 decoded rollout": relative(stage2, ref).max(),
        "stage 3 decoded rollout": relative(stage3_u, ref).max(),
    }
    curves[split] = {
        "reconstruction": relative(recon, ref, axis=2).max(axis=0),
        "stage 2": relative(stage2, ref, axis=2).max(axis=0),
        "stage 3": relative(stage3_u, ref, axis=2).max(axis=0),
        "u": stage3_u,
    }
print(f"\nrelative L2 error over the trajectories (worst mu), r = {R}")
print(f"  {'':<30}{'train':>12}{'held-out':>12}")
for name in rows["train"]:
    print(f"  {name:<30}{rows['train'][name]:>12.2e}{rows['held-out'][name]:>12.2e}")

# 8. Figure: FOM and stage-3 rollout snapshots (first held-out mu), error vs time.
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))[:, 0]
ref = np.asarray(test.full())[0]
for k, color in zip((0, STEPS // 4, STEPS // 2, STEPS), ("C0", "C1", "C2", "C3")):
    ax[0].plot(x, ref[k], color=color, label=f"t = {k * DT:.2f}")
    ax[0].plot(x, curves["held-out"]["u"][0, k], "--", color=color)
ax[0].set_xlabel("x")
ax[0].set_title("FOM (solid) and stage-3 ROM rollout (dashed), held-out mu")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
times = DT * np.arange(STEPS + 1)
for name, style in (("reconstruction", ":"), ("stage 2", "--"), ("stage 3", "-")):
    for split, color in (("train", "C0"), ("held-out", "C3")):
        ax[1].semilogy(
            times[1:],
            curves[split][name][1:],
            style,
            color=color,
            label=f"{name}, {split}",
        )
ax[1].set_xlabel("t")
ax[1].set_ylabel("relative L2 error (worst mu)")
ax[1].legend(fontsize=7, ncol=2)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("burgers_cnn_autoencoder_rom.png"), dpi=100)
