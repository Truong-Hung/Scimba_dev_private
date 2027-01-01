"""A trained autoencoder against POD at equal r on the viscous Burgers equation (phase L).

    u_t + u u_x - nu u_xx = 0   in (0, 1),  u = 0 at the ends,  u(0) = a sin(pi x),

with mu = (a, nu) in [0.5, 1.5] x [0.02, 0.08]. The solution set has three
coordinates (a, nu, t); a POD of r = 3 modes misses part of it, a nonlinear
manifold of dimension 3 can hold it.

The manifold is ``u = B phi(z)``: ``B`` the first 12 POD modes (fixed),
``phi: R^3 -> R^12`` an MLP decoder and ``E: R^12 -> R^3`` an MLP encoder of the
POD coefficients (route A of the time models on manifolds). Both networks are
trained together by the ``Projector`` (ENG) on the reconstruction of the
training snapshots, ``||phi(E(c)) - c||^2`` with ``c = B^T X u`` (the X-norm of
the decoded error). The time model is then the projected one: the implicit
Euler residual projected on the tangent of the manifold (``ReducedTimeScheme``,
Galerkin, Newton) with an ECSW hyper-reduction fitted on ``B``. The POD ROM of
r = 3 modes uses the same scheme and the same hyper-reduction.

Shown: training time, compilations, the error on unseen parameters for both
models at r = 3, and their online cost.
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
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.learned_dynamics import project_learned
from scimba_jax.rom.manifold import FeatureManifold
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeProblem, TimeSnapshots
from scimba_jax.rom.training import coder_data, coder_projector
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

DT, STEPS, R, N_MODES, EPOCHS = 0.002, 100, 3, 12, 200
low, high = [0.5, 0.02], [1.5, 0.08]
train_mus = scimba.xp.asarray(np.random.default_rng(0).uniform(low, high, (8, 2)))
test_mus = scimba.xp.asarray(np.random.default_rng(1).uniform(low, high, (3, 2)))
train = TimeSnapshots.compute(
    problem, train_mus, 0.0, DT, STEPS, flow=ImplicitEulerFlow
)
test = TimeSnapshots.compute(problem, test_mus, 0.0, DT, STEPS, flow=ImplicitEulerFlow)

# 3. The autoencoder: 12 POD modes, decoder R -> 12 and encoder 12 -> R (tanh MLPs
# of one hidden layer of 32), trained by the Projector (ENG) on the snapshots.
modes = TimePOD(r=N_MODES, space=space).build(train)
manifold = FeatureManifold(
    MLP(R, N_MODES, [32], activation="tanh", key=scimba.random.key(0)),
    modes,
    r=R,
    encoder=MLP(N_MODES, R, [32], activation="tanh", key=scimba.random.key(1)),
)
projector = coder_projector(manifold, coder_data(manifold, train))


def train_once():
    """Train from the starting weights; returns (trained manifold, projector, s)."""
    t0 = time.perf_counter()
    out, trained_projector = project_learned(projector, EPOCHS)
    scimba.tree_util.tree_map(lambda a: a.block_until_ready(), out)
    return out, trained_projector, time.perf_counter() - t0


runs = []
compiles = [scimba.count_compilations(lambda: runs.append(train_once())) for _ in "12"]
trained, projector, train_time = runs[1]
history = np.asarray(projector.losses.losses_history["total"])
print(
    f"training: {projector.space.ndof} weights, {EPOCHS} ENG epochs in "
    f"{train_time:.1f} s ({1e3 * train_time / EPOCHS:.0f} ms/epoch), loss "
    f"{history[0]:.2e} -> {history.min():.2e}; programs compiled: {compiles[0]} "
    f"(first call, {runs[0][2]:.1f} s), {compiles[1]} (second call)"
)

# 4. The two time models at r = 3: same scheme (Galerkin implicit Euler, 3 Newton
# iterations), same hyper-reduction (ECSW).
pod = ReducedModel.build(
    problem, TimePOD(r=R, space=space).build(train), train, time_stride=2
)
rom = ReducedModel.build(problem, None, train, manifold=trained, time_stride=2)
schemes = {
    "POD": (pod, ReducedTimeScheme(pod, DT, "galerkin", 3)),
    "autoencoder": (rom, ReducedTimeScheme(rom, DT, "galerkin", 3)),
}
reference = np.asarray(test.full())
results = {}
print(f"\nunseen mu, r = {R} (relative L2 error over the trajectory, worst mu)")
for name, (model, scheme) in schemes.items():
    z = scheme.trajectories(test_mus, 0.0, STEPS)
    u = np.asarray(model.decode_states(z, test_mus))
    norms = np.linalg.norm(reference, axis=(1, 2))
    error = float(np.max(np.linalg.norm(u - reference, axis=(1, 2)) / norms))
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        model.decode_states(
            scheme.trajectories(test_mus, 0.0, STEPS), test_mus
        ).block_until_ready()
        times.append(time.perf_counter() - t0)
    results[name] = u
    print(
        f"  {name:<12} error {error:.2e}   online {len(test_mus)} x {STEPS} steps "
        f"+ decode: {1e3 * np.median(times):.2f} ms"
    )

# 5. Figure: the training loss, and the last state of the first unseen trajectory.
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].semilogy(history)
ax[0].set_xlabel("ENG epoch")
ax[0].set_ylabel("reconstruction loss")
ax[0].grid(alpha=0.3)
x = np.asarray(space.boundary_dof_positions(np.arange(space.n_nodes_total)))[:, 0]
ax[1].plot(x, reference[0, -1], "k", label="FOM")
ax[1].plot(x, results["POD"][0, -1], "--", label=f"POD r={R}")
ax[1].plot(x, results["autoencoder"][0, -1], ":", label=f"autoencoder r={R}")
ax[1].set_xlabel("x")
ax[1].set_title(f"t = {STEPS * DT:.1f}, first unseen mu")
ax[1].legend()
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("burgers_trained_autoencoder.png"), dpi=100)
