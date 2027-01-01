r"""Identifies the SIR contact rate ``beta`` from data.

The vector field F is a ``ScimbaPytree`` holding ``beta`` as its only
trainable parameter (``gamma`` stays a known, per-simulation conditioning
parameter carried in ``mu`` -- see ``sir_batch_integration.py``). Wrapped in
an ``ApproximationSpace`` and given to ``Rk2Flow`` as ``vector_field``, exactly
like an MLP vector_field would be (see ``basic_discrete_ode_nets.py``): the only
difference is that this "network" has a single scalar weight with an actual
physical meaning.

Two trainings are compared, both fed with data batched over several initial
conditions (S0, I0, R0) and several gamma values but a SINGLE true beta:
    - rollout K=1  (single-step supervision)
    - rollout K=10 (dense multi-step rollout supervision, every intermediate
      step compared to the reference -- see pendulum_flow_rollout.py)
"""

# %%
import sys
import timeit

import jax
import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    FlowsApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    Rk2Flow,
    Rk4Flow,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE, DataResidual
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

jax.config.update("jax_enable_x64", True)

# %% Hyperparameters

key = scimba.random.key(0)


dt = 0.1
beta_true = 0.5
beta_init = 1.0  # starting guess for beta, deliberately far from beta_true
N_sim = 20  # number of (S0, I0, R0, gamma) simulations, batched together
Nt_train = 200  # number of training pairs per simulation
N_COLLOC = 1200
N_EPOCHS = 5
ENG_REGULARIZATION = 1e-6

# %% SIR vector field -- a ScimbaPytree with a single trainable parameter.


class SIRVectorField(ScimbaPytree):
    """F(u, mu) for the SIR model, u = [S, I, R] merged, mu = [gamma].

    ``beta`` is declared ``trainable(True)``, which is what makes it a
    parameter: the default is FROZEN, so a field is optimised only because
    someone said it should be. Being an array is not enough and is not
    supposed to be -- the person writing the model is the one who knows what
    is being identified. (This model would in fact learn without the marker,
    since an ``ApproximationSpace`` declares its own models trainable and the
    role is inherited; the declaration says it in the one place a reader
    looks.)

    Called as ``self(inputs)`` with ``inputs = [S, I, R, gamma]``
    concatenated (``ApproximationSpace``'s default pre-processing), matching
    the raw-array convention any "vec" model must follow.
    """

    beta: NDARRAY_TYPE = trainable(True)

    def __init__(self, beta_init: float):
        self.beta = scimba.xp.array([beta_init])

    def __call__(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        S, I, gamma = inputs[0], inputs[1], inputs[3]  # noqa: E741
        beta = self.beta[0]
        dS = -beta * S * I
        dI = beta * S * I - gamma * I
        dR = gamma * I
        return scimba.xp.array([dS, dI, dR])

    def ndof(self) -> int:
        return 1


# %% Reference SIR dynamics (true beta) -- plain analytic callable, no
# trainable state, plugged into the same Rk4Flow used elsewhere
# (sir_batch_integration.py) instead of a hand-rolled RK4 stepper.


def sir_true_vector_field(u, mu):
    """[dS/dt, dI/dt, dR/dt], u = [S, I, R] merged, mu = [gamma] -- beta is
    fixed to the (known) true value here, closed over as a constant."""
    S, I = u[0], u[1]  # noqa: E741
    gamma = mu[0]
    dS = -beta_true * S * I
    dI = beta_true * S * I - gamma * I
    dR = gamma * I
    return scimba.xp.array([dS, dI, dR])


reference_model = Rk4Flow(
    dim=3, vector_field=sir_true_vector_field, dt=dt, time_dependent=False, params_dim=1
)
reference_space = FlowsApproximationSpace(
    state_dim=3, params_dim=1, model=reference_model, model_type="u_mu", rollout=1
)


# %% Batch of initial conditions AND gamma (single shared true beta)

key, k1, k2, k3 = scimba.random.split(key, 4)
I0s = scimba.random.uniform(k1, (N_sim,), minval=0.01, maxval=0.05)
S0s = 1.0 - I0s
R0s = scimba.xp.zeros(N_sim)
gammas = scimba.random.uniform(k2, (N_sim,), minval=0.05, maxval=0.2)


def make_training_data(n_rollout):
    """Generate pairs (x_t, [x_{t+dt}, ..., x_{t+n_rollout*dt}]) for all
    simulations: one dense target per model-call checkpoint, matching what
    FlowsApproximationSpace.create_variables() returns (the flat rollout
    trajectory) -- see pendulum_flow_rollout.py.
    """

    def simulate_one(S0, I0, R0, gamma):
        x0 = scimba.xp.array([S0, I0, R0])
        mu = scimba.xp.array([gamma])
        # x_all[i] = state at t = i * dt, starting with x0 (see rollout_trajectory).
        x_all = reference_space.rollout_trajectory(
            reference_space, x0, mu, Nt_train + n_rollout - 1
        )
        x_start = x_all[:Nt_train]
        offsets = scimba.xp.arange(1, n_rollout + 1)
        targets = scimba.xp.stack(
            [x_all[off : off + Nt_train] for off in offsets], axis=1
        )  # (Nt_train, n_rollout, 3)
        return x_start, targets

    x_start, targets = scimba.vmap(simulate_one)(S0s, I0s, R0s, gammas)
    # x_start: (N_sim, Nt_train, 3); targets: (N_sim, Nt_train, n_rollout, 3)
    x = x_start.reshape(-1, 3)
    mu = scimba.xp.repeat(gammas, Nt_train)[:, None]
    y = targets.reshape(-1, n_rollout * 3)  # flat, step-major (see self_compose_traj)
    return x, mu, y


# %% Infrastructure: domain, sampler, model, residual


class ModelEmpty(AbstractPhysicalModel):
    def __init__(self, main_domain):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {}


class SIRDataResidual(DataResidual):
    def __init__(
        self,
        size: int,
        model_type: str = "u_mu",
        data: tuple[scimba.xp.ndarray, ...] = tuple(),
    ):
        super().__init__(size=size, model_type=model_type, data=data)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return vars[0]  # forward flow variable (flat rollout trajectory)


domain_x = HypercubeND([(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
domain_mu = [(0.05, 0.2)]


def make_sampler(model):
    return TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)],
        bc=False,
        data_samplers=model.data_residuals,
    )


def make_pde_model(n_rollout, data):
    model = ModelEmpty(main_domain=domain_x)
    model.add_data_residual(
        "data", SIRDataResidual(size=n_rollout * 3, model_type="u_mu", data=data)
    )
    return model


def train_sir(key, n_rollout, beta_init=beta_init):
    x_data, mu_data, y_data = make_training_data(n_rollout)
    pde_model = make_pde_model(n_rollout, (x_data, mu_data, y_data))
    sampler = make_sampler(pde_model)

    sir_field = SIRVectorField(beta_init=beta_init)
    sir_field_space = ApproximationSpace(
        dims={"u": 3, "mu": 1}, list_models=[(sir_field, "vec", 3)], model_type="u_mu"
    )
    rk2_model = Rk2Flow(
        dim=3, vector_field=sir_field_space, dt=dt, time_dependent=False, params_dim=1
    )
    space = FlowsApproximationSpace(
        state_dim=3, params_dim=1, model=rk2_model, model_type="u_mu", rollout=n_rollout
    )

    pinn = Projector(
        pde_model, space, sampler, matrix_regularization=ENG_REGULARIZATION
    )
    key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC)
    beta_learned = float(pinn.space.models[0].F.models[0].beta[0])
    return key, pinn, beta_learned


# %% Train with K=1 (single-step) and K=10 (multi-step rollout)

print(f"true beta = {beta_true}")

start = timeit.default_timer()
key, pinn_k1, beta_k1 = train_sir(key, n_rollout=1)
print(
    f"K=1:  learned beta = {beta_k1:.4f}  "
    f"(final loss {pinn_k1.best_loss['total']:.4e}, {timeit.default_timer() - start:.1f}s)"
)

start = timeit.default_timer()
key, pinn_k10, beta_k10 = train_sir(key, n_rollout=10)
print(
    f"K=10: learned beta = {beta_k10:.4f}  "
    f"(final loss {pinn_k10.best_loss['total']:.4e}, {timeit.default_timer() - start:.1f}s)"
)

# %% Plots

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
ax.semilogy(pinn_k1.losses.losses_history["total"], label="K=1")
ax.semilogy(pinn_k10.losses.losses_history["total"], label="K=10")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("Training loss")
ax.legend()

ax = axes[1]
ax.bar(
    ["true", "init", "K=1", "K=10"],
    [beta_true, beta_init, beta_k1, beta_k10],
    color=["black", "gray", "C0", "C1"],
)
ax.set_ylabel("beta")
ax.set_title("Identified beta")

plt.tight_layout()
plt.show()

# %% Optional figure: python sir_beta_identification.py --plot
# Trajectories of one simulation: the data (true beta), the starting guess and the
# identified beta (K=10), simulated by the same Rk2 flow; loss and beta beside them.
if "--plot" in sys.argv:

    def simulate(beta, x0, mu, n_steps):
        """S, I, R over ``n_steps`` steps of the Rk2 flow with a given beta."""
        field = ApproximationSpace(
            dims={"u": 3, "mu": 1},
            list_models=[(SIRVectorField(beta_init=beta), "vec", 3)],
            model_type="u_mu",
        )
        rk2 = Rk2Flow(
            dim=3, vector_field=field, dt=dt, time_dependent=False, params_dim=1
        )
        flow_space = FlowsApproximationSpace(
            state_dim=3, params_dim=1, model=rk2, model_type="u_mu", rollout=1
        )
        return flow_space.rollout_trajectory(flow_space, x0, mu, n_steps)

    n_steps = Nt_train
    x0, mu0 = scimba.xp.array([S0s[0], I0s[0], R0s[0]]), gammas[0:1]
    data = reference_space.rollout_trajectory(reference_space, x0, mu0, n_steps)
    guess = simulate(beta_init, x0, mu0, n_steps)
    identified = simulate(beta_k10, x0, mu0, n_steps)
    times = dt * scimba.xp.arange(n_steps + 1)

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [2.2, 1, 1]}
    )
    ax = axes[0]
    for j, name in enumerate(("S", "I", "R")):
        ax.plot(times[::6], data[::6, j], "o", color=f"C{j}", ms=4, alpha=0.7)
        ax.plot(times, guess[:, j], ":", color=f"C{j}", lw=1.8)
        ax.plot(times, identified[:, j], "-", color=f"C{j}", lw=1.6, label=name)
    ax.plot([], [], "ko", ms=4, alpha=0.7, label="data (true beta)")
    ax.plot([], [], "k:", label=f"initial guess beta = {beta_init}")
    ax.plot([], [], "k-", label=f"identified beta = {beta_k10:.3f}")
    ax.set_xlabel("t")
    ax.set_title(f"SIR trajectories, gamma = {float(gammas[0]):.3f}")
    ax.legend(fontsize=8, ncol=2, loc="center right")
    ax.grid(alpha=0.3)
    axes[1].semilogy(pinn_k1.losses.losses_history["total"], label="K=1")
    axes[1].semilogy(pinn_k10.losses.losses_history["total"], label="K=10")
    axes[1].set_xlabel("epoch")
    axes[1].set_title("Training loss")
    axes[1].legend()
    axes[2].bar(
        ["true", "init", "K=1", "K=10"],
        [beta_true, beta_init, beta_k1, beta_k10],
        color=["black", "gray", "C0", "C1"],
    )
    axes[2].set_title("Identified beta")
    plt.tight_layout()
    plt.savefig("sir_beta_identification.png", dpi=110)

# %%
