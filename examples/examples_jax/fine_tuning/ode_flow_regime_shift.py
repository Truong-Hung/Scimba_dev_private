r"""Fine-tuning adapters on a network trained through an unrolled ODE flow.

The model is an ``ExplicitEulerFlow`` whose vector field is an MLP; it is trained
by unrolling the flow ``N_ROLLOUT`` times and matching every intermediate state
of reference pendulum trajectories (Verlet), as in ``pendulum_flow_rollout.py``.

    H = p^2/2 + mu q^2/2 + mu 0.012 q^3/3

* Pre-training: regime A (``mu`` in [0.8, 1.2]), short unrolling (2 steps).
* Fine-tuning: regime B (``mu`` in [1.4, 1.8], a shifted parameter range) with a
  MORE EXPENSIVE loss (10 unrolled steps: five times the cost per epoch).

Three ways to reach regime B are compared, all with the same second-order solver
(ENG, damping from ``second_order_options``) and the same budget:

1. full retraining from the pre-trained model (every weight trained),
2. adapters only (``fine_tune(space, "pissa", r=...)``): the base weights are
   frozen, only the low-rank factors are trained,
3. from scratch (random initialisation).

The error is the relative L2 error of a 20-call rollout on 40 unseen initial
states of regime B. The pre-trained space is checked to be left untouched.

Run:  python ode_flow_regime_shift.py   (a few tens of seconds)
"""

# %%
import timeit

import jax

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (
    FlowsApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    fine_tune,
    second_order_options,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.ode_approx.basic_discrete_ode_nets import ExplicitEulerFlow
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import DataResidual

jax.config.update("jax_enable_x64", True)

# %% Hyperparameters

dt = 0.02
L_STEPS = 5  # Verlet steps per model call (as in pendulum_flow_rollout.py)
REGIME_A, REGIME_B = (0.8, 1.2), (1.4, 1.8)
N_ROLLOUT_PRE, N_ROLLOUT_FT = 2, 10
N_SIMU, NT_TRAIN, N_COLLOC = 100, 100, 400
N_EPOCHS_PRE, N_EPOCHS_FT = 300, 150
RANKS = (1, 2, 4, 8)  # adapter ranks compared
N_TEST, H_TEST = 40, 20  # unseen initial states, rollout length (model calls)

# %% Reference data (explicit Verlet scheme)


def verlet_step(q, p, mu):
    def dh_dq(q):
        return mu * q + mu * 0.012 * q**2

    p_half = p - dt / 2 * dh_dq(q)
    q_new = q + dt * p_half
    return q_new, p_half - dt / 2 * dh_dq(q_new)


def make_data(key, n_sim, n_start, n_rollout, mu_range):
    """Pairs ``(x_t, mu, [x_{t+L dt}, ..., x_{t+n_rollout L dt}])``."""
    k1, k2, k3 = scimba.random.split(key, 3)
    q0 = 1.0 + 2.0 * scimba.random.uniform(k1, (n_sim,))
    p0 = 0.4 * scimba.random.uniform(k2, (n_sim,))
    lo, hi = mu_range
    mu = lo + (hi - lo) * scimba.random.uniform(k3, (n_sim,))

    def simulate(q0_i, p0_i, mu_i):
        def step(c, _):
            c = verlet_step(*c, mu_i)
            return c, c

        n = n_start + n_rollout * L_STEPS
        _, (qs, ps) = scimba.lax.scan(step, (q0_i, p0_i), None, length=n)
        return (
            scimba.xp.concatenate([q0_i[None], qs]),
            scimba.xp.concatenate([p0_i[None], ps]),
        )

    qs, ps = scimba.vmap(simulate)(q0, p0, mu)
    x = scimba.xp.stack([qs[:, :n_start].ravel(), ps[:, :n_start].ravel()], -1)
    y = scimba.xp.concatenate(
        [
            scimba.xp.stack(
                [
                    qs[:, k * L_STEPS : k * L_STEPS + n_start].ravel(),
                    ps[:, k * L_STEPS : k * L_STEPS + n_start].ravel(),
                ],
                -1,
            )
            for k in range(1, n_rollout + 1)
        ],
        -1,
    )
    return x, scimba.xp.repeat(mu, n_start)[:, None], y


# %% Space, projector


class ModelEmpty(AbstractPhysicalModel):
    def __init__(self, main_domain):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {}


class FlowDataResidual(DataResidual):
    def construct_residual(self, *vars):
        return vars[0]  # flat rollout trajectory


dx = Square2D([(-4.0, 4.0), (-4.0, 4.0)], is_main_domain=True)


def make_space(key, n_rollout):
    net = MLP(in_size=3, out_size=2, hidden_sizes=[21, 21], key=key)
    inner = ApproximationSpace(
        dims={"u": 2, "mu": 1}, list_models=[(net, "vec", 2)], model_type="u_mu"
    )
    flow = ExplicitEulerFlow(
        dim=2, vector_field=inner, dt=dt, time_dependent=False, params_dim=1
    )
    return with_rollout(flow, n_rollout)


def with_rollout(flow, n_rollout):
    """Same flow (hence same weights), unrolled ``n_rollout`` times in the loss."""
    return FlowsApproximationSpace(
        state_dim=2, params_dim=1, model=flow, model_type="u_mu", rollout=n_rollout
    )


def make_projector(space, data, n_rollout):
    model = ModelEmpty(dx)
    model.add_data_residual(
        "data", FlowDataResidual(size=2 * n_rollout, model_type="u_mu", data=data)
    )
    sampler = TensorizedSampler(
        [DomainSampler(dx), UniformParametricSampler([(0.8, 1.8)])],
        bc=False,
        data_samplers=model.data_residuals,
    )
    return Projector(model, space, sampler, **second_order_options("ENG"))


def rollout_error(space, x, mu, ref):
    """Relative L2 error of an ``H_TEST``-call rollout against the reference."""
    traj = scimba.vmap(lambda x0, m: space.rollout_trajectory(space, x0, m, H_TEST))(
        x, mu
    )[:, 1 : H_TEST + 1]
    ref = ref.reshape(ref.shape[0], H_TEST, 2)
    return float(scimba.xp.linalg.norm(traj - ref) / scimba.xp.linalg.norm(ref))


# %% Pre-training on regime A (short unrolling)

key = scimba.random.key(0)
k_net, k_a, k_b, k_test, k_scratch, key = scimba.random.split(key, 6)

data_a = make_data(k_a, N_SIMU, NT_TRAIN, N_ROLLOUT_PRE, REGIME_A)
space = make_space(k_net, N_ROLLOUT_PRE)
start = timeit.default_timer()
key, pre = make_projector(space, data_a, N_ROLLOUT_PRE).project(
    key, space, N_EPOCHS_PRE, N_COLLOC
)
t_pre = timeit.default_timer() - start
pre_space = pre.space
print(
    f"pre-training (regime A, {N_ROLLOUT_PRE} unrolled calls): "
    f"loss {pre.best_loss['total']:.2e}, n_theta {pre.optimizer.n_theta}, "
    f"{N_EPOCHS_PRE} epochs, {t_pre:.1f}s"
)

x_t, mu_t, y_t = make_data(k_test, N_TEST, 1, H_TEST, REGIME_B)
print(
    f"error of the pre-trained model on regime B: {rollout_error(pre_space, x_t, mu_t, y_t):.2e}"
)

# %% Regime B, 10 unrolled calls: three ways

data_b = make_data(k_b, N_SIMU, NT_TRAIN, N_ROLLOUT_FT, REGIME_B)
base_leaves = [jax.numpy.array(a) for a in jax.tree_util.tree_leaves(pre_space)]
rows = []


def run(name, space_ft, target_loss=1e-6):
    proj = make_projector(space_ft, data_b, N_ROLLOUT_FT)
    start = timeit.default_timer()
    _, proj = proj.project(scimba.random.key(5), space_ft, N_EPOCHS_FT, N_COLLOC)
    elapsed = timeit.default_timer() - start
    history = proj.losses.losses_history["total"].ravel()
    reached = [i for i, v in enumerate(history) if v <= target_loss]
    rows.append(
        (
            name,
            proj.optimizer.n_theta,
            float(proj.best_loss["total"]),
            reached[0] + 1 if reached else None,
            elapsed,
            rollout_error(proj.space, x_t, mu_t, y_t),
        )
    )
    return proj


base = with_rollout(pre_space.models[0], N_ROLLOUT_FT)
run("full retraining from pre-trained", base)
for rank in RANKS:
    run(f"adapters only (pissa r={rank})", fine_tune(base, "pissa", r=rank))
run("from scratch", make_space(k_scratch, N_ROLLOUT_FT))

print(
    f"\n{'method':36s} {'n_theta':>8s} {'loss':>9s} {'ep<=1e-6':>9s} {'time[s]':>8s} {'error':>9s}"
)
for name, n_theta, loss, ep, el, err in rows:
    print(f"{name:36s} {n_theta:8d} {loss:9.2e} {str(ep):>9s} {el:8.1f} {err:9.2e}")

# the pre-trained model is untouched (fine_tune and project return new objects)
same = all(
    bool((a == b).all())
    for a, b in zip(base_leaves, jax.tree_util.tree_leaves(pre_space))
)
print("pre-trained space untouched:", same)
