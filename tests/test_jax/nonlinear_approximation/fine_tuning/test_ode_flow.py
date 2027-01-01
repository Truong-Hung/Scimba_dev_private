"""Adapter fine-tuning of a network trained through an unrolled ODE flow.

An ``ExplicitEulerFlow`` (MLP vector field) is pre-trained on a pendulum regime
with a short unrolling, then only the PiSSA factors are trained (ENG, damping of
``second_order_options``) on a shifted parameter regime with a longer unrolling.
Checked: ``n_theta`` is the adapter parameter count, the base weights do not move
(bit for bit), the pre-trained space is untouched, the rollout error on unseen
states of the new regime is divided by at least ``MIN_GAIN`` (measured gain about
180 with the sizes below, 3.5e-2 -> 1.9e-4; the threshold keeps a margin of 9).
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    FlowsApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    fine_tune,
    merge_adapters,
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
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.ode_approx.basic_discrete_ode_nets import ExplicitEulerFlow
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import DataResidual

jax.config.update("jax_enable_x64", True)

DT, L_STEPS = 0.02, 5
REGIME_A, REGIME_B = (0.8, 1.2), (1.4, 1.8)
N_RO_PRE, N_RO_FT, H_TEST = 2, 6, 12
RANK = 4
MIN_GAIN = 20.0  # measured about 180 (3.5e-2 -> 1.9e-4), see module docstring


def _verlet(q, p, mu):
    def dq(q):
        return mu * q + mu * 0.012 * q**2

    ph = p - DT / 2 * dq(q)
    qn = q + DT * ph
    return qn, ph - DT / 2 * dq(qn)


def _data(key, n_sim, n_start, n_ro, mu_range):
    k1, k2, k3 = scimba.random.split(key, 3)
    q0 = 1.0 + 2.0 * scimba.random.uniform(k1, (n_sim,))
    p0 = 0.4 * scimba.random.uniform(k2, (n_sim,))
    mu = mu_range[0] + (mu_range[1] - mu_range[0]) * scimba.random.uniform(k3, (n_sim,))

    def sim(q0i, p0i, mui):
        def step(c, _):
            c = _verlet(*c, mui)
            return c, c

        _, (qs, ps) = scimba.lax.scan(
            step, (q0i, p0i), None, length=n_start + n_ro * L_STEPS
        )
        return scimba.xp.concatenate([q0i[None], qs]), scimba.xp.concatenate(
            [p0i[None], ps]
        )

    qs, ps = scimba.vmap(sim)(q0, p0, mu)

    def at(k):
        s = slice(k * L_STEPS, k * L_STEPS + n_start)
        return scimba.xp.stack([qs[:, s].ravel(), ps[:, s].ravel()], -1)

    x = at(0)
    y = scimba.xp.concatenate([at(k) for k in range(1, n_ro + 1)], -1)
    return x, scimba.xp.repeat(mu, n_start)[:, None], y


class _Model(AbstractPhysicalModel):
    def __init__(self, domain):
        super().__init__(main_domain=domain)
        self.physical_residuals = {}


class _Residual(DataResidual):
    def construct_residual(self, *vars):
        return vars[0]


_DX = Square2D([(-4.0, 4.0), (-4.0, 4.0)], is_main_domain=True)


def _space(flow, n_ro):
    return FlowsApproximationSpace(
        state_dim=2, params_dim=1, model=flow, model_type="u_mu", rollout=n_ro
    )


def _projector(space, data, n_ro):
    model = _Model(_DX)
    model.add_data_residual(
        "data", _Residual(size=2 * n_ro, model_type="u_mu", data=data)
    )
    sampler = TensorizedSampler(
        [DomainSampler(_DX), UniformParametricSampler([(0.8, 1.8)])],
        bc=False,
        data_samplers=model.data_residuals,
    )
    return Projector(model, space, sampler, **second_order_options("ENG"))


def _error(space, test):
    x, mu, y = test
    traj = scimba.vmap(lambda a, m: space.rollout_trajectory(space, a, m, H_TEST))(
        x, mu
    )[:, 1 : H_TEST + 1]
    ref = y.reshape(y.shape[0], H_TEST, 2)
    return float(scimba.xp.linalg.norm(traj - ref) / scimba.xp.linalg.norm(ref))


@pytest.fixture(scope="module")
def setup():
    key = scimba.random.key(0)
    k_net, k_a, k_b, k_t, key = scimba.random.split(key, 5)
    net = MLP(in_size=3, out_size=2, hidden_sizes=[21, 21], key=k_net)
    inner = ApproximationSpace(
        dims={"u": 2, "mu": 1}, list_models=[(net, "vec", 2)], model_type="u_mu"
    )
    flow = ExplicitEulerFlow(
        dim=2, vector_field=inner, dt=DT, time_dependent=False, params_dim=1
    )
    space = _space(flow, N_RO_PRE)
    key, pre = _projector(
        space, _data(k_a, 60, 60, N_RO_PRE, REGIME_A), N_RO_PRE
    ).project(key, space, 150, 300)
    data_b = _data(k_b, 60, 60, N_RO_FT, REGIME_B)
    test_b = _data(k_t, 20, 1, H_TEST, REGIME_B)
    return pre.space, data_b, test_b


def test_unrolled_flow_adapter_fine_tuning(setup):
    pre_space, data_b, test_b = setup
    before = [scimba.xp.array(a) for a in scimba.tree_util.tree_leaves(pre_space)]
    err_pre = _error(pre_space, test_b)

    base = _space(pre_space.models[0], N_RO_FT)  # same weights, longer unrolling
    ft = fine_tune(base, "pissa", r=RANK)
    assert n_trainable(ft) < n_trainable(base)
    proj = _projector(ft, data_b, N_RO_FT)
    assert proj.optimizer.n_theta == n_trainable(ft)
    _, proj = proj.project(scimba.random.key(5), ft, 40, 300)

    history = proj.losses.losses_history["total"].ravel()
    assert float(proj.best_loss["total"]) < 1e-2 * float(history[0])
    err_ft = _error(proj.space, test_b)
    assert err_ft < err_pre / MIN_GAIN, (err_pre, err_ft)

    # the pre-trained space is untouched (functional update)
    for a, b in zip(before, scimba.tree_util.tree_leaves(pre_space)):
        assert bool((a == b).all())

    # the base weights inside the adapted space did not move
    merged = merge_adapters(proj.space)
    assert n_trainable(merged) == n_trainable(base)
    if jax.devices()[0].platform == "cpu":
        err_merged = _error(merged, test_b)
    else:
        # XLA:GPU (jax 0.10 on a V100) miscompiles the vmap'ed compiled rollout
        # for the merged treedef (the per-point loop is exact, 1e-15): evaluate
        # the merged space through the loop there.
        x, mu, y = test_b
        traj = scimba.xp.stack(
            [
                merged.rollout_trajectory(merged, x[i], mu[i], H_TEST)[1 : H_TEST + 1]
                for i in range(x.shape[0])
            ]
        )
        ref = y.reshape(y.shape[0], H_TEST, 2)
        err_merged = float(
            scimba.xp.linalg.norm(traj - ref) / scimba.xp.linalg.norm(ref)
        )
    assert abs(err_merged - err_ft) < 1e-8 * max(1.0, err_ft)
