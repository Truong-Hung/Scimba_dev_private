"""Rollouts of the flow spaces: time advance, live trainable fields, compilation."""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    FlowsApproximationSpace,
    MultistepFlowsApproxSpace,
    PhaseSpaceFlowApproximationSpace,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    AdamsBashforth2Flow,
    ExplicitEulerFlow,
    Rk2Flow,
    Rk4Flow,
)
from scimba_jax.ode_approx.symplec_discrete_ode_nets import SymplecticEulerFlowSep
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

jax.config.update("jax_enable_x64", True)

MU = scimba.xp.zeros((0,))
T0, DT = 0.3, 0.1


def cos_field(t, u, mu):
    return scimba.xp.cos(t) * scimba.xp.ones_like(u)


def _euler_space(rollout=1):
    flow = ExplicitEulerFlow(dim=1, vector_field=cos_field, dt=DT, time_dependent=True)
    return FlowsApproximationSpace(
        state_dim=1, model=flow, model_type="t_u_mu", rollout=rollout
    )


def _euler_by_hand(n):
    """``u_k = dt sum_{j<k} cos(t0 + j dt)`` from ``u_0 = 0``."""
    return np.concatenate([[0.0], np.cumsum(DT * np.cos(T0 + DT * np.arange(n)))])


def test_rollout_trajectory_advances_the_time_of_a_scheme_flow():
    """Each step is taken at its own time, ``t0 + k dt`` (it used to stay at t0)."""
    space = _euler_space()
    traj = space.rollout_trajectory(
        space, scimba.xp.array([0.0]), MU, 4, t=scimba.xp.array([T0])
    )
    assert np.allclose(traj[:, 0], _euler_by_hand(4), atol=1e-14)


def test_the_training_rollout_advances_the_time_too():
    """``create_variables`` (rollout = 3) is ``rollout_trajectory``'s steps 1..3."""
    space = _euler_space(rollout=3)
    (rolled,) = space.create_variables()
    out = rolled(space, scimba.xp.array([T0, 0.0]))
    assert np.allclose(out, _euler_by_hand(3)[1:], atol=1e-14)


def test_phase_space_rollout_advances_the_time():
    """``U = -t q``: ``p_{k+1} = p_k + dt t_k``, ``q_{k+1} = q_k + dt p_{k+1}``."""

    def potentials(t, q, p, mu):
        return scimba.xp.array([0.5 * p[0] ** 2, -t[0] * q[0]])

    flow = SymplecticEulerFlowSep(
        dim=2, potentials_net=potentials, dt=DT, time_dependent=True
    )
    space = PhaseSpaceFlowApproximationSpace(
        state_dim=1, model=flow, model_type="t_q_p_mu", rollout=2
    )
    q0, p0 = scimba.xp.array([0.0]), scimba.xp.array([0.0])
    qs, ps = space.rollout_trajectory(space, q0, p0, MU, 3, t=scimba.xp.array([T0]))
    q, p, expected = 0.0, 0.0, [(0.0, 0.0)]
    for k in range(3):
        p = p + DT * (T0 + k * DT)
        q = q + DT * p
        expected.append((q, p))
    assert np.allclose(qs[:, 0], [e[0] for e in expected], atol=1e-14)
    assert np.allclose(ps[:, 0], [e[1] for e in expected], atol=1e-14)
    (rolled,) = space.create_variables()
    out = rolled(space, scimba.xp.array([T0, 0.0, 0.0]))
    assert np.allclose(out, np.ravel(expected[1:3]), atol=1e-14)


def test_multistep_rollout_matches_its_steps_one_by_one():
    """AB2 on ``u' = cos t``, through the compiled rollout: ``t`` advances by dt."""
    flow = AdamsBashforth2Flow(
        dim=1, vector_field=cos_field, dt=DT, time_dependent=True
    )
    space = MultistepFlowsApproxSpace(dim=1, model=flow, model_type="t_un_unm1_mu")
    window = (scimba.xp.array([0.1]), scimba.xp.array([0.0]))
    traj = space.rollout_trajectory(space, window, MU, 3, t0=scimba.xp.array([T0]))
    expected, (un, unm1), t = [window[0]], window, scimba.xp.array([T0])
    for _ in range(3):
        un, unm1 = flow.step(flow, t, un, unm1, MU), un
        t = t + DT
        expected.append(un)
    assert np.allclose(traj, scimba.xp.stack(expected), atol=1e-14)


def test_a_raw_continuous_flow_keeps_t_as_a_fixed_conditioning():
    """A raw callable reads ``[state, t, mu]``; ``t`` is the same at every call."""

    def raw(inputs):
        return inputs[:1] + inputs[1:2]  # u + t

    space = FlowsApproximationSpace(state_dim=1, model=raw, model_type="t_u_mu")
    traj = space.rollout_trajectory(
        space, scimba.xp.array([0.0]), MU, 3, t=scimba.xp.array([T0])
    )
    assert np.allclose(traj[:, 0], T0 * np.arange(4), atol=1e-14)


@pytest.mark.parametrize("cls, tol", [(Rk2Flow, 1e-4), (Rk4Flow, 1e-8)])
def test_runge_kutta_stages_read_their_own_time(cls, tol):
    """``u' = cos t``: one step is a quadrature (midpoint, Simpson) of cos.

    Measured 4.0e-5 (RK2) and 3.3e-9 (RK4); the stages at ``t`` alone gave
    1.6e-3 for both.
    """
    flow = cls(dim=1, vector_field=cos_field, dt=DT, time_dependent=True)
    u1 = flow.step(flow, scimba.xp.array([T0]), scimba.xp.array([0.0]), MU)
    error = abs(float(u1[0]) - (np.sin(T0 + DT) - np.sin(T0)))
    assert error < tol


class LinearField(ScimbaPytree):
    """``F(u) = w0 u + w1``, a callable pytree with declared weights, no space."""

    w = trainable(True)

    def __init__(self):
        self.w = scimba.xp.array([0.5, 2.0])
        self.frozen = scimba.xp.array([1.0, 1.0, 1.0])

    def __call__(self, u, mu):
        return self.w[0] * u + self.w[1]


def test_a_callable_pytree_field_is_read_live():
    """Its weights get a gradient (they used to be baked in: zero gradient)."""
    flow = ExplicitEulerFlow(dim=1, vector_field=LinearField(), dt=DT)
    assert flow.ndof() == 2
    u0 = scimba.xp.array([1.5])
    grad = scimba.grad(lambda fl: fl.step(fl, u0, MU)[0])(flow)
    assert np.allclose(grad.F.w, [DT * 1.5, DT], atol=1e-14)

    space = FlowsApproximationSpace(state_dim=1, model=flow, model_type="u_mu")
    grads = scimba.grad(lambda sp: sp.rollout_trajectory(sp, u0, MU, 3)[-1, 0])(space)
    assert np.all(np.asarray(grads.models[0].F.w) != 0.0)


def test_compute_ndof_without_ndof_counts_only_declared_leaves():
    """A model with no ``ndof``: 2 declared reals, the frozen 3-vector left out."""

    class Raw(LinearField):
        def __call__(self, inputs):
            return self.w[0] * inputs[:1] + self.w[1]

    space = FlowsApproximationSpace(state_dim=1, model=Raw(), model_type="u_mu")
    assert space.compute_ndof() == 2  # used to be 5


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX only: counts traces")
def test_rollout_trajectory_compiles_once():
    """A second call with the same shapes does not trace the field again."""
    calls = []

    def field(u, mu):
        calls.append(None)
        return -u

    flow = Rk4Flow(dim=2, vector_field=field, dt=DT)
    space = FlowsApproximationSpace(state_dim=2, model=flow, model_type="u_mu")
    u0 = scimba.xp.array([1.0, 2.0])
    space.rollout_trajectory(space, u0, MU, 5)
    n_first = len(calls)
    space.rollout_trajectory(space, 2.0 * u0, MU, 5)
    assert n_first > 0 and len(calls) == n_first
