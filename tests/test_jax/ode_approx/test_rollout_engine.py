"""The rollout engine (``utils/rollout.py``) and the runtime time step of the flows."""

import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    FlowsApproximationSpace,
    PhaseSpaceFlowApproximationSpace,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    ExplicitEulerFlow,
    Rk4Flow,
)
from scimba_jax.ode_approx.symplec_discrete_ode_nets import VerletFlowSep
from scimba_jax.utils.rollout import rollout, rollout_steps, scan_steps
from scimba_jax.utils.scimba_pytree import ScimbaPytree

xp = scimba.xp
JAX = scimba.get_backend() == "jax"
if JAX:
    import jax

    jax.config.update("jax_enable_x64", True)

jax_only = pytest.mark.skipif(not JAX, reason="JAX only: traces, jit, memory")

#: The XLA GPU compiler accounts for temporaries differently from the CPU one.
ON_CPU = not JAX or jax.devices()[0].platform == "cpu"

U0 = xp.asarray([1.0, 0.0])
MU = xp.asarray([1.3])
DT = 0.05


def pend(t, u, mu):
    """One explicit Euler step of a forced pendulum (``t`` may be None)."""
    force = 0.0 if t is None else 0.1 * xp.cos(t)
    return u + DT * xp.stack([u[1], -mu[0] * xp.sin(u[0]) + force])


def hand(state, n, t=None, dt=None):
    """The states after 0..n steps, by a Python loop."""
    out = [state]
    for _ in range(n):
        state = pend(t, state, MU)
        if dt is not None:
            t = t + dt
        out.append(state)
    return xp.stack(out)


@pytest.mark.parametrize("timed", [False, True])
def test_keep_last_all_and_every_k_match_a_hand_loop(timed):
    t0, dt = (xp.asarray(0.2), 0.1) if timed else (None, None)
    ref = np.asarray(hand(U0, 12, t0, dt))
    kw = {"t0": t0, "dt": dt, "n": 12, "mu": MU}
    last = rollout_steps(pend, U0, **kw)
    every = rollout_steps(pend, U0, keep="all", **kw)
    every3 = rollout_steps(pend, U0, keep=3, **kw)
    no_first = rollout_steps(pend, U0, keep="all", first=False, **kw)
    np.testing.assert_allclose(np.asarray(every), ref, rtol=1e-14, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(last), np.asarray(every)[-1])
    np.testing.assert_array_equal(np.asarray(every3), np.asarray(every)[::3])
    np.testing.assert_array_equal(np.asarray(no_first), np.asarray(every)[1:])
    if JAX:  # the compiled entry gives the same numbers
        np.testing.assert_array_equal(
            np.asarray(rollout(pend, U0, keep="all", **kw)), np.asarray(every)
        )


def test_time_without_dt_stays_at_t0():
    t0 = xp.asarray(0.7)
    got = rollout_steps(pend, U0, t0, None, 5, MU, keep="all")
    np.testing.assert_allclose(np.asarray(got), np.asarray(hand(U0, 5, t0)), rtol=1e-14)


def test_pytree_state_and_observe():
    """A (q, p) pair state, the kept part chosen by ``observe``."""

    def step(t, qp, mu):
        q, p = qp
        p = p - DT * mu[0] * xp.sin(q)
        return (q + DT * p, p)

    traj = rollout_steps(step, (U0[:1], U0[1:]), n=4, mu=MU, keep="all")
    assert traj[0].shape == (5, 1) and traj[1].shape == (5, 1)
    qs = rollout_steps(
        step, (U0[:1], U0[1:]), n=4, mu=MU, keep="all", observe=lambda s: s[0]
    )
    np.testing.assert_array_equal(np.asarray(qs), np.asarray(traj[0]))


@pytest.mark.parametrize("remat", ["step", 4, 5])
def test_remat_gives_the_same_values(remat):
    plain = rollout_steps(pend, U0, n=12, mu=MU, keep="all")
    ckpt = rollout_steps(pend, U0, n=12, mu=MU, keep="all", remat=remat)
    np.testing.assert_array_equal(np.asarray(plain), np.asarray(ckpt))
    last = rollout_steps(pend, U0, n=12, mu=MU, remat=remat)
    np.testing.assert_array_equal(np.asarray(last), np.asarray(plain)[-1])


@jax_only
@pytest.mark.parametrize("remat", ["step", 4, 5])
def test_remat_gradient_equals_the_plain_gradient(remat):
    def loss(mu, remat):
        return xp.sum(rollout(pend, U0, n=12, mu=mu, keep="all", remat=remat) ** 2)

    plain = scimba.grad(loss)(MU, None)
    ckpt = scimba.grad(loss)(MU, remat)
    np.testing.assert_allclose(np.asarray(ckpt), np.asarray(plain), rtol=1e-13)


@jax_only
def test_remat_segments_lower_the_gradient_memory():
    """64 steps of an 8-layer map of a 256-vector: segments of 8 store fewer states."""
    w = 0.1 * scimba.random.normal(scimba.random.key(0), (256, 256))

    def step(t, u, w):
        for _ in range(8):
            u = xp.tanh(w @ u)
        return u

    u0 = xp.ones(256)

    def temp_bytes(remat):
        fn = scimba.jit(
            scimba.grad(
                lambda w: xp.sum(rollout_steps(step, u0, n=64, mu=w, remat=remat))
            )
        )
        return fn.lower(w).compile().memory_analysis().temp_size_in_bytes

    plain, seg = temp_bytes(None), temp_bytes(8)
    # measured 2026-11-05 (CPU): 2.1 MB plain, 0.82 MB segments of 8, 0.17 MB
    # remat="step"; on GPU the compiler accounts 2.2 MB and 1.4 MB (ratio 0.61)
    assert seg < (0.5 if ON_CPU else 0.9) * plain, (plain, seg)


def test_dynamic_length_pads_and_masks():
    """``n_max = 10``, ``n = 6``: states 0..6 as with a static n, then the final one."""
    static = np.asarray(rollout_steps(pend, U0, n=6, mu=MU, keep="all"))
    traj, mask = rollout_steps(pend, U0, n=xp.asarray(6), mu=MU, keep="all", n_max=10)
    traj, mask = np.asarray(traj), np.asarray(mask)
    assert traj.shape == (11, 2)
    np.testing.assert_array_equal(mask, np.arange(11) <= 6)
    np.testing.assert_array_equal(traj[:7], static)
    np.testing.assert_array_equal(traj[7:], np.repeat(static[-1:], 4, axis=0))
    last = rollout_steps(pend, U0, n=xp.asarray(6), mu=MU, n_max=10)
    np.testing.assert_array_equal(np.asarray(last), static[-1])
    every2, mask2 = rollout_steps(
        pend, U0, n=xp.asarray(6), mu=MU, keep=2, n_max=10, remat=2, first=False
    )
    np.testing.assert_array_equal(np.asarray(every2)[:3], static[2::2])
    np.testing.assert_array_equal(np.asarray(mask2), [True] * 3 + [False] * 2)


@jax_only
def test_dynamic_length_gradient_equals_the_static_one():
    def loss(mu, n, n_max):
        out = rollout(pend, U0, n=n, mu=mu, n_max=n_max)
        return xp.sum(out**2)

    static = scimba.grad(loss)(MU, 7, None)
    dynamic = scimba.grad(loss)(MU, xp.asarray(7), 12)
    np.testing.assert_allclose(np.asarray(dynamic), np.asarray(static), rtol=1e-13)


TRACES = []


class Field(ScimbaPytree):
    """A pytree step with an array leaf (traced through ``rollout``)."""

    def __init__(self, k):
        self.k = k

    def __call__(self, t, u, mu):
        TRACES.append(None)  # one entry per trace
        return pend(t, u, mu * self.k)


@jax_only
def test_no_recompilation_when_values_change():
    """New dt, t0, mu, state0, step weights or traced n: no new trace."""
    field = Field(xp.asarray(1.0))
    rollout(field, U0, xp.asarray(0.0), 0.1, xp.asarray(5), MU, keep="all", n_max=8)
    traced = len(TRACES)
    for args in [
        (U0 + 1, xp.asarray(0.3), 0.2, xp.asarray(3), 2 * MU),
        (U0, xp.asarray(0.1), 0.05, xp.asarray(8), MU),
    ]:
        u, t0, dt, n, mu = args
        out, mask = rollout(field, u, t0, dt, n, mu, keep="all", n_max=8)
        assert int(np.sum(np.asarray(mask))) == int(n) + 1
    field.k = xp.asarray(2.0)
    rollout(field, U0, xp.asarray(0.0), 0.1, xp.asarray(5), MU, keep="all", n_max=8)
    assert len(TRACES) == traced
    # a static n is a new program per value
    rollout(field, U0, xp.asarray(0.0), 0.1, 5, MU, keep="all")
    assert len(TRACES) > traced


@jax_only
def test_default_path_adds_no_primitive():
    """Static n, no remat: the jaxpr of a hand-written scan, nothing more."""

    def by_hand(u0, mu):
        def body(u, _):
            u = pend(None, u, mu)
            return u, u

        _, ys = scimba.lax.scan(body, u0, None, length=7)
        return xp.concatenate([u0[None], ys])

    def engine(u0, mu):
        return rollout_steps(pend, u0, n=7, mu=mu, keep="all")

    def histogram(fn):
        eqns = jax.make_jaxpr(fn)(U0, MU).jaxpr.eqns
        out = {}
        for e in eqns:
            out[e.primitive.name] = out.get(e.primitive.name, 0) + 1
        return out

    assert histogram(engine) == histogram(by_hand)
    assert str(jax.make_jaxpr(engine)(U0, MU)) == str(jax.make_jaxpr(by_hand)(U0, MU))


def test_scan_steps_is_a_scan():
    body = lambda c, x: (c + x, 2 * c)  # noqa: E731
    carry, ys = scan_steps(body, xp.asarray(0.0), 4, xs=xp.arange(4.0))
    assert float(carry) == 6.0
    np.testing.assert_array_equal(np.asarray(ys), [0.0, 0.0, 2.0, 6.0])


def test_invalid_options_are_refused():
    with pytest.raises(ValueError):
        rollout_steps(pend, U0, n=10, mu=MU, keep=3)
    with pytest.raises(ValueError):
        rollout_steps(pend, U0, n=12, mu=MU, keep=3, remat=4)
    with pytest.raises(ValueError):
        rollout_steps(pend, U0, n=12, mu=MU, keep="first")


# ── the runtime time step of the flows (phase 1c) ──────────────────────────


def field2(u, mu):
    return xp.stack([u[1], -mu[0] * u[0]])


def _rk4_space(dt):
    flow = Rk4Flow(dim=2, vector_field=field2, dt=dt, params_dim=1)
    return FlowsApproximationSpace(state_dim=2, params_dim=1, model=flow)


@jax_only
def test_an_array_dt_never_recompiles_and_matches_the_float_dt():
    calls = []

    def counted(u, mu):
        calls.append(None)
        return field2(u, mu)

    flow = Rk4Flow(dim=2, vector_field=counted, dt=xp.asarray(0.05), params_dim=1)
    space = FlowsApproximationSpace(state_dim=2, params_dim=1, model=flow)
    space.rollout_trajectory(space, U0, MU, 20)
    traced = len(calls)
    flow.dt = xp.asarray(0.07)
    got = space.rollout_trajectory(space, U0, MU, 20)
    assert len(calls) == traced
    ref = _rk4_space(0.07)
    expected = ref.rollout_trajectory(ref, U0, MU, 20)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-14)
    # with_dt: a copy sharing the step, the same program
    other = flow.with_dt(xp.asarray(0.03))
    assert other.step is flow.step and float(flow.dt) == 0.07
    space2 = FlowsApproximationSpace(state_dim=2, params_dim=1, model=other)
    space2.rollout_trajectory(space2, U0, MU, 20)
    assert len(calls) == traced


@jax_only
def test_gradient_with_respect_to_an_array_dt():
    """d u_n / d dt by AD equals a centred finite difference."""

    def final(dt):
        flow = VerletFlowSep(
            dim=2,
            potentials_net=lambda q, p, mu: xp.stack(
                [0.5 * p[0] ** 2, mu[0] * (1 - xp.cos(q[0]))]
            ),
            dt=dt,
            params_dim=1,
        )
        space = PhaseSpaceFlowApproximationSpace(state_dim=1, params_dim=1, model=flow)
        q, p = space.rollout_trajectory(space, U0[:1], U0[1:], MU, 30)
        return q[-1, 0]

    g = scimba.grad(final)(xp.asarray(0.05))
    h = 1e-6
    fd = (final(xp.asarray(0.05 + h)) - final(xp.asarray(0.05 - h))) / (2 * h)
    np.testing.assert_allclose(float(g), float(fd), rtol=1e-6)


def test_the_training_rollout_and_the_stages_read_the_same_dt():
    """``flow.dt`` changed after construction: stages and time advance follow it.

    Before 2026-11-05 the stages kept the ``dt`` given to the constructor
    while ``t`` advanced by the new one.
    """

    def tfield(t, u, mu):
        return xp.cos(t) * xp.ones_like(u)

    def space_of(dt):
        flow = Rk4Flow(dim=1, vector_field=tfield, dt=dt, time_dependent=True)
        return FlowsApproximationSpace(
            state_dim=1, model=flow, model_type="t_u_mu", rollout=3
        )

    moved = space_of(0.1)
    moved.models[0].dt = 0.2
    fresh = space_of(0.2)
    inp = xp.asarray([0.3, 0.0])
    (rolled_moved,) = moved.create_variables()
    (rolled_fresh,) = fresh.create_variables()
    np.testing.assert_array_equal(
        np.asarray(rolled_moved(moved, inp)), np.asarray(rolled_fresh(fresh, inp))
    )
    # three RK4 steps of u' = cos t: sin(t0 + 3 dt) - sin(t0)
    assert abs(float(rolled_fresh(fresh, inp)[-1]) - (np.sin(0.9) - np.sin(0.3))) < 1e-6


def test_self_compose_last_is_the_last_of_the_trajectory():
    flow = ExplicitEulerFlow(dim=2, vector_field=field2, dt=DT, params_dim=1)
    last = flow.step.self_compose(6)(flow, U0, MU)
    traj = flow.step.self_compose_traj(6)(flow, U0, MU)
    np.testing.assert_array_equal(np.asarray(last), np.asarray(traj)[-2:])


FIELD_TRACES = []


def counted_field(u, mu):
    """``field2``, recording each trace."""
    FIELD_TRACES.append(None)
    return field2(u, mu)


def _traced_rollouts(flow):
    space = FlowsApproximationSpace(state_dim=2, params_dim=1, model=flow)
    before = len(FIELD_TRACES)
    space.rollout_trajectory(space, U0, MU, 7)
    return len(FIELD_TRACES) - before


@jax_only
def test_a_rebuilt_identical_flow_shares_its_program():
    """Same class, field, float dt and options: same treedef, no new trace.

    A different float dt or another scheme is a new program.
    """
    first = _traced_rollouts(Rk4Flow(dim=2, vector_field=counted_field, dt=0.05))
    assert first > 0
    assert _traced_rollouts(Rk4Flow(dim=2, vector_field=counted_field, dt=0.05)) == 0
    assert _traced_rollouts(Rk4Flow(dim=2, vector_field=counted_field, dt=0.06)) > 0
    euler = ExplicitEulerFlow(dim=2, vector_field=counted_field, dt=0.05)
    assert _traced_rollouts(euler) > 0
    # and the shared program gives the rebuilt flow's own numbers
    a = _rk4_space(0.05)
    b = _rk4_space(0.05)
    np.testing.assert_array_equal(
        np.asarray(a.rollout_trajectory(a, U0, MU, 9)),
        np.asarray(b.rollout_trajectory(b, U0, MU, 9)),
    )
