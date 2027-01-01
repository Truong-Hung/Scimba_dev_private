# ruff: noqa: D102, D103, E501
"""Cases C1-C3 and C5 of the time-operator benchmarks (see ``common`` for the metrics).

Each case is ``variants(size) -> [names]`` and ``run(variant, size) -> dict``;
``size`` is ``tiny`` (harness check, seconds) or ``full`` (the plan's sizes).
The code measured is the CURRENT API, untouched: this file is the "before".
"""

from __future__ import annotations

import importlib.util
import time
from functools import partial

import jax
import jax.numpy as jnp
from common import (
    ROOT,
    block,
    counting,
    measure,
    primitive_histogram,
    time_calls,
)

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
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)

DT = 0.05


# ── C1. FNO in Rk4Flow vs hand-written RK4 scan ─────────────────────────────


class FieldFromFNO(ScimbaPytree):
    """Adapter: flat state -> FNO on the grid -> flat field (``F(u, mu)``)."""

    def __init__(self, fno, n):
        self.fno = fno
        self.n = n

    def __call__(self, u, mu):
        return self.fno(u.reshape(self.n, self.n, 1)).reshape(-1)


def _c1_fno(size):
    from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
    from scimba_jax.neural_operator.data_for_no.grid_data import GridData
    from scimba_jax.neural_operator.discrete_no.grid_based.fno import FNO

    n, modes, hidden, blocks = (64, 12, 32, 4) if size == "full" else (16, 4, 8, 2)
    grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (n, n))
    fno = FNO(
        grid,
        1,
        1,
        scimba.random.key(0),
        n_modes=modes,
        hidden_channels=hidden,
        n_blocks=blocks,
        use_coordinates=True,
    )
    return fno, n


def _c1_variants(size):
    sizes = [
        ("fwd", 10, 1),
        ("fwd", 100, 1),
        ("fwd", 10, 8),
        ("grad", 10, 1),
        ("grad", 10, 8),
        ("grad", 100, 1),
        ("gradremat", 100, 1),
    ]
    if size == "tiny":
        sizes = [("fwd", 3, 1), ("fwd", 3, 2), ("grad", 3, 1), ("gradremat", 6, 1)]
    names = [
        f"{impl}_{kind}_n{n}_b{b}"
        for kind, n, b in sizes
        for impl in ("api", "hand")
        if not (impl == "api" and kind == "gradremat")
    ]
    return names + ["fno_alone_fwd", "fno_alone_vjp"]


def _c1_run(variant, size):
    fno, n = _c1_fno(size)
    dim = n * n
    field_of = lambda f: FieldFromFNO(f, n)  # noqa: E731
    mu = jnp.zeros((0,))
    key = scimba.random.key(1)

    def api_traj(f, u0, steps):
        flow = Rk4Flow(
            dim=dim, vector_field=field_of(f), dt=DT, time_dependent=False, params_dim=0
        )
        space = FlowsApproximationSpace(
            state_dim=dim, model=flow, model_type="u_mu", rollout=1
        )
        return space.rollout_trajectory(space, u0, mu, steps)

    def hand_traj(f, u0, steps, remat=False):
        F = field_of(f)

        def step(u):
            k1 = F(u, mu)
            k2 = F(u + DT / 2 * k1, mu)
            k3 = F(u + DT / 2 * k2, mu)
            k4 = F(u + DT * k3, mu)
            return u + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        if remat:
            step = jax.checkpoint(step)

        def body(u, _):
            u = step(u)
            return u, u

        _, outs = jax.lax.scan(body, u0, None, steps)
        return jnp.concatenate([u0[None], outs])

    if variant.startswith("fno_alone"):
        u = jax.random.normal(key, (n, n, 1))
        if variant.endswith("fwd"):
            fn = lambda f, u: f(u)  # noqa: E731
        else:
            fn = lambda f, u: jax.vjp(lambda f: f(u), f)[1](jnp.ones((n, n, 1)))  # noqa: E731
        return measure(jax.jit(fn), (fno, u), steps=1)

    impl, kind, nn_, b_ = variant.split("_")
    steps, batch = int(nn_[1:]), int(b_[1:])
    traj = api_traj if impl == "api" else partial(hand_traj, remat=kind == "gradremat")
    u0 = 0.1 * jax.random.normal(key, (batch, dim))
    target = jax.random.normal(scimba.random.key(2), (batch, steps + 1, dim))

    def forward(f, u0):
        return (
            jax.vmap(lambda u: traj(f, u, steps))(u0)
            if batch > 1
            else traj(f, u0[0], steps)[None]
        )

    if kind == "fwd":
        fn = forward
    else:
        fn = jax.grad(lambda f, u0: jnp.mean((forward(f, u0) - target) ** 2))
    fn = jax.jit(fn)  # both implementations measured under the same outer jit
    result = measure(fn, (fno, u0), steps=steps * batch, memory_fn=fn)
    if impl == "api" and kind == "fwd" and batch == 1 and size == "tiny":
        result["note"] = "tiny size: harness check only"
    return result


# ── C2. one small ODE ───────────────────────────────────────────────────────


def _pend(u, mu):
    return jnp.array([u[1], -mu[0] * u[0] - mu[0] * 0.012 * u[0] ** 2])


def _potentials(q, p, mu):
    return jnp.array(
        [0.5 * p[0] ** 2, 0.5 * mu[0] * q[0] ** 2 + 0.012 * mu[0] * q[0] ** 3 / 3]
    )


def _flow_space(kind, dt=DT):
    """(space, call) with ``call(space, u0, mu, n) -> (n + 1, 2)``."""
    if kind in ("rk4", "euler"):
        cls = Rk4Flow if kind == "rk4" else ExplicitEulerFlow
        flow = cls(dim=2, vector_field=_pend, dt=dt, time_dependent=False, params_dim=1)
        space = FlowsApproximationSpace(
            state_dim=2, params_dim=1, model=flow, model_type="u_mu", rollout=1
        )
        return space, lambda sp, u0, mu, n: sp.rollout_trajectory(sp, u0, mu, n)
    flow = VerletFlowSep(
        dim=2, potentials_net=_potentials, dt=dt, time_dependent=False, params_dim=1
    )
    space = PhaseSpaceFlowApproximationSpace(
        state_dim=1, params_dim=1, model=flow, model_type="q_p_mu", rollout=1
    )
    return space, lambda sp, u0, mu, n: _phase_space_call(sp, u0, mu, n=int(n))


@partial(jax.jit, static_argnames=("n",))
def _phase_space_call(sp, u0, mu, n):
    """Split ``u0`` into (q, p), roll out, merge back: one program (2026-11-05).

    The split and the merge ran eagerly before: two extra compilations at the
    first call (``dynamic_slice``, ``concatenate``) and one per new ``n``.
    """
    q, p = sp.rollout_trajectory(sp, u0[:1], u0[1:], mu, n)
    return jnp.concatenate([q, p], -1)


def _hand_scan(kind, n, cond=False):
    """Hand-written jit(scan) of the same pendulum (RK4 or Euler), optional lax.cond."""

    def step(u, mu):
        if kind == "euler":
            return u + DT * _pend(u, mu)
        k1 = _pend(u, mu)
        k2 = _pend(u + DT / 2 * k1, mu)
        k3 = _pend(u + DT / 2 * k2, mu)
        k4 = _pend(u + DT * k3, mu)
        return u + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    @jax.jit
    def run(u0, mu, n_dyn=None):
        def body(u, k):
            if cond:
                u = jax.lax.cond(k < n_dyn, step, lambda u, mu: u, u, mu)
            else:
                u = step(u, mu)
            return u, u

        _, outs = jax.lax.scan(body, u0, jnp.arange(n))
        return jnp.concatenate([u0[None], outs])

    return run


def _c2_variants(size):
    ns = (100, 1000, 10000) if size == "full" else (20, 100)
    v = [f"{k}_n{n}" for k in ("rk4", "euler", "verlet") for n in ns]
    v += [f"hand_{k}_n{n}" for k in ("rk4", "euler") for n in ns]
    v += [f"handcond_{k}_n{ns[-1]}" for k in ("rk4", "euler")]
    v += ["call_overhead_rk4_n1", "phases_rk4", "phases_verlet", "jaxpr_histograms"]
    return v


def _c2_phases(kind):
    u0 = jnp.array([1.0, 0.0])
    u1 = jnp.array([1.1, 0.0])
    mu = jnp.array([1.0])
    mu2 = jnp.array([2.0])
    out = {}
    with counting() as c:
        space, call = _flow_space(kind)
        for phase, make in [
            ("cold", lambda: call(space, u0, mu, 50)),
            ("warm_same", lambda: call(space, u1, mu, 50)),
            ("mu_change", lambda: call(space, u0, mu2, 50)),
            ("n_change", lambda: call(space, u0, mu, 51)),
            ("rebuild_same_flow", lambda: call(_flow_space(kind)[0], u0, mu, 50)),
            ("dt_change", lambda: call(_flow_space(kind, dt=0.07)[0], u0, mu, 50)),
        ]:
            c.phase = phase
            block(make())
        out = dict(c.counts)
    return {"compiles": out}


def _c2_run(variant, size):
    u0 = jnp.array([1.0, 0.0])
    mu = jnp.array([1.0])
    if variant == "jaxpr_histograms":
        return {"histograms": _c2_histograms(size)}
    if variant.startswith("phases_"):
        return _c2_phases(variant.split("_")[1])
    if variant == "call_overhead_rk4_n1":
        space, call = _flow_space("rk4")
        block(call(space, u0, mu, 1))
        reps = 2000 if size == "full" else 50
        t = time_calls(lambda: call(space, u0, mu, 1), (), reps)
        t.sort()
        return {
            "python_call_n1_us_median": 1e6 * t[len(t) // 2],
            "python_call_n1_us_min": 1e6 * t[0],
        }
    head, *rest = variant.split("_")
    if head in ("hand", "handcond"):
        kind, n = rest[0], int(rest[1][1:])
        f = _hand_scan(kind, n, cond=head == "handcond")
        n_dyn = jnp.asarray(n)  # traced: the cond is a real conditional
        return measure(f, (u0, mu, n_dyn), steps=n, memory_fn=f)
    kind, n = head, int(rest[0][1:])
    space, call = _flow_space(kind)
    fn = lambda u0, mu: call(space, u0, mu, n)  # noqa: E731
    return measure(fn, (u0, mu), steps=n, memory_fn=fn)


def _c2_histograms(size):
    """Primitive histograms of the small-ODE rollouts: the 'same jaxpr' reference."""
    u0 = jnp.array([1.0, 0.0])
    mu = jnp.array([1.0])
    out = {}
    for kind in ("rk4", "euler", "verlet"):
        space, call = _flow_space(kind)
        out[f"rollout_{kind}_n50"] = primitive_histogram(
            lambda u, m: call(space, u, m, 50), u0, mu
        )
        out[f"vmap_rollout_{kind}_n50_b4"] = primitive_histogram(
            lambda u, m: jax.vmap(lambda a: call(space, a, m, 50))(u),
            jnp.tile(u0, (4, 1)),
            mu,
        )
    out["hand_rk4_n50"] = primitive_histogram(
        _hand_scan("rk4", 50), u0, mu, jnp.asarray(50)
    )
    return out


# ── C3. batches of small ODEs ───────────────────────────────────────────────


def _c3_variants(size):
    bs = (10_000, 100_000) if size == "full" else (100, 200)
    return [f"{k}_b{b}" for k in ("rk4", "verlet") for b in bs] + [f"gradmlp_b{bs[0]}"]


def _c3_run(variant, size):
    kind, b_ = variant.split("_")
    batch = int(b_[1:])
    n = 100 if size == "full" else 10
    key = scimba.random.key(3)
    q0 = 1.0 + 2.0 * jax.random.uniform(key, (batch,))
    p0 = jnp.zeros(batch)
    mu = jnp.array([1.0])
    if kind == "gradmlp":
        return _c3_grad(batch, n, q0, p0)
    space, call = _flow_space(kind)
    fn = lambda q, p: jax.vmap(lambda a, b: call(space, jnp.stack([a, b]), mu, n))(q, p)  # noqa: E731
    return measure(fn, (q0, p0), steps=n, per=batch, memory_fn=fn)


def _c3_grad(batch, n, q0, p0):
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        ApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.networks.mlp import MLP

    net = MLP(in_size=3, out_size=2, hidden_sizes=[21, 21], key=scimba.random.key(0))
    inner = ApproximationSpace(
        dims={"u": 2, "mu": 1}, list_models=[(net, "vec", 2)], model_type="u_mu"
    )
    flow = ExplicitEulerFlow(
        dim=2, vector_field=inner, dt=0.02, time_dependent=False, params_dim=1
    )
    space = FlowsApproximationSpace(
        state_dim=2, params_dim=1, model=flow, model_type="u_mu", rollout=1
    )
    mu = jnp.array([1.0])
    target = jnp.zeros((batch, 2))

    def loss(sp, q, p):
        traj = jax.vmap(
            lambda a, b: sp.rollout_trajectory(sp, jnp.stack([a, b]), mu, n)
        )(q, p)
        return jnp.mean((traj[:, -1] - target) ** 2)

    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
        auto_combine,
        auto_partition,
    )

    params, frozen = auto_partition(space)
    fn = jax.jit(jax.grad(lambda pr, q, p: loss(auto_combine(pr, frozen), q, p)))
    return measure(fn, (params, q0, p0), steps=n, per=batch, memory_fn=fn)


# ── C5. the fine-tuning pendulum flow ───────────────────────────────────────


def _c5_variants(size):
    return ["pretrain_and_finetune"]


def _c5_run(variant, size):
    path = ROOT / "tests/test_jax/nonlinear_approximation/fine_tuning/test_ode_flow.py"
    spec = importlib.util.spec_from_file_location("_ode_flow_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        ApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.fine_tuning import fine_tune
    from scimba_jax.nonlinear_approximation.networks.mlp import MLP

    e_pre, e_ft = (300, 40) if size == "full" else (5, 3)
    key = scimba.random.key(0)
    k_net, k_a, k_b, k_t, key = scimba.random.split(key, 5)
    net = MLP(in_size=3, out_size=2, hidden_sizes=[21, 21], key=k_net)
    inner = ApproximationSpace(
        dims={"u": 2, "mu": 1}, list_models=[(net, "vec", 2)], model_type="u_mu"
    )
    flow = ExplicitEulerFlow(
        dim=2, vector_field=inner, dt=m.DT, time_dependent=False, params_dim=1
    )
    space = m._space(flow, m.N_RO_PRE)
    out = {"epochs": [e_pre, e_ft]}
    with counting() as c:
        c.phase = "pretrain_project"
        proj0 = m._projector(
            space, m._data(k_a, 60, 60, m.N_RO_PRE, m.REGIME_A), m.N_RO_PRE
        )
        t0 = time.perf_counter()
        key, pre = proj0.project(key, space, 150, e_pre)
        out["pretrain_s"] = time.perf_counter() - t0
        out["pretrain_final_loss"] = float(pre.best_loss["total"])
        c.phase = "finetune_project"
        data_b = m._data(k_b, 60, 60, m.N_RO_FT, m.REGIME_B)
        base = m._space(pre.space.models[0], m.N_RO_FT)
        ft = fine_tune(base, "pissa", r=m.RANK)
        proj = m._projector(ft, data_b, m.N_RO_FT)
        t0 = time.perf_counter()
        _, proj = proj.project(scimba.random.key(5), ft, e_ft, 300)
        out["finetune_s"] = time.perf_counter() - t0
        out["finetune_final_loss"] = float(proj.best_loss["total"])
        c.phase = "finetune_project_again"
        proj2 = m._projector(ft, data_b, m.N_RO_FT)
        t0 = time.perf_counter()
        proj2.project(scimba.random.key(6), ft, e_ft, 300)
        out["finetune_again_s"] = time.perf_counter() - t0
    out["compiles"] = dict(c.counts)
    return out


CASES = {
    "c1": (_c1_variants, _c1_run),
    "c2": (_c2_variants, _c2_run),
    "c3": (_c3_variants, _c3_run),
    "c5": (_c5_variants, _c5_run),
}
