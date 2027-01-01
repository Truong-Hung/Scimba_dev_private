"""Loop bodies compiled once by torch (modes "on" / "all"), against eager and JAX."""

import functools
import warnings

import numpy as np
import pytest
import torch
import torch._dynamo
from torch._dynamo.utils import counters

import scimba
from scimba._backends import _torch
from scimba_jax.utils.scimba_pytree import ScimbaPytree

rng = np.random.default_rng(3)
M = rng.standard_normal((12, 3))
Q0 = np.array([0.5, 1.0, 1.5, 2.0])


@pytest.fixture
def compiled(monkeypatch):
    """Torch in mode "on", every loop body worth compiling, empty caches."""
    monkeypatch.setattr(_torch, "LOOP_COMPILE_SECONDS", 0.0)
    monkeypatch.setattr(_torch, "LOOP_COMPILE_STEPS", 0)
    monkeypatch.setattr(_torch, "_loop_stats", {})
    monkeypatch.setattr(_torch, "_loop_compile_cost", {})
    monkeypatch.setattr(_torch, "_loop_failed", set())
    monkeypatch.setattr(_torch, "_loop_breaks", set())
    # compiled in pieces: no timing against eager (tiny bodies)
    monkeypatch.setattr(_torch, "_TIMED_CALLS", 10**9)
    monkeypatch.setattr(_torch, "_loop_entries", {})
    torch._dynamo.reset()
    counters.clear()
    scimba.set_backend("torch")
    scimba.set_torch_compile("on")
    yield
    torch._dynamo.reset()


def eager(case, *args):
    """``case`` on eager torch (mode "off"), as numpy."""
    scimba.set_torch_compile("off")
    try:
        return scimba.tree.map(scimba.to_numpy, case(*args))
    finally:
        scimba.set_torch_compile("on")


def assert_trees_close(a, b, rtol):
    scimba.tree.map(lambda u, v: np.testing.assert_allclose(u, v, rtol), a, b)


def as_numpy(tree):
    return scimba.tree.map(scimba.to_numpy, tree)


def step(carry, x):
    """A body with a pytree carry, a Python float and a scanned row."""
    w, count = carry["w"], carry["count"]
    w = w - 0.1 * scimba.xp.tanh(w + x)
    return {"w": w, "count": count + 1}, (scimba.xp.sum(w**2), None)


def run_scan(m, reverse=False):
    init = {"w": scimba.xp.zeros(3), "count": 0}
    return scimba.scan(step, init, m, reverse=reverse)


def test_scan_body_compiled_matches_eager_and_jax(compiled):
    m = scimba.xp.asarray(M)
    for reverse in (False, True):
        out = as_numpy(run_scan(m, reverse))
        ref = eager(run_scan, m, reverse)
        scimba.tree.map(lambda a, b: np.testing.assert_allclose(a, b, 1e-14), out, ref)
    assert len(_torch._loop_entries) == 1  # the body compiled, once
    scimba.set_backend("jax")
    jax_out = as_numpy(run_scan(scimba.xp.asarray(M)))
    scimba.set_backend("torch")
    out = as_numpy(run_scan(m))
    np.testing.assert_allclose(out[0]["w"], jax_out[0]["w"], 1e-13)
    np.testing.assert_allclose(out[1][0], jax_out[1][0], 1e-13)


def test_fresh_closures_do_not_recompile(compiled):
    """A body rebuilt at every call (new closure, new captured values): one graph."""

    def integrate(a, dt):
        def body(c, _):
            return c + dt * a * c, c

        return scimba.scan(body, scimba.xp.ones(2), None, length=10)

    for k in range(4):
        a = scimba.xp.asarray([0.1 * k, -0.2])
        out = as_numpy(integrate(a, 0.01))
        ref = eager(integrate, a, 0.01)
        np.testing.assert_allclose(out[1], ref[1], 1e-15)
    assert counters["stats"]["unique_graphs"] == 1


def test_scan_body_compiled_under_vmap(compiled):
    """vmap around the loop: the compiled body vmaps itself, as JAX batches a scan."""

    def flow(q0, m):
        def body(c, x):
            q, p = c
            p = p - 0.05 * scimba.xp.sin(q) + 0.0 * x[0]
            return (q + 0.05 * p, p), q * p

        return scimba.scan(body, (q0, 0.0 * q0), m)

    q0, m = scimba.xp.asarray(Q0), scimba.xp.asarray(M)
    case = scimba.vmap(flow, in_axes=(0, None))
    out = as_numpy(case(q0, m))
    ref = eager(case, q0, m)
    scimba.tree.map(lambda a, b: np.testing.assert_allclose(a, b, 1e-14), out, ref)
    assert out[1].shape == (4, 12)
    assert len(_torch._loop_entries) == 1


def test_fori_and_while_bodies_compiled(compiled):
    def fori(x):
        return scimba.fori_loop(0, 30, lambda i, v: 0.5 * (v + x / v) + 0.0 * i, x)

    def while_(x):
        return scimba.while_loop(
            lambda s: s[1] < 25, lambda s: (0.5 * (s[0] + x / s[0]), s[1] + 1), (x, 0)
        )

    x = scimba.xp.asarray([2.0, 9.0])
    np.testing.assert_allclose(as_numpy(fori(x)), np.sqrt([2.0, 9.0]), 1e-15)
    out, ref = as_numpy(while_(x)), eager(while_, x)
    np.testing.assert_allclose(out[0], ref[0], 1e-15)
    assert int(out[1]) == int(ref[1]) == 25
    assert len(_torch._loop_entries) == 2


def test_loops_nested_in_a_compiled_body(compiled):
    """A fori_loop (Newton) inside a scan body: unrolled in the body's graph."""

    def newton_steps(q0):
        def body(q, _):
            def newton(i, v):
                return v - (v * v - q - 1.0) / (2.0 * v)

            return scimba.fori_loop(0, 6, newton, q + 1.0), q

        return scimba.scan(body, q0, None, length=7)

    q0 = scimba.xp.asarray(Q0)
    case = scimba.vmap(newton_steps)
    out, ref = as_numpy(case(q0)), eager(case, q0)
    scimba.tree.map(lambda a, b: np.testing.assert_allclose(a, b, 1e-14), out, ref)
    assert counters["stats"]["unique_graphs"] == 1


def test_body_with_a_graph_break_compiles_in_pieces(compiled):
    def body(c, _):
        c = 0.5 * c
        torch._dynamo.graph_break()
        return c + 1.0, c

    def case(x):
        return scimba.scan(body, x, None, length=8)

    x = scimba.xp.asarray([1.0, 2.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = as_numpy(case(x))
    assert not [w for w in caught if "runs eagerly" in str(w.message)]
    scimba.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, 0), out, eager(case, x)
    )
    assert [k[0] for k in _torch._loop_breaks] == [body.__code__]
    assert not _torch._loop_failed


def test_body_failing_in_both_modes_falls_back_once(compiled, monkeypatch):
    def failing_backend(graph, example_inputs):
        raise RuntimeError("no code generated")

    monkeypatch.setattr(_torch, "COMPILE_BACKEND", failing_backend)

    def body(c, _):
        return 0.5 * c, c

    def case(x):
        return scimba.scan(body, x, None, length=8)

    x = scimba.xp.asarray([1.0, 2.0])
    with pytest.warns(UserWarning, match="runs eagerly on torch"):
        out = as_numpy(case(x))
    np.testing.assert_allclose(out[1], eager(case, x)[1], 0)
    assert [k[0] for k in _torch._loop_failed] == [body.__code__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no second attempt, no second warning
        np.testing.assert_allclose(as_numpy(case(x))[0], out[0], 0)


def test_gradient_through_a_compiled_body(compiled):
    """torch autograd through the compiled iterations, and torch.func.grad (eager)."""

    def loss(w):
        xs = scimba.xp.linspace(0.0, 1.0, 9)
        _, ys = scimba.scan(lambda c, x: (c * scimba.xp.cos(x), c), w, xs)
        return scimba.xp.sum(ys**2)

    w = scimba.xp.asarray([0.3, 0.7])
    g_func = as_numpy(scimba.grad(loss)(w))
    ref = eager(scimba.grad(loss), w)
    np.testing.assert_allclose(g_func, ref, 1e-14)
    leaf = w.clone().requires_grad_()
    loss(leaf).backward()
    np.testing.assert_allclose(leaf.grad.cpu().detach().numpy(), ref, 1e-14)
    assert len(_torch._loop_entries) == 1  # the autograd case compiled


def test_scan_tqdm_bar_completes(compiled):
    pytest.importorskip("tqdm")
    body = scimba.scan_tqdm(10)(lambda c, x: (c + x, c))
    _, ys = scimba.scan(body, scimba.xp.zeros(3), scimba.xp.asarray(M[:10]))
    np.testing.assert_allclose(as_numpy(ys)[-1], M[:9].sum(0), 1e-14)
    assert len(_torch._loop_entries) == 1


def test_one_wrapper_around_two_bodies_keeps_two_keys(compiled):
    """A wrapper lambda shared by two bodies: two compile keys, two statistics."""

    def wrapped(advance, x):
        return scimba.scan(lambda c, _: advance(c), x, None, length=5)

    def halve(c):
        return 0.5 * c, c

    class Doubler:
        def __call__(self, c):
            return 2.0 * c, c

    def double(c):
        return Doubler()(c)

    x = scimba.xp.asarray([1.0, 3.0])
    np.testing.assert_allclose(
        as_numpy(wrapped(halve, x)[0]), x.cpu().detach().numpy() / 32
    )
    np.testing.assert_allclose(
        as_numpy(wrapped(double, x)[0]), x.cpu().detach().numpy() * 32
    )
    assert len(_torch._loop_stats) == len(_torch._loop_entries) == 2


def test_eager_mode_and_short_loops_do_not_compile(compiled, monkeypatch):
    scimba.set_torch_compile("off")
    run_scan(scimba.xp.asarray(M))
    assert not _torch._loop_entries and not _torch._loop_stats
    scimba.set_torch_compile("on")
    monkeypatch.setattr(_torch, "LOOP_COMPILE_SECONDS", 1e3)
    run_scan(scimba.xp.asarray(M))
    assert not _torch._loop_entries  # not worth a compilation
    ((key, (iterations, _)),) = _torch._loop_stats.items()
    assert key[0] is step.__code__ and iterations == M.shape[0]


class _Weights(ScimbaPytree):
    """A pytree with a tensor child and a size read from a numpy table."""

    def __init__(self, w, table):
        self.w = w
        self.table = table

    @property
    @scimba.static_value
    def n(self):
        return int(np.prod(self.table))


def _advance(weights, c, x):
    # a size from static data: a data-dependent integer if traced through numpy
    return c + x * scimba.xp.sum(scimba.xp.ones(weights.n)) * weights.w[0], c


def test_partial_body_takes_its_pytree_as_an_argument(compiled, monkeypatch):
    """partial(f, pytree): the pytree goes in as scimba.jit takes an argument."""
    monkeypatch.setenv("SCIMBA_TORCH_STRICT_JIT", "1")

    def case(w):
        weights = _Weights(w, np.array([2, 3]))
        return scimba.scan(functools.partial(_advance, weights), w[1:], xs)

    xs = scimba.xp.asarray(M[:, :1])
    for w in ([0.5, 1.0], [-0.25, 2.0]):  # a new object of the same structure
        w = scimba.xp.asarray(w)
        out = as_numpy(case(w))
        scimba.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, 1e-14), out, eager(case, w)
        )
    assert len(_torch._loop_entries) == 1
    assert counters["stats"]["unique_graphs"] == 1


class _Box:
    def __init__(self, value):
        self.value = value


def test_writes_after_a_control_flow_operator_are_kept(compiled, monkeypatch):
    """torch 2.14.1 lost them (see _restore_hop_side_effects_in_place)."""
    monkeypatch.setenv("SCIMBA_TORCH_STRICT_JIT", "1")

    def body(c, _):
        box = _Box(c)
        bumped = scimba.lax.cond(
            scimba.xp.sum(c) > 0, lambda v: v + 1.0, lambda v: v - 1.0, c
        )
        box.value = 0.5 * bumped
        return box.value, c

    def case(x):
        return scimba.scan(body, x, None, length=6)

    x = scimba.xp.asarray([1.0, 2.0])
    out = as_numpy(case(x))
    scimba.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, 0), out, eager(case, x)
    )
    assert len(_torch._loop_entries) == 1


_DEPTH = [0]


def test_loop_with_side_effects_in_its_body_compiles_in_pieces(compiled):
    """A while_loop whose body writes Python state: run by Python between graphs."""

    def halve(v):
        _DEPTH[0] += 1  # a context entered and left in the loop body
        try:
            return 0.5 * v
        finally:
            _DEPTH[0] -= 1

    def body(c, _):
        v = scimba.lax.while_loop(lambda v: scimba.xp.max(v) > 0.1, halve, 3.0 * c)
        return v + c, v

    def case(x):
        return scimba.scan(body, x, None, length=6)

    x = scimba.xp.asarray([1.0, 2.0])
    out = as_numpy(case(x))
    scimba.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, 0), out, eager(case, x)
    )
    assert [k[0] for k in _torch._loop_breaks] == [body.__code__]
    assert not _torch._loop_failed and _DEPTH[0] == 0


def test_the_measured_compile_cost_decides_later_loops(monkeypatch):
    """A body's measured compile cost replaces the assumed one; a body already
    compiled always reuses its program."""
    monkeypatch.setattr(_torch, "_loop_stats", {})
    monkeypatch.setattr(_torch, "_loop_entries", {})
    monkeypatch.setattr(_torch, "_loop_breaks", set())
    monkeypatch.setattr(_torch, "_loop_compile_cost", {"body": 10.0})
    # assumed cost 1 s + 2000 x 1 ms = 3 s; measured 10 s
    assert not _torch._loop_pays("body", 1e-3, 5000)
    assert _torch._loop_pays("body", 1e-3, 10000)
    assert _torch._loop_pays("other", 1e-3, 3000)
    assert not _torch._loop_pays("other", 1e-3, 2500)
    monkeypatch.setattr(_torch, "_loop_entries", {("body", None): object()})
    assert _torch._loop_pays("body", 1e-3, 1)
