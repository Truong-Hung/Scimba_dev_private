"""scimba.jit: the jax.jit contract on both backends."""

import functools
from typing import NamedTuple

import jax
import numpy as np
import pytest
import torch
import torch._dynamo
from torch._dynamo.utils import counters

import scimba

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def compile_on_torch(monkeypatch):
    """These tests check compilation, off by default on torch."""
    monkeypatch.setenv("SCIMBA_TORCH_COMPILE", "all")


@pytest.fixture
def torch_backend():
    scimba.set_backend("torch")
    torch._dynamo.reset()
    counters.clear()
    yield
    scimba.set_backend("jax")


def graphs():
    return counters["stats"]["unique_graphs"]


class Config:
    """Static argument with value equality, as the aux_data objects of scimba."""

    def __init__(self, power):
        self.power = power

    def __eq__(self, other):
        return isinstance(other, Config) and other.power == self.power

    def __hash__(self):
        return hash(self.power)


def power_sum(x, config):
    out = x
    for _ in range(config.power - 1):
        out = out * x
    return scimba.xp.sum(out)


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_results_and_static_arguments(name):
    scimba.set_backend(name)
    x = scimba.xp.asarray(np.linspace(0.0, 1.0, 5))
    f = scimba.jit(power_sum, static_argnums=1)
    np.testing.assert_allclose(
        scimba.to_numpy(f(x, Config(3))), np.sum(np.linspace(0, 1, 5) ** 3)
    )
    g = scimba.jit(lambda x, n=2: scimba.xp.sum(x**n), static_argnames="n")
    np.testing.assert_allclose(
        scimba.to_numpy(g(x, n=4)), np.sum(np.linspace(0, 1, 5) ** 4)
    )
    scimba.set_backend("jax")


def test_equal_static_values_share_one_compilation_on_both_backends(torch_backend):
    traces = {"jax": 0}

    def counted(x, config):
        traces["jax"] += 1
        return power_sum(x, config)

    for name in ("jax", "torch"):
        scimba.set_backend(name)
        f = scimba.jit(counted if name == "jax" else power_sum, static_argnums=1)
        x = scimba.xp.ones(4)
        f(x, Config(2))
        f(x, Config(2))  # another object, equal by value
        if name == "jax":
            assert traces["jax"] == 1
            f(x, Config(3))
            assert traces["jax"] == 2
        else:
            assert len(f._cache) == 1 and graphs() == 1
            f(x, Config(3))
            assert len(f._cache) == 2 and graphs() == 2


def test_one_compilation_per_shape_and_none_for_new_values(torch_backend):
    f = scimba.jit(lambda x, s: scimba.xp.sum(x) * s)
    f(torch.ones(3), 2.0)
    f(torch.zeros(3), 5.0)  # same shapes, new values: no recompilation
    assert graphs() == 1
    f(torch.ones(4), 2.0)
    assert graphs() == 2


def test_pytrees_built_identically_share_one_compilation(torch_backend):
    f = scimba.jit(lambda p, x: scimba.xp.sum(p["w"] @ x + p["b"]))
    for _ in range(3):
        params = {"w": torch.randn(2, 3), "b": torch.randn(2)}
        f(params, torch.randn(3))
    assert len(f._cache) == 1 and graphs() == 1


class _State(NamedTuple):
    value: torch.Tensor
    step: float
    aux: object = None


def test_cond_returns_captured_values_numbers_and_none(torch_backend):
    """torch.cond refuses all three in a branch output; scimba.lax.cond takes them."""

    def pick(x, flag):
        a, b = _State(x * 2, 0.5), _State(x + 1, 1.5)
        return scimba.lax.cond(flag, lambda: a, lambda: b)

    f = scimba.jit(pick)
    x = torch.ones(3, dtype=torch.float64)
    for flag, value, step in ((True, 2.0, 0.5), (False, 2.0, 1.5)):
        out = f(x, torch.tensor(flag))
        assert out.aux is None and float(out.step) == step
        assert torch.equal(out.value, torch.full((3,), value, dtype=torch.float64))
    assert graphs() == 1


def test_scalar_inputs_compile_in_one_attempt(torch_backend):
    """A 0-d float64 input made dynamo restart its analysis; one object given
    twice, then two objects, made it recompile."""
    metrics = torch._dynamo.utils.compilation_time_metrics
    metrics.clear()
    f = scimba.jit(lambda x, a, b: x * a + b)
    x, w = torch.ones(3, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)
    assert torch.equal(f(x, w, w), torch.full((3,), 4.0, dtype=torch.float64))
    assert torch.equal(f(x, w, w + 1), torch.full((3,), 5.0, dtype=torch.float64))
    assert graphs() == 1 and "compile_attempt_1" not in metrics


def test_bad_static_arguments_raise(torch_backend):
    f = scimba.jit(lambda x, n: x * len(n), static_argnums=1)
    with pytest.raises(ValueError, match="hashable"):
        f(torch.ones(2), [1, 2])
    with pytest.raises(ValueError, match="tensor"):
        scimba.jit(lambda x, y: x * y, static_argnums=1)(torch.ones(2), torch.ones(2))
    with pytest.raises(TypeError, match="not a valid dynamic argument"):
        scimba.jit(lambda x, s: x)(torch.ones(2), "text")
    scimba.set_backend("jax")
    with pytest.raises(ValueError):
        scimba.jit(lambda x, n: x * len(n), static_argnums=1)(scimba.xp.ones(2), [1, 2])


def test_recompile_limit_raises_instead_of_running_eagerly(torch_backend):
    f = scimba.jit(lambda x: x * 2)
    limit = torch._dynamo.config.recompile_limit
    torch._dynamo.config.recompile_limit = 2
    try:
        with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
            for n in range(1, 6):
                f(torch.ones(n))
    finally:
        torch._dynamo.config.recompile_limit = limit


def test_decorator_forms(torch_backend):
    @scimba.jit
    def a(x):
        return x + 1

    @scimba.jit(static_argnames="n")
    def b(x, n):
        return x * n

    c = functools.partial(scimba.jit, static_argnums=1)(lambda x, n: x - n)
    x = torch.ones(2)
    assert a(x).tolist() == [2.0, 2.0]
    assert b(x, n=3).tolist() == [3.0, 3.0]
    assert c(x, 1).tolist() == [0.0, 0.0]


def test_nested_jit_runs_inline(torch_backend):
    inner = scimba.jit(lambda x: scimba.xp.sin(x))
    outer = scimba.jit(lambda x: inner(x) * 2)
    outer(torch.ones(3))
    assert graphs() == 1 and len(inner._cache) == 0


def test_jit_under_vmap_and_grad_runs_inline(torch_backend):
    f = scimba.jit(lambda x: scimba.xp.sum(scimba.xp.sin(x) * x))
    xs = torch.randn(4, 3)
    v = scimba.vmap(f)(xs)
    g = scimba.grad(f)(xs[0])
    np.testing.assert_allclose(
        v.cpu().numpy(), np.sum(np.sin(xs.cpu().numpy()) * xs.cpu().numpy(), axis=1)
    )
    np.testing.assert_allclose(
        g.cpu().numpy(), (torch.sin(xs[0]) + xs[0] * torch.cos(xs[0])).cpu().numpy()
    )


def test_a_tensor_cached_under_grad_is_read_by_a_compiled_function(torch_backend):
    """A constant made under ``grad`` and cached outlives it as a dead wrapper
    without storage: eager torch reads it, an inductor graph raised "Cannot
    access data pointer of Tensor that doesn't have storage" (a FEM assembly
    plan prepared inside a Krylov matvec's linearization, then compiled)."""
    cache = {}

    def f(x):
        cache["c"] = scimba.xp.ones(3) * 2.0
        return scimba.xp.sum(x * cache["c"])

    scimba.grad(f)(torch.ones(3))
    assert torch._C._functorch.is_functorch_wrapped_tensor(cache["c"])
    out = scimba.jit(lambda c: c * 3.0)(cache["c"])
    np.testing.assert_allclose(out.cpu().numpy(), np.full(3, 6.0))


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_outside_traces(name):
    """False under vmap and grad, True outside (``trace_state_clean`` on JAX)."""
    scimba.set_backend(name)
    seen = []

    def probe(x):
        seen.append(scimba.outside_traces())
        return scimba.xp.sum(x)

    x = scimba.xp.ones(3)
    probe(x)
    scimba.vmap(probe)(scimba.xp.ones((2, 3)))
    scimba.grad(probe)(x)
    assert seen == [True, False, False]
    scimba.set_backend("jax")


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_jit_of_transformations(name):
    """The PINN path in one graph: Laplacian by scimba.hessian, then its gradient."""
    scimba.set_backend(name)
    rng = np.random.default_rng(0)
    params = {
        "w1": scimba.xp.asarray(rng.standard_normal((8, 2))),
        "w2": scimba.xp.asarray(rng.standard_normal(8)),
    }
    pts = scimba.xp.asarray(rng.standard_normal((6, 2)))

    def u(p, x):
        return scimba.xp.dot(p["w2"], scimba.xp.tanh(p["w1"] @ x))

    def loss(p, x):
        lap = scimba.vmap(
            lambda y: scimba.xp.trace(scimba.hessian(lambda z: u(p, z))(y))
        )(x)
        return scimba.xp.mean(lap**2)

    value, grads = scimba.jit(scimba.value_and_grad(loss))(params, pts)
    ref_value, ref_grads = scimba.value_and_grad(loss)(params, pts)
    np.testing.assert_allclose(
        scimba.to_numpy(value), scimba.to_numpy(ref_value), rtol=1e-12
    )
    for k in grads:
        np.testing.assert_allclose(
            scimba.to_numpy(grads[k]), scimba.to_numpy(ref_grads[k]), rtol=1e-10
        )
    scimba.set_backend("jax")


def test_disable_jit(torch_backend):
    f = scimba.jit(lambda x: x * 3)
    with scimba.disable_jit():
        assert f(torch.ones(2)).tolist() == [3.0, 3.0]
    assert len(f._cache) == 0 and graphs() == 0


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_is_tracing_and_numpy_conversion(name):
    scimba.set_backend(name)
    seen = []

    def probe(x):
        seen.append(scimba.is_tracing(x))
        return scimba.xp.sum(x)

    x = scimba.xp.ones(3)
    probe(x)
    scimba.vmap(probe)(scimba.xp.ones((2, 3)))
    scimba.grad(probe)(x)
    assert seen == [False, True, True]
    out = scimba.device_get({"a": x, "n": 2})
    assert isinstance(out["a"], np.ndarray) and out["n"] == 2
    assert isinstance(scimba.to_numpy(x), np.ndarray)
    assert scimba.block_until_ready(x) is x
    scimba.set_backend("jax")


def test_static_argname_passed_by_position(both):
    """As jax.jit: an argument named in static_argnames may come positionally."""

    def scaled(x, op):
        return op(x)

    x = np.linspace(0.0, 1.0, 5)
    out = both(lambda x: scimba.jit(scaled, static_argnames="op")(x, scimba.xp.sin), x)
    np.testing.assert_allclose(out, np.sin(x))


def test_torch_compile_modes(monkeypatch):
    """off: nothing compiles; on: only the marked sites; read at each call."""
    from scimba._backends import _torch as backend

    monkeypatch.delenv("SCIMBA_TORCH_COMPILE", raising=False)
    monkeypatch.setattr(backend, "_torch_compile_mode", None)
    scimba.set_backend("torch")
    try:
        torch._dynamo.reset()
        counters.clear()

        def doubled(x):
            return 2 * x + 1

        def tripled(x):
            return 3 * x

        site, plain = scimba.torch_compile_site(doubled), scimba.jit(tripled)
        x = torch.ones(3)
        assert scimba.get_torch_compile() == "off" and plain is tripled
        site(x)
        assert len(site._cache) == 0  # off: eager
        scimba.set_torch_compile("on")
        assert torch.equal(site(x), doubled(x)) and len(site._cache) == 1
        plain(x)
        assert counters["stats"]["unique_graphs"] == 1  # only the site
        scimba.set_torch_compile("off")
        site(x)
        assert counters["stats"]["unique_graphs"] == 1
        with pytest.raises(ValueError):
            scimba.set_torch_compile("yes")
    finally:
        scimba.set_backend("jax")


def test_jax_ignores_the_torch_compile_mode():
    def f(x):
        return x + 1

    scimba.set_backend("jax")
    assert scimba.torch_compile_site(f) is f
    scimba.set_torch_compile("on")
    assert scimba.get_torch_compile() == "on"
    scimba.set_torch_compile("off")


def test_torch_does_not_compile_by_default(monkeypatch):
    monkeypatch.delenv("SCIMBA_TORCH_COMPILE", raising=False)
    scimba.set_backend("torch")
    try:

        def f(x):
            return x + 1

        assert scimba.jit(f) is f
        assert scimba.jit(static_argnames="n")(f) is f
        assert scimba.jit(f, torch_compile=True) is not f
    finally:
        scimba.set_backend("jax")
