"""Control flow written once with scimba, run on JAX and torch."""

import numpy as np
import pytest
import torch
import torch._dynamo
from torch._dynamo.utils import counters

import scimba

rng = np.random.default_rng(2)
A = np.array([2.0, 9.0, 0.5, 30.0])
X = rng.standard_normal(5)
M = rng.standard_normal((6, 3))


def newton_sqrt(a, max_iter=None):
    """sqrt(a) by Newton, stopped on the residual: the iteration count depends on a."""

    def go(state):
        x, k = state
        return (scimba.xp.abs(x * x - a) > 1e-12 * a) & (k < 50)

    def step(state):
        x, k = state
        return 0.5 * (x + a / x), k + 1

    return scimba.while_loop(go, step, (a, 0), max_iter=max_iter)


def test_while_loop(both):
    out = both(lambda a: newton_sqrt(a[1]), A)
    np.testing.assert_allclose(out[0], 3.0)


def test_while_loop_under_vmap(both):
    out = both(lambda a: scimba.vmap(lambda s: newton_sqrt(s, max_iter=50))(a), A)
    np.testing.assert_allclose(out[0], np.sqrt(A), rtol=1e-12)
    assert len(set(out[1].tolist())) > 1  # elements stopped at different counts


def test_while_loop_under_vmap_without_max_iter(both):
    """No max_iter: torch runs the vmap one element at a time, as JAX's values."""
    out = both(lambda a: scimba.vmap(newton_sqrt)(a), A)
    np.testing.assert_allclose(out[0], np.sqrt(A), rtol=1e-10)


def test_while_loop_compiled_in_one_graph(both, monkeypatch):
    monkeypatch.setenv("SCIMBA_TORCH_COMPILE", "all")
    torch._dynamo.reset()
    counters.clear()
    out = both(lambda a: scimba.jit(newton_sqrt)(a[3]), A)
    np.testing.assert_allclose(out[0], np.sqrt(30.0))
    assert counters["stats"]["unique_graphs"] == 1


def test_fori_loop_and_its_gradient(both):
    def poly(x):
        return scimba.fori_loop(
            0, 4, lambda i, acc: acc * x + i, scimba.xp.zeros_like(x)
        )

    both(poly, X)
    both(lambda x: scimba.grad(lambda y: scimba.xp.sum(poly(y)))(x), X)


def test_cond(both):
    def f(x):
        return scimba.cond(
            scimba.xp.sum(x) > 0, lambda y: scimba.xp.sin(y), lambda y: y**2, x
        )

    both(f, X)
    both(f, -np.abs(X))
    both(lambda m: scimba.vmap(f)(m), M)
    both(lambda x: scimba.jit(f)(x), X)
    both(lambda m: scimba.vmap(scimba.grad(lambda y: scimba.xp.sum(f(y))))(m), M)


def test_switch(both):
    branches = [lambda y: y + 1.0, lambda y: 2.0 * y, lambda y: scimba.xp.cos(y)]

    both(lambda x: scimba.switch(1, branches, x), X)
    both(lambda x: scimba.switch(7, branches, x), X)  # clamped to the last branch
    both(lambda x: scimba.switch(-3, branches, x), X)  # clamped to the first
    idx = np.array([0, 2, 1, 5, -1, 1])
    both(
        lambda i, m: scimba.vmap(lambda k, row: scimba.switch(k, branches, row))(i, m),
        idx,
        M,
    )


def test_scan(both):
    def cumulative(xs):
        return scimba.scan(lambda c, x: (c + x, c * x), scimba.xp.zeros(3), xs)

    both(cumulative, M)
    both(
        lambda xs: scimba.scan(
            lambda c, x: (c + x, c), scimba.xp.zeros(3), xs, reverse=True
        ),
        M,
    )
    both(lambda x: scimba.scan(lambda c, _: (c * 0.5, c), x, None, length=4), X)
    both(lambda xs: scimba.scan(lambda c, x: (c + scimba.xp.sum(x), None), 0.0, xs), M)
    both(lambda xs: scimba.grad(lambda m: scimba.xp.sum(cumulative(m)[1] ** 2))(xs), M)
    both(lambda xs: scimba.vmap(cumulative, in_axes=1)(xs.reshape(3, 2, 3)), M)


def test_map(both):
    both(lambda xs: scimba.map(lambda r: scimba.xp.sum(r**2), xs), M)
    both(lambda xs: scimba.map(lambda r: scimba.xp.sum(r**2), xs, batch_size=4), M)
    # In batches, as jax.lax.map: a None leaf and a numpy array among the inputs.
    table = np.arange(M.shape[0], dtype=float)
    both(
        lambda xs: scimba.map(
            lambda e: scimba.xp.sum(e[0] ** 2) + e[2], (xs, None, table), batch_size=4
        ),
        M,
    )


def test_slices(both):
    both(lambda m: scimba.dynamic_slice(m, (2, 1), (3, 2)), M)
    both(lambda m: scimba.dynamic_slice(m, (5, 2), (3, 2)), M)  # starts clamped
    starts = np.array([0, 3, 4, 1])
    both(
        lambda m, s: scimba.vmap(lambda k: scimba.dynamic_slice(m, (k, 0), (2, 3)))(s),
        M,
        starts,
    )
    both(lambda m: scimba.slice_in_dim(m, 1, 5, 2, axis=0), M)
    both(lambda m: scimba.lax.dynamic_slice_in_dim(m, 2, 3, axis=1), M)
    both(lambda m: scimba.lax.dynamic_slice_in_dim(m, 5, 3), M)  # start clamped


def test_scan_compiled(both):
    """A training-like scan under jit: dict carry, outputs, and None outputs."""

    def train(m):
        def step(state, row):
            new = {"w": state["w"] - 0.1 * row, "count": state["count"] + 1}
            return new, scimba.xp.sum(new["w"] ** 2)

        init = {"w": scimba.xp.zeros(3), "count": 0}
        return scimba.scan(step, init, m)

    both(lambda m: scimba.jit(train)(m), M)
    both(
        lambda x: scimba.jit(
            lambda v: scimba.scan(lambda c, _: (c * 0.5, None), v, None, length=4)
        )(x),
        X,
    )


def test_vmap_of_a_loop_without_bound(both):
    """A while_loop with no max_iter under vmap: each element stops on its own
    (torch: the vmap runs its batch one element at a time)."""

    def halvings(x):
        def cond(c):
            return c[0] > 1.0

        def body(c):
            return (c[0] / 2.0, c[1] + 1)

        return scimba.lax.while_loop(cond, body, (x, scimba.xp.asarray(0)))[1]

    out = both(lambda xs: scimba.vmap(halvings)(xs), np.array([1.5, 7.0, 100.0]))
    np.testing.assert_array_equal(out, [1, 3, 7])


def test_switch_refuses_a_float_index():
    for name in ("jax", "torch"):
        scimba.set_backend(name)
        try:
            with pytest.raises(TypeError):
                scimba.switch(scimba.xp.asarray(0.9), [lambda: 1.0, lambda: 2.0])
        finally:
            scimba.set_backend("jax")


def test_scan_stacks_python_scalar_outputs(both):
    """A step returning a Python float: JAX stacks it as an array."""
    both(lambda xs: scimba.scan(lambda c, x: (c + x, 0.5), 0.0, xs), np.arange(4.0))
