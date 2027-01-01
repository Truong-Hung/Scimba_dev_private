"""ICNN: convexity along a segment, a convex output activation, jit, vmap, grad."""

import scimba
from scimba_jax.nonlinear_approximation.networks.icnn import ICNN

xp = scimba.xp


def _convex_on_a_segment(model, x1, x2, lam=0.3):
    xm = lam * x1 + (1 - lam) * x2
    return bool(xp.all(model(xm) <= lam * model(x1) + (1 - lam) * model(x2) + 1e-5))


def test_icnn_is_convex_and_transforms_like_a_network():
    key = scimba.random.key(2)
    model = ICNN(in_size=3, out_size=2, hidden_sizes=[4, 4], key=key)
    assert model.ndof() > 0
    x = scimba.random.normal(scimba.random.key(9), (10, 3))
    y = scimba.vmap(model)(x)
    assert y.shape == (10, 2)
    assert _convex_on_a_segment(model, xp.zeros(3), xp.ones(3))
    assert xp.allclose(scimba.jit(model)(x[0]), y[0], atol=1e-6)
    grads = scimba.tree_util.tree_leaves(
        scimba.grad(lambda m, x: xp.sum(m(x) ** 2))(model, x[0])
    )
    assert all(bool(xp.all(xp.isfinite(g))) for g in grads)
    # softplus is convex non-decreasing: positive output, convexity kept
    soft = ICNN(3, 2, [4, 4], activation_output="softplus", key=key)
    assert callable(soft.activation_output)
    assert xp.allclose(scimba.vmap(soft)(x), scimba.nn.softplus(y))
    assert _convex_on_a_segment(soft, x[0], x[1])
