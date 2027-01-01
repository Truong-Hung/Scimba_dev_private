"""Slow runs moved from tests/test_jax/nonlinear_approximation/fine_tuning/test_fine_tuning.py (each over 5 s); run by hand, not by pytest."""

import jax
import pytest
from test_jax.nonlinear_approximation.fine_tuning.test_fine_tuning import KINDS, R, _mlp

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning import fine_tune
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
    n_trainable,
)
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    ScimbaSsBfgs,
    optimize_pytree,
)


@pytest.mark.parametrize("kind", KINDS)
def bench_base_weights_are_frozen(kind):
    """Zero gradient on W, b (not even in the active part); an SS-BFGS run moves
    only the adapters, on a tiny PINN ``u'' = -pi^2 sin(pi x)``, ``u(0) = u(1) = 0``.
    """
    ft = fine_tune(_mlp(1, 1), kind, r=R)
    pts = scimba.xp.linspace(0.0, 1.0, 9)

    def loss(m):
        u = lambda x: m(x[None])[0]  # noqa: E731
        d2 = jax.vmap(jax.grad(jax.grad(u)))(pts)
        res = d2 + scimba.xp.pi**2 * scimba.xp.sin(scimba.xp.pi * pts)
        bc = u(pts[0]) ** 2 + u(pts[-1]) ** 2
        return scimba.xp.mean(res**2) + bc

    opt = optimize_pytree(
        ScimbaSsBfgs, ft, loss, partition=auto_partition, combine=auto_combine
    )
    assert opt.n_theta == n_trainable(ft)
    model, l0 = ft, float(loss(ft))
    for _ in range(3):
        _, model, opt = opt.update(model, {})
    assert float(loss(model)) < l0
    for before, after in zip(ft.layers, model.layers):
        assert bool((before.weight == after.weight).all())
        assert bool((before.bias == after.bias).all())
        assert float(abs(before.adapter.A - after.adapter.A).max()) > 0
        assert float(abs(before.adapter.B - after.adapter.B).max()) > 0
        assert bool(before.adapter.scale == after.adapter.scale)
