"""Fine-tuning through the real scimba path: space, PDE, ``Projector``.

Pre-train a PINN (Poisson, 2D) with Adam, ``fine_tune(space, "pissa")``, rebuild
the projector on the adapted space, train with a second-order optimizer (SS-BFGS
and the default natural gradient ENG), then ``merge_adapters``.

Checked: the optimizer's ``n_theta`` is the adapter parameter count (the gates of
``auto_partition`` are respected by the projector), the frozen base ``W``/``b``
do not move (bit for bit), the loss decreases, the merged space reproduces the
adapted output. Tolerance of the last check: the merge is exact up to rounding
(measured 6e-17 in float64 on this size), asserted at ``1e-12``.
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import fine_tune, merge_adapters
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

jax.config.update("jax_enable_x64", True)

N_COLLOC = 40
R = 2


def f_rhs(xy):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def _setup():
    dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
    key = scimba.random.key(0)
    nn = MLP(in_size=2, out_size=1, hidden_sizes=[6, 6], key=key)
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x")

    def make_model():  # rebuilt on each space, the standard way
        return LaplacianDirichletND(dx, f_rhs, bc="weak", model_type="x")

    return key, make_model, space, sampler


def _mlp_of(space):
    return scimba.tree_util.tree_leaves(space, is_leaf=lambda n: isinstance(n, MLP))[0]


@pytest.fixture(scope="module")
def pretrained():
    key, make_model, space, sampler = _setup()
    weights = {"interior": [1.0], "boundary": [40.0]}
    pre = Projector(make_model(), space, sampler, optimizer="Adam", weights=weights)
    key, pre = pre.project(key, space, 30, N_COLLOC, N_COLLOC)
    return key, make_model, pre.space, sampler, weights


@pytest.mark.parametrize("optimizer", ["SS-BFGS", "ENG"])
def test_projector_fine_tuning(pretrained, optimizer):
    """Adapter-only training through ``Projector``, then merge."""
    key, make_model, space, sampler, weights = pretrained
    ft = fine_tune(space, "pissa", r=R)
    mlp = _mlp_of(ft)
    n_adapter = sum(layer.adapter.n_params() for layer in mlp.layers)
    assert n_trainable(ft) == n_adapter
    base = [(layer.weight, layer.bias) for layer in mlp.layers]

    pinn = Projector(make_model(), ft, sampler, optimizer=optimizer, weights=weights)
    assert pinn.optimizer.n_theta == n_adapter
    key, pinn = pinn.project(key, ft, 8, N_COLLOC, N_COLLOC, resample=False)
    trained = pinn.space
    history = pinn.losses.losses_history["total"]  # fixed sample: comparable
    assert float(pinn.best_loss["total"].ravel()[0]) < float(history[0].ravel()[0])
    # the base weights did not move, bit for bit; the adapters did
    for (w, b), layer in zip(base, _mlp_of(trained).layers):
        assert bool((layer.weight == w).all()) and bool((layer.bias == b).all())
    moved = scimba.tree_util.tree_leaves(
        scimba.tree_util.tree_map(
            lambda a, c: bool((a != c).any()),
            [layer.adapter for layer in mlp.layers],
            [layer.adapter for layer in _mlp_of(trained).layers],
        )
    )
    assert any(moved)

    merged = merge_adapters(trained)
    assert n_trainable(merged) == n_trainable(space)
    x = scimba.xp.array([[0.3, 0.4], [-0.2, 0.9], [0.7, -0.5]])
    err = float(scimba.xp.max(scimba.xp.abs(merged.evaluate(x) - trained.evaluate(x))))
    assert err < 1e-12
