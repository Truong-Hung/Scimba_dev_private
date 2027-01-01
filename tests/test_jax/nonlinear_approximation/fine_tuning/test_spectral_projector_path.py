"""Spectral fine-tuning through the standard neural-operator training path.

A small FNO is pre-trained on a data set with ``NOProjector`` (Adam), then
``fine_tune(..., spectral=...)`` and a new ``NOProjector`` on the adapted FNO.
Checked: the optimizer's ``n_theta`` is the adapter parameter count, the frozen
weights do not move (bit for bit), the loss decreases, the merged FNO
reproduces the adapted one (asserted at 1e-12; rounding level in float64).
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.fno import FNO
from scimba_jax.nonlinear_approximation.fine_tuning import fine_tune, merge_adapters
from scimba_jax.nonlinear_approximation.fine_tuning.api import _collect_spectral
from scimba_jax.nonlinear_approximation.numerical_solvers.no_projectors import (
    NOProjector,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)

jax.config.update("jax_enable_x64", True)

N = 16
GRID = GridData(1, HypercubeND([(0.0, 1.0)]), (N,))


def _data(n=24):
    x = scimba.xp.linspace(0.0, 1.0, N, endpoint=False)
    a = scimba.random.normal(scimba.random.key(1), (n, 3))
    u = sum(
        a[:, k : k + 1] * scimba.xp.sin(2 * scimba.xp.pi * (k + 1) * x)
        for k in range(3)
    )
    # operator to learn: a smoothing plus a quadratic term
    v = 0.5 * u + 0.3 * scimba.xp.roll(u, 1, axis=1) ** 2
    return u[..., None], v[..., None]


@pytest.fixture(scope="module")
def pretrained():
    inputs, targets = _data()
    net = FNO(
        GRID, key=scimba.random.key(0), n_modes=4, hidden_channels=6, n_blocks=2,
        lifting_channels=6, projection_channels=6,
    )  # fmt: skip
    pre = NOProjector(net, (inputs, targets), optimizer="Adam")
    key, pre = pre.project(scimba.random.key(0), net, 30)
    return inputs, targets, pre.operator


@pytest.mark.parametrize("kind", ["spectral_modescale", "spectral_tucker"])
@pytest.mark.parametrize("optimizer", ["Adam", "SS-BFGS"])
def test_projector_spectral_fine_tuning(pretrained, kind, optimizer):
    """Adapter-only training of the spectral weights, then merge."""
    inputs, targets, net = pretrained
    ft = fine_tune(net, None, spectral=kind)
    nodes = []
    _collect_spectral(ft, "", nodes)
    n_adapter = sum(n.adapter.n_params() for _, n in nodes)
    assert n_trainable(ft) == n_adapter
    base = [(n.weight_real, n.weight_imag) for _, n in nodes]

    proj = NOProjector(ft, (inputs, targets), optimizer=optimizer)
    assert proj.optimizer.n_theta == n_adapter
    key, proj = proj.project(scimba.random.key(1), ft, 12)
    history = proj.losses.losses_history["total"]
    assert float(proj.best_loss["total"]) < float(history[0].ravel()[0])

    trained = proj.operator
    tnodes = []
    _collect_spectral(trained, "", tnodes)
    for (wr, wi), (_, n) in zip(base, tnodes):
        assert bool((n.weight_real == wr).all()) and bool((n.weight_imag == wi).all())
    moved = [
        bool((a != b).any())
        for (_, x), (_, y) in zip(nodes, tnodes)
        for a, b in zip(scimba.tree_util.tree_leaves(x.adapter),
                        scimba.tree_util.tree_leaves(y.adapter))
    ]  # fmt: skip
    assert any(moved)
    # the lifting/projection MLPs did not move either
    for a, b in zip(
        scimba.tree_util.tree_leaves(trained.lifting),
        scimba.tree_util.tree_leaves(net.lifting),
    ):
        assert bool((a == b).all())

    merged = merge_adapters(trained)
    assert n_trainable(merged) == n_trainable(net)
    u = inputs[:4]
    err = float(
        scimba.xp.max(scimba.xp.abs(scimba.vmap(merged)(u) - scimba.vmap(trained)(u)))
    )
    assert err < 1e-12
