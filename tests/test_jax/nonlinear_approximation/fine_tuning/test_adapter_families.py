"""All adapter families on ``Linear``, ``MLP`` and ``ScannedMLP``.

Tolerances (float64, measured on the sizes below):

* identity at init: max |adapted - base| <= 5.6e-17 measured (exactly 0 for svf,
  oft, diag, bias on the MLP), MLP and ScannedMLP; asserted with
  ``TOL_ID = 1e-13`` (margin 6 orders);
* merge == forward after a random move of the adapter: <= 1.1e-16 measured;
  asserted with ``TOL_MERGE = 1e-12`` (margin 4 orders);
* kernel of the Jacobian of ``Delta W`` (gauge): singular values below
  ``1e-10 * s_max`` count as zero; measured, the smallest value kept is 3e-4
  and the largest value dropped 1.2e-15 (8 x 6 layer).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning import (
    ADAPTERS,
    fine_tune,
    merge_adapters,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.scanned_mlp import ScannedMLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
    n_trainable,
)
from scimba_jax.utils.scimba_pytree import stack_pytrees

jax.config.update("jax_enable_x64", True)

KINDS = list(ADAPTERS)
TOL_ID = 1e-13
TOL_MERGE = 1e-12
CFG = {"pissa": {"r": 2}, "lora": {"r": 2}, "dora": {"r": 2}}
X = scimba.xp.array([[0.3, 0.4], [-0.2, 0.9]])


def _mlp(seed=0):
    return MLP(2, 1, [6, 6], key=scimba.random.key(seed))


def _scanned(seed=0, hidden=(6, 6, 6)):
    return ScannedMLP(2, 1, list(hidden), key=scimba.random.key(seed))


def _move(model, seed=7, amp=0.3):
    """Random move of the active parameters (the adapters)."""
    active, frozen = auto_partition(model)
    flat, unravel = scimba.ravel(active)
    noise = amp * scimba.random.normal(scimba.random.key(seed), flat.shape)
    return auto_combine(unravel(flat + noise), frozen)


def _ft(model, kind, **kw):
    return fine_tune(model, kind, **{**CFG.get(kind, {}), **kw})


# Number of trainable scalars of one (out=8, in=6) layer, rank 2 where relevant:
# o1 o2 = 2*4, i1 i2 = 2*3 for lokr; b = 3 (largest divisor of 6 up to 4) for oft;
# r = 8 for vera.
N_PARAMS = {
    "pissa": 2 * (6 + 8),
    "lora": 2 * (6 + 8),
    "dora": 2 * (6 + 8) + 8,
    "lokr": 2 * 2 + 2 * (4 + 3),
    "svf": 6,
    "vera": 8 + 8,
    "oft": 2 * 3,
    "diag": 8,
    "bias": 8,
}
# Dimension of the kernel of d(Delta W)/d(params) at a generic point (bias:
# of d(bias)/d(params)): gauge of the parametrisation.
GAUGE = {
    "pissa": 4,  # r^2
    "lora": 4,
    "dora": 4,
    "lokr": 5,  # r^2 + 1 (scale of W1 against W2)
    "svf": 0,
    "vera": 1,  # d -> c d, b -> b / c
    "oft": 0,
    "diag": 0,
    "bias": 0,
}


@pytest.mark.parametrize("kind", KINDS)
def test_layer_n_params_and_gauge(kind):
    """``n_params`` formula and kernel dimension of the Jacobian of the correction."""
    W = scimba.random.normal(scimba.random.key(1), (8, 6))
    cls = ADAPTERS[kind]
    ad, base = cls.init(W, key=scimba.random.key(2), **CFG.get(kind, {}))
    assert ad.n_params() == N_PARAMS[kind]
    active, frozen = auto_partition(ad)
    flat, unravel = scimba.ravel(active)
    assert (
        scimba.xp.size(flat) == N_PARAMS[kind]
    )  # exactly the adapter parameters are active
    flat = flat + 0.3 * scimba.random.normal(scimba.random.key(3), flat.shape)

    def delta(v):
        a = auto_combine(unravel(v), frozen)
        if kind == "bias":
            return a.merge_bias(scimba.xp.zeros(8))
        return a.delta_weight(base).ravel()

    s = np.linalg.svd(np.asarray(scimba.jacfwd(delta)(flat)), compute_uv=False)
    rank = int((s > 1e-10 * s[0]).sum())
    assert scimba.xp.size(flat) - rank == GAUGE[kind]


@pytest.mark.parametrize("kind", KINDS)
def test_identity_counts_and_freeze(kind):
    """Identity at init, only the adapters active, input model untouched."""
    for net in (_mlp(), _scanned()):
        n_old = n_trainable(net)
        ft = _ft(net, kind)
        assert n_trainable(net) == n_old
        assert scimba.xp.abs(scimba.vmap(ft)(X) - scimba.vmap(net)(X)).max() < TOL_ID
        active, _ = auto_partition(ft)
        assert sum(
            scimba.xp.size(a) for a in scimba.tree_util.tree_leaves(active)
        ) == n_trainable(ft)
        # the optimiser sees nothing but the adapters
        assert n_trainable(ft) > 0


@pytest.mark.parametrize("kind", KINDS)
def test_merge_equals_forward(kind):
    """After a random move of the adapters, merge == adapted forward; treedef back."""
    for net in (_mlp(1), _scanned(1)):
        ft = _move(_ft(net, kind))
        assert (
            scimba.xp.abs(scimba.vmap(ft)(X) - scimba.vmap(net)(X)).max() > 1e-6
        )  # moved
        merged = merge_adapters(ft)
        assert (
            scimba.xp.abs(scimba.vmap(merged)(X) - scimba.vmap(ft)(X)).max() < TOL_MERGE
        )
        assert scimba.tree_util.tree_structure(
            merged
        ) == scimba.tree_util.tree_structure(net)
        assert n_trainable(merged) == n_trainable(net)


@pytest.mark.parametrize("kind", KINDS)
def test_jit_no_recompile_and_vmap_over_models(kind):
    """Within a mode: one trace for new values; a stack of adapted models vmaps."""
    for build in (_mlp, _scanned):
        models = [_move(_ft(build(s), kind), seed=s) for s in (3, 4)]
        traces = []

        @scimba.jit
        def f(m, x):
            traces.append(1)
            return m(x)

        a, b = f(models[0], X[0]), f(models[1], X[0])
        # torch runs the Python body at every call (nothing is traced)
        assert len(traces) == 1 or scimba.get_backend() != "jax"
        assert scimba.xp.abs(a - models[0](X[0])).max() < TOL_MERGE
        stack = stack_pytrees(*models)
        out = scimba.vmap(lambda m: m(X[0]))(stack)
        assert scimba.xp.abs(out - scimba.xp.stack([a, b])).max() < TOL_MERGE


@pytest.mark.parametrize("kind", KINDS)
def test_gradient_reaches_only_the_adapter(kind):
    """The gradient of the active part has the size of the adapters."""
    ft = _move(_ft(_mlp(), kind))
    active, frozen = auto_partition(ft)
    g = scimba.grad(
        lambda a: scimba.xp.sum(scimba.vmap(auto_combine(a, frozen))(X) ** 2)
    )(active)
    leaves = scimba.tree_util.tree_leaves(g)
    assert sum(scimba.xp.size(leaf) for leaf in leaves) == n_trainable(ft)
    assert all(bool(scimba.xp.isfinite(leaf).all()) for leaf in leaves)
    assert any(float(scimba.xp.abs(leaf).max()) > 0 for leaf in leaves)


def test_linear_layer_alone_and_bias_free_layer():
    """A bare ``Linear`` is a valid model; a bias adapter gives a bias at merge."""
    lin = Linear(6, 8, use_bias=False, key=scimba.random.key(0))
    x = scimba.random.normal(scimba.random.key(1), (5, 6))
    for kind in KINDS:
        ft = _move(_ft(lin, kind))
        assert scimba.xp.abs(ft(x) - merge_adapters(ft)(x)).max() < TOL_MERGE


# ---------------------------------------------------------------- ScannedMLP


def test_scanned_stacked_adapter_shapes_and_targets():
    """One adapter for the stack (leading axis L), targetable as ``scan``."""
    net = _scanned()
    L = net.scan_weight.shape[0]
    assert L == 2
    ft = fine_tune(net, "lora", r=2)
    assert ft.adapter.A.shape == (L, 2, 6) and ft.adapter.B.shape == (L, 6, 2)
    assert ft.first_layer.adapter is not None and ft.last_layer.adapter is not None
    only = fine_tune(net, "lora", targets="scan", r=2)
    assert only.first_layer.adapter is None and only.last_layer.adapter is None
    assert n_trainable(only) == L * 2 * (6 + 6)
    n_lin = 2 * (2 + 6) + 1 * (6 + 1)
    assert n_trainable(ft) == n_trainable(only) + n_lin
    assert net.adapter is None  # the input is untouched


def test_scanned_without_stacked_layer():
    """L = 0: nothing to adapt in the scan, the first and last layers are."""
    net = _scanned(hidden=(6,))
    assert net.scan_weight.shape[0] == 0
    ft = fine_tune(net, "pissa", r=2)
    assert ft.adapter is None
    assert n_trainable(ft) == 2 * (2 + 6) + 1 * (6 + 1)
    assert scimba.xp.abs(scimba.vmap(ft)(X) - scimba.vmap(net)(X)).max() < TOL_ID
    with pytest.raises(ValueError):
        fine_tune(net, "pissa", targets="scan")
    merged = merge_adapters(_move(ft))
    assert scimba.tree_util.tree_structure(merged) == scimba.tree_util.tree_structure(
        net
    )


def test_no_adapter_scanned_mlp_is_unchanged():
    """Non-regression: treedef, leaves, ``n_theta`` and output of a plain
    ``ScannedMLP`` (values recorded before ``ScannedMLP.adapter`` existed)."""
    net = _scanned(hidden=(4, 4, 4))
    assert n_trainable(net) == 57
    assert len(scimba.tree_util.tree_leaves(net)) == 6
    assert "adapter" not in vars(net)
    children, aux = net.tree_flatten()
    assert len(children) == 4 and aux["unmarked_dynamic_names"] == (
        "first_layer",
        "last_layer",
    )
    # same function as the equivalent MLP-like loop
    h = net.first_layer(X[0])
    h = net.activation(h)
    for w, b in zip(net.scan_weight, net.scan_bias):
        h = net.activation(h @ w.T + b)
    ref = net.activation_output(net.last_layer(h))
    # Rounding only: measured 0 at XLA's default CPU optimisation level and
    # 1.4e-17 at level 0 (tests/test_jax/conftest.py), where the scan and the
    # eager loop are fused differently.
    assert scimba.xp.abs(net(X[0]) - ref).max() < 1e-14
