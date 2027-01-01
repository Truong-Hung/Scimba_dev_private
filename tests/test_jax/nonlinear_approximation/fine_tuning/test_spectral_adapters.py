"""Adapters of the spectral weights of the FNO (opt-in, ``spectral=``).

Tolerances (float64, 2D FNO 12x12, 3 modes, 4 hidden channels, 2 blocks; measured):

* identity at init: max |adapted - base| on the FNO output is 0.0 measured (the
  residual ``(W - Delta) + Delta`` rounds back to ``W``; on the weights alone
  <= 2.2e-16), asserted with ``TOL_ID = 1e-13``;
* merge == forward after a random move of the adapters: 0.0 measured (same
  expression), asserted with ``TOL_MERGE = 1e-12``;
* kernel of the Jacobian of ``Delta W`` (gauge): singular values below
  ``1e-10 * s_max`` count as zero; the smallest kept is >= 0.16 and the largest
  dropped <= 1.5e-14 (weights ``5 x 3 x 4 x 6``, ``X = 6``).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.fno import FNO, FNOModulated
from scimba_jax.neural_operator.layers.grid_based.fno_block import SpectralConvolution
from scimba_jax.neural_operator.layers.grid_based.spectral_linear import (
    ModulatedSpectralLinear,
    SpectralLinear,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    SPECTRAL_ADAPTERS,
    fine_tune,
    merge_adapters,
)
from scimba_jax.nonlinear_approximation.fine_tuning.api import _collect_spectral
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
    n_trainable,
)
from scimba_jax.utils.scimba_pytree import stack_pytrees

jax.config.update("jax_enable_x64", True)

KINDS = list(SPECTRAL_ADAPTERS)
#: XLA reorders the float64 reductions on GPU, so a jitted forward and the
#: eager one of the same model differ by ~2e-11 there (measured on a V100);
#: the merge tolerance is relaxed off-CPU.
ON_CPU = jax.devices()[0].platform == "cpu"
TOL_ID = 1e-13
TOL_MERGE = 1e-12 if ON_CPU else 1e-9
N = 12
GRID = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (N, N))
U = scimba.random.normal(scimba.random.key(1), (N, N, 1))
MU = scimba.xp.array([0.3, -0.7])
#: Parameter count of the adapters of ONE spectral layer of the test FNO
#: (mode shape (5, 3) Fourier or (3, 3) real, 4 -> 4 channels, 2 blocks).
CFGS = {
    "spectral_lora_shared": {"r": 2},
    "spectral_tucker": {"rank_modes": 2, "rank_in": 2, "rank_out": 2},
    "spectral_modescale": {},
}


def _fno(basis="fourier", seed=0, **kw):
    return FNO(
        GRID,
        1,
        1,
        scimba.random.key(seed),
        n_modes=3,
        hidden_channels=4,
        n_blocks=2,
        basis=basis,
        **kw,
    )


def _ft(model, kind, **kw):
    return fine_tune(model, None, spectral=kind, spectral_cfg=CFGS[kind], **kw)


def _move(model, seed=7, amp=0.3):
    active, frozen = auto_partition(model)
    flat, unravel = scimba.ravel(active)
    noise = amp * scimba.random.normal(scimba.random.key(seed), flat.shape)
    return auto_combine(unravel(flat + noise), frozen)


def _spectral_nodes(model):
    out = []
    _collect_spectral(model, "", out)
    return [n for _, n in out]


def _adapter_count(model):
    return sum(n.adapter.n_params() for n in _spectral_nodes(model))


def _n_params(kind, mode_shape, cx, c_in=4, x=4, cfg=None):
    """Closed-form parameter count of one adapter (``cx``: Fourier)."""
    p, m = (2 if cx else 1), int(np.prod(mode_shape))
    cfg = cfg or CFGS[kind]
    if kind == "spectral_lora_shared":
        r = cfg["r"]
        return p * r * (c_in + x) * (m if cfg.get("per_mode") else 1)
    if kind == "spectral_modescale":
        return p * m * (x if cfg.get("per_channel") else 1)
    want = cfg["rank_modes"]
    want = [want] * len(mode_shape) if isinstance(want, int) else want
    rm = [min(r, s) for r, s in zip(want, mode_shape)]
    ri, ro = min(cfg["rank_in"], c_in), min(cfg["rank_out"], x)
    return (
        p * int(np.prod(rm)) * ri * ro
        + sum(s * r for s, r in zip(mode_shape, rm))
        + c_in * ri
        + x * ro
    )


# ---------------------------------------------------------------- no adapter


def test_model_without_adapter_is_unchanged():
    """No adapter field: treedef, leaves and ``n_theta`` are those of a plain FNO."""
    net = _fno()
    assert n_trainable(net) == 1113  # pinned: value before the hook existed
    for node in _spectral_nodes(net):
        assert node.adapter is None and "adapter" not in vars(node)
        assert len(scimba.tree_util.tree_leaves(node)) == 2  # weight_real, weight_imag
    assert "adapter" not in str(scimba.tree_util.tree_structure(net))
    cos = _fno("cosine")
    assert n_trainable(cos) == 441
    assert len(scimba.tree_util.tree_leaves(_spectral_nodes(cos)[0])) == 1


def test_default_fine_tune_does_not_touch_the_spectral_weights():
    """Opt-in: the default adapts the Linear layers only."""
    net = _fno()
    ft = fine_tune(net, "lora", r=2)
    assert all(n.adapter is None for n in _spectral_nodes(ft))
    for a, b in zip(_spectral_nodes(net), _spectral_nodes(ft)):
        assert scimba.xp.array_equal(a.weight_real, b.weight_real)
        assert scimba.xp.array_equal(a.weight_imag, b.weight_imag)
    # frozen, not moved: nothing of the spectral layers is active
    active, _ = auto_partition(ft)
    n_lin = sum(
        layer.adapter.n_params()
        for layer in scimba.tree_util.tree_leaves(
            ft, is_leaf=lambda n: hasattr(n, "adapter") and hasattr(n, "weight")
        )
        if hasattr(layer, "weight") and layer.adapter is not None
    )
    assert n_trainable(ft) == n_lin


# ------------------------------------------------------------------ families


@pytest.mark.parametrize(
    ("kind", "basis"),
    [(k, "fourier") for k in KINDS]
    + [("spectral_lora_shared", "cosine"), ("spectral_tucker", "sine")],
)
def test_identity_counts_freeze_merge(kind, basis):
    """Identity at init, count formula, only adapters active, merge == forward."""
    net = _fno(basis)
    n_old = n_trainable(net)
    ft = _ft(net, kind)
    assert n_trainable(net) == n_old
    assert scimba.xp.abs(ft(U) - net(U)).max() < TOL_ID
    cx = basis == "fourier"
    shape = (5, 3) if cx else (3, 3)
    assert _adapter_count(ft) == 2 * _n_params(kind, shape, cx)
    assert n_trainable(ft) == _adapter_count(ft)
    for node in _spectral_nodes(ft):  # every leaf real: no complex leaf anywhere
        assert all(
            not scimba.xp.iscomplexobj(a)
            for a in scimba.tree_util.tree_leaves(node.adapter)
        )
    moved = _move(ft)
    assert scimba.xp.abs(moved(U) - net(U)).max() > 1e-6
    merged = merge_adapters(moved)
    assert scimba.xp.abs(merged(U) - moved(U)).max() < TOL_MERGE
    assert scimba.tree_util.tree_structure(merged) == scimba.tree_util.tree_structure(
        net
    )
    assert n_trainable(merged) == n_old
    assert all(n.adapter is None for n in _spectral_nodes(merged))


@pytest.mark.parametrize(
    ("kind", "cfg"),
    [
        ("spectral_lora_shared", {"r": 3, "per_mode": True}),
        ("spectral_tucker", {"rank_modes": [2, 3], "rank_in": 3, "rank_out": 1}),
        ("spectral_modescale", {"per_channel": True}),
    ],
)
def test_options(kind, cfg):
    """Variants: per-mode LoRA, other ranks, per-channel gain."""
    net = _fno()
    ft = fine_tune(net, None, spectral=kind, spectral_cfg=cfg)
    assert scimba.xp.abs(ft(U) - net(U)).max() < TOL_ID
    assert _adapter_count(ft) == 2 * _n_params(kind, (5, 3), True, cfg=cfg)
    moved = _move(ft)
    assert scimba.xp.abs(merge_adapters(moved)(U) - moved(U)).max() < TOL_MERGE


#: Kernel of d(Delta W)/d(params): (complex, real) at ranks 2, weights 5x3x4x6.
GAUGE = {
    ("spectral_lora_shared", ()): (8, 4),  # 2 r^2 (GL(r, C)) and r^2
    ("spectral_lora_shared", ("per_mode",)): (120, 60),  # times the 15 modes
    ("spectral_tucker", ()): (16, 16),  # sum of r_j^2 over the 4 factors
    ("spectral_modescale", ()): (0, 0),
}


@pytest.mark.parametrize(("kind", "flags"), list(GAUGE))
@pytest.mark.parametrize("cx", [True, False])
def test_gauge(kind, flags, cx):
    """Kernel dimension of the Jacobian of the correction, measured."""
    cls = SPECTRAL_ADAPTERS[kind]
    cfg = {**CFGS[kind], **{f: True for f in flags}}
    shape = (5, 3, 4, 6)
    wr = scimba.random.normal(scimba.random.key(0), shape)
    wi = scimba.random.normal(scimba.random.key(5), shape) if cx else None
    ad, br, bi = cls.init(wr, wi, key=scimba.random.key(2), n_mode_axes=2, **cfg)
    assert ad.n_params() == _n_params(kind, (5, 3), cx, 4, 6, cfg)
    active, frozen = auto_partition(ad)
    flat, unravel = scimba.ravel(active)
    assert scimba.xp.size(flat) == ad.n_params()
    flat = flat + 0.3 * scimba.random.normal(scimba.random.key(3), flat.shape)

    def delta(v):
        d = auto_combine(unravel(v), frozen).delta(cls.pack(br, bi))
        return (
            scimba.xp.concatenate([d.real.ravel(), d.imag.ravel()]) if cx else d.ravel()
        )

    s = np.linalg.svd(
        np.asarray(scimba.jit(scimba.jacfwd(delta))(flat)), compute_uv=False
    )
    rank = int((s > 1e-10 * s[0]).sum())
    assert scimba.xp.size(flat) - rank == GAUGE[(kind, flags)][0 if cx else 1]


@pytest.mark.parametrize("basis", ["fourier", "cosine"])
def test_redundancy_of_the_base_weights_only(basis):
    """The Hermitian redundancy of a real FFT sits in the base weights.

    Measured on a 1D layer, 2 -> 2 channels, 3 modes: the imaginary part of the
    last-axis zero mode has no effect (kernel 4 = 2 x 2 channels of 24
    parameters); the adapters add no kernel beyond their own gauge.
    """
    conv = SpectralConvolution(1, (16,), 2, 2, 3, scimba.random.key(0), basis=basis)
    xs = scimba.random.normal(scimba.random.key(7), (4, 16, 2))

    def kernel(model):
        active, frozen = auto_partition(model)
        flat, unravel = scimba.ravel(active)
        flat = flat + 0.2 * scimba.random.normal(scimba.random.key(3), flat.shape)
        f = lambda v: scimba.vmap(auto_combine(unravel(v), frozen))(xs).ravel()  # noqa
        s = np.linalg.svd(
            np.asarray(scimba.jit(scimba.jacfwd(f))(flat)), compute_uv=False
        )
        return scimba.xp.size(flat) - int((s > 1e-10 * s[0]).sum())

    assert kernel(conv) == (4 if basis == "fourier" else 0)
    gauge = {"fourier": (8, 12, 0), "cosine": (4, 12, 0)}[basis]
    for kind, expected in zip(KINDS, gauge):
        ft = fine_tune(conv, None, spectral=kind, spectral_cfg=CFGS[kind])
        assert kernel(ft) == expected


# ------------------------------------------------------- jit / vmap / ckpt


@pytest.mark.parametrize("kind", KINDS)
def test_jit_no_recompile_and_vmap_over_models(kind):
    """One trace for new adapter values; a stack of adapted models vmaps."""
    models = [_move(_ft(_fno(seed=s), kind), seed=s) for s in (3, 4)]
    traces = []

    @scimba.jit
    def f(m, u):
        traces.append(1)
        return m(u)

    a, b = f(models[0], U), f(models[1], U)
    # torch runs the Python body at every call (nothing is traced)
    assert len(traces) == 1 or scimba.get_backend() != "jax"
    assert scimba.xp.abs(a - models[0](U)).max() < TOL_MERGE
    out = scimba.vmap(lambda m: m(U))(stack_pytrees(*models))
    assert scimba.xp.abs(out - scimba.xp.stack([a, b])).max() < TOL_MERGE


@pytest.mark.parametrize(
    ("kind", "basis"),
    [(k, "fourier") for k in KINDS] + [("spectral_lora_shared", "cosine")],
)
def test_checkpoint_round_trip(kind, basis, tmp_path):
    """A saved adapted FNO is restored exactly in a template of the same structure."""
    saved = _move(_ft(_fno(basis), kind), seed=5)
    saved._save(str(tmp_path / "ck"))
    template = _ft(_fno(basis, seed=1), kind)
    assert scimba.xp.abs(template(U) - saved(U)).max() > 1e-6
    ok, loaded = template._load(str(tmp_path / "ck"))
    assert ok
    assert scimba.xp.array_equal(loaded(U), saved(U))
    assert scimba.tree_util.tree_structure(loaded) == scimba.tree_util.tree_structure(
        saved
    )


@pytest.mark.parametrize("kind", KINDS)
def test_gradient_reaches_only_the_adapter(kind):
    """Finite, non zero gradient of the size of the adapters (real leaves)."""
    ft = _move(_ft(_fno(), kind))
    active, frozen = auto_partition(ft)
    g = scimba.grad(lambda a: scimba.xp.sum(auto_combine(a, frozen)(U) ** 2))(active)
    leaves = scimba.tree_util.tree_leaves(g)
    assert sum(scimba.xp.size(leaf) for leaf in leaves) == n_trainable(ft)
    assert all(bool(scimba.xp.isfinite(leaf).all()) for leaf in leaves)
    assert any(float(scimba.xp.abs(leaf).max()) > 0 for leaf in leaves)


# ------------------------------------------------------------------- API


def test_api_combinations_and_errors():
    net = _fno()
    both = fine_tune(net, "lora", spectral="spectral_modescale", r=2)
    n_spec = 2 * _n_params("spectral_modescale", (5, 3), True)
    n_lin = n_trainable(fine_tune(net, "lora", r=2))
    assert n_trainable(both) == n_lin + n_spec
    assert scimba.xp.abs(both(U) - net(U)).max() < TOL_ID
    moved = _move(both)
    assert scimba.xp.abs(merge_adapters(moved)(U) - moved(U)).max() < TOL_MERGE

    one = fine_tune(
        net, None, spectral="spectral_modescale", spectral_targets=["blocks.0"]
    )
    assert [n.adapter is not None for n in _spectral_nodes(one)] == [True, False]
    last = fine_tune(net, None, spectral="spectral_modescale", spectral_targets=1)
    assert [n.adapter is not None for n in _spectral_nodes(last)] == [False, True]

    with pytest.raises(ValueError, match="unknown spectral adapter"):
        fine_tune(net, None, spectral="nope")
    with pytest.raises(ValueError, match="nothing to do"):
        fine_tune(net, None)
    with pytest.raises(ValueError, match="already has adapters"):
        fine_tune(one, None, spectral="spectral_modescale")
    with pytest.raises(ValueError, match="no spectral layer"):
        fine_tune(MLPLike(), None, spectral="spectral_modescale")
    with pytest.raises(TypeError, match="unknown spectral LoRA"):
        fine_tune(net, None, spectral="spectral_lora_shared", spectral_cfg={"x": 1})


class MLPLike:  # a pytree-free object with no spectral layer
    pass


def test_freeze_others_false_keeps_the_user_roles():
    """With ``freeze_others=False`` the targeted spectral weights are frozen, the
    others stay trainable; merge restores the original roles."""
    net = _fno()
    ft = _ft(net, "spectral_modescale", freeze_others=False)
    # two layers, each 2 parts x 15 modes x 16 channel pairs frozen
    assert n_trainable(ft) == n_trainable(net) - 2 * 2 * 15 * 16 + _adapter_count(ft)
    merged = merge_adapters(ft)
    assert n_trainable(merged) == n_trainable(net)


def test_separable_layer():
    """Separable layers: one weight per channel and mode (X = c, in = 1)."""
    net = _fno(separable=True)
    for kind in KINDS:
        ft = _ft(net, kind)
        assert scimba.xp.abs(ft(U) - net(U)).max() < TOL_ID
        moved = _move(ft)
        assert scimba.xp.abs(merge_adapters(moved)(U) - moved(U)).max() < TOL_MERGE


def test_modulated_layer():
    """``W . phi(mu)``: the adapter acts on the stored tensor ``W`` (q folded in X)."""
    net = FNOModulated(
        GRID,
        key=scimba.random.key(0),
        n_modes=2,
        hidden_channels=4,
        n_blocks=1,
        param_size=2,
        latent_size=3,
    )
    assert isinstance(_spectral_nodes(net)[0], ModulatedSpectralLinear)
    for kind in KINDS:
        ft = _ft(net, kind)
        assert scimba.xp.abs(ft(U, MU) - net(U, MU)).max() < TOL_ID
        moved = _move(ft)
        assert scimba.xp.abs(moved(U, MU) - net(U, MU)).max() > 1e-6
        assert (
            scimba.xp.abs(merge_adapters(moved)(U, MU) - moved(U, MU)).max() < TOL_MERGE
        )


def test_spectral_linear_alone():
    """A bare ``SpectralLinear`` is a valid model."""
    layer = SpectralLinear((5, 3), 4, 4, scimba.random.key(0))
    ft = fine_tune(layer, None, spectral="spectral_tucker")
    spec = scimba.random.normal(scimba.random.key(1), (5, 3, 4)) + 0j
    assert scimba.xp.abs(ft(spec) - layer(spec)).max() < TOL_ID
