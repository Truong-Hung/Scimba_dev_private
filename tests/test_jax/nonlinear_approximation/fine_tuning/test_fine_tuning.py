"""Adapters (LoRA, PiSSA) on ``Linear``: identity at init, gating, merge, batching.

Tolerances: the frozen residual ``W0 - B A`` is stored in float64, so the adapted
output equals the base one up to rounding (measured 1e-16 on these sizes), and
the merge up to the same; ``1e-12`` leaves a margin of four orders.
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning import fine_tune, merge_adapters
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
    n_trainable,
)
from scimba_jax.utils.scimba_pytree import stack_pytrees

jax.config.update("jax_enable_x64", True)

R = 2
KINDS = ["pissa", "lora"]
TOL = 1e-12


def _mlp(seed=0, in_size=2):
    return MLP(in_size, 1, [4, 4], key=scimba.random.key(seed))


def _expected_params(model, r=R):
    return sum(
        min(r, n.in_features, n.out_features) * (n.in_features + n.out_features)
        for n in model.layers
    )


X = scimba.xp.array([[0.3, 0.4], [-0.2, 0.9]])


def test_no_adapter_is_exactly_the_classic_layer():
    """Non-regression: treedef, ``n_theta`` and attributes as before the hook.

    The values were recorded on the code before ``Linear.adapter`` existed.
    """
    layer = Linear(2, 4, key=scimba.random.key(0))
    children, aux = layer.tree_flatten()
    assert len(children) == 2
    assert aux == {
        "static": {},
        "unmarked_static": {},
        "unmarked_dynamic_names": (),
        "n_dynamic": 0,
        "n_role": 2,
    }
    assert "adapter" not in vars(layer)
    assert len(scimba.tree_util.tree_leaves(layer)) == 2  # weight and bias only
    mlp = _mlp()
    assert n_trainable(mlp) == 37  # 2*4+4 + 4*4+4 + 4*1+1
    assert len(scimba.tree_util.tree_leaves(mlp)) == 6
    active, _ = auto_partition(mlp)
    assert sum(scimba.xp.size(a) for a in scimba.tree_util.tree_leaves(active)) == 37
    scale = scimba.xp.array([0.3, 0.4])
    assert float(mlp(scale)[0]) == pytest.approx(0.33459392, abs=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_identity_at_init_and_counts(kind):
    """Same output, only the adapters are active, ``n_theta`` = sum of ``n_params``."""
    base = _mlp()
    ft = fine_tune(base, kind, r=R)
    assert n_trainable(base) == 37  # the input is untouched
    assert scimba.xp.abs(scimba.vmap(ft)(X) - scimba.vmap(base)(X)).max() < TOL
    assert n_trainable(ft) == _expected_params(base)
    assert n_trainable(ft) == sum(ly.adapter.n_params() for ly in ft.layers)
    active, _ = auto_partition(ft)
    assert sum(
        scimba.xp.size(a) for a in scimba.tree_util.tree_leaves(active)
    ) == n_trainable(ft)
    # the residual differs from the pre-trained weight: the adapter carries it
    assert float(scimba.xp.abs(ft.layers[0].weight - base.layers[0].weight).max()) > 0


@pytest.mark.parametrize("kind", KINDS)
def test_merge_gives_back_a_classic_model(kind):
    """Merge equals the adapted model; treedef and ``n_theta`` are the original ones."""
    base = _mlp(2)
    ft = fine_tune(base, kind, r=R)
    # move the adapters so that the merge is not trivial
    ft.layers[0].adapter.B = ft.layers[0].adapter.B + 0.3
    merged = merge_adapters(ft)
    assert scimba.xp.abs(scimba.vmap(merged)(X) - scimba.vmap(ft)(X)).max() < TOL
    assert scimba.tree_util.tree_structure(merged) == scimba.tree_util.tree_structure(
        base
    )
    assert n_trainable(merged) == 37
    assert ft.layers[0].adapter is not None  # input of merge untouched


@pytest.mark.parametrize("kind", KINDS)
def test_jit_vmap_over_models_and_no_recompile(kind):
    """A stack of adapted models vmaps; new values do not recompile."""
    models = [fine_tune(_mlp(s), kind, r=R) for s in (3, 4)]
    stack = stack_pytrees(*models)
    out = scimba.vmap(lambda m: m(X[0]))(stack)
    ref = scimba.xp.stack([m(X[0]) for m in models])
    assert scimba.xp.abs(out - ref).max() < TOL

    traces = []

    @scimba.jit
    def f(m, x):
        traces.append(1)
        return m(x)

    f(models[0], X[0])
    f(models[1], X[0])
    # torch runs the Python body at every call (nothing is traced)
    assert len(traces) == 1 or scimba.get_backend() != "jax"


def test_targets_and_exclusions():
    """Last k, names, exclusion; ICNN layers are frozen and never adapted."""
    base = _mlp()
    ft = fine_tune(base, "pissa", targets=1, r=R)
    assert [ly.adapter is not None for ly in ft.layers] == [False, False, True]
    ft = fine_tune(base, "pissa", targets="layers.0", r=R)
    assert [ly.adapter is not None for ly in ft.layers] == [True, False, False]
    ft = fine_tune(base, "lora", exclude=[0], r=R)
    assert [ly.adapter is not None for ly in ft.layers] == [False, True, True]
    assert n_trainable(ft) == _expected_params(base) - R * (2 + 4)
    assert ft.layers[0].adapter is None
    assert ft.layers[0].weight is base.layers[0].weight  # frozen, not modified

    from scimba_jax.nonlinear_approximation.networks.icnn import ICNN

    net = ICNN(2, 1, [3], key=scimba.random.key(0))
    assert n_trainable(net) > 0
    out = fine_tune([base, net], "pissa", r=R)
    assert n_trainable(out) == _expected_params(base)  # ICNN: frozen, no adapter
    with pytest.raises(ValueError):
        fine_tune(ft, "pissa")
    with pytest.raises(ValueError):
        fine_tune(base, "nope")


@pytest.mark.parametrize("kind", KINDS)
def test_freeze_others(kind):
    """Default: only the adapters are active, also with a partial target and a
    non-Linear parameter; ``freeze_others=False`` freezes only the weight and bias
    of the targeted layers and keeps every other field active."""
    base = _mlp()
    n_old = n_trainable(base)
    ft = fine_tune(base, kind, targets=1, r=R)
    assert n_trainable(ft) == ft.layers[2].adapter.n_params()  # layers 0, 1 frozen
    free = fine_tune(base, kind, targets=1, freeze_others=False, r=R)
    n_last = 4 * 1 + 1  # weight and bias of the targeted layer, frozen
    assert n_trainable(free) == n_old - n_last + free.layers[2].adapter.n_params()
    both = fine_tune(base, kind, freeze_others=False, r=R)
    assert n_trainable(both) == _expected_params(base)  # all layers targeted
    assert n_trainable(base) == n_old  # the input keeps its roles

    # a non-Linear trainable parameter in the model is frozen too
    from scimba_jax.nonlinear_approximation.networks.icnn import ICNN

    net = ICNN(2, 1, [3], key=scimba.random.key(0))
    out = fine_tune([base, net], kind, freeze_others=False, r=R)
    assert n_trainable(out) == n_trainable(net) + _expected_params(base)
    out = fine_tune([base, net], kind, r=R)
    assert n_trainable(out) == _expected_params(base)
    # merging restores the original roles
    assert n_trainable(merge_adapters(out)) == n_old + n_trainable(net)


@pytest.mark.parametrize("kind", KINDS)
def test_merge_keeps_user_roles(kind):
    """A field frozen by the user before ``fine_tune`` is still frozen after the
    merge (also with ``freeze_others=False``), and the treedef is the original."""
    from scimba_jax.utils.scimba_pytree import trainable

    for freeze_others in (True, False):
        base = _mlp()
        trainable(base.layers[0], False, field="bias")  # user choice
        n_old = n_trainable(base)
        assert n_old == 37 - 4
        td = scimba.tree_util.tree_structure(base)
        ft = fine_tune(base, kind, targets=1, freeze_others=freeze_others, r=R)
        merged = merge_adapters(ft)
        assert n_trainable(merged) == n_old
        assert scimba.tree_util.tree_structure(merged) == td
        assert merged.layers[0]._trainable_field_roles == {"bias": False}
        assert not hasattr(merged.layers[1], "_trainable_field_roles")
        assert not hasattr(merged.layers[1], "_finetune_prev_roles")
