"""Functional API of the fine-tuning (``fine_tune``, ``merge_adapters``...).

All functions take a model (any pytree holding :class:`Linear` layers) and
return a NEW model: the input is never modified. They walk the model with
``tree_map(..., is_leaf=Linear)``, so no network class has to know about them.

Mechanism (variant B, see ``doc_math/01_adapters.html``):

* ``Linear.adapter`` is a plain class attribute (``None``): a model without
  adapter has the treedef, the ``n_theta`` and the checkpoints it always had;
* ``fine_tune`` puts an adapter in ``layer.adapter`` (the stacked layers of a
  :class:`ScannedMLP` get one stacked adapter) and freezes the base weight and
  bias of the targeted layers and, by default, every OTHER trainable field of
  the model, with per-instance field roles (``trainable(node, False,
  field=...)``); the fields of the adapter are declared ``trainable(True)`` by
  the adapter class. The previous role of each field is recorded on the node;
* the spectral weights of the FNO layers (:class:`SpectralLinear`,
  :class:`ModulatedSpectralLinear`) are adapted only on request
  (``fine_tune(..., spectral="spectral_modescale")``): same mechanism, with the
  adapter on ``SpectralLinear.adapter`` (``doc_math/03_spectral_adapters.html``);
* ``merge_adapters`` folds the adapters into the weights and restores the
  roles that were there before ``fine_tune`` (the user's own roles stay): the
  treedef is the original one.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import scimba
from scimba_jax.neural_operator.layers.grid_based.spectral_linear import (
    ModulatedSpectralLinear,
    SpectralLinear,
)
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.nonlinear_approximation.fine_tuning.bias import BiasAdapter
from scimba_jax.nonlinear_approximation.fine_tuning.diag import Diag
from scimba_jax.nonlinear_approximation.fine_tuning.dora import DoRA
from scimba_jax.nonlinear_approximation.fine_tuning.lokr import LoKr
from scimba_jax.nonlinear_approximation.fine_tuning.lora import LoRA
from scimba_jax.nonlinear_approximation.fine_tuning.oft import OFT
from scimba_jax.nonlinear_approximation.fine_tuning.pissa import PiSSA
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_adapter import (
    SpectralAdapter,
)
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_lora import SpectralLoRA
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_modescale import (
    SpectralModeScale,
)
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_tucker import (
    SpectralTucker,
)
from scimba_jax.nonlinear_approximation.fine_tuning.svf import SVF
from scimba_jax.nonlinear_approximation.fine_tuning.vera import VeRA
from scimba_jax.nonlinear_approximation.networks.icnn import ICNN, PICNN
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.scanned_mlp import ScannedMLP
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleLayer,
    InvertibleNet,
)
from scimba_jax.utils.scimba_pytree import (
    TRAINABLE_FIELDS_ATTRIBUTE,
    ScimbaPytree,
    trainable,
)

#: Adapter families by name.
ADAPTERS: dict[str, type[Adapter]] = {
    "pissa": PiSSA,
    "lora": LoRA,
    "dora": DoRA,
    "lokr": LoKr,
    "svf": SVF,
    "vera": VeRA,
    "oft": OFT,
    "diag": Diag,
    "bias": BiasAdapter,
}

#: Adapters of the spectral weights of the FNO layers (opt-in, ``spectral=``).
SPECTRAL_ADAPTERS: dict[str, type[SpectralAdapter]] = {
    "spectral_lora_shared": SpectralLoRA,
    "spectral_tucker": SpectralTucker,
    "spectral_modescale": SpectralModeScale,
}

#: Containers whose layers read ``weight`` directly (convexity, symplecticity,
#: invertibility): never adapted by default, and their layers are frozen.
DEFAULT_EXCLUDED_TYPES: tuple[type, ...] = (ICNN, PICNN, InvertibleLayer, InvertibleNet)

_TargetSpec = int | str | Callable[[str, Linear], bool]


def _is_node(n: Any) -> bool:
    """Layers that can receive an adapter, and the containers left alone."""
    return isinstance(n, (Linear, *DEFAULT_EXCLUDED_TYPES)) or _is_scan(n)


def _is_scan(n: Any) -> bool:
    """A :class:`ScannedMLP` with at least one stacked layer."""
    return isinstance(n, ScannedMLP) and n.scan_weight.shape[0] > 0


def _is_layer(n: Any) -> bool:
    return isinstance(n, Linear) or _is_scan(n)


def _is_spectral(n: Any) -> bool:
    """A layer that holds spectral weights."""
    return isinstance(n, (SpectralLinear, ModulatedSpectralLinear))


def _collect_spectral(node: Any, path: str, out: list[tuple[str, Any]]) -> None:
    """Append ``(path, node)`` for every spectral weight layer, in tree order."""
    if _is_spectral(node):
        out.append((path, node))
        return
    for name, child in _children(node):
        _collect_spectral(child, f"{path}.{name}" if path else name, out)


def _children(node: Any) -> list[tuple[str, Any]]:
    """Named children of a pytree node, in the order of ``tree_flatten``."""
    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        _named_children,
    )

    named = _named_children(node)
    if named is not None:
        return named
    if isinstance(node, dict):
        return [(str(k), node[k]) for k in sorted(node)]
    if isinstance(node, (list, tuple)):
        return [(str(i), c) for i, c in enumerate(node)]
    flatten = getattr(node, "tree_flatten", None)
    if flatten is not None:
        return [(str(i), c) for i, c in enumerate(flatten()[0])]
    return []


def _collect(node: Any, path: str, out: list[tuple[str, Any]]) -> None:
    """Append ``(path, node)`` for every Linear / excluded container, in tree order."""
    if _is_scan(node):  # the stacked layers, then the first and last Linear
        out.append((f"{path}.scan" if path else "scan", node))
    elif _is_node(node):
        out.append((path, node))
        return
    for name, child in _children(node):
        _collect(child, f"{path}.{name}" if path else name, out)


def _matches(spec: _TargetSpec, path: str, layer: Linear, index: int) -> bool:
    if callable(spec):
        return bool(spec(path, layer))
    if isinstance(spec, int):
        return index == spec
    return path == spec or path.startswith(spec + ".") or path.endswith("." + spec)


def _select(
    entries: list[tuple[str, Any]],
    targets: Any,
    exclude: Sequence[_TargetSpec],
    is_target: Callable[[Any], bool] = _is_layer,
) -> list[bool]:
    """Which entries get an adapter."""
    eligible = [
        is_target(node) and not any(_matches(e, p, node, i) for e in exclude)
        for i, (p, node) in enumerate(entries)
    ]
    chosen = list(eligible)
    if targets is None:
        return chosen
    if isinstance(targets, int) and not isinstance(targets, bool):
        idx = [i for i, ok in enumerate(eligible) if ok]
        keep = set(idx[-targets:]) if targets > 0 else set()
        return [i in keep for i in range(len(entries))]
    specs = (
        [targets] if (isinstance(targets, str) or callable(targets)) else list(targets)
    )
    return [
        ok and any(_matches(s, p, node, i) for s in specs)
        for i, (ok, (p, node)) in enumerate(zip(eligible, entries))
    ]


def _fresh(model: Any) -> Any:
    """A structural copy of ``model``: new nodes, the same arrays.

    The nodes of the copy may be modified in place without touching ``model``.
    """
    return scimba.tree_util.tree_map(lambda x: x, model)


def _all_pytree_nodes(model: Any) -> list[ScimbaPytree]:
    """Every :class:`ScimbaPytree` node of ``model`` (parents before children)."""
    nodes: list[ScimbaPytree] = []

    def visit(n):
        if isinstance(n, ScimbaPytree):
            nodes.append(n)
        return False

    scimba.tree_util.tree_leaves(model, is_leaf=visit)
    return nodes


#: Per-instance record ``{field: previous role or None}`` of the roles that
#: ``fine_tune`` set on a node (``None``: the field had no instance role).
_ADDED_ROLES_ATTRIBUTE = "_finetune_prev_roles"


def _set_role(node: ScimbaPytree, name: str, value: bool) -> None:
    """Set the instance role of a field, remembering the first previous state."""
    prev = dict(vars(node).get(_ADDED_ROLES_ATTRIBUTE, {}))
    if name not in prev:
        prev[name] = dict(getattr(node, TRAINABLE_FIELDS_ATTRIBUTE, {})).get(name)
    setattr(node, _ADDED_ROLES_ATTRIBUTE, prev)
    trainable(node, value, field=name)


def _freeze_others(model: Any) -> None:
    """Freeze, in place, every trainable field of the nodes of ``model``.

    Uses the per-field role of the trainable mechanism
    (``trainable(node, False, field=name)``); nothing else is touched.
    """
    for node in _all_pytree_nodes(model):
        for name in type(node)._trainable_coefficients:
            _set_role(node, name, False)


def _freeze_base(node: Any) -> None:
    """Freeze, in place, the weight and bias of a targeted layer."""
    names = (
        ("weight", "bias") if isinstance(node, Linear) else ("scan_weight", "scan_bias")
    )
    for name in names:
        _set_role(node, name, False)


def _restore_roles(model: Any) -> None:
    """Undo, in place, the roles added by ``fine_tune`` (the user's ones stay)."""
    for node in _all_pytree_nodes(model):
        prev = vars(node).get(_ADDED_ROLES_ATTRIBUTE)
        if prev is None:
            continue
        roles = dict(getattr(node, TRAINABLE_FIELDS_ATTRIBUTE, {}))
        for name, old in prev.items():
            if old is None:
                roles.pop(name, None)
            else:
                roles[name] = old
        if roles:
            setattr(node, TRAINABLE_FIELDS_ATTRIBUTE, roles)
        elif TRAINABLE_FIELDS_ATTRIBUTE in vars(node):
            delattr(node, TRAINABLE_FIELDS_ATTRIBUTE)
        delattr(node, _ADDED_ROLES_ATTRIBUTE)


def _resolve_spectral(adapter: str | type[SpectralAdapter]) -> type[SpectralAdapter]:
    if isinstance(adapter, str):
        try:
            return SPECTRAL_ADAPTERS[adapter.lower()]
        except KeyError:
            raise ValueError(
                f"unknown spectral adapter {adapter!r}; "
                f"available: {sorted(SPECTRAL_ADAPTERS)}"
            ) from None
    return adapter


def _resolve(adapter: str | type[Adapter]) -> type[Adapter]:
    if isinstance(adapter, str):
        try:
            return ADAPTERS[adapter.lower()]
        except KeyError:
            raise ValueError(
                f"unknown adapter {adapter!r}; available: {sorted(ADAPTERS)}"
            ) from None
    return adapter


def fine_tune(
    model: Any,
    adapter: str | type[Adapter] | None = "pissa",
    targets: Any = None,
    exclude: Sequence[_TargetSpec] = (),
    *,
    spectral: str | type[SpectralAdapter] | None = None,
    spectral_targets: Any = None,
    spectral_cfg: dict[str, Any] | None = None,
    freeze_others: bool = True,
    key: scimba.Array | None = None,
    **cfg: Any,
) -> Any:
    """Return a copy of ``model`` in fine-tuning mode.

    The targeted layers receive an adapter. With ``freeze_others=True`` (the
    default) every other trainable field of the model is frozen (weights and
    biases of all layers, targeted or not, and the non-:class:`Linear`
    parameters), so that only the adapter parameters are active for
    ``auto_partition``. The output of the returned model equals the output of
    ``model`` (up to rounding).

    Args:
        model: Any pytree holding :class:`Linear` layers.
        adapter: Family name (see :data:`ADAPTERS`) or an :class:`Adapter` class
            for the :class:`Linear` layers; ``None`` leaves them alone (to adapt
            the spectral weights only).
        targets: ``None`` (every eligible layer), an ``int`` k (the last k
            eligible layers in tree order), a path name (``"layers.1"``, matches
            the layer or what is below; ``"scan"`` is the stacked part of a
            :class:`ScannedMLP`), a layer index, a callable ``(path, layer) ->
            bool``, or a sequence of those.
        exclude: Same kinds of specs, removed from the targets.
        spectral: Opt-in adapter of the spectral weights of the FNO layers
            (:class:`SpectralLinear`, :class:`ModulatedSpectralLinear`): a
            family name of :data:`SPECTRAL_ADAPTERS` or a
            :class:`SpectralAdapter` class. ``None`` (default): the spectral
            weights are not adapted (and are frozen with ``freeze_others``).
        spectral_targets: Which spectral layers (``None``: all; same kinds of
            specs as ``targets``, paths such as ``"blocks.0.spectral.linear"``).
        spectral_cfg: Options of the spectral family (``r=``, ``per_mode=``...).
        freeze_others: Freeze all the other trainable fields (default). With
            ``False`` only the weight and bias of the targeted layers are
            frozen (an adapter plus a free ``W`` is redundant): all the other
            trainable fields keep their role and are trained with the adapters.
        key: Random key (``jax.random.key(0)`` by default); one sub-key per layer.
        **cfg: Options of the family (``r=``, ``alpha=``, ``rs=``...).

    Returns:
        The fine-tuning model; ``model`` is untouched.

    Raises:
        ValueError: if ``model`` already holds adapters, or no layer is targeted,
            or neither ``adapter`` nor ``spectral`` is given.
    """
    cls = None if adapter is None else _resolve(adapter)
    scls = None if spectral is None else _resolve_spectral(spectral)
    if cls is None and scls is None:
        raise ValueError("nothing to do: give an adapter and/or a spectral family")
    new = _fresh(model)
    entries: list[tuple[str, Any]] = []
    _collect(new, "", entries)
    spec_entries: list[tuple[str, Any]] = []
    _collect_spectral(new, "", spec_entries)
    if any(_is_layer(n) and n.adapter is not None for _, n in entries) or any(
        n.adapter is not None for _, n in spec_entries
    ):
        raise ValueError("the model already has adapters: merge_adapters first")
    chosen = _select(entries, targets, exclude) if cls is not None else []
    chosen = chosen or [False] * len(entries)
    if cls is not None and not any(chosen):
        raise ValueError("no Linear layer is targeted")
    spec_chosen = [False] * len(spec_entries)
    if scls is not None:
        spec_chosen = _select(spec_entries, spectral_targets, (), _is_spectral)
        if not any(spec_chosen):
            raise ValueError("no spectral layer is targeted")
    key = scimba.random.key(0) if key is None else key
    if freeze_others:
        _freeze_others(new)
    for i, ((_, node), ok) in enumerate(zip(spec_entries, spec_chosen)):
        if not ok:
            continue
        k = scimba.random.fold_in(scimba.random.fold_in(key, 10_000_000), i)
        ad, wr, wi = scls.init(
            node.weight_real,
            node.weight_imag,
            key=k,
            n_mode_axes=len(node.mode_shape),
            **(spectral_cfg or {}),
        )
        node.weight_real, node.weight_imag, node.adapter = wr, wi, ad
        if not freeze_others:  # an adapter plus free weights is redundant
            for name in ("weight_real", "weight_imag"):
                _set_role(node, name, False)
    for i, (node, ok) in enumerate(zip((n for _, n in entries), chosen)):
        if not ok:
            continue
        k = scimba.random.fold_in(key, i)
        if isinstance(node, Linear):
            ad, base = cls.init(node.weight, key=k, **cfg)
        else:  # stacked layers: one adapter per layer, stacked on axis 0
            keys = scimba.random.split(k, node.scan_weight.shape[0])
            ad, base = scimba.vmap(lambda w, kk: cls.init(w, key=kk, **cfg))(
                node.scan_weight, keys
            )
            node.scan_weight = base
            node.adapter = ad
            continue
        node.weight = base
        node.adapter = ad
    if not freeze_others:  # an adapter plus a free W is redundant (gauge)
        for node, ok in zip((n for _, n in entries), chosen):
            if ok:
                _freeze_base(node)
    return new


def merge_adapters(model: Any) -> Any:
    """Fold every adapter into its weight: a classic model, original treedef.

    The adapters and the per-field roles set by :func:`fine_tune` are removed
    (roles set by the user before :func:`fine_tune` are kept), so the result
    is trainable as the original model was and its output equals the one of
    the fine-tuned model. (A bias adapter on a layer without bias gives the
    layer a bias.)

    Args:
        model: A pytree, with or without adapters.

    Returns:
        A new model without adapters.
    """
    new = _fresh(model)
    entries: list[tuple[str, Any]] = []
    _collect(new, "", entries)
    spec_entries: list[tuple[str, Any]] = []
    _collect_spectral(new, "", spec_entries)
    for _, node in spec_entries:
        if node.adapter is None:
            continue
        node.weight_real, node.weight_imag = node.adapter.merge(
            node.weight_real, node.weight_imag
        )
        del node.adapter
    for _, node in entries:
        if not _is_layer(node) or node.adapter is None:
            continue
        if isinstance(node, Linear):
            node.weight = node.adapter.merge(node.weight)
            node.bias = node.adapter.merge_bias(node.bias)
        else:
            node.scan_weight = scimba.vmap(lambda a, w: a.merge(w))(
                node.adapter, node.scan_weight
            )
            node.scan_bias = scimba.vmap(lambda a, b: a.merge_bias(b))(
                node.adapter, node.scan_bias
            )
        del node.adapter
    _restore_roles(new)
    return new
