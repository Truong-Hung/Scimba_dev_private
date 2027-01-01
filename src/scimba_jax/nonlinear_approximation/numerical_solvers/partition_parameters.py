"""Module for partition/combine functions."""

from typing import Any, Callable, Sequence

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
)
from scimba_jax.utils.scimba_pytree import (  # noqa: F401
    TRAINABLE_ATTRIBUTE,
    TRAINABLE_FIELDS_ATTRIBUTE,
    ScimbaPytree,
    trainable,
)

PARTITION_FUNCTION_TYPE = Callable[[AbstractApproxSpace], tuple[Any, Any]]
COMBINE_FUNCTION_TYPE = Callable[[Any, Any], AbstractApproxSpace]


def default_partition(space: AbstractApproxSpace) -> tuple:
    """Default active/frozen split: everything active, ``dofsl`` included.

    For a space holding variables, pass ``partition=auto_partition,
    combine=auto_combine`` (the ``Projector`` default).

    Args:
        space: The approximation space to partition.

    Returns:
        ``(space, None)``.
    """
    return space, None


def default_combine(
    active_params: AbstractApproxSpace, frozen_params: Any
) -> AbstractApproxSpace:
    """Inverse of :func:`default_partition`.

    Args:
        active_params: The active-params half of the split.
        frozen_params: Unused (always ``None`` from :func:`default_partition`).

    Returns:
        ``active_params`` unchanged.
    """
    return active_params


# The declarative partition: the role is read from `trainable`, never from
# `dynamic()`; `trainable` is re-exported from `scimba_pytree`.


def trainable_boundary(node: Any) -> bool | None:
    """The instance mark of a node: active, frozen, or none.

    ``True``/``False`` mark a subtree active/frozen; ``None`` means unmarked.

    Args:
        node: The pytree node to inspect.

    Returns:
        ``True``/``False`` if ``node`` is a boundary, ``None`` otherwise.
    """
    marked = getattr(node, TRAINABLE_ATTRIBUTE, None)
    if marked is not None:
        return bool(marked)
    return None


def is_trainable(node: Any) -> bool:
    """Whether a node is marked active (see :func:`trainable_boundary`).

    Args:
        node: The pytree node to inspect.

    Returns:
        Whether ``node`` is a boundary with ``True``.
    """
    return trainable_boundary(node) is True


def _named_children(node: Any) -> list[tuple[str, Any]] | None:
    """``[(field_name, child), ...]``, or ``None`` for a hand-written flatten."""
    flatten = getattr(node, "tree_flatten", None)
    if flatten is None:
        return None
    try:
        children, aux = flatten()
    except Exception:  # not a pytree node we can read: treat as opaque
        return None
    if not (isinstance(aux, dict) and "unmarked_dynamic_names" in aux):
        return None
    cls = type(node)
    names = (
        *cls._dynamic_coefficients,
        *cls._trainable_coefficients,
        *cls._frozen_coefficients,
        *aux["unmarked_dynamic_names"],
    )
    return list(zip(names, children))


def _leaf_status(tree: Any) -> list[tuple[Any, bool]]:
    """Every leaf of ``tree``, with whether an optimiser may move it."""
    out: list = []

    def freeze(node):
        for leaf in scimba.tree_util.tree_leaves(node):
            out.append((leaf, False))

    def walk(node, declared_active):
        if getattr(node, TRAINABLE_ATTRIBUTE, None) is False:
            freeze(node)
            return

        if scimba.tree_util.all_leaves([node]):
            out.append((node, bool(declared_active)))
            return

        named = _named_children(node)
        if named is not None:
            cls = type(node)
            declared = {
                **{n: True for n in cls._trainable_coefficients},
                **{n: False for n in cls._frozen_coefficients},
                # Instance roles (`trainable(..., field=)`) override the class.
                **getattr(node, TRAINABLE_FIELDS_ATTRIBUTE, {}),
            }
            for name, child in named:
                walk(child, declared.get(name, False))
            return

        # A plain container or hand-written flatten: transparent. Per-field
        # roles cannot be matched to names there, so they raise.
        cls = type(node)
        if (
            getattr(cls, "_trainable_coefficients", ())
            or getattr(cls, "_frozen_coefficients", ())
            or getattr(node, TRAINABLE_FIELDS_ATTRIBUTE, None)
        ):
            raise TypeError(
                f"{cls.__name__} declares a per-field role but writes "
                "`tree_flatten` by hand, so its children cannot be matched to "
                "field names. Delegate the flattening to `ScimbaPytree`."
            )
        for child in scimba.tree_util.tree_flatten(
            node, is_leaf=lambda x: x is not node
        )[0]:
            walk(child, declared_active)

    walk(tree, False)
    return out


class _FrozenPart:
    """Everything the optimiser must not move, as a JAX pytree.

    Frozen arrays are the children; the treedef and slot map are ``aux_data``.

    Args:
        leaves: The frozen arrays, in walk order.
        treedef: The treedef of the original (unsplit) pytree.
        slots: For each leaf of the original pytree, ``(is_active, index)``
            into the active or frozen leaves.
    """

    def __init__(
        self,
        leaves: Sequence[Any],
        treedef: scimba.tree_util.PyTreeDef,
        slots: Sequence[tuple[bool, int]],
    ):
        self.leaves = tuple(leaves)
        self.treedef = treedef
        self.slots = tuple(slots)

    def tree_flatten(
        self,
    ) -> tuple[
        tuple[Any, ...], tuple[scimba.tree_util.PyTreeDef, tuple[tuple[bool, int], ...]]
    ]:
        """Frozen arrays as children, structure as aux_data.

        Returns:
            ``(leaves, (treedef, slots))``.
        """
        return self.leaves, (self.treedef, self.slots)

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[scimba.tree_util.PyTreeDef, tuple[tuple[bool, int], ...]],
        children: tuple[Any, ...],
    ) -> "_FrozenPart":
        """Rebuild from the structure and the frozen arrays.

        Args:
            aux_data: ``(treedef, slots)``, as produced by :meth:`tree_flatten`.
            children: The frozen arrays, in walk order.

        Returns:
            The rebuilt :class:`_FrozenPart`.
        """
        treedef, slots = aux_data
        return cls(children, treedef, slots)


scimba.register_pytree_node_class(_FrozenPart)


def _split_on_trainable(
    tree: Any,
) -> tuple[tuple[Any, ...], list[Any], list[tuple[bool, int]]]:
    """``tree`` as (active leaves, frozen leaves, slots), positionally."""
    active, frozen_leaves, slots = [], [], []
    for leaf, is_active in _leaf_status(tree):
        if is_active:
            slots.append((True, len(active)))
            active.append(leaf)
        else:
            slots.append((False, len(frozen_leaves)))
            frozen_leaves.append(leaf)
    return tuple(active), frozen_leaves, slots


def _reject_shared_active_leaves(active: Sequence[Any]) -> None:
    """Refuse the same object appearing twice among the active leaves."""
    if scimba.is_compiling():
        # BACKEND DIFFERENCE (torch): under torch.compile an `id()` becomes a
        # guard on object identity, and every training step brings new arrays:
        # one recompilation per epoch. The check is about concrete objects; the
        # eager calls before compiling (and JAX, always) still make it.
        return
    seen: dict[int, int] = {}
    for index, leaf in enumerate(active):
        first = seen.setdefault(id(leaf), index)
        if first != index:
            raise ValueError(
                "the same array object is an ACTIVE parameter in two places "
                f"(slots {first} and {index}, shape "
                f"{getattr(leaf, 'shape', '?')}). A pytree cannot keep that "
                "sharing across a `jit` boundary -- it would become two "
                "independent tracers, and the parameter count would differ "
                "inside and outside the traced code. Express the sharing "
                "structurally instead: let the container own ONE copy (the "
                "`shared_pde` pattern) so the object appears once in "
                "`children`. If the copies were meant to be independent, note "
                "that `scimba.xp.asarray(a) is a` -- use `scimba.xp.array` to actually "
                "copy."
            )


def auto_partition(space: Any) -> tuple[tuple[Any, ...], "_FrozenPart"]:
    """Split a pytree into its declared trainable leaves and a frozen part.

    Invariant: the active size equals the sum of the declared trainable fields.

    Args:
        space: Any pytree (an approximation space, a scheme, a container).

    Returns:
        ``(active, frozen)`` for :func:`auto_combine`.
    """
    treedef = scimba.tree_util.tree_structure(space)
    active, frozen_leaves, slots = _split_on_trainable(space)
    _reject_shared_active_leaves(active)
    return active, _FrozenPart(frozen_leaves, treedef, slots)


def n_trainable(tree: Any) -> int:
    """Number of trainable reals of a pytree: the optimiser's ``n_theta``.

    Args:
        tree: Any pytree.

    Returns:
        The total size of the declared trainable leaves.
    """
    active, _ = auto_partition(tree)
    return sum(
        int(scimba.xp.size(leaf)) for leaf in scimba.tree_util.tree_leaves(active)
    )


def auto_combine(active: Sequence[Any], frozen: "_FrozenPart") -> Any:
    """Put :func:`auto_partition`'s active leaves back where they came from.

    Args:
        active: The active leaves, as returned by :func:`auto_partition`.
        frozen: The frozen part, as returned by :func:`auto_partition`.

    Returns:
        The recombined pytree.
    """
    leaves = [
        active[index] if is_active else frozen.leaves[index]
        for is_active, index in frozen.slots
    ]
    return scimba.tree_util.tree_unflatten(frozen.treedef, leaves)


def has_trainable_leaf(obj: Any) -> bool:
    """Whether ``obj`` declares a leaf an optimiser may move.

    Args:
        obj: Any pytree, or None.

    Returns:
        True when one of its leaves is active under the ``trainable`` rules.
    """
    if obj is None:
        return False
    return any(active for _, active in _leaf_status(obj))
