"""``ScimbaPytree``: a base class that registers every subclass as a JAX pytree.

A field goes to ``children`` if it carries a ``scimba.xp`` leaf, to ``aux_data``
otherwise. ``dynamic()`` and ``trainable`` declare what the value cannot say.
"""

from __future__ import annotations

import functools
import hashlib
import os
import shutil
import warnings
from abc import ABC
from typing import Any, Sequence

import numpy as np
from orbax.checkpoint import v1 as ocp

import scimba
from scimba_jax import (
    get_verbosity,
)
from scimba_jax.utils.paths import (
    DEFAULT_PATH_FOR_SAVING,
    FOLDER_FOR_SAVED_PROJECTORS,
    get_dirpath_for_save,
)
from scimba_jax.utils.typing_protocols import (
    NDARRAY_TYPE,
)

#: Whether a compiled torch function reads the static arrays as tensors made
#: outside the trace (see ``_HashableArray``).
_STATIC_TENSORS = scimba.get_backend() == "torch"

#: Whether the values of ``scimba.static_value`` methods travel in the aux_data
#: (torch only: see :func:`scimba.static_value`).
_STATIC_VALUES_IN_AUX = scimba.get_backend() == "torch"


@functools.cache
def _static_value_names(klass: type) -> tuple[str, ...]:
    """The names of the ``scimba.static_value`` methods of ``klass``, sorted."""
    return tuple(
        sorted(
            {
                name
                for base in klass.__mro__
                for name, attr in vars(base).items()
                if getattr(getattr(attr, "fget", attr), "_scimba_static_value", False)
            }
        )
    )


def _static_values(obj: Any) -> tuple:
    """The ``scimba.static_value`` methods of ``obj``'s class, evaluated."""
    return tuple((name, getattr(obj, name)) for name in _static_value_names(type(obj)))


class _StaticCaches:
    """The static-derived caches of an object, for the object a flatten rebuilds.

    BACKEND DIFFERENCE (torch): an object rebuilt inside a compiled function
    starts with an empty ``__dict__`` cache, and recomputing a topology table
    there is numpy that torch.compile traces as tensors (data-dependent
    integers, or a recompilation). The caches named by
    ``_scimba_static_caches`` derive from the aux_data alone, so two equal
    treedefs have equal caches: this wrapper compares equal to any other and
    adds nothing to the hash. It reads the source ``__dict__`` when used, so a
    cache filled after the flatten is handed on too.

    Args:
        source: The ``__dict__`` of the flattened object.
        names: The cache keys to hand on.
    """

    __slots__ = ("source", "names")

    def __init__(self, source: dict, names: tuple[str, ...]):
        self.source = source
        self.names = names

    def present(self) -> dict:
        """The named caches the source holds now."""
        return {k: self.source[k] for k in self.names if k in self.source}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StaticCaches)

    def __hash__(self) -> int:
        return 0


class KeyEquality:
    """Value ``__eq__`` and ``__hash__`` on :meth:`_eq_key`.

    For an object that sits in an ``aux_data``: JAX compares the ``aux_data``
    to reuse an executable, so two objects built alike must be equal (root
    CLAUDE.md, compilation). Equal when of the same class with equal keys.
    """

    def _eq_key(self) -> Any:
        """What distinguishes two objects of this class."""
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        """Same class and equal :meth:`_eq_key`."""
        if type(other) is not type(self):
            return NotImplemented
        return self._eq_key() == other._eq_key()

    def __hash__(self) -> int:
        """Hash of :meth:`_eq_key`."""
        return hash(self._eq_key())


def array_digest(arrays: Any) -> str:
    """The sha1 of the shape, dtype and bytes of each array, a host-side value key.

    Args:
        arrays: An iterable of arrays (numpy, or concrete backend arrays).

    Returns:
        The hex digest.
    """
    digest = hashlib.sha1()
    for array in arrays:
        array = np.ascontiguousarray(np.asarray(array))
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def pytree_value_key(obj: Any) -> tuple:
    """A hashable key for the value of a pytree: its treedef and leaf digest.

    Args:
        obj: A pytree with concrete leaves.

    Returns:
        ``(treedef, digest)``.
    """
    leaves, treedef = scimba.tree_util.tree_flatten(obj)
    return treedef, array_digest(leaves)


class _HashableArray:
    """A numpy array with value ``__eq__`` and ``__hash__``, for ``aux_data``.

    Args:
        array: The array to wrap.
    """

    array: np.ndarray

    __slots__ = ("array", "tensor", "_hash")

    def __init__(self, array: NDARRAY_TYPE | np.ndarray):
        # A concrete jax array becomes numpy; a tracer cannot be wrapped.
        self.array = np.asarray(array)
        self._hash = None
        # BACKEND DIFFERENCE (torch): the tensor a compiled function reads in
        # place of the array, made once here, outside any trace (dynamo crashes
        # on numpy constants turned into tensors while tracing).
        self.tensor = (
            scimba.xp.asarray(self.array)
            if _STATIC_TENSORS and not scimba.is_compiling()
            else None
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _HashableArray):
            return NotImplemented
        a, b = self.array, other.array
        return self is other or (
            a.shape == b.shape
            and a.dtype == b.dtype
            and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
        )

    def __hash__(self) -> int:
        # Cached: JAX hashes the treedef at every dispatch. Equal arrays hash
        # alike: -0.0 as 0.0, every NaN as one NaN (utils NOTES).
        if self._hash is None:
            a = self.array
            if a.dtype.kind in "fc":
                a = np.where(np.isnan(a), np.nan, a + 0.0).astype(a.dtype)
            self._hash = hash((a.shape, a.dtype.str, a.tobytes()))
        return self._hash


class _FlattenWrapped(_HashableArray):
    """An array wrapped by the generic flatten, the only kind it unwraps.

    Keeps its ``source`` array so the next flatten can reuse the same wrapper.

    Args:
        array: The array to wrap.
    """

    __slots__ = ("source",)

    def __init__(self, array: NDARRAY_TYPE | np.ndarray):
        super().__init__(array)
        self.source = array


def _wrap_static_arrays(
    val: Any, previous: dict | None = None, used: dict | None = None
) -> Any:
    """Wrap the array leaves of plain dicts, lists and tuples in ``_FlattenWrapped``."""
    if isinstance(val, (np.ndarray, scimba.xp.ndarray)):
        wrapped = None if previous is None else previous.get(id(val))
        if wrapped is None or not (wrapped.source is val or wrapped.array is val):
            wrapped = _FlattenWrapped(val)
        if used is not None:
            used[id(val)] = wrapped
        return wrapped
    if isinstance(val, dict):
        return {k: _wrap_static_arrays(v, previous, used) for k, v in val.items()}
    if isinstance(val, list):
        return [_wrap_static_arrays(v, previous, used) for v in val]
    if isinstance(val, tuple):
        return tuple(_wrap_static_arrays(v, previous, used) for v in val)
    return val


def _unwrapped_aux(aux_data: dict) -> tuple:
    """The static fields of an aux_data, unwrapped: ``(seen, static, unmarked)``.

    Args:
        aux_data: The auxiliary data of a flatten.

    Returns:
        The wrappers met, the explicit static fields and the unmarked ones.
    """
    # Not memoised by aux_data: a lookup in a module dict is guarded by
    # torch.compile, and the aux_data objects change at every eager flatten
    # (one recompilation per training call, measured).
    seen: dict = {}
    static = _unwrap_static_arrays(aux_data["static"], seen)
    unmarked_static = _unwrap_static_arrays(aux_data["unmarked_static"], seen)
    return seen, static, unmarked_static


def _freeze_for_key(val: Any) -> Any:
    """Turn auxiliary data into a hashable equivalent, without losing information."""
    if isinstance(val, dict):
        return tuple(
            sorted(
                ((k, _freeze_for_key(v)) for k, v in val.items()),
                key=lambda kv: str(kv[0]),
            )
        )
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_for_key(v) for v in val)
    if isinstance(val, (np.ndarray, scimba.xp.ndarray)):
        return _HashableArray(val)
    return val


def _unwrap_static_arrays(val: Any, seen: dict | None = None) -> Any:
    """Inverse of :func:`_wrap_static_arrays` (same identity-preserving recursion)."""
    # A wrapper a class stored itself is left as it is.
    if type(val) is _FlattenWrapped:
        if seen is not None:
            seen[id(val.array)] = val
        if _STATIC_TENSORS and val.tensor is not None and scimba.is_compiling():
            return val.tensor
        return val.array
    if isinstance(val, dict):
        return {k: _unwrap_static_arrays(v, seen) for k, v in val.items()}
    if isinstance(val, list):
        return [_unwrap_static_arrays(v, seen) for v in val]
    if isinstance(val, tuple):
        return tuple(_unwrap_static_arrays(v, seen) for v in val)
    return val


class _DynamicDefault:
    """Sentinel placed as a class-level default to mark a field as dynamic.

    Args:
        default: the field
    """

    __slots__ = ("default",)

    def __init__(self, default: Any):
        self.default = default


def dynamic(default: Any = None) -> Any:
    """Class-level marker that puts a field in the pytree ``children``.

    For a value that carries no ``scimba.xp`` leaf and must still vary at run time.

    Args:
        default: The field's default value.

    Returns:
        The class-level sentinel.
    """
    return _DynamicDefault(default)


class _StaticDefault:
    """Sentinel placed as a class-level default to mark a field as static.

    Args:
        default: the field
    """

    __slots__ = ("default",)

    def __init__(self, default: Any):
        self.default = default


def static(default: Any = None) -> Any:
    """Class-level marker that forces a field holding ``scimba.xp`` into ``aux_data``.

    A last resort: write a constant as a Python scalar or a ``numpy`` array
    instead. Says nothing about gradients.

    Args:
        default: The field's default value.

    Returns:
        The class-level sentinel.
    """
    return _StaticDefault(default)


# Not named `_scimba_*`: `tree_flatten` drops those.
TRAINABLE_ATTRIBUTE = "_trainable_role"
#: Per-instance, per-field roles ``{field_name: bool}`` (``trainable(..., field=)``).
TRAINABLE_FIELDS_ATTRIBUTE = "_trainable_field_roles"


class _TrainableDefault:
    """Sentinel placed as a class-level default to declare a field's role.

    Args:
        role: whether the field is trainable.
        default: the field's default value.
    """

    def __init__(self, role: bool, default: Any = None):
        self.role = bool(role)
        self.default = default


def trainable(
    obj: Any = True,
    value: bool = True,
    default: Any = None,
    field: str | None = None,
) -> Any:
    """Declare what an optimiser may move.

    Class form ``sigma = trainable(True)`` declares a field (stored in
    ``children``). ``trainable(obj, False)`` freezes the whole subtree of
    ``obj``; ``trainable(obj, True)`` selects nothing.

    Args:
        obj: A ``bool`` for the class form (the role), else the object to mark.
        value: Instance form: ``False`` freezes ``obj``; with ``field``, the role.
        default: Class form: the field's default value.
        field: Name of one of ``obj``'s fields to declare instead of ``obj``.

    Returns:
        The class-level sentinel, or ``obj`` itself.
    """
    if isinstance(obj, bool):
        return _TrainableDefault(role=obj, default=default)
    if field is not None:
        roles = dict(getattr(obj, TRAINABLE_FIELDS_ATTRIBUTE, {}))
        roles[field] = bool(value)
        setattr(obj, TRAINABLE_FIELDS_ATTRIBUTE, roles)
        return obj
    setattr(obj, TRAINABLE_ATTRIBUTE, bool(value))
    return obj


def _public_vars(obj: Any) -> dict:
    """``vars(obj)`` without the ``_scimba_*`` caches and transient fields."""
    transient = getattr(type(obj), "_scimba_transient_fields", ())
    return {
        k: v
        for k, v in vars(obj).items()
        if not k.startswith("_scimba_") and k not in transient
    }


class ValueEquality:
    """Equality by type and attributes, for pytree nodes with no array.

    Only for classes whose attributes are plain Python values (no arrays, no
    bound methods).
    """

    def __eq__(self, other: Any) -> bool:
        """Whether two instances have the same type and the same attributes."""
        if type(self) is not type(other):
            return NotImplemented
        return _public_vars(self) == _public_vars(other)

    def __hash__(self) -> int:
        """Hash on the type alone: coarse, but consistent with ``__eq__``."""
        return hash(type(self))


def _fast_signature(value: Any, static_pytrees: list | None) -> Any:
    """The identity signature of a field's value, or ``None`` if it cannot have one.

    Identities all the way through the plain containers (tuple, list, dict),
    so that an in-place change of a container shows; a ScimbaPytree by
    identity (a static one is recorded: its own key, dropped by any
    assignment inside it, is checked); any other object by identity when it
    is a pytree leaf (it lands in the aux_data as itself and is compared
    live). ``None`` for another registered pytree (its classification reads
    its content). ``static_pytrees=None``: a check against a recorded
    signature (nothing is classified again).
    """
    if isinstance(value, ScimbaPytree):
        # inside a static field: every nested pytree sits in the aux_data
        if static_pytrees is not None:
            static_pytrees.append(value)
        return id(value)
    if isinstance(value, (tuple, list)):
        items = tuple(_fast_signature(v, static_pytrees) for v in value)
        return None if None in items else (type(value), id(value), items)
    if isinstance(value, dict):
        items = tuple((k, _fast_signature(v, static_pytrees)) for k, v in value.items())
        if any(v is None for _, v in items):
            return None
        return (dict, id(value), items)
    if static_pytrees is not None and not isinstance(
        value, (str, bytes, bool, int, float, complex, type(None))
    ):
        leaves = scimba.tree_util.tree_leaves(value)
        if not (len(leaves) == 1 and leaves[0] is value):
            return None
    return id(value)


def _fast_flatten_record(obj: Any, cached: tuple, static_names: set) -> Any:
    """What lets the next eager flatten of ``obj`` read ``cached`` back, or None.

    ``(cached, signature, static_pytrees)``: the identity signature of every
    field (:func:`_fast_signature`) and the static nested ScimbaPytree, each
    with its own record (checked recursively: a write bypassing its
    ``__setattr__`` keeps its key, not its fields' identities). The
    flatten's output is a function of the fields' identities, of the plain
    containers' contents and of the nested pytrees' classification: when
    none of them moved, the last flatten is the flatten.
    """
    static_pytrees: list = []
    signature = _object_signature(obj, static_pytrees, static_names)
    if signature is None:
        return None
    # each static nested pytree with its own record: a write that bypasses
    # its __setattr__ keeps its key but moves its fields' identities
    nested_records = []
    for nested in static_pytrees:
        nested._scimba_aux_key()
        nested_records.append((nested, nested.__dict__.get("_scimba_fast_flatten")))
    return cached, signature, tuple(nested_records)


def _holds_mutable(value: Any) -> bool:
    """Whether a plain container holds a list, dict or set (changeable in place)."""
    if isinstance(value, (list, dict, set)):
        return True
    if type(value) is tuple:
        return any(_holds_mutable(v) for v in value)
    return False


def _object_signature(obj: Any, static_pytrees: list, static_names: set) -> Any:
    """Per field ``(name, id, deep signature or None)`` (caches left out).

    A child (a field outside ``static_names``) is checked by identity only:
    it is read back live and its class is sticky. A static field holding no
    mutable container is checked by identity too (a tuple's content cannot
    change); the others by their signature.
    """
    transient = type(obj)._scimba_transient_fields
    out = []
    for name, value in tuple(vars(obj).items()):
        if name.startswith("_scimba_") or name in transient:
            continue
        if name not in static_names:
            out.append((name, id(value), None))
            continue
        signature = _fast_signature(value, static_pytrees)
        if signature is None:
            return None
        out.append((name, id(value), signature if _holds_mutable(value) else None))
    return tuple(out)


def _fast_flatten_valid(obj: Any, fast: tuple) -> bool:
    """Whether ``obj`` is unchanged since ``fast`` was recorded."""
    _, signature, static_pytrees = fast
    for p, record in static_pytrees:
        if "_scimba_aux_key_cache" not in p.__dict__:
            return False
        if record is not None and (
            p.__dict__.get("_scimba_fast_flatten") is not record
            or not _fast_flatten_valid(p, record)
        ):
            return False
    transient = type(obj)._scimba_transient_fields
    n = 0
    try:
        for name, value in obj.__dict__.items():
            if name.startswith("_scimba_") or name in transient:
                continue
            if n >= len(signature):
                return False
            recorded_name, recorded_id, deep = signature[n]
            if recorded_name != name or recorded_id != id(value):
                return False
            if deep is not None and _fast_signature(value, None) != deep:
                return False
            n += 1
    except RuntimeError:
        # another thread's flatten wrote a cache into the dict meanwhile (a
        # set-up step in a thread, utils NOTES): not provably unchanged
        return False
    return n == len(signature)


class StaticRef:
    """A box that keeps a value out of the pytree, whole in the ``aux_data``.

    For a value that carries arrays and must stay a program constant (a
    template, an object owned elsewhere). Equality and hash delegate to it.

    Args:
        value: The boxed object.
    """

    __slots__ = ("value",)

    def __init__(self, value: Any):
        self.value = value

    def __eq__(self, other: object) -> bool:
        """Equal when the boxed values are (identity first, then ``==``)."""
        if not isinstance(other, StaticRef):
            return NotImplemented
        if self.value is other.value:
            return True
        try:
            result = self.value == other.value
        except (TypeError, ValueError):  # arrays nested in containers
            return False
        return result if isinstance(result, bool) else False

    def __hash__(self) -> int:
        """The value's hash, or its type's when it has none."""
        try:
            return hash(self.value)
        except TypeError:
            return hash(type(self.value))

    def __repr__(self) -> str:
        """``StaticRef(<value>)``."""
        return f"StaticRef({self.value!r})"


#: From this many concrete trees, :func:`stack_pytrees` stacks on the host.
HOST_STACK_FROM = 64

#: Below this many bytes, concrete trees are stacked on the host: a compiled
#: stack costs 50 ms per new structure (measured: 80 programs, 4.2 s, on a
#: flux-aligned multigrid set-up), the copy through the host far less.
HOST_STACK_BYTES = 1 << 28


def stack_pytrees(*trees: Any, host: bool = False) -> Any:
    """Stack pytrees along a new leading axis on every leaf, in one compiled call.

    Many concrete trees (:data:`HOST_STACK_FROM` or more) are stacked on the
    host instead: the compiled call takes every leaf of every tree as an
    input, and its compilation grows with their number (NOTES).

    Args:
        *trees: Pytrees of one structure, array leaves of equal shapes.
        host: Stack concrete trees on the host whatever their number (set-up
            code that stacks each structure once: no program to compile).

    Returns:
        The stacked pytree, same structure.
    """
    from scimba_jax.utils.padded_batch import is_concrete

    if is_concrete(trees):
        leaves = scimba.tree_util.tree_leaves(trees)
        small = sum(np.prod(np.shape(a)) * 8 for a in leaves) <= HOST_STACK_BYTES
        if (host or len(trees) >= HOST_STACK_FROM or small) and all(
            isinstance(a, np.ndarray) or scimba.is_array(a) for a in leaves
        ):

            def host_stack(*xs):
                return scimba.xp.asarray(np.stack([scimba.to_numpy(x) for x in xs]))

            return scimba.tree.map(host_stack, *trees)
    return _stack_pytrees(*trees)


@scimba.jit
def _stack_pytrees(*trees: Any) -> Any:
    """The stacking of :func:`stack_pytrees`, compiled."""
    return scimba.tree.map(lambda *xs: scimba.xp.stack(xs), *trees)


@scimba.jit
def take_slot(stacked: Any, slot: Any) -> Any:
    """Leaf-wise ``a[slot]`` of a stacked pytree, in one compiled call.

    Args:
        stacked: A pytree whose leaves carry a leading stacking axis.
        slot: The index along that axis.

    Returns:
        The member's pytree, same structure, leading axis removed.
    """
    return scimba.tree.map(lambda a: a[slot], stacked)


def strip_weak_types(tree: Any) -> Any:
    """The same pytree with every weakly typed array leaf made strongly typed.

    Call it once before the first training step. Dtypes are unchanged.

    Args:
        tree: Any pytree.

    Returns:
        The same pytree; strongly typed leaves are returned as they are.
    """
    return scimba.tree.map(
        lambda x: (
            scimba.xp.asarray(x, dtype=x.dtype) if getattr(x, "weak_type", False) else x
        ),
        tree,
    )


def _is_dynamic_value(val: Any) -> bool:
    """Whether an unmarked attribute goes to ``children``.

    It does when it carries a ``scimba.xp.ndarray`` leaf, or a nested
    :class:`ScimbaPytree` with ``children`` of its own (a field declared
    ``dynamic()`` may hold a Python float).

    Args:
        val: The attribute's value.

    Returns:
        True for ``children``, False for ``aux_data``.
    """
    if _has_leaf(val, arrays=True):
        return True
    return _has_leaf(val, arrays=False) and _holds_declared_children(val)


def _has_leaf(val: Any, arrays: bool) -> bool:
    """Whether ``val`` has a pytree leaf (a ``scimba.xp.ndarray`` leaf if ``arrays``).

    ``tree_leaves`` stopped at the first leaf found: the walk of a field's
    whole subtree, once per enclosing level, was most of the first flatten
    of a container and its multigrid (utils NOTES).
    """
    if isinstance(val, scimba.xp.ndarray):
        return True
    if val is None:
        return False
    if isinstance(val, ScimbaPytree):
        return any(_has_leaf(child, arrays) for child in val.tree_flatten()[0])
    if type(val) in (list, tuple, dict):
        items = val.values() if type(val) is dict else val
        return any(_has_leaf(item, arrays) for item in items)
    leaves = scimba.tree_util.tree_leaves(val)
    if arrays:
        return any(isinstance(leaf, scimba.xp.ndarray) for leaf in leaves)
    return bool(leaves)


def _holds_declared_children(val: Any) -> bool:
    """Whether ``val`` holds a :class:`ScimbaPytree` whose flatten has leaves."""
    if isinstance(val, ScimbaPytree):
        return _has_leaf(val, arrays=False)
    if isinstance(val, (list, tuple)):
        return any(_holds_declared_children(item) for item in val)
    if isinstance(val, dict):
        return any(_holds_declared_children(item) for item in val.values())
    return False


def _checkpoint_tree(tree: Any) -> Any:
    """What orbax saves for ``tree``: itself on JAX.

    BACKEND DIFFERENCE (torch): orbax knows JAX pytrees only; on torch the
    leaves, as numpy arrays, in a list (the structure is the loader's ``self``).

    Args:
        tree: The pytree to save.

    Returns:
        The tree orbax reads and writes.
    """
    if scimba.get_backend() == "jax":
        return tree
    return [
        np.asarray(leaf) if isinstance(leaf, scimba.xp.ndarray) else leaf
        for leaf in scimba.tree_util.tree_leaves(tree)
    ]


def _from_checkpoint_tree(template: Any, loaded: Any) -> Any:
    """The pytree back from what orbax loaded, ``template`` giving its structure.

    Args:
        template: A pytree of the saved structure.
        loaded: What :func:`_checkpoint_tree` produced, as orbax read it back.

    Returns:
        The loaded pytree.

    Raises:
        ValueError: the saved leaves do not match the template's.
    """
    if scimba.get_backend() == "jax":
        return loaded
    expected = scimba.tree_util.tree_leaves(template)
    if len(expected) != len(loaded) or any(
        np.shape(a) != np.shape(b) for a, b in zip(expected, loaded, strict=True)
    ):
        # as orbax does on JAX, where it checks the structure itself
        raise ValueError("the saved pytree does not match the template's structure")
    treedef = scimba.tree_util.tree_structure(template)
    leaves = [
        scimba.xp.asarray(leaf) if isinstance(leaf, np.ndarray) else leaf
        for leaf in loaded
    ]
    return scimba.tree_util.tree_unflatten(treedef, leaves)


def _contains_prng_key(val: Any) -> bool:
    """Whether any leaf of ``val`` is a typed PRNG key array (dtype ``key<...>``)."""
    return any(
        isinstance(leaf, scimba.xp.ndarray)
        and scimba.xp.issubdtype(leaf.dtype, scimba.dtypes.prng_key)
        for leaf in scimba.tree_util.tree_leaves(val)
    )


class ScimbaPytree(ABC):
    """Base class that registers every subclass as a JAX pytree.

    Fields declared with ``static()``, ``dynamic()`` or ``trainable`` are
    placed as declared; any other attribute goes to ``children`` if it carries
    a ``scimba.xp`` leaf, to ``aux_data`` otherwise. Do not override the flatten.
    """

    _dynamic_coefficients: tuple[str, ...] = ()
    #: Fields forced into the aux_data via ``static()``.
    _static_coefficients: tuple[str, ...] = ()
    #: Fields declared via the class form of ``trainable``.
    _trainable_coefficients: tuple[str, ...] = ()
    _frozen_coefficients: tuple[str, ...] = ()
    #: ``__dict__`` caches derived from the aux_data alone (topology tables),
    #: handed to the object a flatten rebuilds (see ``_StaticCaches``).
    _scimba_static_caches: tuple[str, ...] = ()
    #: Attributes that hold a context during a call, not a value: outside the
    #: pytree, and setting one keeps the caches (it is set and reset around
    #: every evaluation; torch.compile replays those writes on the real object,
    #: which then recompiled at the next call). Give them a class default.
    _scimba_transient_fields: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs: dict):
        """Init subclasses."""
        super().__init_subclass__(**kwargs)
        new_dynamic = []
        new_static = []
        new_trainable = []
        new_frozen = []
        for name, val in list(vars(cls).items()):
            if isinstance(val, _TrainableDefault):
                if _contains_prng_key(val.default):
                    raise TypeError(
                        f"Field '{name}' of {cls.__name__} is declared trainable"
                        " and cannot hold a PRNG key: the key would enter the"
                        " ravelled active parameters, where every optimizer"
                        " corrupts it. A key must stay a plain dynamic field."
                    )
                (new_trainable if val.role else new_frozen).append(name)
                if val.default is not None:
                    setattr(cls, name, val.default)
                else:
                    delattr(cls, name)
            elif isinstance(val, _DynamicDefault):
                new_dynamic.append(name)
                if val.default is not None:
                    setattr(cls, name, val.default)
                else:
                    delattr(cls, name)
            elif isinstance(val, _StaticDefault):
                if _contains_prng_key(val.default):
                    raise TypeError(
                        f"Field '{name}' of {cls.__name__} is declared static"
                        " and cannot hold a PRNG key: a typed key cannot be"
                        " wrapped for the aux_data, and the aux_data is never"
                        " persisted by orbax. A key must stay a plain dynamic"
                        " field."
                    )
                new_static.append(name)
                if val.default is not None:
                    setattr(cls, name, val.default)
                else:
                    delattr(cls, name)
        parent_dynamic = next(
            (
                getattr(b, "_dynamic_coefficients", ())
                for b in cls.__mro__[1:]
                if "_dynamic_coefficients" in vars(b)
            ),
            (),
        )
        parent_static = next(
            (
                getattr(b, "_static_coefficients", ())
                for b in cls.__mro__[1:]
                if "_static_coefficients" in vars(b)
            ),
            (),
        )
        parent_trainable = next(
            (
                getattr(b, "_trainable_coefficients", ())
                for b in cls.__mro__[1:]
                if "_trainable_coefficients" in vars(b)
            ),
            (),
        )
        parent_frozen = next(
            (
                getattr(b, "_frozen_coefficients", ())
                for b in cls.__mro__[1:]
                if "_frozen_coefficients" in vars(b)
            ),
            (),
        )
        cls._dynamic_coefficients = tuple(parent_dynamic) + tuple(new_dynamic)
        cls._static_coefficients = tuple(parent_static) + tuple(new_static)
        cls._trainable_coefficients = tuple(parent_trainable) + tuple(new_trainable)
        cls._frozen_coefficients = tuple(parent_frozen) + tuple(new_frozen)
        try:
            scimba.register_pytree_node_class(cls)
        except ValueError:
            pass  # already registered (e.g. module reimported during pytest collection)

    # Value equality: two objects built the same way share a treedef.
    def _scimba_aux_key(self) -> tuple:
        """A hashable key over the ``aux_data`` and the children's structure, cached."""
        cached = self.__dict__.get("_scimba_aux_key_cache")
        if cached is not None:
            return cached
        children, aux_data = self.tree_flatten()
        # The children's structure, never their values (tracers must compare equal).
        key = (
            type(self),
            _freeze_for_key(aux_data),
            scimba.tree_util.tree_structure(children),
        )
        if not scimba.is_compiling():
            self.__dict__["_scimba_aux_key_cache"] = key
        return key

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute, drop the equality key, and mark the field as changed."""
        d = self.__dict__
        if name in type(self)._scimba_transient_fields:
            object.__setattr__(self, name, value)
            return
        if name != "_scimba_aux_key_cache":
            d.pop("_scimba_aux_key_cache", None)
        if not name.startswith("_scimba_"):
            d.pop("_scimba_flatten_cache", None)
        if not name.startswith("_scimba_") and "_scimba_dynamic_names" in d:
            # A new frozenset, never an update: `copy.copy` shares it.
            d["_scimba_changed"] = d.get("_scimba_changed", frozenset()) | {name}
        if name in self._static_coefficients and _contains_prng_key(value):
            raise TypeError(
                f"Field '{name}' of {type(self).__name__} is declared static"
                " and cannot hold a PRNG key: a typed key cannot be wrapped"
                " for the aux_data, and the aux_data is never persisted by"
                " orbax. A key must stay a plain dynamic field."
            )
        if name in self._trainable_coefficients and _contains_prng_key(value):
            raise TypeError(
                f"Field '{name}' of {type(self).__name__} is declared trainable"
                " and cannot hold a PRNG key: the key would enter the ravelled"
                " active parameters, where every optimizer corrupts it. A key"
                " must stay a plain dynamic field."
            )
        object.__setattr__(self, name, value)

    def __eq__(self, other: object) -> bool:
        """Compare by value of the auxiliary data."""
        if type(self) is not type(other):
            return NotImplemented
        return self._scimba_aux_key() == other._scimba_aux_key()

    def __hash__(self) -> int:
        """Hash the same key :meth:`__eq__` compares."""
        return hash(self._scimba_aux_key())

    def tree_flatten(self) -> tuple[Sequence[Any], dict[str, Any]]:
        """Flatten self seen as a Pytree.

        Returns:
            the children and the auxiliary data.
        """
        if scimba.is_compiling():
            # BACKEND DIFFERENCE (torch): torch.compile traces this method at
            # every flatten of the traced code (thousands per training step:
            # most of the tracing time). The structure of the last eager
            # flatten is read back instead while the object is unchanged (any
            # assignment drops it): the same children names and aux_data.
            cached = self.__dict__.get("_scimba_flatten_cache")
            if cached is not None:
                names, aux = cached
                return tuple(getattr(self, n) for n in names), aux
        else:
            # Eager: the last flatten read back while the object is provably
            # unchanged (_fast_flatten_valid); 2 111 flattens of 15 us per
            # dispatch of a 245-piece container (utils NOTES).
            fast = self.__dict__.get("_scimba_fast_flatten")
            cached = self.__dict__.get("_scimba_flatten_cache")
            if (
                fast is not None
                and cached is not None
                and fast[0] is cached
                and _fast_flatten_valid(self, fast)
            ):
                names, aux = cached
                return tuple(getattr(self, n) for n in names), aux
        explicit_dynamic = tuple(getattr(self, f) for f in self._dynamic_coefficients)
        # A field declared with `trainable` goes to `children` whatever its value.
        role_names = (*self._trainable_coefficients, *self._frozen_coefficients)
        explicit_role = tuple(getattr(self, f) for f in role_names)
        explicit_static = {f: getattr(self, f) for f in self._static_coefficients}
        explicit_names = (
            set(self._dynamic_coefficients)
            | set(self._static_coefficients)
            | set(role_names)
            | set(self._scimba_transient_fields)
        )

        # Classified once, then kept; only fields assigned since and mutable
        # containers or nested pytrees are re-examined by value.
        _stored = self.__dict__.get("_scimba_dynamic_names")

        unmarked_dynamic_names: list[str] = []
        unmarked_dynamic_vals: list = []
        unmarked_static: dict = {}

        if _stored is not None:
            changed = self.__dict__.get("_scimba_changed", frozenset())
            stored_set = set(_stored)
            now_dynamic = set()
            for name, val in tuple(vars(self).items()):
                if name.startswith("_scimba_") or name in explicit_names:
                    continue
                if name in changed:
                    is_dynamic = _is_dynamic_value(val)
                elif name in stored_set:
                    is_dynamic = True  # possibly a sentinel: keep it dynamic
                else:
                    is_dynamic = isinstance(
                        val, (dict, list, ScimbaPytree)
                    ) and _is_dynamic_value(val)
                if is_dynamic:
                    now_dynamic.add(name)
                else:
                    unmarked_static[name] = val
            # Original child order first, then the newcomers, sorted.
            names = [n for n in _stored if n in now_dynamic]
            names += sorted(now_dynamic - stored_set)
            for name in names:
                unmarked_dynamic_names.append(name)
                unmarked_dynamic_vals.append(getattr(self, name))
            if (changed or len(names) != len(_stored)) and not scimba.is_compiling():
                self.__dict__["_scimba_dynamic_names"] = tuple(names)
                self.__dict__.pop("_scimba_changed", None)
        else:
            for name, val in tuple(vars(self).items()):
                # `_scimba_*` attributes are caches, outside the pytree.
                if name in explicit_names or name.startswith("_scimba_"):
                    continue
                if _is_dynamic_value(val):
                    unmarked_dynamic_names.append(name)
                    unmarked_dynamic_vals.append(val)
                else:
                    unmarked_static[name] = val
            if not scimba.is_compiling():
                self.__dict__["_scimba_dynamic_names"] = tuple(unmarked_dynamic_names)

        children = (*explicit_dynamic, *explicit_role, *unmarked_dynamic_vals)
        previous = self.__dict__.get("_scimba_wrappers")
        used: dict = {}
        aux_data = {
            # Arrays wrapped so JAX can compare the aux_data with `==`.
            "static": _wrap_static_arrays(explicit_static, previous, used),
            "unmarked_static": _wrap_static_arrays(unmarked_static, previous, used),
            "unmarked_dynamic_names": tuple(unmarked_dynamic_names),
            "n_dynamic": len(explicit_dynamic),
            "n_role": len(explicit_role),
        }
        if _STATIC_VALUES_IN_AUX:
            # BACKEND DIFFERENCE (torch): torch.compile traces numpy, so sizes
            # computed from static data are unknown in its graph; they are
            # computed here, on the real object, and travel as Python ints.
            # Inside a compilation the object is rebuilt: its cache is passed on.
            cached = self.__dict__.get("_scimba_static_values")
            if cached is not None:
                values = tuple(sorted(cached.items()))
            elif not scimba.is_compiling():
                values = _static_values(self)
            else:
                values = ()
            if values:
                aux_data["static_values"] = values
            if type(self)._scimba_static_caches:
                aux_data["static_caches"] = _StaticCaches(
                    self.__dict__, type(self)._scimba_static_caches
                )
        # Only this flatten's wrappers, so the cache cannot grow. Caches are not
        # written while torch compiles: its loop operators refuse mutations of
        # objects from outside the loop (the classification is recomputed).
        if not scimba.is_compiling():
            self.__dict__["_scimba_wrappers"] = used
            cached = (
                (*self._dynamic_coefficients, *role_names, *unmarked_dynamic_names),
                aux_data,
            )
            self.__dict__["_scimba_flatten_cache"] = cached
            self.__dict__["_scimba_fast_flatten"] = _fast_flatten_record(
                self, cached, {*explicit_static, *unmarked_static}
            )
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: dict[str, Any], children: Sequence[Any]):
        """Unflatten a Pytree as an instance of cls.

        Args:
            aux_data: the auxiliary data.
            children: the children.

        Returns:
            the unflatten Pytree.
        """
        res = cls.__new__(cls)

        n_dynamic = aux_data["n_dynamic"]
        n_role = aux_data.get("n_role", 0)
        learnable_vals = children[:n_dynamic]
        role_vals = children[n_dynamic : n_dynamic + n_role]
        dynamic_vals = children[n_dynamic + n_role :]

        # object.__setattr__: a fresh object has no cache to drop (descriptors
        # and properties are still honoured), and torch.compile traces every
        # call of ScimbaPytree.__setattr__.
        put = object.__setattr__
        for name, val in zip(cls._dynamic_coefficients, learnable_vals):
            put(res, name, val)
        role_names = (*cls._trainable_coefficients, *cls._frozen_coefficients)
        for name, val in zip(role_names, role_vals):
            put(res, name, val)
        seen, static, unmarked_static = _unwrapped_aux(aux_data)
        for name, val in static.items():
            put(res, name, val)
        for name, val in zip(aux_data["unmarked_dynamic_names"], dynamic_vals):
            put(res, name, val)
        for name, val in unmarked_static.items():
            put(res, name, val)
        if "static_values" in aux_data:
            res.__dict__["_scimba_static_values"] = dict(aux_data["static_values"])
        if "static_caches" in aux_data:
            res.__dict__.update(aux_data["static_caches"].present())
        # The wrappers this object came from: its first flatten hands them back,
        # so the whole chain of rebuilds keeps comparing by identity.
        object.__setattr__(res, "_scimba_wrappers", seen)

        # Kept so that a flatten of sentinel leaves keeps the same structure.
        object.__setattr__(
            res, "_scimba_dynamic_names", tuple(aux_data["unmarked_dynamic_names"])
        )
        # Built from this structure: its flatten under torch.compile reads it back.
        res.__dict__["_scimba_flatten_cache"] = (
            (
                *cls._dynamic_coefficients,
                *role_names,
                *aux_data["unmarked_dynamic_names"],
            ),
            aux_data,
        )

        return res

    def _save(
        self,
        location: str,
        metadata: dict = {},
        verbose: bool | None = None,
    ):
        """Save a Pytree to a location."""
        verbose = get_verbosity() if verbose is None else verbose

        ckpt_dir = os.path.abspath(location)

        if verbose:
            print(f"Saving {self.__class__.__name__} to {ckpt_dir}")

        if os.path.exists(ckpt_dir):
            warnings.warn(
                UserWarning(f"Directory {ckpt_dir} already exists and will be erased.")
            )
            shutil.rmtree(ckpt_dir)

        metadata_to_save = metadata | {"class_name": self.__class__.__name__}
        # ocp.save(ckpt_dir, self)
        ocp.save(ckpt_dir, _checkpoint_tree(self), custom_metadata=metadata_to_save)

        if verbose:
            print(f"{self.__class__.__name__} saved successfully")

    def _load_metadata(
        self,
        location: str,
        verbose: bool | None = None,
    ) -> tuple[bool, dict]:
        """Load a Pytree metadata from a location."""
        verbose = get_verbosity() if verbose is None else verbose
        ckpt_dir = os.path.abspath(location)

        if verbose:
            print(f"Loading {self.__class__.__name__} metadata from {ckpt_dir}")

        if not os.path.exists(ckpt_dir):
            if verbose:
                print(f"Directory {ckpt_dir} does not exist. Doing nothing.")
            return False, {}

        try:
            ckpt_meta = ocp.metadata(ckpt_dir)
        except ValueError:
            # raise ValueError(
            #     f"Could not load {self.__class__.__name__} metadata from {ckpt_dir}"
            # )
            # return self
            if verbose:
                print(f"Incompatible structures for loading metadata from {ckpt_dir}.")
            return False, {}

        if verbose:
            print(f"{self.__class__.__name__} metadata loaded successfully")

        assert isinstance(ckpt_meta.custom_metadata, dict)
        return True, ckpt_meta.custom_metadata

    def _load(
        self,
        location: str,
        verbose: bool | None = None,
    ) -> tuple[bool, ScimbaPytree]:
        """Load a Pytree from a location."""
        verbose = get_verbosity() if verbose is None else verbose
        ckpt_dir = os.path.abspath(location)

        if verbose:
            print(f"Loading {self.__class__.__name__} from {ckpt_dir}")

        if not os.path.exists(ckpt_dir):
            warnings.warn(
                UserWarning(f"Directory {ckpt_dir} does not exist. Doing nothing.")
            )
            children, aux_data = self.tree_flatten()
            return False, self.__class__.tree_unflatten(aux_data, children)

        try:
            loaded = ocp.load(ckpt_dir, _checkpoint_tree(self))
            loaded_self = _from_checkpoint_tree(self, loaded)
        except ValueError:
            # raise ValueError(
            #     f"Could not load {self.__class__.__name__} from {ckpt_dir}"
            # )
            # return self
            warnings.warn(
                UserWarning(f"Incompatible structures for loading  from {ckpt_dir}.")
            )
            children, aux_data = self.tree_flatten()
            return False, self.__class__.tree_unflatten(aux_data, children)

        if verbose:
            print(f"{self.__class__.__name__} loaded successfully")

        return True, loaded_self

    def save(
        self,
        scriptname: str,
        postfix: str = "",
        path: str = DEFAULT_PATH_FOR_SAVING,
        folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
        metadata: dict = {},
        verbose: bool | None = None,
    ) -> None:
        """Save a pytree with name facility.

        Args:
            scriptname: The name of the script.
            postfix: An optional postfix for the dirname. (Default value = "")
            path: (Default value = DEFAULT_PATH_FOR_SAVING)
            folder_name: (Default value = FOLDER_FOR_SAVED_PROJECTORS)
            metadata: optional dict containing metadata.
            verbose: if None then global verbosity of scimba is used;
                otherwise the wanted verbosity (Default value = None)
        """
        location = get_dirpath_for_save(scriptname, postfix, path, folder_name)
        return self._save(location=location, metadata=metadata, verbose=verbose)

    def load_metadata(
        self,
        scriptname: str,
        postfix: str = "",
        path: str = DEFAULT_PATH_FOR_SAVING,
        folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
        verbose: bool | None = None,
    ) -> tuple[bool, dict]:
        """Loads the metadata of a pytree with name facility.

        Args:
            scriptname: The name of the script.
            postfix: An optional postfix for the dirname. (Default value = "")
            path: (Default value = DEFAULT_PATH_FOR_SAVING)
            folder_name: (Default value = FOLDER_FOR_SAVED_PROJECTORS)
            verbose: if None then global verbosity of scimba is used;
                otherwise the wanted verbosity (Default value = None)

        Returns:
            Whether the loading was successful and the loaded metadata.
        """
        location = get_dirpath_for_save(scriptname, postfix, path, folder_name)
        return self._load_metadata(location=location, verbose=verbose)

    def load(
        self,
        scriptname: str,
        postfix: str = "",
        path: str = DEFAULT_PATH_FOR_SAVING,
        folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
        verbose: bool | None = None,
    ) -> tuple[bool | int, ScimbaPytree]:
        """Loads a pytree with name facility.

        Args:
            scriptname: The name of the script.
            postfix: An optional postfix for the dirname. (Default value = "")
            path: (Default value = DEFAULT_PATH_FOR_SAVING)
            folder_name: (Default value = FOLDER_FOR_SAVED_PROJECTORS)
            verbose: if None then global verbosity of scimba is used;
                otherwise the wanted verbosity (Default value = None)

        Returns:
            Whether the loading was successful and the loaded pytree.
        """
        location = get_dirpath_for_save(scriptname, postfix, path, folder_name)
        return self._load(location=location, verbose=verbose)
