"""Monte Carlo integration methods for compact boxes of R^n."""

import collections
import functools
import hashlib
import types
from typing import Any, Callable

import numpy as np

import scimba
import scimba_jax

NDARRAY_TYPE = scimba.xp.ndarray
KEY_TYPE = scimba.xp.ndarray


def _hashable(n: Any) -> Any:
    """A hashable copy of a point count (int, or nested dicts/sequences of ints)."""
    if isinstance(n, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in n.items()))
    if isinstance(n, (list, tuple)):
        return tuple(_hashable(v) for v in n)
    return n


def _keep_dict_order(func: Callable) -> Callable:
    """``scimba.jit(func)``, with the insertion order of a returned dict kept.

    JAX returns the dicts of a jitted output with sorted keys; a sample dict is
    keyed by subdomain and boundary labels, in the domain's order.

    Args:
        func: ``key -> (key, *outputs)``; a single dict output keeps its order.

    Returns:
        The compiled function.
    """
    order: list = []

    def as_values(key: KEY_TYPE) -> tuple:
        out = func(key)
        if len(out) == 2 and isinstance(out[1], dict):
            order[:] = list(out[1])
            return out[0], tuple(out[1].values())
        return out

    compiled = scimba.jit(as_values)

    def sample_func(key: KEY_TYPE) -> tuple:
        out = compiled(key)
        return (out[0], dict(zip(order, out[1]))) if order else out

    return sample_func


class _NoValueKeyError(Exception):
    """An object :func:`value_key` cannot describe by value."""


#: Arrays above this many bytes in total: the sampler is keyed by identity.
_VALUE_KEY_MAX_BYTES = 1 << 24

_PLAIN = (type(None), bool, int, float, complex, str, bytes)
_CLASS_SKIP = ("__dict__", "__weakref__", "__doc__", "__module__", "__qualname__")


def value_key(obj: Any) -> Any:
    """A hashable description of ``obj`` by value, or None.

    Two objects with equal keys hold equal numbers in equal structures: plain
    values, containers, arrays (by dtype, shape and a digest of their bytes),
    functions (by code object, defaults and the values their closure cells
    hold), bound methods (function and ``self``), classes defined inside a
    function (by their body), instances (type and ``__dict__``, without the
    ``_compiled_cache`` of a sampler and the ``_scimba_*`` caches). A shared
    object or a cycle is described once, then by its position. None when
    something cannot be described (an object with ``__slots__`` only, a
    traced array, a C extension object) or when the arrays are too large.

    Args:
        obj: Any object, typically a sampler.

    Returns:
        A hashable key, or None.
    """
    seen: dict[int, tuple] = {}
    budget = [_VALUE_KEY_MAX_BYTES]

    def arr(a: Any) -> tuple:
        if scimba.is_tracing(a):
            raise _NoValueKeyError
        try:
            h = np.ascontiguousarray(scimba.to_numpy(a))
        except (TypeError, ValueError):  # a typed PRNG key
            h = np.ascontiguousarray(scimba.to_numpy(scimba.random.key_data(a)))
        budget[0] -= h.nbytes
        if budget[0] < 0:
            raise _NoValueKeyError
        return ("a", str(h.dtype), h.shape, hashlib.blake2b(h.tobytes()).digest())

    def key(o: Any) -> Any:
        if isinstance(o, _PLAIN):
            return (type(o), o)
        if isinstance(o, (np.ndarray, np.generic)) or isinstance(o, scimba.Array):
            return arr(o)
        if isinstance(o, (types.ModuleType, types.BuiltinFunctionType)):
            return ("id", id(o))
        if isinstance(o, type):
            if "<locals>" not in o.__qualname__:
                return ("id", id(o))
            # a class defined in a function: one class object per call
            body = {k: v for k, v in vars(o).items() if k not in _CLASS_SKIP}
            return ("cls", o.__module__, o.__qualname__, key(o.__bases__), key(body))
        i = id(o)
        if i in seen:
            return ("ref", seen[i][0])
        # `o` kept alive: a temporary (a filtered __dict__) freed during the
        # walk would hand its id to the next one
        seen[i] = (len(seen), o)
        if isinstance(o, (tuple, list)):
            return (type(o), tuple(key(v) for v in o))
        if isinstance(o, dict):
            return (type(o), tuple((key(k), key(v)) for k, v in o.items()))
        if isinstance(o, (set, frozenset)):
            return (type(o), frozenset(key(v) for v in o))
        if isinstance(o, functools.partial):
            return ("partial", key(o.func), key(o.args), key(o.keywords))
        if isinstance(o, types.MethodType):
            return ("method", key(o.__func__), key(o.__self__))
        if isinstance(o, types.FunctionType):
            cells = tuple(c.cell_contents for c in (o.__closure__ or ()))
            return (
                "fn",
                id(o.__code__),
                key(o.__defaults__),
                key(o.__kwdefaults__),
                key(cells),
            )
        attrs = getattr(o, "__dict__", None)
        if attrs is None or getattr(type(o), "__slots__", None):
            raise _NoValueKeyError
        attrs = {
            k: v
            for k, v in attrs.items()
            if k != "_compiled_cache" and not k.startswith("_scimba_")
        }
        return (key(type(o)), key(attrs))

    try:
        return key(obj)
    except (_NoValueKeyError, ValueError, TypeError, RecursionError):
        return None


#: Compiled sampling functions shared by samplers equal by value.
_SHARED_COMPILED: collections.OrderedDict = collections.OrderedDict()
_SHARED_COMPILED_SIZE = 256


class SamplerEquality:
    """Mixin: ``==`` and ``hash`` by :func:`value_key`, cached.

    A sampler sits in the ``aux_data`` of a pytree (a ``TensorizedSampler``, a
    projector): two built alike must compare equal (integration NOTES). One
    that :func:`value_key` cannot describe compares by identity.
    """

    def _value_key(self) -> Any:
        """:func:`value_key` of this sampler, cached; its identity if it has none."""
        cached = self.__dict__.get("_scimba_value_key")
        if cached is None:
            described = value_key(self)
            cached = ("id", id(self)) if described is None else described
            self.__dict__["_scimba_value_key"] = cached
        return cached

    def __eq__(self, other: object) -> bool:
        """Equal when of the same type and equal by value."""
        if type(other) is not type(self):
            return NotImplemented
        return self is other or self._value_key() == other._value_key()

    def __hash__(self) -> int:
        """Hash of the cached value key."""
        return hash(self._value_key())


class CompiledSampler(SamplerEquality):
    """Mixin: ``sample`` runs ``build_sample_func`` under ``jit``, once per count.

    The compiled function captures the sampler as it is when first called.
    Samplers equal by value (:func:`value_key`: same class, same domain
    numbers, same counts) share it, and with it the compiled program: the
    tests build many identical samplers, each compiled anew before.
    """

    def _compiled(self, build: Callable, *n: Any) -> Callable:
        """``scimba.jit(build(*n))``, cached on the sampler and by value.

        Args:
            build: A ``build_*_func`` method of this sampler.
            *n: Its point counts.

        Returns:
            The compiled sampling function.
        """
        cache = self.__dict__.setdefault("_compiled_cache", {})
        key = (build.__name__, _hashable(n), scimba_jax.get_default_dtype())
        if key not in cache:
            described = value_key(self)
            if described is None:
                cache[key] = _keep_dict_order(build(*n))
                return cache[key]
            # the counts by value: 1 and 1.0 are equal dict keys, and the
            # float must reach `build` (it raises TypeError)
            shared_key = (described, key, value_key(n))
            func = _SHARED_COMPILED.get(shared_key)
            if func is None:
                func = _keep_dict_order(build(*n))
                _SHARED_COMPILED[shared_key] = func
                if len(_SHARED_COMPILED) > _SHARED_COMPILED_SIZE:
                    _SHARED_COMPILED.popitem(last=False)
            else:
                _SHARED_COMPILED.move_to_end(shared_key)
            cache[key] = func
        return cache[key]

    def sample(self, key: KEY_TYPE, n: Any) -> tuple:
        """Samples ``n`` points.

        Args:
            key: A PRNG state.
            n: Number of points to sample.

        Returns:
            A PRNG state and the sample, as ``build_sample_func(n)`` returns them.
        """
        return self._compiled(self.build_sample_func, n)(key)


def _check_n_argument(n: int) -> None:
    """Raise unless ``n`` is a non-negative int.

    Args:
        n: The number of points.

    Raises:
        TypeError: If ``n`` is not an int.
        ValueError: If ``n`` is negative.
    """
    if not isinstance(n, int):
        raise TypeError("second argument to sample method must be an integer")
    if n < 0:
        raise ValueError("second argument to sample method must be non-negative")


def _check_bounds(bounds: Any) -> NDARRAY_TYPE:
    """``bounds`` as an array of shape ``(0,)`` or ``(dim, 2)``.

    Args:
        bounds: The box, as an array or a list of ``(low, high)``.

    Returns:
        The bounds array.

    Raises:
        ValueError: If the shape is not ``(0,)`` or ``(dim, 2)``.
    """
    bounds = bounds if isinstance(bounds, NDARRAY_TYPE) else scimba.xp.array(bounds)
    if not (bounds.shape == (0,) or (bounds.ndim == 2 and bounds.shape[1] == 2)):
        raise ValueError(f"bounds must have shape (0,) or (dim, 2), got {bounds.shape}")
    return bounds


class BoxSampler(CompiledSampler):
    """A class for sampling uniformly a cartesian product of compact intervals.

    Args:
        bounds: the box domain being sampled.
    """

    def __init__(self, bounds: list[tuple[float, float]] | NDARRAY_TYPE):
        self.bounds = _check_bounds(bounds)
        self.dim = self.bounds.shape[0]

    _check_n_argument = staticmethod(_check_n_argument)

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function.
        """
        _check_n_argument(n)
        dtype = scimba_jax.get_default_dtype()
        if self.dim == 0:
            return lambda key: (key, scimba.xp.zeros((n, 0), dtype=dtype))
        # the whole array is captured and sliced inside: two captured slices
        # are views of one tensor on torch, which its while_loop refuses
        bounds = self.bounds

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
            key, subkey = scimba.random.split(key)
            low, high = bounds[:, 0], bounds[:, 1]
            return key, scimba.random.uniform(subkey, (n, self.dim), dtype, low, high)

        return sample_func


class NumpyUniform(SamplerEquality):  # for debug
    """Uniform sampling of a box with the global numpy RNG (not jit-compatible).

    Args:
        bounds: the box domain being sampled.
    """

    def __init__(self, bounds: list[tuple[float, float]] | NDARRAY_TYPE):
        self.bounds = _check_bounds(bounds)
        self.dim = self.bounds.shape[0]
        self.lower, self.upper = self.bounds[:, 0], self.bounds[:, 1]

    def sample(self, key: KEY_TYPE, n: int) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
        """Samples points within the box; ``key`` is returned unchanged.

        Args:
            key: a PRNG state.
            n: Number of points to sample.

        Returns:
            A PRNG state and an array of sampled points of shape (n, dim).
        """
        return self.build_sample_func(n)(key)

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function.
        """
        dtype = scimba_jax.get_default_dtype()

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
            points = np.random.uniform(self.lower, self.upper, (n, self.dim))
            return key, scimba.xp.array(points, dtype=dtype)

        return sample_func
