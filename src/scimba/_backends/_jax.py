"""JAX side of the scimba backend layer: every name passes straight to JAX.

One exception: ``xp.asarray`` / ``xp.array`` upload a numpy array outside any
trace with ``jax.device_put``. Since JAX 0.11 ``jnp.asarray`` stages it through
the ``stage`` primitive, compiled eagerly once per shape and dtype (5 to 20 ms
each, 130 of the 1062 compilations of ``test_schwarz.py``).
"""

import contextlib
import contextvars
import functools
import os
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.fft
import jax.scipy.linalg
import jax.scipy.sparse.linalg
import numpy as np
from jax.flatten_util import ravel_pytree

NAME = "jax"

try:
    from jax._src.config import eager_constant_folding as _folding
    from jax._src.core import trace_state_clean as _clean

    def _outside_traces() -> bool:
        """Outside any trace, or where constants fold (``ensure_compile_time_eval``)."""
        return _clean() or bool(_folding.value)

except ImportError:  # moved in a later JAX: always the jnp path

    def _outside_traces() -> bool:
        return False


def _uploads(a: Any, dtype: Any, copy: Any) -> bool:
    """Whether ``a`` is a numpy array that ``device_put`` uploads unchanged."""
    if type(a) is not np.ndarray or copy is False or not _outside_traces():
        return False
    try:
        return dtype is None or np.dtype(dtype) == a.dtype
    except TypeError:
        return False


def _upload(a: np.ndarray) -> jax.Array:
    """``a`` on the device, from a copy of it.

    On CPU ``device_put`` often shares an aligned numpy buffer, whatever
    ``may_alias`` says (20 times out of 30 measured): writing to ``a``
    afterwards would change the array.
    """
    return jax.device_put(np.array(a, copy=True))


def _asarray(
    a: Any, dtype: Any = None, order: Any = None, *, copy: Any = None, **kwargs: Any
) -> jax.Array:
    """``jnp.asarray``, a numpy array uploaded by ``device_put`` outside traces.

    Args:
        a: The value.
        dtype: The dtype, or None.
        order: As ``jnp.asarray``.
        copy: As ``jnp.asarray``.
        **kwargs: Other options of ``jnp.asarray`` (``device``).

    Returns:
        The array.
    """
    if order is None and not kwargs and _uploads(a, dtype, copy):
        return _upload(a)
    return jnp.asarray(a, dtype=dtype, order=order, copy=copy, **kwargs)


def _array(object: Any, dtype: Any = None, *args: Any, **kwargs: Any) -> jax.Array:  # noqa: A002
    """``jnp.array``, a numpy array uploaded by ``device_put`` outside traces.

    Args:
        object: The value.
        dtype: The dtype, or None.
        *args: Other positional options of ``jnp.array``.
        **kwargs: Other options of ``jnp.array``.

    Returns:
        The array.
    """
    if not args and not kwargs and _uploads(object, dtype, None):
        return _upload(object)
    return jnp.array(object, dtype, *args, **kwargs)


class _Numpy(ModuleType):
    """``jax.numpy``, with ``asarray`` and ``array`` uploading numpy arrays."""

    def __getattr__(self, name: str) -> Any:
        return getattr(jnp, name)


#: Array namespace with the ``jax.numpy`` API.
xp = _Numpy("scimba.xp", jnp.__doc__)
xp.__dict__.update({k: v for k, v in vars(jnp).items() if not k.startswith("__")})
xp.asarray = _asarray
xp.array = _array
# numpy's name (no jnp counterpart): a JAX array is always in row-major layout
xp.ascontiguousarray = _asarray

#: Array type, for annotations and ``isinstance``.
ndarray = jax.Array

#: Largest eager draw rounded up to a power of two (larger draws: the plain call,
#: whose compile is small next to the draw itself).
_BUCKET_MAX = 1 << 22


def _bucketed_draw(
    draw: Any, key: Any, shape: Any, dtype: Any, args: tuple
) -> jax.Array | None:
    """``draw(key, shape, dtype, *args)`` from a power-of-two flat draw, or None.

    Outside traces, every new ``shape`` compiles a new random program (about
    0.1 s each for ``normal``, one per layer shape at network initialisation).
    With the partitionable threefry, element ``i`` of a draw depends only on
    the key and on its flat index, so the first ``prod(shape)`` values of a
    longer flat draw are bit for bit the values of the draw of ``shape``. The
    draw is made at the next power of two (one program per bucket) and cut on
    the host, which compiles nothing.

    Args:
        draw: ``jax.random.normal`` or ``jax.random.uniform``.
        key: The key.
        shape: The requested shape.
        dtype: The requested dtype.
        args: Further scalar arguments of ``draw`` (``minval, maxval``).

    Returns:
        The draw, or None where the shortcut does not apply (inside a trace,
        a non-scalar or non-threefry key, array bounds, a size out of range).
    """
    if not _outside_traces() or not jax.config.jax_threefry_partitionable:
        return None
    # constant folding stays on inside a jit entered under it: the key is then
    # a tracer and the draw cannot leave the trace
    if isinstance(key, jax.core.Tracer):
        return None
    try:
        shape = tuple(int(s) for s in shape)
        if key.shape != () or not jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
            return None
        if "threefry" not in str(jax.random.key_impl(key)):
            return None
    except (TypeError, AttributeError):
        return None
    if any(np.ndim(a) != 0 for a in args):
        return None
    size = int(np.prod(shape, dtype=np.int64))
    if size == 0 or size > _BUCKET_MAX:
        return None
    bucket = 1 << (size - 1).bit_length()
    flat = np.asarray(draw(key, (bucket,), dtype, *args))
    return _upload(flat[:size].reshape(shape))


class _Random(ModuleType):
    """``jax.random``, with eager ``normal``/``uniform`` drawn by size bucket."""

    def __getattr__(self, name: str) -> Any:
        return getattr(jax.random, name)

    @staticmethod
    def normal(key: Any, shape: Any = (), dtype: Any = None, **kwargs: Any) -> Any:
        """``jax.random.normal``; outside traces, one program per size bucket.

        Args:
            key: The key.
            shape: The shape.
            dtype: The dtype, or None for the default float.
            **kwargs: Other options of ``jax.random.normal``.

        Returns:
            The draw, the same bits as ``jax.random.normal``.
        """
        if not kwargs:
            out = _bucketed_draw(jax.random.normal, key, shape, dtype, ())
            if out is not None:
                return out
        return jax.random.normal(key, shape, dtype, **kwargs)

    @staticmethod
    def uniform(
        key: Any,
        shape: Any = (),
        dtype: Any = None,
        minval: Any = 0.0,
        maxval: Any = 1.0,
        **kwargs: Any,
    ) -> Any:
        """``jax.random.uniform``; outside traces, one program per size bucket.

        Args:
            key: The key.
            shape: The shape.
            dtype: The dtype, or None for the default float.
            minval: The lower bound.
            maxval: The upper bound.
            **kwargs: Other options of ``jax.random.uniform``.

        Returns:
            The draw, the same bits as ``jax.random.uniform``.
        """
        if not kwargs:
            out = _bucketed_draw(
                jax.random.uniform, key, shape, dtype, (minval, maxval)
            )
            if out is not None:
                return out
        return jax.random.uniform(key, shape, dtype, minval, maxval, **kwargs)


#: Random numbers with explicit keys (``jax.random``).
random = _Random("scimba.random", jax.random.__doc__)
random.__dict__.update(
    {
        k: v
        for k, v in vars(jax.random).items()
        if not k.startswith("__") and k not in ("normal", "uniform")
    }
)


def activate() -> None:
    """Hook run when the backend is selected (JAX needs nothing)."""


def at(x: jax.Array) -> Any:
    """Functional update helper: ``at(x)[idx].set(v)`` is ``x.at[idx].set(v)``.

    Args:
        x: array to update.

    Returns:
        ``x.at``.
    """
    return x.at


# ------------------------------------------------------------ transformations
vmap = jax.vmap
grad = jax.grad
value_and_grad = jax.value_and_grad
jacrev = jax.jacrev
jacfwd = jax.jacfwd
jacobian = jax.jacobian
hessian = jax.hessian
jvp = jax.jvp
vjp = jax.vjp
linearize = jax.linearize
linear_transpose = jax.linear_transpose
checkpoint = jax.checkpoint
custom_jvp = jax.custom_jvp
custom_vjp = jax.custom_vjp


def stop_gradient(x: Any) -> Any:
    """Treat ``x`` (a pytree) as a constant for differentiation.

    Args:
        x: array or pytree of arrays.

    Returns:
        ``x``, with no gradient flowing through it.
    """
    return jax.lax.stop_gradient(x)


# ---------------------------------------------------------------- compilation
def jit(
    fun: Any = None,
    *,
    allow_graph_breaks: bool = False,
    torch_compile: bool = False,
    **kwargs: Any,
) -> Any:
    """Compile ``fun`` (``jax.jit``; usable as a decorator, with or without options).

    Args:
        fun: function to compile; omitted when used as ``@jit(...)``.
        allow_graph_breaks: torch option, ignored by JAX.
        torch_compile: torch option, ignored by JAX.
        **kwargs: options of ``jax.jit`` (``static_argnums``, ``static_argnames``...).

    Returns:
        The compiled function, or a decorator when ``fun`` is omitted.
    """
    if fun is None:
        return functools.partial(jit, **kwargs)
    return jax.jit(fun, **kwargs)


TORCH_COMPILE_MODES = ("off", "on", "all")
_torch_compile_mode: str | None = None


def set_torch_compile(mode: str) -> None:
    """Choose what torch compiles (``"off"``, ``"on"``, ``"all"``); JAX ignores it.

    Args:
        mode: one of :data:`TORCH_COMPILE_MODES`.

    Raises:
        ValueError: unknown mode.
    """
    global _torch_compile_mode
    if mode not in TORCH_COMPILE_MODES:
        raise ValueError(f"torch compile mode {mode!r}, expected {TORCH_COMPILE_MODES}")
    _torch_compile_mode = mode


def get_torch_compile() -> str:
    """The torch compile mode (has no effect on JAX).

    Returns:
        ``"off"``, ``"on"`` or ``"all"``.
    """
    return _torch_compile_mode or os.environ.get("SCIMBA_TORCH_COMPILE", "off")


def is_torch_compiling() -> bool:
    """Whether torch is compiling the running code (never, on JAX).

    Returns:
        False.
    """
    return False


def torch_compile_site(fun: Any = None, **options: Any) -> Any:
    """Mark a function torch compiles in the ``"on"`` mode; JAX leaves it as is.

    For a function JAX does not jit (it runs inside the caller's trace) but
    that pays to compile on torch.

    Args:
        fun: function; omitted when used as ``@torch_compile_site(...)``.
        **options: torch's compile options (``static_argnames``...), ignored.

    Returns:
        ``fun``, or a decorator returning it when ``fun`` is omitted.
    """
    if fun is None:
        return lambda f: f
    return fun


disable_jit = jax.disable_jit
clear_caches = jax.clear_caches
block_until_ready = jax.block_until_ready
device_get = jax.device_get


def scan_tqdm(
    n: int, print_rate: int = 1, tqdm_type: str = "std", **kwargs: Any
) -> Any:
    """Progress bar decorator of a scan body (``jax_tqdm.scan_tqdm``).

    Args:
        n: number of steps.
        print_rate: steps between updates.
        tqdm_type: tqdm flavour.
        **kwargs: passed to ``jax_tqdm.scan_tqdm``.

    Returns:
        The decorator.
    """
    from jax_tqdm import scan_tqdm as decorator  # ImportError when absent

    return decorator(n, print_rate=print_rate, tqdm_type=tqdm_type, **kwargs)


def is_tracing(x: Any) -> bool:
    """Whether ``x`` is an abstract value of a transformation (jit, vmap, grad...).

    Args:
        x: value to test.

    Returns:
        True when ``x`` is a JAX tracer.
    """
    return isinstance(x, jax.core.Tracer)


def concrete_value(x: Any) -> Any:
    """``x`` read as a constant: unchanged (JAX keeps a constant concrete).

    Args:
        x: value that is not traced.

    Returns:
        ``x``.
    """
    return x


def outside_traces() -> bool:
    """Whether no ``jit``, ``vmap`` or ``grad`` is being traced right now.

    Returns:
        ``jax._src.core.trace_state_clean()`` (False if JAX moved it).
    """
    try:
        from jax._src.core import trace_state_clean
    except ImportError:  # the caller then evaluates under ensure_compile_time_eval
        return False
    return trace_state_clean()


def run_outside_traces(fn: Any) -> Any:
    """``fn()`` where no ``jit``, ``vmap`` or ``grad`` is being traced.

    For a setup that reads only concrete values (tables of a mesh or a
    space) and is first met inside a trace: run in place, every operation of
    it would be staged into the trace (its results tracers that leak once
    cached) or, under ``ensure_compile_time_eval``, compiled one by one. The
    trace state of JAX is thread-local, so a worker thread starts with none;
    the context variables are copied over and the caller waits.

    Args:
        fn: The work, without arguments; it must not read a traced value.

    Returns:
        ``fn()``.
    """
    if outside_traces():
        return fn()
    import concurrent.futures

    context = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(context.run, fn).result()


def is_batched(x: Any) -> bool:
    """Whether ``x`` varies over the members of a ``vmap`` being traced.

    A value of a batched computation that does not depend on the batched
    inputs is not batched (JAX batches per operation); a batch of one member
    does not vary.

    Args:
        x: value to test.

    Returns:
        True for a ``vmap`` tracer with a mapped axis of more than one member.
    """
    from jax._src.interpreters import batching

    if not isinstance(x, batching.BatchTracer):
        return False
    axis = x.batch_dim
    return isinstance(axis, int) and x.val.shape[axis] > 1


def context_var(name: str, default: Any = None) -> contextvars.ContextVar:
    """A context variable (``contextvars.ContextVar``).

    Args:
        name: name of the variable.
        default: value outside any ``set``.

    Returns:
        The variable.
    """
    return contextvars.ContextVar(name, default=default)


def constant_function(fn: Any) -> Any:
    """Mark a function of static arguments (ints, tuples) returning a constant.

    Args:
        fn: function (no array argument), typically numpy precomputation.

    Returns:
        ``fn``.
    """
    return fn


def static_value(method: Any) -> Any:
    """Mark a method whose result is computed from static data only.

    JAX runs numpy on static data as plain Python during a trace: nothing to do.

    Args:
        method: method (no array argument) returning a constant (int, tuple...).

    Returns:
        ``method``.
    """
    method._scimba_static_value = True
    return method


def is_compiling() -> bool:
    """Whether code runs inside a compiler trace that refuses Python side effects.

    JAX traces Python as it runs, side effects included: always False.

    Returns:
        False.
    """
    return False


def to_numpy(x: Any) -> np.ndarray:
    """Concrete numpy copy of an array.

    Args:
        x: array.

    Returns:
        The numpy array.
    """
    return np.asarray(x)


@contextlib.contextmanager
def log_compiles(enable: bool = True) -> Iterator[None]:
    """Log every compilation inside the block (``jax.log_compiles``).

    Args:
        enable: whether to log.

    Yields:
        None: the block runs with compilations logged.
    """
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", enable)
    try:
        yield
    finally:
        jax.config.update("jax_log_compiles", previous)


#: The loggers JAX writes its ``Compiling ...`` records to.
_COMPILE_LOGGERS = ("jax._src.interpreters.pxla", "jax._src.dispatch")


def count_compilations(fn: Any, match: str | None = None) -> int:
    """Run ``fn()`` and count the programs compiled meanwhile (:func:`log_compiles`).

    Args:
        fn: A function without arguments.
        match: Count only the compilations whose log line contains this text
            (the name of a jitted function), or None for all of them.

    Returns:
        The number of compilations (the records are not printed).
    """
    import logging

    count = [0]

    class _Counter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            message = record.getMessage()
            if "Compiling" in message and (match is None or match in message):
                count[0] += 1
            return False

    counter = _Counter()
    for name in _COMPILE_LOGGERS:
        logging.getLogger(name).addFilter(counter)
    try:
        with log_compiles(True):
            fn()
    finally:
        for name in _COMPILE_LOGGERS:
            logging.getLogger(name).removeFilter(counter)
    return count[0]


# --------------------------------------------------------------- control flow
def while_loop(
    cond_fun: Any, body_fun: Any, init_val: Any, max_iter: int | None = None
) -> Any:
    """Loop while ``cond_fun(val)`` holds (``jax.lax.while_loop``).

    Args:
        cond_fun: function of the carried value returning a boolean scalar.
        body_fun: function returning the next carried value.
        init_val: initial carried value (pytree).
        max_iter: bound on the iterations used by torch under ``vmap``;
            ignored by JAX.

    Returns:
        The final carried value.
    """
    return jax.lax.while_loop(cond_fun, body_fun, init_val)


fori_loop = jax.lax.fori_loop
cond = jax.lax.cond
switch = jax.lax.switch
scan = jax.lax.scan
map = jax.lax.map  # noqa: A001
dynamic_slice = jax.lax.dynamic_slice
slice_in_dim = jax.lax.slice_in_dim


# --------------------------------------------------------------------- pytrees
tree_flatten = jax.tree_util.tree_flatten
tree_unflatten = jax.tree_util.tree_unflatten
tree_leaves = jax.tree_util.tree_leaves
tree_structure = jax.tree_util.tree_structure
tree_map = jax.tree_util.tree_map
ravel = ravel_pytree


def register_pytree_node_class(cls: type) -> type:
    """Register a class with ``tree_flatten`` / ``tree_unflatten`` methods.

    Args:
        cls: class following the JAX pytree protocol.

    Returns:
        ``cls``.
    """
    try:
        return jax.tree_util.register_pytree_node_class(cls)
    except ValueError:  # already registered
        return cls


def is_array(x: Any) -> bool:
    """Whether ``x`` is an array of this backend.

    Args:
        x: value to test.

    Returns:
        True for a JAX array (tracers included).
    """
    return isinstance(x, jax.Array)


# ------------------------------------------- the rest of the JAX namespace
# scimba mirrors the module layout of JAX, so that pass A is a prefix substitution:
# jax.lax.X -> scimba.lax.X, jax.nn.X -> scimba.nn.X, and so on.
Array = jax.Array
TreeDef = jax.tree_util.PyTreeDef
ShapeDtypeStruct = jax.ShapeDtypeStruct
lax = jax.lax


def _dot_product_attention(
    query: Any, key: Any, value: Any, bias: Any = None, mask: Any = None, **kwargs: Any
) -> Any:
    """``jax.nn.dot_product_attention``, exact in float64.

    BACKEND DIFFERENCE (jax): ``jax.nn.dot_product_attention`` forms the
    logits and the softmax in float32 whatever the input (measured: 8e-8
    from the float64 result, torch 2e-16). In float64 the same formula is
    written here with ``einsum``, which XLA fuses as well; in lower precision
    the call goes to JAX unchanged.

    Args:
        query: ``(..., T, N, H)``.
        key: ``(..., S, N, H)``.
        value: ``(..., S, N, H)``.
        bias: added to the logits, broadcastable to ``(..., N, T, S)``.
        mask: ``True`` where allowed, broadcastable to ``(..., N, T, S)``.
        **kwargs: ``scale``, and the other options of JAX (float64 accepts
            ``scale`` and ``is_causal`` only).

    Returns:
        ``(..., T, N, H)``.

    Raises:
        NotImplementedError: an option other than ``scale`` and
            ``is_causal`` in float64.
    """
    if jnp.result_type(query, key, value) != jnp.float64:
        return jax.nn.dot_product_attention(query, key, value, bias, mask, **kwargs)
    scale = kwargs.pop("scale", None)
    is_causal = kwargs.pop("is_causal", False)
    if any(v not in (None, False) for v in kwargs.values()):
        raise NotImplementedError(
            f"scimba.nn.dot_product_attention in float64: {sorted(kwargs)}"
        )
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    logits = jnp.einsum("...tnh,...snh->...nts", query, key) * scale
    if bias is not None:
        logits = logits + bias
    lowest = jnp.finfo(logits.dtype).min
    if mask is not None:
        logits = jnp.where(mask, logits, lowest)
    if is_causal:
        t, s = logits.shape[-2:]
        logits = jnp.where(jnp.tril(jnp.ones((t, s), dtype=bool)), logits, lowest)
    weights = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("...nts,...snh->...tnh", weights, value)


class _NN:
    """``jax.nn``, with ``dot_product_attention`` kept exact in float64."""

    dot_product_attention = staticmethod(_dot_product_attention)

    def __getattr__(self, name: str) -> Any:
        return getattr(jax.nn, name)


nn = _NN()
scipy = jax.scipy
ops = jax.ops
tree_util = jax.tree_util
tree = jax.tree
debug = jax.debug
errors = jax.errors
devices = jax.devices
default_backend = jax.default_backend
device_put = jax.device_put
eval_shape = jax.eval_shape
ensure_compile_time_eval = jax.ensure_compile_time_eval
closure_convert = jax.closure_convert
make_jaxpr = jax.make_jaxpr
custom_derivatives = jax.custom_derivatives

_FEATURES = frozenset({"jaxpr", "aot", "eval_shape", "custom_linear_solve"})


def has(feature: str) -> bool:
    """Whether this backend provides ``feature`` (e.g. ``"jaxpr"``).

    Args:
        feature: name of the feature.

    Returns:
        True when available.
    """
    return feature in _FEATURES


# ------------------------------------------- dtypes
dtypes = jax.dtypes
