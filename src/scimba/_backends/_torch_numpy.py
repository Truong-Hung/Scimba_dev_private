"""The ``jax.numpy`` functions scimba uses, written with torch.

Closed list: a name absent from this module raises ``AttributeError``; there is
no fallback to ``torch.<name>``. Several torch functions share a name with
``jax.numpy`` and behave differently without raising (``torch.max`` returns a
pair, ``torch.var`` divides by n - 1, ``torch.split`` takes sizes); every name
here follows the ``jax.numpy`` semantics.

Inputs may be torch tensors, numpy arrays, Python scalars or (nested) lists;
outputs are torch tensors.
"""

import builtins
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional

Array = torch.Tensor
ndarray = torch.Tensor

# ----------------------------------------------------------------- constants
pi = math.pi
inf = math.inf
nan = math.nan
newaxis = None

int8 = torch.int8
int16 = torch.int16
int32 = torch.int32
int64 = torch.int64
uint8 = torch.uint8
uint32 = torch.uint32
float16 = torch.float16
float32 = torch.float32
float64 = torch.float64


class floating:  # noqa: N801  (mirrors jnp.floating)
    """Abstract dtype class: real floating point."""


class inexact:  # noqa: N801  (mirrors jnp.inexact)
    """Abstract dtype class: real or complex floating point."""


class prng_key:  # noqa: N801  (mirrors jax.dtypes.prng_key)
    """Abstract dtype class of PRNG keys; a torch key is a plain int64 tensor."""


def _to_dtype(obj: Any) -> torch.dtype:
    """Torch dtype of ``obj`` (a dtype, a dtype name, a numpy type or an array).

    Args:
        obj: what to convert.

    Returns:
        The torch dtype.
    """
    if isinstance(obj, torch.dtype):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.dtype
    if obj is float:
        return torch.get_default_dtype()
    if isinstance(obj, str) and obj.startswith("torch."):
        return getattr(torch, obj[len("torch.") :])  # str(torch.float32)
    return torch.from_numpy(np.zeros(0, dtype=np.dtype(obj))).dtype


dtype = _to_dtype


def issubdtype(arg: Any, kind: Any) -> bool:
    """Whether ``arg`` is a dtype of kind ``kind`` (``floating``, ``inexact``, a dtype).

    Args:
        arg: dtype to test.
        kind: abstract class or dtype.

    Returns:
        The test result.
    """
    d = _to_dtype(arg)
    if kind is floating:
        return d.is_floating_point
    if kind is inexact:
        return d.is_floating_point or d.is_complex
    if kind is prng_key:
        return False  # a torch key is a plain int64 tensor: no dtype matches

    return d == _to_dtype(kind)


def finfo(arg: Any) -> torch.finfo:
    """Machine limits of a floating point dtype."""
    return torch.finfo(_to_dtype(arg))


def result_type(*args: Any) -> torch.dtype:
    """Dtype resulting from promoting the arguments (arrays, scalars or dtypes)."""
    out = None
    for a in args:
        if isinstance(a, torch.Tensor):
            d = a.dtype
        elif isinstance(a, bool):
            d = torch.bool
        elif isinstance(a, int):
            d = torch.int64
        elif isinstance(a, float):
            d = torch.get_default_dtype()
        elif isinstance(a, np.ndarray):
            d = _to_dtype(a.dtype)
        else:
            d = _to_dtype(a)
        out = d if out is None else torch.promote_types(out, d)
    return out


#: The device numpy arrays are moved to, ``None`` to follow torch's default
#: device (set from ``SCIMBA_TORCH_DEVICE`` by the backend, or to cuda by
#: importing ``scimba_torch``; a module value, which torch.compile reads as a
#: constant, unlike ``torch.get_default_device()``).
DEVICE: torch.device | None = None


# ------------------------------------------------------------------ creation
def _tensor(a: Any, dtype: Any = None, copy: bool = False) -> torch.Tensor:
    d = None if dtype is None else _to_dtype(dtype)
    if isinstance(a, torch.Tensor):
        out = a if d is None else a.to(d)
        return out.clone() if copy and out is a else out
    if isinstance(a, (list, tuple)) and builtins.any(_has_tensor(e) for e in a):
        return torch.stack([_tensor(e, d) for e in a])
    if isinstance(a, np.ndarray):
        if torch.compiler.is_compiling():
            # dynamo converts a numpy array itself (and cannot read .strides)
            return torch.as_tensor(a, dtype=d)
        if builtins.any(stride < 0 for stride in a.strides):
            a = np.ascontiguousarray(a)  # torch refuses negative strides
        # a read-only view (np.broadcast_to) would share memory torch may write
        copy = copy or not a.flags.writeable
        out = torch.from_numpy(np.array(a, copy=True) if copy else a)
        # from_numpy ignores the default device: move to DEVICE when the backend
        # set one, else follow the default device, so that numpy arrays and
        # torch.* creations land on the same device (eager only: under
        # torch.compile the branch above already returned)
        device = DEVICE if DEVICE is not None else torch.get_default_device()
        if out.device != device:
            out = out.to(device)
        return out if d is None else out.to(d)
    if isinstance(a, np.generic):
        a = a.item()
    return torch.tensor(a, dtype=d) if (copy or d is not None) else torch.as_tensor(a)


def cholesky_nan(a: torch.Tensor, upper: bool = False) -> torch.Tensor:
    """The Cholesky factor, its triangle NaN where ``a`` is not positive definite.

    JAX's failure, matrix by matrix in a batch, where ``torch.linalg.cholesky``
    raises (an ENG Gram that lost definiteness stopped a torch run at once).

    Args:
        a: ``(..., n, n)``.
        upper: the upper factor.

    Returns:
        The factor.
    """
    c, info = torch.linalg.cholesky_ex(a, upper=upper)
    n = a.shape[-1]
    tri = torch.ones(n, n, dtype=torch.bool, device=a.device)
    tri = tri.triu() if upper else tri.tril()
    failed = (info != 0)[..., None, None] & tri
    return torch.where(failed, torch.full_like(c, float("nan")), c)


def _has_tensor(a: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return True
    if isinstance(a, (list, tuple)):
        return builtins.any(_has_tensor(e) for e in a)
    return False


def astype(x: Any, dtype: Any) -> torch.Tensor:
    """``x`` converted to ``dtype`` (``jnp.astype``, the method ``x.astype``)."""
    return _tensor(x).to(_to_dtype(dtype))


def asarray(a: Any, dtype: Any = None) -> torch.Tensor:
    """Convert to a tensor, without copy when possible."""
    return _tensor(a, dtype)


def array(a: Any, dtype: Any = None) -> torch.Tensor:
    """Convert to a tensor, always copying."""
    return _tensor(a, dtype, copy=True)


def ascontiguousarray(a: Any, dtype: Any = None) -> torch.Tensor:
    """Convert to a tensor in row-major layout (a copy only when it is not)."""
    return _tensor(a, dtype).contiguous()


def _dt(d: Any) -> torch.dtype | None:
    return None if d is None else _to_dtype(d)


def _shape(shape: Any) -> tuple[int, ...]:
    """A shape as Python ints (torch refuses numpy integers in shapes)."""
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(n) for n in shape)


def zeros(shape: Any, dtype: Any = None) -> torch.Tensor:
    """Array of zeros."""
    return torch.zeros(
        _shape(shape), dtype=_dt(dtype), device=torch.get_default_device()
    )


def ones(shape: Any, dtype: Any = None) -> torch.Tensor:
    """Array of ones."""
    return torch.ones(_shape(shape), dtype=_dt(dtype))


def empty(shape: Any, dtype: Any = None) -> torch.Tensor:
    """Array of zeros.

    ``jnp.empty`` is uninitialized (fresh zero pages on CPU, stale device
    memory on GPU); zeros keep the torch backend deterministic.
    """
    return torch.zeros(_shape(shape), dtype=_dt(dtype))


def full(shape: Any, fill_value: Any, dtype: Any = None) -> torch.Tensor:
    """Array filled with ``fill_value`` (scalar or broadcastable array)."""
    fill = _tensor(fill_value, dtype)
    if dtype is None and not isinstance(fill_value, torch.Tensor):
        fill = fill.to(result_type(fill_value))
    return torch.broadcast_to(fill, _shape(shape)).clone()


def zeros_like(a: Any, dtype: Any = None) -> torch.Tensor:
    """Zeros with the shape and dtype of ``a``."""
    return torch.zeros_like(_tensor(a), dtype=_dt(dtype))


def ones_like(a: Any, dtype: Any = None) -> torch.Tensor:
    """Ones with the shape and dtype of ``a``."""
    return torch.ones_like(_tensor(a), dtype=_dt(dtype))


def full_like(a: Any, fill_value: Any, dtype: Any = None) -> torch.Tensor:
    """Array with the shape of ``a`` filled with ``fill_value``."""
    a = _tensor(a)
    return full(a.shape, fill_value, a.dtype if dtype is None else dtype)


def eye(N: int, M: int | None = None, k: int = 0, dtype: Any = None) -> torch.Tensor:  # noqa: N803
    """Identity-like matrix with ones on diagonal ``k``."""
    M = N if M is None else M
    i = torch.arange(N)[:, None]
    j = torch.arange(M)[None, :]
    return (j - i == k).to(_dt(dtype) or torch.get_default_dtype())


def arange(
    start: Any, stop: Any = None, step: Any = 1, dtype: Any = None
) -> torch.Tensor:
    """Evenly spaced values in ``[start, stop)``."""
    if stop is None:
        start, stop = 0, start
    return torch.arange(start, stop, step, dtype=_dt(dtype))


def linspace(
    start: Any, stop: Any, num: int = 50, endpoint: bool = True, dtype: Any = None
) -> torch.Tensor:
    """``num`` evenly spaced values from ``start`` to ``stop``.

    An integer ``dtype`` gets the floating point values rounded down, as in jnp.
    """
    target = _dt(dtype)
    integer = target is not None and not (target.is_floating_point or target.is_complex)
    start = _tensor(start, None if integer else dtype)
    stop = _tensor(stop, None if integer else dtype)
    d = (None if integer else target) or torch.promote_types(
        torch.promote_types(start.dtype, stop.dtype), torch.get_default_dtype()
    )
    div = (num - 1) if endpoint else num
    t = torch.arange(num, dtype=d) / builtins.max(div, 1)
    t = t.reshape((num,) + (1,) * start.ndim)
    out = start.to(d) + (stop.to(d) - start.to(d)) * t
    if endpoint and num > 1:  # the last value is exactly ``stop``, as in jnp
        out = torch.cat([out[:-1], stop.to(d).unsqueeze(0)])
    return torch.floor(out).to(target) if integer else out


def triu(m: Any, k: int = 0) -> torch.Tensor:
    """Upper triangle (on the last two axes)."""
    return torch.triu(_tensor(m), diagonal=k)


def tril(m: Any, k: int = 0) -> torch.Tensor:
    """Lower triangle (on the last two axes)."""
    return torch.tril(_tensor(m), diagonal=k)


def trapezoid(y: Any, x: Any = None, dx: float = 1.0, axis: int = -1) -> torch.Tensor:
    """Integral by the trapezoidal rule along ``axis``."""
    y = _tensor(y)
    if x is None:
        return torch.trapezoid(y, dx=dx, dim=axis)
    return torch.trapezoid(y, _tensor(x), dim=axis)


def logspace(
    start: Any,
    stop: Any,
    num: int = 50,
    endpoint: bool = True,
    base: float = 10.0,
    dtype: Any = None,
) -> torch.Tensor:
    """``base ** linspace(start, stop, num)``."""
    return _tensor(base, dtype) ** linspace(start, stop, num, endpoint, dtype)


def geomspace(
    start: Any, stop: Any, num: int = 50, endpoint: bool = True, dtype: Any = None
) -> torch.Tensor:
    """``num`` values from ``start`` to ``stop`` evenly spaced on a log scale."""
    start, stop = _tensor(start, dtype), _tensor(stop, dtype)
    out = 10.0 ** linspace(torch.log10(start), torch.log10(stop), num, endpoint)
    head = start.to(out.dtype).unsqueeze(0)
    if endpoint and num > 1:
        out = torch.cat([head, out[1:-1], stop.to(out.dtype).unsqueeze(0)])
    elif num > 0:
        out = torch.cat([head, out[1:]])
    return out if dtype is None else out.to(_dt(dtype))


def meshgrid(*xi: Any, indexing: str = "xy") -> list[torch.Tensor]:
    """Coordinate matrices from coordinate vectors."""
    return list(torch.meshgrid(*[_tensor(x) for x in xi], indexing=indexing))


def diag(v: Any, k: int = 0) -> torch.Tensor:
    """Extract a diagonal, or build a diagonal matrix."""
    return torch.diag(_tensor(v), k)


def diagonal(a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> torch.Tensor:
    """Diagonal of ``a`` along two axes (the diagonal is the last axis)."""
    return torch.diagonal(_tensor(a), offset, axis1, axis2)


def trace(a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> torch.Tensor:
    """Sum along a diagonal."""
    return diagonal(a, offset, axis1, axis2).sum(-1)


def tile(a: Any, reps: Any) -> torch.Tensor:
    """Repeat ``a`` ``reps`` times along each axis."""
    return torch.tile(_tensor(a), _shape(reps))


def repeat(a: Any, repeats: Any, axis: int | None = None) -> torch.Tensor:
    """Repeat each element of ``a`` (flattened when ``axis`` is None)."""
    a = _tensor(a)
    if a.ndim == 0:  # jnp repeats a scalar as a length-1 array, any axis
        a, axis = a.reshape(1), None
    return torch.repeat_interleave(a, _rep(repeats), dim=axis)


def _rep(r: Any) -> Any:
    return r if isinstance(r, int) else _tensor(r)


def broadcast_to(a: Any, shape: Any) -> torch.Tensor:
    """Broadcast ``a`` to ``shape``."""
    return torch.broadcast_to(_tensor(a), _shape(shape))


def atleast_1d(*arys: Any) -> Any:
    """View inputs as arrays with at least one dimension."""
    out = [torch.atleast_1d(_tensor(a)) for a in arys]
    return out[0] if len(out) == 1 else out


def atleast_2d(*arys: Any) -> Any:
    """View inputs as arrays with at least two dimensions."""
    out = [torch.atleast_2d(_tensor(a)) for a in arys]
    return out[0] if len(out) == 1 else out


def atleast_3d(*arys: Any) -> Any:
    """View inputs as arrays with at least three dimensions."""
    out = [torch.atleast_3d(_tensor(a)) for a in arys]
    return out[0] if len(out) == 1 else out


# --------------------------------------------------------------------- shape
def _axes(axis: Any) -> Any:
    return tuple(axis) if isinstance(axis, (list, tuple)) else axis


def reshape(a: Any, shape: Any) -> torch.Tensor:
    """Give a new shape to ``a``."""
    return torch.reshape(_tensor(a), _shape(shape))


def ravel(a: Any) -> torch.Tensor:
    """Flatten ``a``."""
    return torch.ravel(_tensor(a))


def squeeze(a: Any, axis: Any = None) -> torch.Tensor:
    """Remove axes of length one."""
    a = _tensor(a)
    return torch.squeeze(a) if axis is None else torch.squeeze(a, _axes(axis))


def expand_dims(a: Any, axis: Any) -> torch.Tensor:
    """Insert axes of length one at positions ``axis``."""
    a = _tensor(a)
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    ndim = a.ndim + len(axes)
    for ax in sorted(x % ndim for x in axes):
        a = a.unsqueeze(ax)
    return a


def swapaxes(a: Any, axis1: int, axis2: int) -> torch.Tensor:
    """Swap two axes."""
    return torch.swapaxes(_tensor(a), axis1, axis2)


def transpose(a: Any, axes: Any = None) -> torch.Tensor:
    """Permute axes (reverse them when ``axes`` is None)."""
    a = _tensor(a)
    return a.permute(*reversed(range(a.ndim)) if axes is None else axes)


def moveaxis(a: Any, source: Any, destination: Any) -> torch.Tensor:
    """Move axes to new positions (by permute: moveaxis has no vmap rule)."""
    a = _tensor(a)
    source = [source] if isinstance(source, int) else list(source)
    destination = [destination] if isinstance(destination, int) else list(destination)
    source = [k % a.ndim for k in source]
    destination = [k % a.ndim for k in destination]
    order = [k for k in range(a.ndim) if k not in source]
    for dst, src in sorted(zip(destination, source, strict=True)):
        order.insert(dst, src)
    return a.permute(order)


def flip(m: Any, axis: Any = None) -> torch.Tensor:
    """Reverse the order of elements along ``axis`` (all axes when None)."""
    m = _tensor(m)
    dims = (
        tuple(range(m.ndim))
        if axis is None
        else ((axis,) if isinstance(axis, int) else tuple(axis))
    )
    return torch.flip(m, dims)


def roll(a: Any, shift: Any, axis: Any = None) -> torch.Tensor:
    """Roll elements along ``axis`` (on the flattened array when None)."""
    return torch.roll(_tensor(a), shift, axis)


def size(a: Any, axis: int | Sequence[int] | None = None) -> int:
    """Number of elements, or along ``axis`` (an int or a tuple of axes).

    As ``jnp.size``, an object that is not an array but has a ``size``
    attribute (a ``ParamVecFunction``, for example) returns that attribute.
    """
    if (
        axis is None
        and not isinstance(a, torch.Tensor)
        and isinstance(getattr(a, "size", None), int)
    ):
        return a.size
    a = _tensor(a)
    if axis is None:
        return a.numel()
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    return math.prod(a.shape[i] for i in axes)


def shape(a: Any) -> tuple[int, ...]:
    """Shape of ``a``."""
    return tuple(_tensor(a).shape)


def ndim(a: Any) -> int:
    """Number of dimensions of ``a``."""
    return _tensor(a).ndim


# ---------------------------------------------------------- joining, splitting
def _tensors(arrays: Sequence[Any]) -> list[torch.Tensor]:
    ts = [_tensor(a) for a in arrays]
    d = result_type(*ts)
    return [t.to(d) for t in ts]


def concatenate(arrays: Sequence[Any], axis: int | None = 0) -> torch.Tensor:
    """Join arrays along an existing axis (flattened when ``axis`` is None)."""
    ts = _tensors(arrays)
    if axis is None:
        return torch.cat([t.ravel() for t in ts])
    return torch.cat(ts, dim=axis)


def stack(arrays: Sequence[Any], axis: int = 0) -> torch.Tensor:
    """Join arrays along a new axis."""
    return torch.stack(_tensors(arrays), dim=axis)


def vstack(tup: Sequence[Any]) -> torch.Tensor:
    """Stack arrays row-wise."""
    return torch.vstack(_tensors(tup))


def block(arrays: Any) -> torch.Tensor:
    """Assemble an array from nested lists of blocks."""

    def depth(x: Any) -> int:
        return 1 + depth(x[0]) if isinstance(x, list) else 0

    d = depth(arrays)

    def rec(x: Any, level: int) -> torch.Tensor:
        if not isinstance(x, list):
            return _tensor(x)
        parts = _tensors([rec(e, level + 1) for e in x])
        ndim = builtins.max(d, *(p.ndim for p in parts))
        parts = [p.reshape((1,) * (ndim - p.ndim) + tuple(p.shape)) for p in parts]
        return torch.cat(parts, dim=-(d - level))

    return rec(arrays, 0)


def split(ary: Any, indices_or_sections: Any, axis: int = 0) -> list[torch.Tensor]:
    """Split into equal sections (int) or at the given indices (sequence)."""
    a = _tensor(ary)
    if isinstance(indices_or_sections, int):
        if a.shape[axis] % indices_or_sections:
            raise ValueError("array split does not result in an equal division")
        return list(torch.tensor_split(a, indices_or_sections, dim=axis))
    return list(torch.tensor_split(a, list(indices_or_sections), dim=axis))


def array_split(
    ary: Any, indices_or_sections: Any, axis: int = 0
) -> list[torch.Tensor]:
    """Split into sections that may differ by one in size, or at given indices."""
    a = _tensor(ary)
    if isinstance(indices_or_sections, int):
        return list(torch.tensor_split(a, indices_or_sections, dim=axis))
    return list(torch.tensor_split(a, list(indices_or_sections), dim=axis))


def delete(arr: Any, obj: Any, axis: int | None = None) -> torch.Tensor:
    """Remove the entries ``obj`` along ``axis`` (flattened when None)."""
    a = _tensor(arr)
    if axis is None:
        a, axis = a.ravel(), 0
    keep = torch.ones(a.shape[axis], dtype=torch.bool)
    keep[_tensor(obj)] = False
    return a[(slice(None),) * (axis % a.ndim) + (keep,)]


def pad(
    array: Any,
    pad_width: Any,
    mode: str = "constant",
    constant_values: Any = 0,
    reflect_type: str = "even",
) -> torch.Tensor:
    """Pad an array (modes constant, edge, wrap, reflect, symmetric)."""
    a = _tensor(array)
    pw = np.broadcast_to(np.asarray(pad_width, dtype=int), (a.ndim, 2))
    if mode == "constant":
        flat = [int(v) for pair in reversed(pw.tolist()) for v in pair]
        return functional.pad(a, flat, mode="constant", value=float(constant_values))
    for ax in range(a.ndim):
        before, after = (int(v) for v in pw[ax])
        if before == after == 0:
            continue
        n = a.shape[ax]
        i = torch.arange(-before, n + after)
        if mode == "edge":
            j = i.clamp(0, n - 1)
        elif mode == "wrap":
            j = i % n
        elif mode in ("reflect", "symmetric"):
            period = 2 * (n - 1) if mode == "reflect" else 2 * n
            m = i % period
            j = torch.where(m < n, m, period - m - (0 if mode == "reflect" else 1))
        else:
            raise NotImplementedError(f"jnp.pad mode {mode!r} (torch)")
        out = a.index_select(ax, j)
        if mode in ("reflect", "symmetric") and reflect_type == "odd":
            shape = [1] * a.ndim
            shape[ax] = -1
            first = a.narrow(ax, 0, 1)
            last = a.narrow(ax, n - 1, 1)
            edge = torch.where((i < 0).reshape(shape), first, last)
            outside = ((i < 0) | (i >= n)).reshape(shape)
            out = torch.where(outside, 2 * edge - out, out)
        a = out
    return a


# --------------------------------------------------------------- elementwise
def _unary(name: str, fn: Any) -> Any:
    def f(x: Any) -> torch.Tensor:
        return fn(_tensor(x))

    f.__name__ = name
    f.__doc__ = f"Elementwise ``{name}``."
    return f


sqrt = _unary("sqrt", torch.sqrt)
abs = _unary("abs", torch.abs)  # noqa: A001
cos = _unary("cos", torch.cos)
sin = _unary("sin", torch.sin)
exp = _unary("exp", torch.exp)
expm1 = _unary("expm1", torch.expm1)
log = _unary("log", torch.log)
log10 = _unary("log10", torch.log10)
tanh = _unary("tanh", torch.tanh)
floor = _unary("floor", torch.floor)
sign = _unary("sign", torch.sgn)
square = _unary("square", torch.square)
isfinite = _unary("isfinite", torch.isfinite)
isnan = _unary("isnan", torch.isnan)
isinf = _unary("isinf", torch.isinf)
log2 = _unary("log2", torch.log2)
cosh = _unary("cosh", torch.cosh)
degrees = _unary("degrees", torch.rad2deg)
conj = _unary("conj", lambda x: torch.conj(x).resolve_conj())
real = _unary("real", lambda x: torch.real(x) if x.is_complex() else x)
imag = _unary(
    "imag", lambda x: torch.imag(x) if x.is_complex() else torch.zeros_like(x)
)
logical_not = _unary("logical_not", torch.logical_not)
tan = _unary("tan", torch.tan)
arctan = _unary("arctan", torch.atan)
arcsin = _unary("arcsin", torch.asin)
arccos = _unary("arccos", torch.acos)
sinh = _unary("sinh", torch.sinh)
arcsinh = _unary("arcsinh", torch.asinh)
arccosh = _unary("arccosh", torch.acosh)
arctanh = _unary("arctanh", torch.atanh)
log1p = _unary("log1p", torch.log1p)
exp2 = _unary("exp2", torch.exp2)
cbrt = _unary("cbrt", lambda x: torch.sign(x) * torch.abs(x) ** (1.0 / 3.0))
radians = _unary("radians", torch.deg2rad)
deg2rad = _unary("deg2rad", torch.deg2rad)
rad2deg = _unary("rad2deg", torch.rad2deg)
ceil = _unary("ceil", torch.ceil)
trunc = _unary("trunc", torch.trunc)
rint = _unary("rint", torch.round)
reciprocal = _unary("reciprocal", torch.reciprocal)
negative = _unary("negative", torch.neg)
positive = _unary("positive", lambda x: x)
fabs = _unary("fabs", torch.abs)
sinc = _unary("sinc", torch.sinc)
signbit = _unary("signbit", torch.signbit)


def _weak_dtype(t: torch.Tensor, scalar: Any) -> torch.dtype:
    """Dtype of a Python scalar next to ``t`` (JAX weak typing).

    The scalar takes the dtype of ``t`` when it is of the same kind or a lower
    one (bool < int < float < complex), the default dtype of its kind otherwise.
    Pure Python: ``torch.result_type`` returns a dtype, which dynamo cannot trace.
    """
    if isinstance(scalar, bool) or t.is_complex():
        return t.dtype
    if isinstance(scalar, int):
        return torch.int64 if t.dtype == torch.bool else t.dtype
    if isinstance(scalar, float):
        return t.dtype if t.is_floating_point() else torch.get_default_dtype()
    return t.dtype if t.is_complex() else torch.complex128


def _pair(x: Any, y: Any) -> tuple[torch.Tensor, torch.Tensor]:
    # A Python scalar takes the dtype kind of the other operand (JAX weak typing).
    scalar = (bool, int, float, complex)
    if isinstance(y, scalar) and not isinstance(x, scalar):
        x = _tensor(x)
        return x, torch.as_tensor(y, dtype=_weak_dtype(x, y))
    if isinstance(x, scalar) and not isinstance(y, scalar):
        y = _tensor(y)
        return torch.as_tensor(x, dtype=_weak_dtype(y, x)), y
    return _tensor(x), _tensor(y)


def _promoted_pair(x: Any, y: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`_pair`, then one dtype for both, as ``jax.numpy`` products promote.

    Torch's elementwise operators promote; its products (``tensordot``,
    ``matmul``, ``outer``) refuse two dtypes (a complex field against a real
    normal: "both inputs should have same dtype").

    Args:
        x: First operand.
        y: Second operand.

    Returns:
        The two operands as tensors of one dtype.
    """
    a, b = _pair(x, y)
    if a.dtype != b.dtype:
        d = torch.promote_types(a.dtype, b.dtype)
        a, b = a.to(d), b.to(d)
    return a, b


def _binary(name: str, fn: Any) -> Any:
    def f(x: Any, y: Any) -> torch.Tensor:
        return fn(*_pair(x, y))

    f.__name__ = name
    f.__doc__ = f"Elementwise ``{name}`` with broadcasting."
    return f


arctan2 = _binary("arctan2", torch.atan2)
mod = _binary("mod", torch.remainder)
remainder = _binary("remainder", torch.remainder)
power = _binary("power", torch.pow)
pow = _binary("pow", torch.pow)  # noqa: A001
logical_and = _binary("logical_and", torch.logical_and)
logical_or = _binary("logical_or", torch.logical_or)
logical_xor = _binary("logical_xor", torch.logical_xor)
logaddexp = _binary("logaddexp", torch.logaddexp)
hypot = _binary("hypot", torch.hypot)
copysign = _binary("copysign", torch.copysign)
fmod = _binary("fmod", torch.fmod)
add = _binary("add", torch.add)
subtract = _binary("subtract", torch.sub)
multiply = _binary("multiply", torch.mul)
divide = _binary("divide", torch.true_divide)
true_divide = _binary("true_divide", torch.true_divide)
floor_divide = _binary("floor_divide", torch.floor_divide)


class _MinMax:
    """``jnp.minimum`` / ``jnp.maximum``, with ``.accumulate`` along an axis."""

    def __init__(self, name: str, fn: Any, cumulative: Any) -> None:
        self.__name__ = name
        self._fn = fn
        self._cumulative = cumulative

    def __call__(self, x: Any, y: Any) -> torch.Tensor:
        return self._fn(*_pair(x, y))

    def accumulate(self, a: Any, axis: int = 0) -> torch.Tensor:
        return self._cumulative(_tensor(a), dim=axis).values


minimum = _MinMax("minimum", torch.minimum, torch.cummin)
maximum = _MinMax("maximum", torch.maximum, torch.cummax)


def clip(
    a: Any,
    a_min: Any = None,
    a_max: Any = None,
    *,
    min: Any = None,  # noqa: A002
    max: Any = None,  # noqa: A002
) -> torch.Tensor:
    """Clip values to ``[min, max]`` (either bound may be None)."""
    lo = min if min is not None else a_min
    hi = max if max is not None else a_max
    a = _tensor(a)
    lo = None if lo is None else _pair(a, lo)[1]
    hi = None if hi is None else _pair(a, hi)[1]
    return torch.clamp(a, lo, hi)


def round(a: Any, decimals: int = 0) -> torch.Tensor:  # noqa: A001
    """Round to ``decimals`` decimals (half to even)."""
    return torch.round(_tensor(a), decimals=decimals)


def nan_to_num(
    x: Any, copy: bool = True, nan: float = 0.0, posinf: Any = None, neginf: Any = None
) -> torch.Tensor:
    """Replace nan and infinities by finite numbers."""
    return torch.nan_to_num(_tensor(x), nan=nan, posinf=posinf, neginf=neginf)


def where(condition: Any, x: Any = None, y: Any = None) -> Any:
    """Choose from ``x`` or ``y``; with one argument, indices of nonzero entries."""
    condition = _tensor(condition)
    if x is None and y is None:
        return torch.where(condition)
    if condition.dtype is not torch.bool:  # jnp: nonzero is true
        condition = condition != 0
    x, y = _pair(x, y)
    return torch.where(condition, x, y)


def select(
    condlist: Sequence[Any], choicelist: Sequence[Any], default: Any = 0
) -> torch.Tensor:
    """Pick from ``choicelist`` where the first true condition of ``condlist`` holds."""
    out = _tensor(default)
    for cond, choice in zip(reversed(condlist), reversed(choicelist), strict=True):
        out = where(cond, choice, out)
    return out


# ---------------------------------------------------------------- reductions
def _reduce(
    fn_all: Any, fn_axis: Any, a: Any, axis: Any, keepdims: bool
) -> torch.Tensor:
    a = _tensor(a)
    if axis is None:
        out = fn_all(a)
        return out.reshape((1,) * a.ndim) if keepdims else out
    return fn_axis(a, _axes(axis), keepdims)


def sum(
    a: Any, axis: Any = None, dtype: Any = None, keepdims: bool = False
) -> torch.Tensor:  # noqa: A001
    """Sum of elements over ``axis``."""
    a = _tensor(a, dtype)
    if a.dtype is torch.uint32:
        # BACKEND DIFFERENCE (torch): no uint32 sum; in int64, modulo 2**32 as JAX
        wide = _reduce(
            torch.sum,
            lambda t, ax, k: torch.sum(t, dim=ax, keepdim=k),
            a.to(torch.int64),
            axis,
            keepdims,
        )
        return (wide & 0xFFFFFFFF).to(torch.uint32)
    return _reduce(
        torch.sum, lambda t, ax, k: torch.sum(t, dim=ax, keepdim=k), a, axis, keepdims
    )


def mean(
    a: Any, axis: Any = None, dtype: Any = None, keepdims: bool = False
) -> torch.Tensor:
    """Mean over ``axis``."""
    a = _tensor(a, dtype)
    if not (a.is_floating_point() or a.is_complex()):
        a = a.to(torch.get_default_dtype())
    return _reduce(
        torch.mean, lambda t, ax, k: torch.mean(t, dim=ax, keepdim=k), a, axis, keepdims
    )


def prod(a: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
    """Product of elements over ``axis``."""

    def along(t: torch.Tensor, ax: Any, k: bool) -> torch.Tensor:
        axes = (ax,) if isinstance(ax, int) else ax
        for x in sorted((x % t.ndim for x in axes), reverse=True):
            t = torch.prod(t, dim=x, keepdim=k)
        return t

    return _reduce(torch.prod, along, a, axis, keepdims)


def max(a: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:  # noqa: A001
    """Maximum over ``axis`` (values only)."""
    return _reduce(
        torch.amax, lambda t, ax, k: torch.amax(t, dim=ax, keepdim=k), a, axis, keepdims
    )


def min(a: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:  # noqa: A001
    """Minimum over ``axis`` (values only)."""
    return _reduce(
        torch.amin, lambda t, ax, k: torch.amin(t, dim=ax, keepdim=k), a, axis, keepdims
    )


def all(a: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:  # noqa: A001
    """Whether all elements are true over ``axis``."""
    return _reduce(
        torch.all, lambda t, ax, k: torch.all(t, dim=ax, keepdim=k), a, axis, keepdims
    )


def any(a: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:  # noqa: A001
    """Whether any element is true over ``axis``."""
    return _reduce(
        torch.any, lambda t, ax, k: torch.any(t, dim=ax, keepdim=k), a, axis, keepdims
    )


def std(
    a: Any, axis: Any = None, ddof: int = 0, keepdims: bool = False
) -> torch.Tensor:
    """Standard deviation, dividing by ``n - ddof`` (n by default)."""
    return _reduce(
        lambda t: torch.std(t, correction=ddof),
        lambda t, ax, k: torch.std(t, dim=ax, correction=ddof, keepdim=k),
        a,
        axis,
        keepdims,
    )


def argmax(a: Any, axis: int | None = None, keepdims: bool = False) -> torch.Tensor:
    """Index of the maximum (on the flattened array when ``axis`` is None)."""
    a = _tensor(a)
    if a.dtype is torch.bool:  # jnp takes booleans; torch does not
        a = a.to(torch.uint8)
    return torch.argmax(a, dim=axis, keepdim=keepdims)


def argmin(a: Any, axis: int | None = None, keepdims: bool = False) -> torch.Tensor:
    """Index of the minimum (on the flattened array when ``axis`` is None)."""
    a = _tensor(a)
    if a.dtype is torch.bool:
        a = a.to(torch.uint8)
    return torch.argmin(a, dim=axis, keepdim=keepdims)


def nanargmin(a: Any, axis: int | None = None, keepdims: bool = False) -> torch.Tensor:
    """Index of the minimum ignoring nan, -1 where a slice is all nan (as jnp)."""
    a = _tensor(a)
    if not a.is_floating_point():
        return argmin(a, axis, keepdims)
    is_nan = torch.isnan(a)
    out = argmin(torch.where(is_nan, torch.inf, a), axis, keepdims)
    return torch.where(all(is_nan, axis, keepdims), -1, out)


def nanargmax(a: Any, axis: int | None = None, keepdims: bool = False) -> torch.Tensor:
    """Index of the maximum ignoring nan, -1 where a slice is all nan (as jnp)."""
    a = _tensor(a)
    if not a.is_floating_point():
        return argmax(a, axis, keepdims)
    is_nan = torch.isnan(a)
    out = argmax(torch.where(is_nan, -torch.inf, a), axis, keepdims)
    return torch.where(all(is_nan, axis, keepdims), -1, out)


def nanmin(a: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
    """Minimum over ``axis`` ignoring nan, nan where a slice is all nan."""
    a = _tensor(a)
    if not a.is_floating_point():
        return min(a, axis, keepdims)
    is_nan = torch.isnan(a)
    out = min(torch.where(is_nan, torch.inf, a), axis, keepdims)
    return torch.where(all(is_nan, axis, keepdims), torch.nan, out)


def cumsum(a: Any, axis: int | None = None, dtype: Any = None) -> torch.Tensor:
    """Cumulative sum along ``axis`` (on the flattened array when None)."""
    a = _tensor(a, dtype)
    return torch.cumsum(a.ravel(), 0) if axis is None else torch.cumsum(a, axis)


def cumprod(a: Any, axis: int | None = None, dtype: Any = None) -> torch.Tensor:
    """Cumulative product along ``axis`` (on the flattened array when None)."""
    a = _tensor(a, dtype)
    return torch.cumprod(a.ravel(), 0) if axis is None else torch.cumprod(a, axis)


def diff(a: Any, n: int = 1, axis: int = -1) -> torch.Tensor:
    """``n``-th discrete difference along ``axis``."""
    return torch.diff(_tensor(a), n=n, dim=axis)


def bincount(
    x: Any, weights: Any = None, minlength: int = 0, *, length: int | None = None
) -> torch.Tensor:
    """Count occurrences of each non-negative integer (weighted when given)."""
    x = _tensor(x)
    w = None if weights is None else _tensor(weights)
    if length is not None:
        out = torch.bincount(x, w, minlength=length)
        return out[:length]
    return torch.bincount(x, w, minlength=minlength)


def allclose(
    a: Any, b: Any, rtol: float = 1e-05, atol: float = 1e-08, equal_nan: bool = False
) -> torch.Tensor:
    """Whether two arrays are elementwise equal within a tolerance (0-d bool array)."""
    a, b = _pair(a, b)
    d = torch.promote_types(a.dtype, b.dtype)
    close = torch.isclose(a.to(d), b.to(d), rtol=rtol, atol=atol, equal_nan=equal_nan)
    return torch.all(close)


def isclose(
    a: Any, b: Any, rtol: float = 1e-05, atol: float = 1e-08, equal_nan: bool = False
) -> torch.Tensor:
    """Elementwise equality within a tolerance (bool array)."""
    a, b = _pair(a, b)
    d = torch.promote_types(a.dtype, b.dtype)
    return torch.isclose(a.to(d), b.to(d), rtol=rtol, atol=atol, equal_nan=equal_nan)


def array_equal(a1: Any, a2: Any, equal_nan: bool = False) -> torch.Tensor:
    """Same shape and same elements (0-d bool array)."""
    a1, a2 = _tensor(a1), _tensor(a2)
    if a1.shape != a2.shape:
        return torch.tensor(False)
    if equal_nan:
        return torch.all((a1 == a2) | (torch.isnan(a1) & torch.isnan(a2)))
    return torch.all(a1 == a2)


def iscomplexobj(x: Any) -> bool:
    """Whether ``x`` has a complex dtype (a Python bool)."""
    return _tensor(x).is_complex()


def unique(
    ar: Any,
    return_index: bool = False,
    return_inverse: bool = False,
    return_counts: bool = False,
    axis: int | None = None,
    size: int | None = None,
) -> Any:
    """Sorted unique values, with the inverse map / counts (no return_index, size)."""
    if return_index or size is not None:
        raise NotImplementedError("scimba.xp.unique(return_index / size) (torch)")
    out = torch.unique(
        _tensor(ar),
        sorted=True,
        return_inverse=return_inverse,
        return_counts=return_counts,
        dim=axis,
    )
    return out


def intersect1d(ar1: Any, ar2: Any, assume_unique: bool = False) -> torch.Tensor:
    """Sorted unique values present in both arrays."""
    a, b = torch.unique(_tensor(ar1)), torch.unique(_tensor(ar2))
    return a[torch.isin(a, b)]


def searchsorted(a: Any, v: Any, side: str = "left") -> torch.Tensor:
    """Insertion indices of ``v`` in the sorted 1D array ``a`` (int32, as jnp)."""
    a, v = _pair(a, v)
    return torch.searchsorted(a, v, side=side, out_int32=True)


def nanmedian(a: Any, axis: Any = None, keepdims: bool = False) -> torch.Tensor:
    """The median ignoring NaNs, the mean of the two middle values as numpy's.

    BACKEND DIFFERENCE (torch): ``torch.nanmedian`` returns the lower of the
    two middle values; ``nanquantile`` at 0.5 interpolates like numpy.
    """
    a = _tensor(a)
    if axis is None:
        out = torch.nanquantile(a.reshape(-1), 0.5)
        return out.reshape((1,) * a.ndim) if keepdims else out
    return torch.nanquantile(a, 0.5, dim=axis, keepdim=keepdims)


def percentile(
    a: Any, q: Any, axis: Any = None, keepdims: bool = False
) -> torch.Tensor:
    """The ``q``-th percentile of a floating array, interpolated linearly as jnp."""
    a = _tensor(a)
    q = torch.as_tensor(q, dtype=a.dtype, device=a.device) / 100
    if axis is None:
        out = torch.quantile(a.reshape(-1), q)
        return out.reshape(q.shape + (1,) * a.ndim) if keepdims else out
    return torch.quantile(a, q, dim=axis, keepdim=keepdims)


def sort(a: Any, axis: int = -1) -> torch.Tensor:
    """Sorted copy (values only, stable)."""
    return torch.sort(_tensor(a), dim=axis, stable=True).values


def argsort(
    a: Any, axis: int = -1, *, stable: bool = True, descending: bool = False
) -> torch.Tensor:
    """Indices that sort ``a`` (stable, as ``jnp.argsort``)."""
    return torch.argsort(_tensor(a), dim=axis, stable=True, descending=descending)


def nonzero(
    a: Any, *, size: int | None = None, fill_value: Any = None
) -> tuple[torch.Tensor, ...]:
    """Indices of nonzero entries, one array per axis (padded to ``size``)."""
    idx = torch.nonzero(_tensor(a), as_tuple=True)
    if size is None:
        return idx
    fill = 0 if fill_value is None else fill_value
    out = []
    for i in idx:
        i = i[:size]
        out.append(
            torch.cat([i, torch.full((size - i.shape[0],), fill, dtype=i.dtype)])
        )
    return tuple(out)


def unravel_index(indices: Any, shape: Any) -> tuple[torch.Tensor, ...]:
    """Convert flat indices into a tuple of coordinate arrays.

    As ``jnp.unravel_index``: a negative index counts from the end, and an
    index out of ``[-size, size)`` is clipped to the first or last element
    (``torch.unravel_index`` wraps it around instead). The coordinates are
    computed by integer division and remainder: ``torch.unravel_index`` guards
    on the sign of its input, which a compiled graph cannot do on a traced
    index (``GuardOnDataDependentSymNode`` under ``torch.compile``).
    """
    shape = _shape(shape)
    size = builtins.max(math.prod(shape), 1)
    flat = _tensor(indices)
    flat = torch.where(flat < 0, flat + size, flat).clamp(0, size - 1)
    out = []
    for n in reversed(shape):
        out.append(torch.remainder(flat, n))
        flat = torch.div(flat, n, rounding_mode="floor")
    return tuple(reversed(out))


def ravel_multi_index(
    multi_index: Sequence[Any], dims: Any, mode: str = "raise"
) -> torch.Tensor:
    """Convert a tuple of coordinate arrays into flat indices (C order)."""
    out = 0
    for idx, n in zip(multi_index, dims, strict=True):
        idx = _tensor(idx)
        if mode == "clip":
            idx = idx.clamp(0, n - 1)
        elif mode == "wrap":
            idx = idx % n
        out = out * n + idx
    return _tensor(out)


def take(
    a: Any, indices: Any, axis: int | None = None, mode: str | None = None
) -> torch.Tensor:
    """Take elements along ``axis`` (from the flattened array when None)."""
    a = _tensor(a)
    idx = _tensor(indices)
    if axis is None:
        a, axis = a.ravel(), 0
    axis = axis % a.ndim
    n = a.shape[axis]
    idx = idx.clamp(-n, n - 1) if mode == "clip" else idx
    idx = torch.where(idx < 0, idx + n, idx)
    # index_select keeps a tensor index in the graph; indexing by a 0-d tensor
    # makes torch.compile read it as a Python int (unbacked symbol)
    out = torch.index_select(a, axis, idx.reshape(-1))
    shape = a.shape[:axis] + idx.shape + a.shape[axis + 1 :]
    return out.reshape(shape)


# -------------------------------------------------------------- products, linalg
def einsum(
    subscripts: str, *operands: Any, optimize: Any = None, precision: Any = None
) -> torch.Tensor:
    """Einstein summation (``optimize`` and ``precision`` are accepted and ignored)."""
    ts = _tensors(operands)
    if len(ts) > 1 and not torch.compiler.is_compiling():
        peeled = _einsum_peeling_vmap(subscripts, ts)
        if peeled is not None:
            return peeled
    return torch.einsum(subscripts, *ts)


def _einsum_peeling_vmap(subscripts: str, ts: list) -> torch.Tensor | None:
    """The einsum with the innermost vmap level written as an explicit index.

    BACKEND DIFFERENCE (torch): torch lowers an einsum to ``bmm``, and the
    batching rule of ``bmm`` (as of ``matmul``) expands an operand the vmap
    does not batch to the batch size and copies it. An operand shared by every
    element of the batch is then stored once per element: a graph kernel of
    one ``(o, i)`` matrix per pair read by a batch of fields (``"poi,pi->po"``),
    or the patch keys read by every query point. XLA batches the contraction
    without the copy. When the operands batched at the innermost level are
    BatchedTensors there, that level is peeled: their batch axis becomes an
    explicit index, the einsum runs one level down (where the shared operand
    is unbatched, so ``bmm`` sees it once), and the result is batched again.
    Measured 2026-10-26: the fine evaluation of
    ``gnn_unet_lopsided_laplacian.py`` grew by 0.33 GB per sample on a
    4096-cell level (flat on JAX), see ``notes/dual_backend_plan.md``.

    Args:
        subscripts: the einsum specification.
        ts: the operands, as tensors.

    Returns:
        The result, or None when nothing is to be peeled (no operand batched,
        every operand batched at the innermost level, an implicit output or an
        ellipsis): ``torch.einsum`` then runs as is.
    """
    functorch = torch._C._functorch
    levels = [
        functorch.maybe_get_level(t) if functorch.is_functorch_wrapped_tensor(t) else -1
        for t in ts
    ]
    top = builtins.max(levels)
    if top < 0 or builtins.min(levels) == top:
        return None
    if "->" not in subscripts or "." in subscripts:
        return None
    if not builtins.all(
        functorch.is_batchedtensor(t) for t, lv in zip(ts, levels) if lv == top
    ):
        return None  # a grad or jvp wrapper on top: left to torch
    live = {
        i.level()
        for i in functorch.get_interpreter_stack() or ()
        if i.key() == functorch.TransformType.Vmap
    }
    if top not in live:
        return None  # a wrapper that escaped its vmap
    inputs, output = subscripts.replace(" ", "").split("->")
    specs = inputs.split(",")
    used = set(subscripts)
    letter = next(
        c
        for c in "zyxwvutsrqponmlkjihgfedcbaZYXWVUTSRQPONMLKJIHGFEDCBA"
        if c not in used
    )
    lowered = []
    for t, spec, lv in zip(ts, specs, levels, strict=True):
        if lv == top:
            value, bdim = functorch._unwrap_batched(t, top)
            lowered.append(torch.movedim(value, bdim, 0))
            spec = letter + spec
        else:
            lowered.append(t)
        specs[len(lowered) - 1] = spec
    out = einsum(",".join(specs) + "->" + letter + output, *lowered)
    return functorch._add_batch_dim(out, 0, top)


def dot(a: Any, b: Any) -> torch.Tensor:
    """``numpy.dot`` semantics.

    Inner product, matrix product, or sum over the last axis of ``a`` and the
    second-to-last axis of ``b``.
    """
    a, b = _promoted_pair(a, b)
    if a.ndim == 0 or b.ndim == 0:
        return a * b
    if b.ndim == 1:
        return torch.tensordot(a, b, dims=([-1], [0]))
    return torch.tensordot(a, b, dims=([-1], [-2]))


def vdot(a: Any, b: Any) -> torch.Tensor:
    """Dot product of the flattened arrays, conjugating the first."""
    a, b = _promoted_pair(a, b)
    return torch.sum(torch.conj(a.ravel()) * b.ravel())


def matmul(a: Any, b: Any) -> torch.Tensor:
    """Matrix product with broadcasting."""
    return torch.matmul(*_promoted_pair(a, b))


def tensordot(a: Any, b: Any, axes: Any = 2) -> torch.Tensor:
    """Tensor dot product over ``axes``."""
    return torch.tensordot(*_promoted_pair(a, b), dims=axes)


def outer(a: Any, b: Any) -> torch.Tensor:
    """Outer product of the flattened arrays."""
    a, b = _promoted_pair(a, b)
    return torch.outer(a.ravel(), b.ravel())


def kron(a: Any, b: Any) -> torch.Tensor:
    """Kronecker product (``jnp.kron``)."""
    return torch.kron(*_promoted_pair(a, b))


def take_along_axis(arr: Any, indices: Any, axis: int | None) -> torch.Tensor:
    """Values of ``arr`` at ``indices`` along ``axis`` (``jnp.take_along_axis``).

    ``indices`` broadcasts against ``arr`` on the other axes, as in numpy;
    ``axis=None`` reads the flattened array.
    """
    arr, indices = _tensor(arr), _tensor(indices).long()
    if axis is None:
        return torch.take_along_dim(arr.reshape(-1), indices.reshape(-1))
    return torch.take_along_dim(arr, indices, dim=axis)


def cross(a: Any, b: Any, axis: int = -1) -> torch.Tensor:
    """Cross product of 3-vectors, or z-component for 2-vectors."""
    a, b = _promoted_pair(a, b)
    # this module's permute-based moveaxis: torch.moveaxis has no vmap rule
    # (the face normals of a 3D mesh are computed under a vmap)
    a, b = moveaxis(a, axis, -1), moveaxis(b, axis, -1)
    if a.shape[-1] == 2 and b.shape[-1] == 2:
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    a, b = torch.broadcast_tensors(a, b)
    out = torch.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        dim=-1,
    )
    return moveaxis(out, -1, axis)


def _det_small(a: torch.Tensor) -> torch.Tensor:
    """Determinant of a batch of 2x2 or 3x3 matrices, written out."""
    if a.shape[-1] == 2:
        return a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    return (
        a[..., 0, 0] * (a[..., 1, 1] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 1])
        - a[..., 0, 1] * (a[..., 1, 0] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 0])
        + a[..., 0, 2] * (a[..., 1, 0] * a[..., 2, 1] - a[..., 1, 1] * a[..., 2, 0])
    )


def _small_solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a^-1 b`` for 2x2 / 3x3 ``a`` ``(..., n, n)``, ``b`` ``(..., n, m)``.

    Gaussian elimination with partial pivoting, written out row by row (the
    pivot is chosen by ``torch.where``): backward stable as the LU of
    ``jnp.linalg.solve`` / ``inv``, and still elementwise (it fuses, and its
    forward-mode derivative is right under nested vmaps). The adjugate over
    the determinant is not: ``a d - b c`` cancels on an ill-conditioned
    matrix, and its relative error ``eps * cond`` scales the whole inverse
    (measured: a DG projection on a prior-enriched Taylor cell, condition
    1.7e9, lost 2e-8 against 9e-13 on JAX).
    """
    n = a.shape[-1]
    rows = [a[..., i, :] for i in range(n)]
    rhs = [b[..., i, :] for i in range(n)]
    for k in range(n):
        # the first row of largest |a_ik|, i >= k, becomes row k (as LAPACK)
        for i in range(k + 1, n):
            swap = (rows[i][..., k].abs() > rows[k][..., k].abs())[..., None]
            rows[k], rows[i] = (
                torch.where(swap, rows[i], rows[k]),
                torch.where(swap, rows[k], rows[i]),
            )
            rhs[k], rhs[i] = (
                torch.where(swap, rhs[i], rhs[k]),
                torch.where(swap, rhs[k], rhs[i]),
            )
        for i in range(k + 1, n):
            factor = (rows[i][..., k] / rows[k][..., k])[..., None]
            rows[i] = rows[i] - factor * rows[k]
            rhs[i] = rhs[i] - factor * rhs[k]
    x: list = [None] * n
    for i in reversed(range(n)):
        acc = rhs[i]
        for j in range(i + 1, n):
            acc = acc - rows[i][..., j, None] * x[j]
        x[i] = acc / rows[i][..., i, None]
    return torch.stack(torch.broadcast_tensors(*x), dim=-2)


class _Linalg:
    """``jnp.linalg`` functions scimba uses."""

    @staticmethod
    def norm(
        x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False
    ) -> torch.Tensor:  # noqa: A002
        return torch.linalg.norm(_tensor(x), ord=ord, dim=_axes(axis), keepdim=keepdims)

    @staticmethod
    def vector_norm(
        x: Any, ord: Any = 2, axis: Any = None, keepdims: bool = False
    ) -> torch.Tensor:  # noqa: A002
        return torch.linalg.vector_norm(
            _tensor(x), ord=ord, dim=_axes(axis), keepdim=keepdims
        )

    @staticmethod
    def solve(a: Any, b: Any) -> torch.Tensor:
        a, b = _pair(a, b)
        if a.ndim >= 2 and a.shape[-1] == a.shape[-2] and a.shape[-1] in (2, 3):
            # BACKEND DIFFERENCE (torch): 2x2 / 3x3 written out (pivoted
            # elimination, see _small_solve). torch's forward-mode rule for
            # linalg.solve (and lu_solve) is WRONG under two nested vmaps
            # (measured 2026-10-06: errors of order 1e2 on a 2x2, a mesh's
            # inverse map in a vmap over faces and points); the written-out
            # form is differentiable and fuses.
            if b.ndim == 1:
                return _small_solve(a, b.unsqueeze(-1)).squeeze(-1)
            return _small_solve(a, b)
        if b.ndim == 1:
            # BACKEND DIFFERENCE (torch): as jnp, a 1-D ``b`` is one vector
            # broadcast against the batch of ``a``. Solved as a one-column
            # matrix expanded to that batch: under vmap, torch's own
            # broadcasting mixed the batch axes (``A (Q, 2, 2)``, ``b (2,)``).
            column = b.unsqueeze(-1).expand(*a.shape[:-2], b.shape[-1], 1)
            return torch.linalg.solve(a, column).squeeze(-1)
        return torch.linalg.solve(a, b)

    # BACKEND DIFFERENCE: 2x2 and 3x3 ``det``/``inv`` are written out (``det``
    # by cofactors, ``inv`` by pivoted elimination, see _small_solve).
    # ``torch.linalg`` goes through a batched LU (plus prod, sign and fmod for
    # ``det``), which Inductor leaves as external kernels; the closed forms
    # fuse (FEM geometry, [cells, quad, 2, 2]).
    @staticmethod
    def inv(a: Any) -> torch.Tensor:
        a = _tensor(a)
        n = a.shape[-1] if a.ndim >= 2 else 0
        if a.shape[-2:] == (n, n) and n in (2, 3):
            return _small_solve(a, torch.eye(n, dtype=a.dtype, device=a.device))
        return torch.linalg.inv(a)

    @staticmethod
    def det(a: Any) -> torch.Tensor:
        a = _tensor(a)
        if a.ndim >= 2 and a.shape[-1] == a.shape[-2] and a.shape[-1] in (2, 3):
            return _det_small(a)
        return torch.linalg.det(a)

    @staticmethod
    def slogdet(a: Any) -> Any:
        return torch.linalg.slogdet(_tensor(a))

    @staticmethod
    def lstsq(a: Any, b: Any, rcond: Any = None) -> tuple[torch.Tensor, ...]:
        a, b = _pair(a, b)
        vec = b.ndim == 1
        driver = "gelsd" if a.device.type == "cpu" else None  # gels only on GPU
        res = torch.linalg.lstsq(
            a, b[:, None] if vec else b, rcond=rcond, driver=driver
        )
        x = res.solution[:, 0] if vec else res.solution
        return x, res.residuals, res.rank, res.singular_values

    @staticmethod
    def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True) -> Any:
        a = _tensor(a)
        if not compute_uv:
            return torch.linalg.svdvals(a)
        return tuple(torch.linalg.svd(a, full_matrices=full_matrices))

    @staticmethod
    def qr(a: Any, mode: str = "reduced") -> Any:
        q, r = torch.linalg.qr(_tensor(a), mode=mode)
        return r if mode == "r" else (q, r)

    @staticmethod
    def eigh(a: Any, UPLO: str = "L") -> Any:  # noqa: N803
        return tuple(torch.linalg.eigh(_tensor(a), UPLO=UPLO))

    @staticmethod
    def eigvalsh(a: Any, UPLO: str = "L") -> torch.Tensor:  # noqa: N803
        return torch.linalg.eigvalsh(_tensor(a), UPLO=UPLO)

    @staticmethod
    def eigvals(a: Any) -> torch.Tensor:
        return torch.linalg.eigvals(_tensor(a))

    @staticmethod
    def cholesky(a: Any) -> torch.Tensor:
        return cholesky_nan(_tensor(a))

    @staticmethod
    def pinv(
        a: Any, rtol: Any = None, hermitian: bool = False, *, rcond: Any = None
    ) -> torch.Tensor:
        """Pseudo-inverse; ``rcond`` is an alias of ``rtol``, as in jnp.

        The default cutoff is jnp's, ``10 max(M, N) eps`` (torch's own is ten
        times smaller).
        """
        if rcond is not None:
            if rtol is not None:
                raise ValueError("pinv: only one of rtol and rcond may be specified.")
            rtol = rcond
        a = _tensor(a)
        if rtol is None:
            rtol = 10.0 * max(a.shape[-2:]) * torch.finfo(a.dtype).eps
        return torch.linalg.pinv(a, rtol=rtol, hermitian=hermitian)

    @staticmethod
    def cond(x: Any, p: Any = None) -> torch.Tensor:
        return torch.linalg.cond(_tensor(x), p)


linalg = _Linalg()


class _FFT:
    """``jnp.fft`` functions scimba uses."""

    @staticmethod
    def fft(
        a: Any, n: int | None = None, axis: int = -1, norm: str | None = None
    ) -> torch.Tensor:
        return torch.fft.fft(_tensor(a), n=n, dim=axis, norm=norm)

    @staticmethod
    def ifft(
        a: Any, n: int | None = None, axis: int = -1, norm: str | None = None
    ) -> torch.Tensor:
        return torch.fft.ifft(_tensor(a), n=n, dim=axis, norm=norm)

    @staticmethod
    def rfft(
        a: Any, n: int | None = None, axis: int = -1, norm: str | None = None
    ) -> torch.Tensor:
        return torch.fft.rfft(_tensor(a), n=n, dim=axis, norm=norm)

    @staticmethod
    def irfft(
        a: Any, n: int | None = None, axis: int = -1, norm: str | None = None
    ) -> torch.Tensor:
        return torch.fft.irfft(_tensor(a), n=n, dim=axis, norm=norm)

    @staticmethod
    def rfftn(
        a: Any, s: Any = None, axes: Any = None, norm: str | None = None
    ) -> torch.Tensor:
        return torch.fft.rfftn(_tensor(a), s=s, dim=axes, norm=norm)

    @staticmethod
    def irfftn(
        a: Any, s: Any = None, axes: Any = None, norm: str | None = None
    ) -> torch.Tensor:
        return torch.fft.irfftn(_tensor(a), s=s, dim=axes, norm=norm)

    @staticmethod
    def fftfreq(n: int, d: float = 1.0) -> torch.Tensor:
        return torch.fft.fftfreq(n, d)


fft = _FFT()
