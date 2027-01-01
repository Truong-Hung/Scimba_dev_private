"""The ``jax.random`` functions scimba uses, written with torch tensor operations.

Same keys and same bits as JAX (threefry-2x32, ``jax_threefry_partitionable``
layout): a key is a pair of 32-bit words, held in an ``int64`` tensor of shape
``(2,)`` since torch has little unsigned arithmetic. ``split``, ``fold_in``,
``uniform``, ``randint``, ``permutation`` and ``choice`` give the values of JAX
bit for bit; ``normal`` agrees to rounding (``erfinv`` differs by a few ulps).

Everything is plain tensor arithmetic: it runs under ``vmap`` (over keys),
``torch.compile`` and inside ``scimba.jit``. torch's global generator is never used.
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from scimba._backends import _torch_numpy

_MASK = 0xFFFFFFFF
_ROTATIONS = ((13, 15, 26, 6), (17, 29, 16, 24))


def _threefry2x32(k0: Any, k1: Any, x0: Any, x1: Any) -> tuple[Any, Any]:
    """Threefry-2x32 with 20 rounds on 32-bit words stored in int64 tensors."""

    def rotl(x: Any, r: int) -> Any:
        return ((x << r) | (x >> (32 - r))) & _MASK

    k2 = k0 ^ k1 ^ 0x1BD11BDA
    ks = (k0, k1, k2)
    x0 = (x0 + k0) & _MASK
    x1 = (x1 + k1) & _MASK
    for i in range(5):
        for r in _ROTATIONS[i % 2]:
            x0 = (x0 + x1) & _MASK
            x1 = rotl(x1, r) ^ x0
        x0 = (x0 + ks[(i + 1) % 3]) & _MASK
        x1 = (x1 + ks[(i + 2) % 3] + i + 1) & _MASK
    return x0, x1


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``a * b + c`` rounded once, as the fused multiply-add XLA emits.

    torch has no FMA; error-free transformations (Dekker product, Knuth sum)
    reproduce it. Measured: 0 differences with JAX on 4e6 uniform draws with
    bounds, in float32 and float64 (two roundings differed on 53 %).
    """
    split = 134217729.0 if a.dtype == torch.float64 else 4097.0  # 2**27+1, 2**12+1
    p = a * b
    t = split * a
    a_hi = t - (t - a)
    a_lo = a - a_hi
    t = split * b
    b_hi = t - (t - b)
    b_lo = b - b_hi
    p_err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    s = p + c
    v = s - p
    s_err = (p - (s - v)) + (c - v)
    return s + (p_err + s_err)


def _shape(shape: Any) -> tuple[int, ...]:
    return (shape,) if isinstance(shape, int) else tuple(int(s) for s in shape)


def _key(key: Any) -> torch.Tensor:
    key = _torch_numpy.asarray(key)
    return key.to(torch.int64) & _MASK


def _blocks(key: Any, shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """The two threefry output words for the counters ``0 .. prod(shape) - 1``."""
    key = _key(key)
    counts = torch.arange(math.prod(shape), dtype=torch.int64).reshape(shape)
    return _threefry2x32(key[0], key[1], torch.zeros_like(counts), counts)


def PRNGKey(seed: Any) -> torch.Tensor:  # noqa: N802  (mirrors jax.random.PRNGKey)
    """Key from an integer seed (``jax.random.PRNGKey``).

    Args:
        seed: integer, read as 64 bits.

    Returns:
        The key, int64 tensor of shape ``(2,)``.
    """
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    return torch.tensor([s >> 32, s & _MASK], dtype=torch.int64)


def key(seed: Any) -> torch.Tensor:  # noqa: N802  (mirrors jax.random.key)
    """Key from an integer seed (``jax.random.key``).

    The same threefry key as :func:`PRNGKey`: ``jax.random.key_data`` of the
    JAX key and ``jax.random.PRNGKey(seed)`` hold the same two words. It is
    returned in the torch representation of a key, an int64 tensor of shape
    ``(2,)`` (torch has no typed key).

    Args:
        seed: scalar integer (a bool counts as 0 or 1), read as 64 bits.

    Returns:
        The key, int64 tensor of shape ``(2,)``.

    Raises:
        TypeError: ``seed`` is not a scalar, or is not an integer.
    """
    s = _torch_numpy.asarray(seed)
    if s.ndim != 0:
        raise TypeError(
            "key accepts a scalar seed, but was given an array of shape "
            f"{tuple(s.shape)} != (). Use vmap for batching"
        )
    if s.dtype.is_floating_point or s.dtype.is_complex:
        raise TypeError(f"PRNG key seed must be an integer; got {s.dtype}")
    return PRNGKey(int(s))


def split(key: Any, num: Any = 2) -> torch.Tensor:
    """New keys derived from ``key`` (``jax.random.split``).

    Args:
        key: key.
        num: number of keys, or shape of the key array.

    Returns:
        Keys, of shape ``(*num, 2)``.
    """
    b1, b2 = _blocks(key, _shape(num))
    return torch.stack([b1, b2], dim=-1)


def fold_in(key: Any, data: Any) -> torch.Tensor:
    """Key derived from ``key`` and an integer (``jax.random.fold_in``).

    Args:
        key: key.
        data: integer, read as 32 bits.

    Returns:
        The new key.
    """
    key = _key(key)
    d = _torch_numpy.asarray(data).to(torch.int64) & _MASK
    o0, o1 = _threefry2x32(key[0], key[1], torch.zeros_like(d), d)
    return torch.stack([o0, o1])


def bits(key: Any, shape: Any = (), width: int = 32) -> tuple[torch.Tensor, ...]:
    """Random bits of JAX's ``random_bits(key, width, shape)``.

    A 32-bit draw is returned as one tensor of words; a 64-bit draw as its
    high and low words, since torch has no unsigned 64-bit arithmetic.

    Args:
        key: key.
        shape: output shape.
        width: 32 or 64.

    Returns:
        ``(words,)`` for 32 bits, ``(high, low)`` for 64 bits.

    Raises:
        NotImplementedError: other widths.
    """
    b1, b2 = _blocks(key, _shape(shape))
    if width == 32:
        return (b1 ^ b2,)
    if width == 64:
        return b1, b2
    raise NotImplementedError(f"random bits of width {width} (torch)")


def uniform(
    key: Any, shape: Any = (), dtype: Any = None, minval: Any = 0.0, maxval: Any = 1.0
) -> torch.Tensor:
    """Uniform draws in ``[minval, maxval)`` (``jax.random.uniform``).

    The mantissa is filled with random bits under the exponent of 1.0, and the
    scaling is one fused multiply-add, as in JAX: the values are those of JAX
    bit for bit.

    Args:
        key: key.
        shape: output shape.
        dtype: float32 or float64 (default dtype when None).
        minval: lower bound.
        maxval: upper bound.

    Returns:
        The draws.

    Raises:
        TypeError: ``dtype`` is not float32 or float64.
    """
    dtype = (
        torch.get_default_dtype()
        if dtype in (None, float)
        else _torch_numpy.dtype(dtype)
    )
    shape = _shape(shape)
    if dtype == torch.float64:
        hi, lo = bits(key, shape, 64)
        mantissa = (hi << 20) | (lo >> 12)  # the 52 high bits of (hi, lo)
        # JAX bit-casts 1.mantissa and subtracts 1: exactly mantissa * 2**-52
        # (a bit cast has no vmap rule in torch, an int-to-float conversion has)
        floats = mantissa.to(torch.float64) * 2.0**-52
    elif dtype == torch.float32:
        (words,) = bits(key, shape, 32)
        floats = (words >> 9).to(torch.float32) * 2.0**-23  # the 23 high bits
    else:
        raise TypeError(f"uniform only accepts float32 or float64, got {dtype}")
    minval = _torch_numpy.asarray(minval).to(dtype)
    maxval = _torch_numpy.asarray(maxval).to(dtype)
    return torch.maximum(minval, _fma(floats, maxval - minval, minval))


def normal(key: Any, shape: Any = (), dtype: Any = None) -> torch.Tensor:
    """Standard normal draws (``jax.random.normal``), by ``sqrt(2) erfinv(u)``.

    Args:
        key: key.
        shape: output shape.
        dtype: float32 or float64 (default dtype when None).

    Returns:
        The draws.
    """
    dtype = (
        torch.get_default_dtype()
        if dtype in (None, float)
        else _torch_numpy.dtype(dtype)
    )
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    lo = float(np.nextafter(np_dtype(-1.0), np_dtype(0.0)))
    u = uniform(key, shape, dtype, lo, 1.0)
    return math.sqrt(2.0) * torch.special.erfinv(u)


def _mod_words(hi: torch.Tensor, lo: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
    """``(hi * 2**32 + lo) % span`` without overflow, for ``span < 2**31``."""
    return (((hi % span) * ((1 << 32) % span)) % span + lo % span) % span


def randint(
    key: Any, shape: Any, minval: Any, maxval: Any, dtype: Any = None
) -> torch.Tensor:
    """Integers in ``[minval, maxval)`` (``jax.random.randint``).

    Same construction as JAX (two draws of the dtype's width, combined modulo
    the span), so the values are those of JAX bit for bit.

    Args:
        key: key.
        shape: output shape.
        minval: lower bound (included).
        maxval: upper bound (excluded).
        dtype: int32 or int64 (int64 when None).

    Returns:
        The draws.

    Raises:
        NotImplementedError: a span of 2**31 or more (checked on concrete
            bounds), or another dtype.
    """
    dtype = torch.int64 if dtype in (None, int) else _torch_numpy.dtype(dtype)
    shape = _shape(shape)
    k = split(key)
    concrete = not torch.compiler.is_compiling() and all(
        isinstance(v, (int, np.integer, np.ndarray)) for v in (minval, maxval)
    )
    if concrete and np.any(np.asarray(maxval) - np.asarray(minval) >= 2**31):
        raise NotImplementedError(
            "scimba.random.randint with a span of 2**31 or more (torch)"
        )
    minval = _torch_numpy.asarray(minval).to(torch.int64)
    maxval = _torch_numpy.asarray(maxval).to(torch.int64)
    span = torch.where(maxval <= minval, torch.ones_like(maxval), maxval - minval)
    if dtype == torch.int64:
        higher = _mod_words(*bits(k[0], shape, 64), span)
        lower = _mod_words(*bits(k[1], shape, 64), span)
        multiplier = (1 << 32) % span
    elif dtype == torch.int32:
        higher = bits(k[0], shape, 32)[0] % span
        lower = bits(k[1], shape, 32)[0] % span
        multiplier = (1 << 16) % span
    else:
        raise NotImplementedError(f"scimba.random.randint with dtype {dtype} (torch)")
    multiplier = (multiplier * multiplier) % span
    offset = (higher * multiplier + lower) % span
    return (minval + offset).to(dtype)


def _shuffle(key: Any, x: torch.Tensor, axis: int) -> torch.Tensor:
    """JAX's shuffle: stable sorts by fresh 32-bit keys, ``num_rounds`` times."""
    # math, not numpy: torch.compile turns numpy arithmetic into graph nodes,
    # which keep AOTAutograd from caching the compiled program
    num_rounds = int(math.ceil(3 * math.log(max(1, x.numel())) / math.log(_MASK)))
    for _ in range(num_rounds):
        k = split(key)
        key, subkey = k[0], k[1]
        (sort_keys,) = bits(subkey, x.shape, 32)
        order = torch.sort(sort_keys, dim=axis, stable=True).indices
        x = torch.take_along_dim(x, order, dim=axis)
    return x


def permutation(
    key: Any, x: Any, axis: int = 0, independent: bool = False
) -> torch.Tensor:
    """Random permutation of ``range(x)``, or of ``x`` along ``axis``.

    Same as ``jax.random.permutation``.

    Args:
        key: key.
        x: integer, or array to shuffle.
        axis: shuffled axis.
        independent: shuffle each slice along ``axis`` independently.

    Returns:
        The permuted values.
    """
    if isinstance(x, int):
        return _shuffle(key, torch.arange(x), 0)
    x = _torch_numpy.asarray(x)
    axis = axis % x.ndim
    if independent or x.ndim == 1:
        return _shuffle(key, x, axis)
    ind = _shuffle(key, torch.arange(x.shape[axis]), 0)
    return _torch_numpy.take(x, ind, axis)


def choice(
    key: Any,
    a: Any,
    shape: Sequence[int] = (),
    replace: bool = True,
    p: Any = None,
    axis: int = 0,
) -> torch.Tensor:
    """Random samples from ``a`` or ``range(a)`` (``jax.random.choice``).

    Args:
        key: key.
        a: integer, or array sampled along ``axis``.
        shape: shape of the samples.
        replace: sample with replacement.
        p: probabilities of the entries (with replacement only).
        axis: sampled axis.

    Returns:
        The samples.

    Raises:
        NotImplementedError: weighted sampling without replacement.
    """
    arr = _torch_numpy.asarray(a)
    shape = _shape(shape)
    n_inputs = int(a) if arr.ndim == 0 else arr.shape[axis]
    n_draws = math.prod(shape)
    if p is None:
        if replace:
            ind = randint(key, shape, 0, n_inputs)
            result = ind if arr.ndim == 0 else _torch_numpy.take(arr, ind, axis)
        else:
            source = n_inputs if arr.ndim == 0 else arr
            perm = permutation(key, source, axis)
            result = perm[
                (slice(None),) * (axis if arr.ndim else 0) + (slice(n_draws),)
            ]
    else:
        if not replace:
            raise NotImplementedError(
                "scimba.random.choice with p and replace=False (torch)"
            )
        p_cuml = torch.cumsum(_torch_numpy.asarray(p).to(torch.get_default_dtype()), 0)
        r = p_cuml[-1] * (1 - uniform(key, shape, p_cuml.dtype))
        ind = torch.searchsorted(p_cuml, r)
        result = ind if arr.ndim == 0 else _torch_numpy.take(arr, ind, axis)
    out_shape = (
        shape if arr.ndim == 0 else arr.shape[:axis] + shape + arr.shape[axis + 1 :]
    )
    return result.reshape(out_shape)


def rademacher(key: Any, shape: Any, dtype: Any = None) -> torch.Tensor:
    """Draws of -1 and +1 with equal probability (``jax.random.rademacher``).

    Args:
        key: key.
        shape: output shape.
        dtype: output dtype (int64 when None).

    Returns:
        The draws.
    """
    dtype = torch.int64 if dtype in (None, int) else _torch_numpy.dtype(dtype)
    heads = uniform(key, shape) < 0.5
    return (2 * heads.to(dtype) - 1).to(dtype)
