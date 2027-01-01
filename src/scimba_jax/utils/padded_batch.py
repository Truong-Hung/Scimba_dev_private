"""Concrete batches padded to a few sizes, so that set-up code compiles little.

Set-up code (mesh building, spline fitting, continuity constraints) evaluates
compiled kernels on concrete batches whose length changes from one call to
the next: a curve sampled at 37 points, then 52, an interface matched at 18
points. JAX compiles one program per shape, so every new length is a new
compilation (about 0.1 s for a B-spline basis, against 30 us to run it).
Padding the batch axis to the next power of two, at least :data:`MINIMUM`
(:func:`bucket`), bounds the number of programs by the logarithm of the
largest batch. The padding repeats the last entry (valid input for any
kernel) and is cut from the results.

The minimum is large (256): a set-up kernel costs about as much to run on 256
points as on 8, and its compilation costs 30 to 300 ms. Measured on the set-up
of the JET C^1 flux-aligned space (spline, refine 1): minimum 8, 600 programs
and 29.2 s; minimum 256, 480 programs and 21.9 s (refine 2: 47.0 to 35.9 s).
Minimum 1024 was slower (25.0 s, the larger kernels run longer); a growth of 4
instead of 2 changed less than the run to run noise.

Only concrete values outside any transformation are padded
(:func:`is_concrete`): inside a trace the shapes are fixed and the padding
would only add work.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from typing import Any, Callable

import numpy as np

import scimba

MINIMUM = 256
"""The smallest padded length (:func:`bucket`)."""

GROWTH = 2
"""The ratio between two consecutive padded lengths."""

MAXIMUM = MINIMUM
"""The largest padded length of :func:`padded_call`: a longer batch is cut in
chunks of this length (the last one padded), so a set-up kernel compiles one
program whatever the batch (one bucket per multigrid level before). Measured
on a bicubic field's first jets: 0.11 s to compile at every length, 0.34 us
per point in chunks of 256 against 0.21 us in chunks of 4096 (0.1 s more per
million points, against 0.44 s of compilations saved per kernel and map)."""


def bucket(n: int, minimum: int | None = None) -> int:
    """The padded length of a batch of ``n``: the smallest ``minimum * GROWTH^k >= n``.

    Args:
        n: The batch length.
        minimum: The smallest padded length (default :data:`MINIMUM`).

    Returns:
        The padded length, at least ``n``.
    """
    n = int(n)
    size = int(MINIMUM if minimum is None else minimum)
    while size < n:
        size *= GROWTH
    return size


def concrete_eval() -> Any:
    """``ensure_compile_time_eval`` inside a trace; nothing outside any.

    Outside any trace a compiled kernel runs concretely anyway, and under
    ``ensure_compile_time_eval`` the constants of its body are folded op by
    op, each one program (``iota``, ``add``, ``equal``...: 30 of the 69 of
    the JET ``to_scimba``, utils NOTES).

    Returns:
        A context manager.
    """
    if scimba.outside_traces():
        return contextlib.nullcontext()
    return scimba.ensure_compile_time_eval()


def host_zeros(shape: tuple) -> Any:
    """``scimba.xp.zeros(shape)`` made on the host and uploaded (JAX).

    An eager ``zeros`` is one compiled program per shape (11 of the JET
    multigrid set-up's, one per patch size); an upload compiles nothing.

    Args:
        shape: The shape.

    Returns:
        A backend array of zeros, the default float type.
    """
    if scimba.get_backend() != "jax" or not scimba.outside_traces():
        return scimba.xp.zeros(shape)
    dtype = scimba.xp.zeros(()).dtype  # float64 under x64, else float32
    return scimba.xp.asarray(np.zeros(shape, dtype=dtype))


#: Depth of :func:`concrete_jit` bodies running in this thread.
_JIT_BODIES = threading.local()


def is_concrete(*trees: Any) -> bool:
    """Whether no transformation is traced and no leaf of ``trees`` is a tracer.

    Inside the body of a :func:`concrete_jit` function the answer is False, as
    under ``jit`` on JAX. On torch, where ``scimba.jit`` may return the
    function itself, the body runs eagerly on concrete tensors; a caller that
    dispatches on this test (``if is_concrete(self, v): return compiled(self,
    v)``) would otherwise call itself again from the body, without end.

    Args:
        *trees: Values or pytrees.

    Returns:
        True when the values can be read on the host.
    """
    if getattr(_JIT_BODIES, "depth", 0) or not scimba.outside_traces():
        return False
    return not any(
        scimba.is_tracing(leaf) for leaf in scimba.tree_util.tree_leaves(trees)
    )


#: What a function that reads concrete values raises under ``jit``.
TRACE_ERRORS = (
    scimba.errors.ConcretizationTypeError,
    scimba.errors.TracerArrayConversionError,
    scimba.errors.TracerBoolConversionError,
    scimba.errors.TracerIntegerConversionError,
)


def concrete_jit(fn: Callable) -> Callable:
    """``fn`` run as one jitted program when its arguments are concrete.

    Outside any trace, ``fn``'s operations would each compile one program
    (eager JAX); the jitted ``fn`` is one program per argument structure.
    Inside a trace, or when ``fn`` reads a concrete value (numpy on a traced
    leaf, a Python branch on a value), it runs as is.

    Args:
        fn: A function of pytrees and arrays only (no static arguments).

    Returns:
        The dispatching function.
    """
    jitted = scimba.jit(fn)

    @functools.wraps(fn)
    def call(*args: Any) -> Any:
        if is_concrete(args):
            _JIT_BODIES.depth = getattr(_JIT_BODIES, "depth", 0) + 1
            try:
                return jitted(*args)
            except TRACE_ERRORS:
                pass
            finally:
                _JIT_BODIES.depth -= 1
        return fn(*args)

    return call


def pad_axis(a: Any, size: int, axis: int = 0) -> np.ndarray:
    """``a`` on the host, padded to ``size`` along ``axis`` by repeating its last entry.

    Args:
        a: A concrete array, at least one entry along ``axis``.
        size: The padded length (at least the current one).
        axis: The axis to pad.

    Returns:
        A numpy array.
    """
    a = scimba.to_numpy(a)
    extra = int(size) - a.shape[axis]
    if extra <= 0:
        return a
    widths = [(0, 0)] * a.ndim
    widths[axis] = (0, extra)
    return np.pad(a, widths, mode="edge")


def cut_axis(tree: Any, n: int, axis: int = 0) -> Any:
    """The first ``n`` entries along ``axis`` of every leaf, back as backend arrays.

    Args:
        tree: Results of a padded evaluation.
        n: The true batch length.
        axis: The batch axis of the leaves.

    Returns:
        The same structure, cut and uploaded.
    """

    def cut(leaf: Any) -> Any:
        a = scimba.to_numpy(leaf)
        index = [slice(None)] * a.ndim
        index[axis] = slice(0, int(n))
        return scimba.xp.asarray(np.ascontiguousarray(a[tuple(index)]))

    return scimba.tree_util.tree_map(cut, tree)


def padded_call(function: Any, points: Any, axis: int = 0) -> Any:
    """``function(points)`` on a concrete batch, padded to a few lengths.

    Up to :data:`MAXIMUM` points, one call on the batch padded to
    :func:`bucket`; above it, one call per chunk of :data:`MAXIMUM` points
    (the last one padded), the results joined. The programs are then those
    of the buckets up to :data:`MAXIMUM`, whatever the batch.

    Args:
        function: Takes a backend array ``(m, ...)``, returns a pytree whose
            leaves have the batch along ``axis``.
        points: Concrete points, batch first.
        axis: The batch axis of the results.

    Returns:
        The results of the ``len(points)`` points, backend arrays.
    """
    points = scimba.to_numpy(points)
    m = int(points.shape[0])
    if m <= MAXIMUM:
        return cut_axis(
            function(scimba.xp.asarray(pad_axis(points, bucket(m)))), m, axis
        )
    parts = []
    for start in range(0, m, MAXIMUM):
        chunk = points[start : start + MAXIMUM]
        out = function(scimba.xp.asarray(pad_axis(chunk, MAXIMUM)))
        parts.append(scimba.tree_util.tree_map(lambda a: scimba.to_numpy(a), out))
    joined = scimba.tree_util.tree_map(
        lambda *leaves: np.concatenate(leaves, axis=axis), *parts
    )
    return cut_axis(joined, m, axis)
