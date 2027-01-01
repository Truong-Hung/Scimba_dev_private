"""Host side of the SuperLU backend: numpy in, handles out.

The pattern (CSR -> CSC map, column ordering) is analysed once; values on that
pattern are factored one or a batch at a time; a factor lives in the library
under an int64 handle until it is released.
"""

from __future__ import annotations

import os

import numpy as np

from scimba_native import last_error, library

#: SuperLU's ``colperm_t`` codes accepted by :func:`analyse`.
ORDERINGS = {"NATURAL": 0, "MMD_ATA": 1, "MMD_AT_PLUS_A": 2, "COLAMD": 3}


def analyse(
    n: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    ordering: str = "MMD_AT_PLUS_A",
    pivot_threshold: float = 0.01,
    symmetric_mode: bool = True,
) -> int:
    """The analysis of a CSR pattern (unique columns per row, in any order).

    Args:
        n: The size of the square matrix.
        indptr: ``(n + 1,)`` row pointers.
        indices: ``(nnz,)`` column indices.
        ordering: A key of :data:`ORDERINGS`.
        pivot_threshold: SuperLU's diagonal pivot threshold.
        symmetric_mode: SuperLU's symmetric mode.

    Returns:
        The analysis id.

    Raises:
        ValueError: For a pattern the library refuses.
    """
    indptr = np.ascontiguousarray(indptr, dtype=np.int32)
    indices = np.ascontiguousarray(indices, dtype=np.int32)
    analysis = library().snx_superlu_analysis(
        int(n),
        int(indices.shape[0]),
        indptr.ctypes.data,
        indices.ctypes.data,
        ORDERINGS[ordering],
        float(pivot_threshold),
        int(bool(symmetric_mode)),
    )
    if analysis == 0:
        raise ValueError(f"SuperLU analysis: {last_error()}")
    return int(analysis)


def release_analysis(analysis: int) -> None:
    """Drop an analysis (factors made on it keep what they need).

    Args:
        analysis: The id.
    """
    library().snx_superlu_analysis_release(int(analysis))


def default_threads(batch: int) -> int:
    """Threads for a batch of factorisations: one per member, at most the cores.

    Args:
        batch: The number of members.

    Returns:
        The thread count.
    """
    return max(1, min(int(batch), os.cpu_count() or 1))


def factor(
    analysis: int, values: np.ndarray, n_threads: int | None = None
) -> np.ndarray:
    """Numeric factorisations of values on an analysed pattern.

    Args:
        analysis: The analysis id.
        values: ``(nnz,)`` or ``(batch, nnz)`` values in CSR order.
        n_threads: Threads over the batch members (default
            :func:`default_threads`).

    Returns:
        The int64 handles, of the batch shape (``()`` for one matrix).

    Raises:
        ValueError: When a factorisation fails (a zero pivot, no memory).
    """
    values = np.ascontiguousarray(values, dtype=np.float64)
    shape = values.shape[:-1]
    batch = int(np.prod(shape, dtype=np.int64))
    handles = np.zeros(batch, dtype=np.int64)
    info = np.zeros(batch, dtype=np.int32)
    threads = default_threads(batch) if n_threads is None else int(n_threads)
    failed = library().snx_superlu_factor(
        int(analysis), values.ctypes.data, batch, threads,
        handles.ctypes.data, info.ctypes.data,
    )  # fmt: skip
    if failed:
        release(handles[handles != 0])
        raise ValueError(
            f"SuperLU factorisation: {last_error()} (info {info.tolist()})"
        )
    return handles.reshape(shape)


def release(handles: np.ndarray) -> None:
    """Free factors (unknown handles are ignored).

    Args:
        handles: The handles, any shape.
    """
    flat = np.ascontiguousarray(np.asarray(handles, dtype=np.int64).reshape(-1))
    library().snx_superlu_release(flat.ctypes.data, int(flat.shape[0]))


def solve(handle: int, b: np.ndarray, transpose: bool = False) -> np.ndarray:
    """``A^-1 b`` (or ``A^-T b``) on the host, ``b`` of shape ``(n,)`` or ``(k, n)``.

    Args:
        handle: The factor.
        b: The right-hand sides.
        transpose: Solve with ``A^T``.

    Returns:
        The solutions, shaped as ``b``.

    Raises:
        ValueError: For an unknown handle or a size mismatch.
    """
    x = np.array(b, dtype=np.float64, order="C", copy=True)
    n = x.shape[-1]
    status = library().snx_superlu_solve(
        int(handle), x.ctypes.data, n, x.size // max(n, 1), int(bool(transpose))
    )
    if status:
        raise ValueError(f"SuperLU solve: {last_error()}")
    return x


def fill(handle: int) -> int:
    """Stored entries of ``L`` and ``U`` (SuperLU's count), ``-1`` if unknown.

    Args:
        handle: The factor.

    Returns:
        The count.
    """
    return int(library().snx_superlu_fill(int(handle)))


def live_factors() -> int:
    """The number of factors held by the library.

    Returns:
        The count.
    """
    return int(library().snx_superlu_live_factors())


def create_slot() -> int:
    """A slot for the factors of an in-jit factor call (Python owns it).

    Returns:
        The slot id.
    """
    return int(library().snx_superlu_slot_create())


def release_slot(slot: int) -> None:
    """Drop a slot and the factors it holds.

    Args:
        slot: The id.
    """
    library().snx_superlu_slot_release(int(slot))


def refactors() -> int:
    """Factorisations made by solves whose handle was stale (a counter).

    Returns:
        The count since the library was loaded.
    """
    return int(library().snx_superlu_refactors())


def set_fallback_capacity(capacity: int) -> None:
    """The factors kept for stale handles (default 4; 0 empties the cache).

    Args:
        capacity: The number of factors.
    """
    library().snx_superlu_fallback_capacity(int(capacity))


def slots_remade() -> int:
    """Slots a factor call made again after their release (a counter).

    Returns:
        The count.
    """
    return int(library().snx_superlu_slots_remade())


def live_slots() -> int:
    """The number of slots held by the library.

    Returns:
        The count.
    """
    return int(library().snx_superlu_live_slots())
