"""Local operators and local solvers of the Schwarz methods.

The local operator is the Dirichlet extraction ``A_i = R_i A R_i^T``, dense
per patch: looked up in the operator's COO triplets when it carries them
(pure indexing), else probed with ``matvec`` colour by colour. The local
solvers factor the stacked ``A_i`` once and apply them (and their
transposes) to stacked patch vectors: ``DenseInverse`` (the inverse, one
batched product per application), ``DenseLU`` (an LU factorisation) and
``BandedLU`` (a block-tridiagonal LU in a bandwidth-reducing order).
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, NamedTuple

import numpy as np

import scimba
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.host_graph import (  # noqa: F401 (row_cost: re-exported)
    OVERFLOW_COST,
    padded_groups,
    pattern_colours,
    row_cost,
    table_pattern,
)
from scimba_jax.utils.tensor_product import mode_products

#: The COO lookup of `coo_lookup`, per patch topology: ``id(idx) -> (idx,
#: keys, result)``. ``idx`` is the array cached with the patch topology; the
#: entry holds it, so its id is not reused while the entry is alive.
_COO_LOOKUP = BoundedCache(32)


def coo_lookup(keys: np.ndarray, idx: np.ndarray, n_dofs: int) -> tuple:
    """Where the present entries of each patch block sit among the triplets.

    Sparse: only the ``(patch, i, j)`` that some triplet fills, with the index
    of its summed value, not a dense ``(n_patch, width, width)`` table (a
    constant of the compiled solve when the blocks are traced).

    Args:
        keys: ``row * n_dofs + col`` of the triplets.
        idx: The padded patch table.
        n_dofs: The scratch slot.

    Returns:
        ``(n_unique, inverse, patch, i, j, entry)``: the summed triplets'
        count, each triplet's summed index, and the present entries.
    """
    cached = _COO_LOOKUP.get(id(idx))
    if cached is not None and cached[0] is idx and np.array_equal(cached[1], keys):
        return cached[2]
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    rows, cols = unique_keys // n_dofs, unique_keys % n_dofs
    # Each DOF's (patch, slot) pairs, padded: a triplet (r, c) falls in the
    # patches holding both, found by crossing the pairs of r and of c (at
    # most multiplicity^2 tests per triplet). Generating every patch's
    # width^2 keys instead took 2.2 s at 66k DOFs; it is the cheaper side
    # when DOFs sit in many patches (a smooth spline's cell closures).
    patch_of, slot_of = np.nonzero(idx < n_dofs)
    dof = idx[patch_of, slot_of]
    order = np.argsort(dof, kind="stable")
    dof, patch_of, slot_of = dof[order], patch_of[order], slot_of[order]
    counts = np.bincount(dof, minlength=n_dofs)
    crossing = len(rows) * float(counts.max()) ** 2
    if 8.0 * idx.shape[0] * idx.shape[1] ** 2 < crossing:
        result = (
            int(scimba.xp.size(unique_keys)),
            inverse.reshape(-1).astype(np.int32),
        ) + _generated_lookup(unique_keys, idx, n_dofs)
        _COO_LOOKUP[id(idx)] = (idx, keys, result)
        return result
    table_p, table_s = padded_groups(dof, (patch_of, slot_of), n_dofs, (-1, 0))
    width_m = table_p.shape[1]
    parts = []
    batch = max(1, (32 << 20) // (width_m * width_m))
    for start in range(0, len(rows), batch):
        r, c = rows[start : start + batch], cols[start : start + batch]
        pr, pc = table_p[r], table_p[c]
        match = (pr[:, :, None] == pc[:, None, :]) & (pr[:, :, None] >= 0)
        u, a, b = np.nonzero(match)
        parts.append((pr[u, a], table_s[r[u], a], table_s[c[u], b], u + start))
    patch, i, j, entry = (np.concatenate(q).astype(np.int32) for q in zip(*parts))
    result = (
        int(scimba.xp.size(unique_keys)),
        inverse.reshape(-1).astype(np.int32),
        patch,
        i,
        j,
        entry,
    )
    _COO_LOOKUP[id(idx)] = (idx, keys, result)
    return result


def _generated_lookup(unique_keys: np.ndarray, idx: np.ndarray, n_dofs: int) -> tuple:
    """``(patch, i, j, entry)``: every patch's slot pairs, found among the keys."""
    n_patch, width = idx.shape
    parts = []
    batch = max(1, (16 << 20) // (width * width))
    slots = np.arange(width)
    for start in range(0, n_patch, batch):
        block = idx[start : start + batch]
        key = block[:, :, None].astype(np.int64) * n_dofs + block[:, None, :]
        real = (block[:, :, None] < n_dofs) & (block[:, None, :] < n_dofs)
        pos = np.searchsorted(unique_keys, key)
        pos = np.minimum(pos, unique_keys.size - 1)
        hit = real & (unique_keys[pos] == key)
        p, a, b = np.nonzero(hit)
        parts.append((p + start, slots[a], slots[b], pos[p, a, b]))
    return tuple(np.concatenate(q).astype(np.int32) for q in zip(*parts))


#: The summed keys of `dense_blocks_from_coo` on concrete values, per pattern:
#: ``(digest of the keys) -> (unique_keys, inverse)``.
_SUMMED_KEYS = BoundedCache(8)


def _summed_keys(keys: np.ndarray) -> tuple:
    """``(unique_keys, inverse)`` of the triplet keys, cached by their bytes."""
    digest = hashlib.blake2b(np.ascontiguousarray(keys).view(np.uint8), digest_size=16)
    key = (keys.size, digest.digest())
    cached = _SUMMED_KEYS.get(key)
    if cached is None:
        unique_keys, inverse = np.unique(keys, return_inverse=True)
        cached = (unique_keys, inverse.reshape(-1).astype(np.int32))
        _SUMMED_KEYS[key] = cached
    return cached


def _fill_blocks(
    out: np.ndarray,
    unique_keys: np.ndarray,
    summed: np.ndarray,
    idx: np.ndarray,
    n_dofs: int,
) -> None:
    """Write ``A[I, I]`` of each patch of ``idx`` into ``out``, by rows."""
    n_patch, width = idx.shape
    rows_of = unique_keys // n_dofs
    cols_of = (unique_keys % n_dofs).astype(np.int32)
    indptr = np.zeros(n_dofs + 2, dtype=np.int64)
    np.cumsum(np.bincount(rows_of, minlength=n_dofs), out=indptr[1 : n_dofs + 1])
    indptr[n_dofs + 1] = indptr[n_dofs]  # the padded slot reads no row
    per_row = max(1.0, unique_keys.size / max(1, n_dofs))
    batch = int(max(1, min((4 << 20) / (width * per_row), (32 << 20) / (2 * n_dofs))))
    slot_dtype = np.int16 if width < (1 << 15) else np.int32
    # one slot table for every batch, reset where it was written: a fresh
    # (batch, n_dofs) table per batch made the fill quadratic in the size
    table = np.full((min(batch, n_patch), n_dofs + 1), -1, dtype=slot_dtype)
    local = np.arange(width, dtype=slot_dtype)
    for start in range(0, n_patch, batch):
        block = idx[start : start + batch]
        b = block.shape[0]
        slots = table[:b]
        written = (np.arange(b)[:, None], block)
        slots[written] = local
        slots[:, n_dofs] = -1
        first, length = indptr[block].reshape(-1), np.diff(indptr)[block].reshape(-1)
        total = int(length.sum())
        if total == 0:
            slots[written] = -1
            continue
        owner = np.repeat(np.arange(b * width), length)
        entry = np.arange(total) - np.repeat(np.cumsum(length) - length, length)
        entry += np.repeat(first, length)
        patch, row_slot = owner // width, owner % width
        col_slot = slots[patch, cols_of[entry]]
        keep = col_slot >= 0
        out[start + patch[keep], row_slot[keep], col_slot[keep]] = summed[entry[keep]]
        slots[written] = -1


def summed_entries(triplets: tuple, n_dofs: int) -> tuple:
    """``(keys, values)``: the concrete triplets summed per entry, sorted by key.

    The key of entry ``(i, j)`` is ``i n_dofs + j``. Memoised on the values
    array (the chunks of a set-up read the same operator).

    Args:
        triplets: The operator's COO entries, concrete.
        n_dofs: The number of rows.

    Returns:
        The unique keys and their summed values.
    """
    values, rows, cols = triplets
    cached = _SUMMED_VALUES.get(id(values))
    if cached is not None and cached[0] is values and cached[1] == n_dofs:
        return cached[2]
    unique_keys, inverse = _summed_keys(rows.astype(np.int64) * n_dofs + cols)
    array = np.asarray(values)
    summed = np.bincount(inverse, weights=array.real, minlength=unique_keys.size)
    if np.iscomplexobj(array):
        summed = summed + 1j * np.bincount(
            inverse, weights=array.imag, minlength=unique_keys.size
        )
    _SUMMED_VALUES[id(values)] = (values, n_dofs, (unique_keys, summed))
    return unique_keys, summed


#: The last summed values of `summed_entries`: ``id(values) -> (values,
#: n_dofs, result)`` (the entry holds the array, its id is not reused).
_SUMMED_VALUES = BoundedCache(2)


def sparse_blocks_from_coo(
    triplets: tuple, idx: np.ndarray, mask: np.ndarray, n_dofs: int, patches: tuple
) -> list:
    """The patches' blocks of :func:`dense_blocks_from_coo` as sparse matrices.

    For a local solver that reads the sparsity (:class:`BandedLU`): no
    dense ``w x w`` block is made. The padded slots are the identity (as
    ``_pad_identity`` sets them).

    Args:
        triplets: The operator's COO entries, concrete.
        idx: The padded patch table (padding: ``n_dofs``).
        mask: ``(n_patch, w)`` its real slots.
        n_dofs: The number of rows.
        patches: ``(first, last)``.

    Returns:
        Per patch, a CSR ``(w, w)``.
    """
    import scipy.sparse as sp

    matrix = summed_csr(triplets, n_dofs)
    first, last = patches
    out = []
    for p in range(first, last):
        block = matrix[idx[p]][:, idx[p]]
        out.append((block + sp.diags((~mask[p].astype(bool)).astype(float))).tocsr())
    return out


#: The summed triplets as a CSR with a scratch row (`sparse_blocks_from_coo`).
_SUMMED_CSR = BoundedCache(2)


def summed_csr(triplets: tuple, n_dofs: int) -> Any:
    """The concrete triplets summed into a CSR, with an empty scratch row and column.

    ``(n_dofs + 1, n_dofs + 1)``: the padding slot ``n_dofs`` of a patch table
    reads an empty row. Memoised on the values array.

    Args:
        triplets: The operator's COO entries, concrete.
        n_dofs: The number of rows.

    Returns:
        The CSR matrix.
    """
    import scipy.sparse as sp

    values = triplets[0]
    cached = _SUMMED_CSR.get(id(values))
    if cached is None or cached[0] is not values or cached[1] != n_dofs:
        keys, summed = summed_entries(triplets, n_dofs)
        # the keys are sorted and unique: the CSR arrays directly, no COO sort
        indptr = np.zeros(n_dofs + 2, dtype=np.int64)
        np.cumsum(np.bincount(keys // n_dofs, minlength=n_dofs), out=indptr[1:-1])
        indptr[-1] = indptr[-2]  # the scratch row, empty
        matrix = sp.csr_matrix(
            (summed, (keys % n_dofs).astype(np.int32), indptr),
            shape=(n_dofs + 1, n_dofs + 1),
        )
        cached = (values, n_dofs, matrix)
        _SUMMED_CSR[id(values)] = cached
    return cached[2]


def symmetric_rows(triplets: Any, n_dofs: int) -> Any:
    """The operator as a CSR (:func:`summed_csr`) when it is concrete and symmetric.

    What the multiplicative sweep reads its local residuals from
    (:func:`patch_rows`): symmetric to ``1e-13`` relative, so its rows are
    also those of the transpose the adjoint sweep of a preconditioner runs on.

    Args:
        triplets: ``(values, rows, cols)`` or None.
        n_dofs: The number of rows.

    Returns:
        The CSR ``(n_dofs + 1, n_dofs + 1)``, or None (no triplets, traced
        values, complex or not symmetric).
    """
    if triplets is None or scimba.is_tracing(triplets[0]):
        return None
    if "complex" in str(triplets[0].dtype):  # the dtype only: no eager slice
        return None
    matrix = summed_csr(triplets, n_dofs)
    if matrix.nnz == 0:
        return None
    scale = np.abs(matrix.data).max()
    # canonical (sorted unique keys): the transpose by one linear conversion,
    # the same pattern compared entry by entry (a subtraction sorts, 0.3 s
    # per level of 12M entries)
    transposed = matrix.T.tocsr()
    if np.array_equal(transposed.indptr, matrix.indptr) and np.array_equal(
        transposed.indices, matrix.indices
    ):
        gap = np.abs(transposed.data - matrix.data).max()
    else:
        gap = abs(matrix - transposed).max()
    if gap > 1e-13 * scale:
        return None
    return matrix


def patch_rows(matrix: Any, idx: np.ndarray, n_dofs: int) -> tuple:
    """The rows of ``matrix`` at every slot of ``idx``: padded, plus an overflow.

    ``(cols, vals)`` of shape ``(n, w, k)`` hold each row's first ``k``
    entries (:func:`row_cost`), ``(slot, over_cols, over_vals)`` the rest, by
    flat slot ``i w + j``; then ``(A u)[idx] = sum_k vals * u_pad[cols]`` plus
    the overflow added at its slots, ``u_pad`` the iterate with a zero at
    ``n_dofs`` (the padding's columns and the padded slots' rows read it, with
    a zero value).

    Args:
        matrix: The CSR of :func:`symmetric_rows`.
        idx: ``(n, w)`` DOFs, padded with ``n_dofs``.
        n_dofs: The scratch slot.

    Returns:
        ``(cols, vals, slot, over_cols, over_vals)``.
    """
    lengths = np.diff(matrix.indptr)[idx]
    k, _ = row_cost(lengths)
    start = matrix.indptr[idx]
    pos = start[..., None] + np.arange(k)
    valid = np.arange(k) < lengths[..., None]
    pos = np.where(valid, pos, 0)
    cols = np.where(valid, matrix.indices[pos], n_dofs).astype(np.int32)
    vals = np.where(valid, matrix.data[pos], 0.0)
    extra = np.maximum(lengths.reshape(-1) - k, 0)
    slot = np.repeat(np.arange(extra.size), extra)
    first = np.repeat(start.reshape(-1) + k, extra)
    offset = np.arange(slot.size) - np.repeat(np.cumsum(extra) - extra, extra)
    entry = first + offset
    over_cols = matrix.indices[entry].astype(np.int32)
    return cols, vals, slot.astype(np.int32), over_cols, matrix.data[entry]


def gather_in_bounds(u: Any, idx: Any) -> Any:
    """``u[idx]`` for indices known to be in bounds and non-negative.

    On JAX a bare gather: ``u[idx]`` also wraps negative indices, which
    copies the index array at every call (solvers NOTES, "Fused local
    residuals").

    Args:
        u: A flat array.
        idx: Integer indices into ``u``, any shape.

    Returns:
        ``u[idx]``.
    """
    if scimba.get_backend() != "jax":
        return u[idx]
    lax = scimba.lax
    return lax.gather(
        u,
        idx[..., None],
        lax.GatherDimensionNumbers(
            offset_dims=(), collapsed_slice_dims=(0,), start_index_map=(0,)
        ),
        (1,),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _add(a: Any, b: Any) -> Any:
    """``a + b`` written as ``a - (-b)``: the same value (see :func:`row_sum`)."""
    return a - (-b)


def _row_sum_loop(x: Any) -> Any:
    """The last-axis sum as XLA's own reduction loop (see :func:`row_sum`)."""
    zero = scimba.xp.zeros((), dtype=x.dtype)
    return scimba.lax.reduce(x, zero, _add, (x.ndim - 1,))


def _row_sum_tangent(primals: tuple, tangents: tuple) -> tuple:
    """The plain sum as the derivative (linear, so transposable)."""
    return _row_sum_loop(primals[0]), tangents[0].sum(axis=-1)


#: ``_row_sum_loop`` with its derivative, made on first use (JAX only).
_ROW_SUM: list = []


def scatter_add_in_bounds(u: Any, idx: Any, values: Any) -> Any:
    """``u.at[idx].add(values)`` for indices known to be in bounds and non-negative.

    On JAX a bare scatter-add: the indexed update also wraps negative indices
    and clamps (a compare, a select and an add per index array), which grows
    the compiled sweep with every colour (solvers NOTES, "Fused local
    residuals").

    Args:
        u: A flat array.
        idx: Integer indices into ``u``, any shape.
        values: The values to add, the shape of ``idx``.

    Returns:
        ``u`` with ``values`` added at ``idx``.
    """
    if scimba.get_backend() != "jax":
        return scimba.at(u)[idx].add(values)
    lax = scimba.lax
    return lax.scatter_add(
        u,
        idx[..., None],
        values.astype(u.dtype),  # as ``.at[].add``: the operand's dtype
        lax.ScatterDimensionNumbers(
            update_window_dims=(),
            inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,),
        ),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def row_sum(x: Any) -> Any:
    """``x.sum(-1)``; on JAX a reduction XLA fuses with the gather that feeds it.

    XLA:CPU hands a plain sum to YNNPACK, which does not fuse its producer: a
    gathered operand is written out and read back (solvers NOTES, "Fused
    local residuals"). A reduction whose combiner is not a recognised add
    (``a - (-b)``, the same value in IEEE arithmetic) stays XLA's loop, fused
    with the gather. Same values to rounding (the order of the sum).

    Args:
        x: An array.

    Returns:
        The sum over its last axis.
    """
    if scimba.get_backend() != "jax":
        return x.sum(axis=-1)
    if not _ROW_SUM:
        fused = scimba.custom_jvp(_row_sum_loop)
        fused.defjvp(_row_sum_tangent)
        _ROW_SUM.append(fused)
    return _ROW_SUM[0](x)


def local_product(rows: tuple, u: Any) -> Any:
    """``(A u)[idx]`` from :func:`patch_rows`, ``u`` padded with a zero."""
    cols, vals, slot, over_cols, over_vals = rows
    out = row_sum(vals * gather_in_bounds(u, cols))
    if slot.shape[0]:
        spilled = over_vals * gather_in_bounds(u, over_cols)
        flat = scatter_add_in_bounds(out.reshape(-1), slot, spilled)
        out = flat.reshape(out.shape)
    return out


def row_lengths(matrix: Any) -> np.ndarray:
    """The stored entries per row of a CSR (the cost model of :func:`patch_rows`)."""
    return np.diff(matrix.indptr)


def batched_matvec(data: Any, r: Any, transpose: bool = False) -> Any:
    """``data[i] @ r[i]`` (or ``data[i]^T @ r[i]``) for stacked ``(n, w, w)`` matrices.

    On JAX, for ``16 <= w <= BANDED_MIN_WIDTH``, as a product and a sum (one
    fused reduction, threaded on the CPU), not ``einsum``: XLA's batched
    matrix-vector product runs one batch member after the other, 2.2 times
    longer at ``w = 131`` (solvers NOTES, "Sweep by colour groups"). The same
    values to rounding.

    Args:
        data: ``(n, w, w)``.
        r: ``(n, w)``.
        transpose: Apply the transposes.

    Returns:
        ``(n, w)``.
    """
    w = int(data.shape[-1])
    if scimba.get_backend() == "jax" and 16 <= w <= BANDED_MIN_WIDTH:
        return _fused_matvecs[bool(transpose)](data, r)
    spec = "bji,bj->bi" if transpose else "bij,bj->bi"
    return scimba.xp.einsum(spec, data, r)


def _fused_matvec_rule(transpose: bool):
    """``batched_matvec``'s product and sum, its batching rule a product of matrices.

    Under a ``vmap`` of the right-hand sides alone (the shots of one operator,
    every member of a batch sharing the preconditioner), the product of
    ``data`` with the batched ``r`` broadcast ``data`` to every member: XLA
    materialised ``(members, n, w, w)`` (the line inverses of a DG P3 48^2
    survey times 21 shots, scimba-waves NOTES). There, one ``einsum``
    contracts the batch as a matrix of right-hand sides (no copy of
    ``data``); a batched ``data`` keeps the product per member.

    Args:
        transpose: Apply the transposes.

    Returns:
        ``(data, r) -> (n, w)``, with its batching rule.
    """
    import jax

    def fused(data, r):
        if transpose:
            return (data * r[:, :, None]).sum(axis=1)
        return (data * r[:, None, :]).sum(axis=2)

    fn = jax.custom_batching.custom_vmap(fused)

    @fn.def_vmap
    def _rule(axis_size, in_batched, data, r):
        data_batched, r_batched = in_batched
        if data_batched or not r_batched:
            if not data_batched:
                data = scimba.xp.broadcast_to(data, (axis_size,) + data.shape)
            if not r_batched:
                r = scimba.xp.broadcast_to(r, (axis_size,) + r.shape)
            return jax.vmap(fn)(data, r), True
        spec = "bji,sbj->sbi" if transpose else "bij,sbj->sbi"
        return scimba.xp.einsum(spec, data, r), True

    return fn


class _LazyFused(dict):
    """The two fused products, made on first use (JAX imported then)."""

    def __missing__(self, transpose: bool):
        self[transpose] = _fused_matvec_rule(transpose)
        return self[transpose]


_fused_matvecs = _LazyFused()


def dense_blocks_from_coo(
    triplets: tuple,
    idx: np.ndarray,
    width: int,
    n_dofs: int,
    patches: tuple | None = None,
) -> Any:
    """Every patch's dense matrix, looked up in ``(values, rows, cols)``.

    Concrete values: the summed entries are read by rows, a batch of
    patches at a time, into the output directly (:func:`_fill_blocks`, no lookup
    table of every patch is kept: it was 4 integers per present entry, 650
    MB for the 4096 closures of 100 DOFs of a 3D C^1 spline product).
    Traced values: the sparse lookup of :func:`coo_lookup`, a constant of
    the program.

    Args:
        triplets: The operator's COO entries.
        idx: The padded patch table.
        width: Its width.
        n_dofs: The scratch slot.
        patches: ``(first, last)``: only the patches ``first <= i < last``
            (memory ``(last - first) * width^2``).

    Returns:
        ``(n_patch, width, width)``, numpy when concrete.
    """
    values, rows, cols = triplets
    first, last = (0, idx.shape[0]) if patches is None else patches
    if not scimba.is_tracing(values):
        unique_keys, summed = summed_entries(triplets, n_dofs)
        out = np.zeros((last - first, width, width), dtype=summed.dtype)
        _fill_blocks(out, unique_keys, summed, idx[first:last], n_dofs)
        return out
    keys = rows.astype(np.int64) * n_dofs + cols
    n_unique, inverse, patch, i, j, entry = coo_lookup(keys, idx, n_dofs)
    summed = scimba.at(scimba.xp.zeros((n_unique,)))[scimba.xp.asarray(inverse)].add(
        values
    )
    if patches is not None:
        keep = (patch >= first) & (patch < last)
        patch, i, j, entry = patch[keep] - first, i[keep], j[keep], entry[keep]
    # Traced values, static pattern (under a jitted relinearisation).
    return scimba.at(scimba.xp.zeros((last - first, width, width)))[patch, i, j].set(
        summed[entry]
    )


def probe_colours(
    edges: tuple, table: np.ndarray, n_blocks: int, n_dofs: int
) -> np.ndarray:
    """Colour the patches so that two of the same colour share no coupling.

    The coupled patch pairs are the pattern of ``P^T A P``, with ``A`` the
    pattern of ``edges`` and ``P`` the sparse DOF-to-patch incidence read off
    ``table``: memory in the number of coupled pairs, whatever the number of
    patches a DOF belongs to.

    Args:
        edges: ``(rows, cols)`` the operator can couple.
        table: ``blocks_of_dof`` of the patches (``-1`` padded).
        n_blocks: The number of patches.
        n_dofs: The number of DOFs.

    Returns:
        One colour per patch.
    """
    import scipy.sparse as sp

    rows, cols = (np.asarray(e, dtype=np.int64) for e in edges)
    coupling = sp.coo_matrix((np.ones(rows.size), (rows, cols)), (n_dofs, n_dofs))
    return pattern_colours(
        table_pattern(np.asarray(table)[:n_dofs], n_blocks), coupling
    )


def probe_dense_blocks(
    matvec: Callable, probing: np.ndarray, idx: np.ndarray, width: int, n_dofs: int
) -> Any:
    """Every patch's dense matrix, by probing ``matvec`` colour by colour.

    Args:
        matvec: ``v -> A v``, flat.
        probing: ``probe_colours``: two patches of a colour share no coupling.
        idx: The padded patch table.
        width: Its width.
        n_dofs: The scratch slot.

    Returns:
        ``(n_patch, width, width)``, numpy when concrete.
    """
    distinct, rank = np.unique(probing, return_inverse=True)

    # One probe per (colour, slot); one colour at a time (memory), each
    # batch of size `width` so the residual is traced once.
    slots = np.arange(width)
    mapped = scimba.jit(scimba.vmap(matvec))
    n_blocks = idx.shape[0]
    local = np.empty((n_blocks, width, width))
    traced = None
    for colour in range(len(distinct)):
        members = np.flatnonzero(rank == colour)
        # Built by a scatter from the index table, not as a numpy array: under
        # a trace a dense `(width, n_dofs)` probe per colour is a constant of
        # the compiled solve (2.3 GB captured on a 52k-DOF Helmholtz).
        probes = scimba.at(scimba.xp.zeros((width, n_dofs + 1)))[
            slots[None, :], idx[members]
        ].set(1.0)
        responses = mapped(probes[:, :n_dofs])
        if scimba.is_tracing(responses):
            # Traced responses (jitted relinearisation), numpy pattern.
            responses = scimba.xp.concatenate(
                [responses, scimba.xp.zeros((width, 1))], axis=1
            )
            traced = (
                scimba.xp.zeros((n_blocks, width, width)) if traced is None else traced
            )
            traced = scimba.at(traced)[scimba.xp.asarray(members)].set(
                responses[slots[None, None, :], idx[members][:, :, None]]
            )
            continue
        responses = np.asarray(responses)
        # The scratch column reads zero, so a padded slot contributes nothing.
        responses = np.concatenate([responses, np.zeros((width, 1))], axis=1)
        local[members] = responses[slots[None, None, :], idx[members][:, :, None]]
    return local if traced is None else traced


# ── Local solvers ────────────────────────────────────────────────────────────


#: Blocks from this width on are inverted in threads, one block per task.
#: Below it one batched ``np.linalg.inv`` is faster (no per-block calls):
#: 2262 SPD blocks of 131^2 0.35 s against 0.79 s threaded, 600 of 300^2
#: 0.50 / 0.72, 200 of 600^2 0.85 / 1.03, 256 of 1050^2 4.6 / 2.65 (12
#: cores). Was 64: ITER g1 Q2 r3 cell-list MG set-up 3.7 -> 2.9 s at 512.
THREADED_WIDTH = 512


def numpy_inverse(blocks: np.ndarray) -> np.ndarray:
    """The inverses of stacked blocks, the patches shared among threads.

    ``np.linalg.inv`` on a stack inverts one block after the other and uses
    the cores poorly: 256 blocks of 1050^2 took 4.6 s, 2.65 s in 12 threads
    (numpy releases the GIL in LAPACK). Each block is inverted on the slots
    that are not padding (:func:`_non_identity_slots`), by Cholesky when it
    is symmetric positive definite (:func:`_inverse`).

    Args:
        blocks: ``(n, w, w)``.

    Returns:
        ``(n, w, w)``.
    """
    n, width = blocks.shape[0], blocks.shape[-1]
    workers = min(os.cpu_count() or 1, n)
    if workers < 2:
        return np.linalg.inv(blocks)
    out = np.empty_like(blocks)
    if width < THREADED_WIDTH:
        # narrow blocks: the stack cut in one part per thread, each part one
        # LAPACK call per block as in a single call (the same values)
        bounds = np.linspace(0, n, workers + 1).astype(int)

        def invert_part(i):
            part = slice(bounds[i], bounds[i + 1])
            out[part] = np.linalg.inv(blocks[part])

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(invert_part, range(workers)))
        return out
    kept = _non_identity_slots(blocks)

    # each block inverted on its own slots (the padding's identity kept),
    # the largest first, one block per task
    def invert_one(b):
        k = kept[b]
        out[b] = np.eye(width, dtype=blocks.dtype)
        if k.size:
            out[b][np.ix_(k, k)] = _inverse(blocks[b][np.ix_(k, k)])

    order = np.argsort([-k.size for k in kept], kind="stable")
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(invert_one, order))
    return out


def _inverse(block: np.ndarray) -> np.ndarray:
    """``block^-1``: by Cholesky when it is symmetric positive definite, else LU."""
    import scipy.linalg.lapack as lapack

    scale = np.abs(block).max()
    if block.dtype == np.float64 and np.abs(block - block.T).max() <= 1e-13 * scale:
        factor, info = lapack.dpotrf(block, lower=True)
        if info == 0:
            inverse, info = lapack.dpotri(factor, lower=True)
            if info == 0:
                return np.tril(inverse) + np.tril(inverse, -1).T
    return np.linalg.inv(block)


def _non_identity_slots(blocks: np.ndarray) -> list:
    """Per block, the slots whose row and column are not those of the identity."""
    diagonal = np.einsum("bii->bi", blocks)
    off_rows = np.abs(blocks).sum(axis=2) - np.abs(diagonal)
    off_cols = np.abs(blocks).sum(axis=1) - np.abs(diagonal)
    identity = (diagonal == 1.0) & (off_rows == 0.0) & (off_cols == 0.0)
    return [np.flatnonzero(~row) for row in identity]


def numpy_solve(blocks: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """``blocks[i]^-1 rhs[i]`` for stacked systems, shared among threads.

    The threaded split of :func:`numpy_inverse`, for solves with several
    right-hand sides (``np.linalg.solve`` on a stack also solves one system
    after the other).

    Args:
        blocks: ``(n, w, w)``.
        rhs: ``(n, w, k)``.

    Returns:
        ``(n, w, k)``.
    """
    n, width = blocks.shape[0], blocks.shape[-1]
    workers = min(os.cpu_count() or 1, n)
    if width < THREADED_WIDTH or workers < 2:
        return np.linalg.solve(blocks, rhs)
    out = np.empty(rhs.shape, dtype=np.result_type(blocks, rhs))
    bounds = np.linspace(0, n, workers + 1).astype(int)

    def solve(i):
        part = slice(bounds[i], bounds[i + 1])
        out[part] = np.linalg.solve(blocks[part], rhs[part])

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(solve, range(workers)))
    return out


class DenseInverse:
    """The stacked inverses: one batched product per application.

    Inverted in numpy when the blocks are concrete (no batched XLA LU
    compiled per shape), traced otherwise.
    """

    name = "inverse"

    @staticmethod
    def factor(local: Any, overwrite: bool = False) -> Any:
        """The inverses of ``(n_patch, w, w)`` blocks.

        Args:
            local: The stacked blocks, padding set to the identity.
            overwrite: Concrete blocks the caller drops: scaled in place (no
                copy of every block, the set-up's peak).

        Returns:
            The factor data.
        """
        # Symmetric diagonal equilibration, ``A^-1 = S (S A S)^-1 S``: the
        # derivative DOFs of a Hermite-Bezier space spread a block's diagonal
        # over 1e15 (quintic, 3D), where the plain inverse lost every digit
        # and the multiplicative sweep diverged (NOTES).
        if scimba.is_tracing(local):
            d = scimba.xp.abs(scimba.xp.einsum("bii->bi", local))
            s = scimba.xp.where(d > 0, 1.0 / scimba.xp.sqrt(d), 1.0)
            scaled = local * s[:, :, None] * s[:, None, :]
            return scimba.xp.linalg.inv(scaled) * s[:, :, None] * s[:, None, :]
        # numpy while concrete: the grouping by colour then costs no eager
        # (compiled per shape) device op; converted once by the caller
        local = np.asarray(local)
        d = np.abs(np.einsum("bii->bi", local))
        s = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 1.0)
        # the same products as out of place, (A s_i) s_j, without temporaries
        scaled = local if overwrite and local.flags.writeable else local.copy()
        scaled *= s[:, :, None]
        scaled *= s[:, None, :]
        inverse = numpy_inverse(scaled)
        del scaled, local
        inverse *= s[:, :, None]
        inverse *= s[:, None, :]
        return inverse

    @staticmethod
    def solve(data: Any, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` (or ``A_i^-T r_i``) for every patch.

        Args:
            data: What ``factor`` returned (possibly a subset of patches).
            r: ``(n_patch, w)``.
            transpose: Apply the transposes.

        Returns:
            ``(n_patch, w)``.
        """
        spec = "bji,bj->bi" if transpose else "bij,bj->bi"
        # in the factor's precision (`Schwarz(precision=...)`), back after
        return scimba.xp.einsum(spec, data, r.astype(data.dtype)).astype(r.dtype)

    @staticmethod
    def take(data: Any, rows: Any) -> Any:
        """The factor data of some patches.

        Args:
            data: What ``factor`` returned.
            rows: Patch indices.

        Returns:
            The same data for those patches.
        """
        return data[rows]

    #: The slots :meth:`take_rows` selects come one by one (not by nodes).
    row_unit = 1

    @staticmethod
    def take_rows(data: Any, slots: np.ndarray) -> Any:
        """Some rows of each inverse, ``(n_patch, n_rows, w)``.

        ``solve`` applies them as they are (``(n, n_rows)`` out, and its
        transpose ``(n, w)`` out of ``(n, n_rows)``).

        Args:
            data: What ``factor`` returned.
            slots: ``(n_patch, n_rows)`` row slots of each patch.

        Returns:
            The rows.
        """
        return data[np.arange(len(slots))[:, None], slots]


class DenseLU:
    """The stacked LU factorisations (``lu_factor`` / ``lu_solve``, batched)."""

    name = "lu"

    @staticmethod
    def factor(local: Any) -> Any:
        """The LU factors of ``(n_patch, w, w)`` blocks.

        Args:
            local: The stacked blocks, padding set to the identity.

        Returns:
            ``(lu, pivots)``.
        """
        return scimba.vmap(scimba.scipy.linalg.lu_factor)(scimba.xp.asarray(local))

    @staticmethod
    def solve(data: Any, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` (or ``A_i^-T r_i``) for every patch.

        Args:
            data: What ``factor`` returned.
            r: ``(n_patch, w)``.
            transpose: Apply the transposes.

        Returns:
            ``(n_patch, w)``.
        """
        lu, pivots = data
        trans = 1 if transpose else 0
        return scimba.vmap(
            lambda a, p, b: scimba.scipy.linalg.lu_solve((a, p), b, trans=trans)
        )(lu, pivots, r.astype(lu.dtype)).astype(r.dtype)

    @staticmethod
    def take(data: Any, rows: Any) -> Any:
        """The factor data of some patches.

        Args:
            data: What ``factor`` returned.
            rows: Patch indices.

        Returns:
            The same data for those patches.
        """
        lu, pivots = data
        return lu[rows], pivots[rows]


class DenseComplexInverse:
    """The inverses of blocks that are the real form of complex matrices.

    A complex problem written on ``(u_Re, u_Im)`` (Helmholtz, time-harmonic
    Maxwell), its two components interleaved per node, has local blocks
    ``[[A, -B], [B, A]]``, and so has their inverse ``[[P, -Q], [Q, P]]``,
    ``P + i Q = (A + i B)^-1``: inverted in complex (half the width), only
    ``P`` and ``Q`` are kept, half the entries, and an application reads
    them once (``z_Re = P r_Re - Q r_Im``, ``z_Im = Q r_Re + P r_Im``, one
    batched real product with two right-hand sides; XLA's batched complex
    products were slower on CPU than the real ones). Exact: the operator of
    ``DenseInverse``.
    """

    name = "complex_inverse"

    @staticmethod
    def factor(local: Any) -> Any:
        """``(P, Q)`` of the inverses of ``(n_patch, w, w)`` real-form blocks.

        Args:
            local: The stacked blocks, padding set to the identity.

        Returns:
            ``(n_patch, 2, w/2, w/2)``: ``P`` and ``Q``.

        Raises:
            ValueError: If a block is not a real form ``[[A, -B], [B, A]]``.
        """
        if local.shape[1] % 2:
            raise ValueError(
                "local_solver='complex_inverse' needs (u_Re, u_Im) interleaved "
                f"per node: the blocks have an odd width {local.shape[1]}"
            )
        if not scimba.is_tracing(local):
            local = np.asarray(local)
            # The structure is the operator's, the same in every patch: a few
            # patches checked (all of them cost 0.5 s at 256 x 1050^2).
            sample = local[np.unique(np.linspace(0, len(local) - 1, 8).astype(int))]
            scale = np.abs(sample).max()
            gap = max(
                np.abs(sample[:, 0::2, 1::2] + sample[:, 1::2, 0::2]).max(),
                np.abs(sample[:, 1::2, 1::2] - sample[:, 0::2, 0::2]).max(),
            )
            if gap > 1e-10 * scale:
                raise ValueError(
                    "local_solver='complex_inverse' needs blocks [[A, -B], [B, A]] "
                    "on (u_Re, u_Im) interleaved per node (a complex problem in "
                    f"real form); the gap is {gap / scale:.1e} relative"
                )
            # C^-1 = P + i Q, inverted in complex: half the width, and in
            # threads 1.5 s against 4.6 s for the real blocks (256 x 1050^2)
            # (filled in place: `a + 1j * b` made two more complex temporaries)
            half = np.empty(
                (len(local),) + (local.shape[1] // 2,) * 2,
                dtype=np.result_type(local.dtype, np.complex64),
            )
            half.real = local[:, 0::2, 0::2]
            half.imag = local[:, 1::2, 0::2]
            inverse = numpy_inverse(half)
            del half
            out = np.empty((len(local), 2) + inverse.shape[1:], dtype=local.dtype)
            out[:, 0], out[:, 1] = inverse.real, inverse.imag
            return out
        inverse = DenseInverse.factor(local)
        return scimba.xp.stack([inverse[:, 0::2, 0::2], inverse[:, 1::2, 0::2]], axis=1)

    @staticmethod
    def solve(data: Any, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` (or ``A_i^-T r_i``) for every patch.

        The transpose of ``[[P, -Q], [Q, P]]`` is ``[[P^T, Q^T], [-Q^T, P^T]]``.

        Args:
            data: What ``factor`` returned (possibly a subset of patches).
            r: ``(n_patch, w)``.
            transpose: Apply the transposes.

        Returns:
            ``(n_patch, w)``.
        """
        x = r.reshape(r.shape[0], -1, 2).astype(data.dtype)  # (b, w/2, Re/Im)
        spec = "bkji,bjl->bkil" if transpose else "bkij,bjl->bkil"
        y = scimba.xp.einsum(spec, data, x)  # (b, P/Q, w/2, Re/Im)
        sign = -1.0 if transpose else 1.0
        z_re = y[:, 0, :, 0] - sign * y[:, 1, :, 1]
        z_im = sign * y[:, 1, :, 0] + y[:, 0, :, 1]
        out = scimba.xp.stack([z_re, z_im], axis=-1)
        return out.reshape(r.shape[0], -1).astype(r.dtype)

    @staticmethod
    def take(data: Any, rows: Any) -> Any:
        """The factor data of some patches.

        Args:
            data: What ``factor`` returned.
            rows: Patch indices.

        Returns:
            The same data for those patches.
        """
        return data[rows]


def _complex_take_rows(data: Any, nodes: np.ndarray) -> Any:
    """``(n_patch, 2, n_rows, w/2)``: the rows of ``P`` and ``Q`` of some nodes."""
    rows = data[np.arange(len(nodes))[:, None], :, nodes]  # (n, n_rows, 2, w/2)
    return (
        scimba.xp.moveaxis(rows, 2, 1)
        if scimba.is_tracing(rows)
        else np.moveaxis(rows, 2, 1)
    )


DenseComplexInverse.row_unit = 2  # a node: its two components together
DenseComplexInverse.take_rows = staticmethod(_complex_take_rows)


class KroneckerInverse:
    """Exact patch solves by fast diagonalisation (tensor patches, Kronecker blocks).

    The data come from the operator (``SumFactorisedOperator.
    fast_diagonalisation``): per patch the slot-to-tensor permutation, the free
    slots, per axis the generalised eigenvectors ``V_a`` and values
    ``lambda_a`` of the patch's 1D windows, and the diagonal of ``D``. A
    solve is ``2 d`` small contractions instead of a dense ``w x w`` product:
    ``(d + 1) n^2`` numbers per patch instead of ``n^{2 d}``.
    """

    name = "kronecker"

    @staticmethod
    def factor(local: Any) -> Any:
        """The data are made by the operator, not from dense blocks.

        Args:
            local: Unused.

        Returns:
            Nothing: it raises.

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            "the Kronecker local solver takes its data from the operator "
            "(local_solver='auto' or 'kronecker' with a factorised level)."
        )

    @staticmethod
    def solve(data: Any, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` for every patch (the blocks are symmetric).

        Args:
            data: ``(position, slot_of, free, vectors, values, coef)``.
            r: ``(n_patch, w)``, in the patch's slot order.
            transpose: Unused (symmetric blocks).

        Returns:
            ``(n_patch, w)``.
        """
        position, slot_of, free, vectors, values, coef = data
        dim = len(vectors)
        n_patch = r.shape[0]
        sizes = tuple(int(v.shape[-1]) for v in vectors)
        rows = scimba.xp.arange(n_patch)[:, None]
        local = r[rows, slot_of].astype(vectors[0].dtype)  # tensor order
        t = (local * free).reshape((n_patch,) + sizes)
        t = mode_products(vectors, t, transpose=True)
        denominator = coef[:, 0].reshape((n_patch,) + (1,) * dim)
        for axis in range(dim):
            shape = [n_patch] + [1] * dim
            shape[1 + axis] = sizes[axis]
            denominator = denominator + coef[:, 1 + axis].reshape(
                (n_patch,) + (1,) * dim
            ) * values[axis].reshape(shape)
        t = mode_products(vectors, t / denominator)
        z = t.reshape(n_patch, -1) * free + local * (1.0 - free)
        return z[rows, position].astype(r.dtype)

    @staticmethod
    def take(data: Any, rows: Any) -> Any:
        """The data of some patches.

        Args:
            data: What the operator returned.
            rows: Patch indices.

        Returns:
            The same data for those patches.
        """
        return scimba.tree_util.tree_map(lambda a: a[rows], data)


def _positions(perm: np.ndarray, w: int) -> np.ndarray:
    """Where each slot sits in ``perm`` (``w`` marks padding)."""
    n = perm.shape[0]
    position = np.zeros((n, w + 1), dtype=np.int64)
    np.put_along_axis(position, perm, np.arange(perm.shape[1])[None].repeat(n, 0), 1)
    return position[:, :w]


#: ``local_solver="auto"``: blocks at least this wide try :class:`BandedLU`.
BANDED_MIN_WIDTH = 512
#: ... and keep it when its factors take at most this share of the inverses'.
BANDED_MAX_SHARE = 0.5
#: Symmetric blocks keep their multipliers ``L_k`` up to this size (bytes),
#: beyond it they are recomputed from ``C`` and ``S^-1`` in the application.
BANDED_KEEP_BYTES = 256 << 20


class BandedLU:
    """Block-tridiagonal LU of each block in a bandwidth-reducing order.

    A patch along a strip of cells (a stack across the flux surfaces) is long
    and thin: in reverse Cuthill-McKee order its couplings lie within ``m``
    of the diagonal, so cut in blocks of ``m`` slots it is block-tridiagonal
    and its LU (:mod:`.block_tridiagonal`) stores ``3 w m`` numbers instead
    of the ``w^2`` of an inverse (25 stacks of 3 351 slots on JET's wall
    mesh, ``m`` = 151: 2.25 GB -> 0.3 GB, solvers NOTES). Factored in numpy
    (concrete blocks only), with the diagonal equilibration of
    :class:`DenseInverse`; applied by two scans over the blocks.
    """

    name = "banded"

    @staticmethod
    def ordering(a: Any) -> tuple:
        """``(order, half)``: a block's slots in reverse Cuthill-McKee order.

        The coupled slots first, then the decoupled ones (padding,
        constrained rows); ``half`` the largest ``|a - b|`` of a coupling.

        Args:
            a: A ``(w, w)`` block (dense or sparse).

        Returns:
            The order and the half-bandwidth (at least 1).
        """
        import scipy.sparse as sp
        from scipy.sparse.csgraph import reverse_cuthill_mckee

        a = sp.csr_matrix(a)
        off = (a - sp.diags(a.diagonal())).tocsr()
        off.eliminate_zeros()
        live = np.flatnonzero(
            (np.diff(off.indptr) > 0) | (np.diff(off.tocsc().indptr) > 0)
        )
        if live.size == 0:  # no coupling at all (a diagonal block): any order
            return np.arange(a.shape[0]), 1
        live = live[reverse_cuthill_mckee(off[live][:, live].tocsr(), False)]
        band = off[live][:, live].tocoo()
        half = int(np.abs(band.row - band.col).max()) if band.nnz else 1
        rest = np.setdiff1d(np.arange(a.shape[0]), live)
        return np.concatenate([live, rest]), max(1, half)

    @staticmethod
    def factor(local: Any, half: int = 1, orders: list | None = None) -> Any:
        """``(position, perm, scale, inverses, multipliers, upper)`` of the blocks.

        Args:
            local: ``(n_patch, w, w)`` concrete blocks, or a list of sparse
                ones, padding set to the identity.
            half: The least block size.
            orders: The blocks' :meth:`ordering` orders, when known (``half``
                then their largest half-bandwidth or more).

        Returns:
            ``position`` ``(n, w)`` each slot's place in the blocked order,
            ``perm`` ``(n, n_b m)`` the slot at each place (``w``: padding),
            ``scale`` ``(n, n_b m)``, and the LU's ``S_i^-1``, ``L_i``,
            ``C_i`` stacked ``(n, n_b, m, m)``, ``(n, n_b - 1, m, m)`` twice.
        """
        import scipy.sparse as sp

        from scimba_jax.linear_approximation.solvers.schwarz import block_tridiagonal

        if not isinstance(local, list):
            local = list(np.asarray(local))
        local = [sp.csr_matrix(a) for a in local]
        n, w = len(local), local[0].shape[0]
        if orders is None:
            found = [BandedLU.ordering(a) for a in local]
            orders = [o for o, _ in found]
            half = max([half] + [h for _, h in found])
        scales, scaled = [], []
        for a, order in zip(local, orders):
            d = np.abs(a.diagonal())
            s = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 1.0)
            scales.append(s[order])
            scaled.append((sp.diags(s) @ a @ sp.diags(s)).tocsr()[order][:, order])
        m = half
        n_b = max(2, -(-w // m))
        perm = np.full((n, n_b * m), w, dtype=np.int64)
        perm[:, :w] = np.stack(orders)
        scale = np.ones((n, n_b * m))
        scale[:, :w] = np.stack(scales)
        # each block padded to n_b m slots, the padding an identity
        padded = [
            sp.block_diag([a, sp.identity(n_b * m - w)], format="csr") for a in scaled
        ]

        def block(group, i, j):
            rows, cols = slice(i * m, (i + 1) * m), slice(j * m, (j + 1) * m)
            return np.stack([padded[p][rows][:, cols].toarray() for p in group])

        # symmetric: L_k = C_{k-1}^T S_{k-1}^-1, read from the others (a
        # third of the storage, an application 1.2 times longer)
        drop = n * (n_b - 1) * m * m * 8 > BANDED_KEEP_BYTES and all(
            abs(a - a.T).max() <= 1e-13 * abs(a).max() for a in scaled
        )
        inverses = np.empty((n, n_b, m, m))
        multipliers = np.empty((n, 0 if drop else n_b - 1, m, m))
        upper = np.empty((n, n_b - 1, m, m))
        # a few patches at a time into the stacked factors: all at once, the
        # blocks and the factors' lists were held with their stacked copies
        # (local NOTES)
        step = max(1, BANDED_KEEP_BYTES // (6 * n_b * m * m * 8))
        for first in range(0, n, step):
            group = range(first, min(n, first + step))
            inv, mult, up = block_tridiagonal.factor(
                [block(group, i, i) for i in range(n_b)],
                [block(group, i, i - 1) for i in range(1, n_b)],
                [block(group, i, i + 1) for i in range(n_b - 1)],
            )
            inverses[group.start : group.stop] = np.stack(inv, axis=1)
            upper[group.start : group.stop] = np.stack(up, axis=1)
            if not drop:
                multipliers[group.start : group.stop] = np.stack(mult, axis=1)
        return _positions(perm, w), perm, scale, inverses, multipliers, upper

    @staticmethod
    def storage(data: Any) -> int:
        """Numbers held by the LU blocks.

        Args:
            data: What ``factor`` returned.

        Returns:
            The count.
        """
        return sum(int(scimba.xp.size(a)) for a in data[3:])

    @staticmethod
    def solve(data: Any, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` (or ``A_i^-T r_i``) for every patch.

        Args:
            data: What ``factor`` returned (possibly a subset of patches).
            r: ``(n_patch, w)``.
            transpose: Apply the transposes.

        Returns:
            ``(n_patch, w)``.
        """
        xp = scimba.xp
        position, perm, scale, inverses, multipliers, upper = (
            xp.asarray(a) for a in data
        )
        n, n_b, m = inverses.shape[0], inverses.shape[1], inverses.shape[-1]
        rows = xp.arange(n)[:, None]
        padded = xp.concatenate(
            [r.astype(inverses.dtype), xp.zeros((n, 1), inverses.dtype)], 1
        )
        b = (padded[rows, perm] * scale).reshape(n, n_b, m)
        mv = lambda a, x: xp.einsum("bij,bj->bi", a, x)  # noqa: E731
        mvt = lambda a, x: xp.einsum("bji,bj->bi", a, x)  # noqa: E731
        forward = xp.arange(1, n_b)
        backward = xp.arange(n_b - 2, -1, -1)
        if multipliers.shape[1]:
            lower = lambda i, y: mv(multipliers[:, i - 1], y)  # noqa: E731
            lower_t = lambda i, x: mvt(multipliers[:, i], x)  # noqa: E731
        else:  # symmetric blocks: L_k = C_{k-1}^T S_{k-1}^-1
            lower = lambda i, y: mvt(upper[:, i - 1], mv(inverses[:, i - 1], y))  # noqa: E731
            lower_t = lambda i, x: mv(inverses[:, i], mv(upper[:, i], x))  # noqa: E731
        if not transpose:
            # L y = b, then U x = y
            def down(y, i):
                y = b[:, i] - lower(i, y)
                return y, y

            _, ys = scimba.lax.scan(down, b[:, 0], forward)
            last = mv(inverses[:, n_b - 1], ys[-1])

            ys = xp.concatenate([b[:, 0][None], ys])

            def back(x, i):
                x = mv(inverses[:, i], ys[i] - mv(upper[:, i], x))
                return x, x

            _, xs = scimba.lax.scan(back, last, backward)
            x = xp.concatenate([xp.flip(xs, 0), last[None]])
        else:
            # U^T z = b, then L^T x = z
            def down_t(z, i):
                z = mvt(inverses[:, i], b[:, i] - mvt(upper[:, i - 1], z))
                return z, z

            first = mvt(inverses[:, 0], b[:, 0])
            _, zs = scimba.lax.scan(down_t, first, forward)
            zs = xp.concatenate([first[None], zs])

            def back_t(x, i):
                x = zs[i] - lower_t(i, x)
                return x, x

            _, xs = scimba.lax.scan(back_t, zs[n_b - 1], backward)
            x = xp.concatenate([xp.flip(xs, 0), zs[n_b - 1][None]])
        x = xp.moveaxis(x, 0, 1).reshape(n, n_b * m) * scale
        return x[rows, position].astype(r.dtype)

    @staticmethod
    def take(data: Any, rows: Any) -> Any:
        """The factor data of some patches.

        Args:
            data: What ``factor`` returned.
            rows: Patch indices.

        Returns:
            The same data for those patches.
        """
        return scimba.tree_util.tree_map(lambda a: a[rows], data)


#: Bytes of banded factors (and their transients) a set-up of
#: :func:`banded_entry_solve` holds at a time: the patches go by batches.
BANDED_ENTRY_BYTES = 256 << 20


def banded_entry_plan(
    patch: np.ndarray, i: np.ndarray, j: np.ndarray, live: np.ndarray
) -> dict:
    """Host structure of :func:`banded_entry_solve`: orders and destinations.

    The patch systems are given by their entries ``(patch, i, j)`` (one per
    present pair, as :func:`coo_lookup` lists them); a slot that is not
    ``live`` is an identity row and column. Each patch's live slots in
    reverse Cuthill-McKee order (:meth:`BandedLU.ordering`), the largest
    half-bandwidth ``m`` is the block size of every patch, and every entry
    gets its place in the patch's ``(3, n_b, m, m)`` block tridiagonal
    (lower, diagonal, upper). Structure only, computed once on the host;
    per-patch tables padded to the longest, the padding aimed at a scratch
    slot.

    Args:
        patch: The entries' patches.
        i: Their rows (slots).
        j: Their columns (slots).
        live: ``(n, w)`` the slots whose rows are read from the entries.

    Returns:
        A dict of ``(n, ...)`` integer tables and ``"shape"`` ``(n, n_b, m)``.

    Raises:
        AssertionError: If an entry falls outside the band (a bug of the
            ordering).
    """
    import scipy.sparse as sp

    n, w = live.shape
    keep = np.flatnonzero(live[patch, i] & live[patch, j])
    p, a, b = patch[keep], i[keep], j[keep]
    order = np.argsort(p, kind="stable")
    bounds = np.searchsorted(p[order], np.arange(n + 1))
    orders, half = [], 1
    for q in range(n):
        sel = order[bounds[q] : bounds[q + 1]]
        block = sp.csr_matrix((np.ones(sel.size), (a[sel], b[sel])), shape=(w, w))
        found, h = BandedLU.ordering(block)
        orders.append(found)
        half = max(half, h)
    m = half
    n_b = max(2, -(-w // m))
    places = n_b * m
    perm = np.full((n, places), w, dtype=np.int64)
    perm[:, :w] = np.stack(orders)
    position = _positions(perm, w)
    pa, pb = position[p, a], position[p, b]
    side = pb // m - pa // m + 1  # 0 lower, 1 diagonal, 2 upper
    if side.size and (side.min() < 0 or side.max() > 2):
        raise AssertionError("banded_entry_plan: an entry outside the band")
    dest = ((side * n_b + pa // m) * m + pa % m) * m + pb % m
    scratch = 3 * places * m
    dest, source, row, col = padded_groups(
        p, (dest, keep, pa, pb), n, (scratch, 0, places, places)
    )
    on_diagonal = a == b
    diag_place, diag_source = padded_groups(
        p[on_diagonal], (pa[on_diagonal], keep[on_diagonal]), n, (places, 0)
    )
    # the identity of the other slots (padding, rows not read) on the diagonal
    padded_live = np.concatenate([live, np.zeros((n, 1), bool)], 1)
    owner, place = np.nonzero(~np.take_along_axis(padded_live, perm, 1))
    (eye,) = padded_groups(
        owner, ((((n_b + place // m) * m + place % m) * m + place % m),), n, (scratch,)
    )
    return {
        "dest": dest,
        "source": source,
        "row": row,
        "col": col,
        "diag_place": diag_place,
        "diag_source": diag_source,
        "eye": eye,
        "position": position,
        "perm": perm,
        "shape": (n, n_b, m),
    }


def _banded_entry_solve_eager(
    tables: tuple, entries: Any, rhs: Any, shape: tuple, batch: int
) -> Any:
    """:func:`banded_entry_solve` on the plan's tables."""
    xp = scimba.xp
    _, n_b, m = shape
    places = n_b * m

    def one(table_rhs):
        dest, source, row, col, diag_place, diag_source, eye, position, perm, b = (
            table_rhs
        )
        # equilibrated by the diagonal, s = |a_ii|^-1/2 (as BandedLU.factor)
        d = scimba.at(xp.ones(places + 1, dtype=entries.dtype))[diag_place].set(
            xp.abs(entries[diag_source])
        )
        scale = 1.0 / xp.sqrt(xp.where(d > 0, d, 1.0))
        values = entries[source] * scale[row] * scale[col]
        table = scimba.at(xp.zeros(3 * places * m + 1, dtype=entries.dtype))[dest].set(
            values
        )
        table = scimba.at(table)[eye].set(1.0)[:-1].reshape(3, n_b, m, m)
        diag, lower, upper = table[1], table[0, 1:], table[2, :-1]
        first = xp.linalg.inv(diag[0])

        def step(previous, blocks):
            d_i, l_i, u_i = blocks
            mult = xp.matmul(l_i, previous)
            inverse = xp.linalg.inv(d_i - xp.matmul(mult, u_i))
            return inverse, (inverse, mult)

        _, (rest, mults) = scimba.lax.scan(step, first, (diag[1:], lower, upper))
        data = (
            position[None],
            perm[None],
            scale[None, :places],
            xp.concatenate([first[None], rest])[None],
            mults[None],
            upper[None],
        )
        return scimba.vmap(
            lambda c: BandedLU.solve(data, c[None])[0], in_axes=1, out_axes=1
        )(b)

    return scimba.lax.map(one, (*tables, rhs), batch_size=batch)


_banded_entry_solve = scimba.jit(_banded_entry_solve_eager, static_argnums=(3, 4))


def banded_entry_solve(plan: dict, entries: Any, rhs: Any) -> Any:
    """``A_p^-1 rhs_p`` for patch systems given by their entries, banded.

    Each patch's system is scattered from ``entries`` into its block
    tridiagonal (:func:`banded_entry_plan`), equilibrated by its diagonal,
    factored by one ``scan`` over the blocks and solved for every column of
    its right-hand side. The patches go by batches (``lax.map``) holding
    about :data:`BANDED_ENTRY_BYTES`: the set-up's memory does not grow with
    their number, and a patch holds ``3 n_b m^2`` numbers where its dense
    block held ``w^2`` (schwarz NOTES, "GDSW extensions by banded solves").
    Concrete values run as one compiled call, traced ones inline.

    Args:
        plan: What :func:`banded_entry_plan` returned.
        entries: The values of the entries, in the order the plan was made
            from (``(patch, i, j)``).
        rhs: ``(n, w, k)``.

    Returns:
        ``(n, w, k)``.
    """
    n, n_b, m = plan["shape"]
    per_patch = 8 * 6 * 3 * n_b * m * m  # the table, the factors, transients
    batch = int(max(1, min(n, BANDED_ENTRY_BYTES // per_patch)))
    tables = tuple(
        plan[k]
        for k in (
            "dest",
            "source",
            "row",
            "col",
            "diag_place",
            "diag_source",
            "eye",
            "position",
            "perm",
        )
    )
    if scimba.is_tracing(entries) or scimba.is_tracing(rhs):
        return _banded_entry_solve_eager(
            tuple(scimba.xp.asarray(t) for t in tables),
            entries,
            rhs,
            (n, n_b, m),
            batch,
        )
    return _banded_entry_solve(
        tuple(scimba.device_put(t) for t in tables),
        scimba.device_put(np.asarray(entries)),
        scimba.device_put(np.asarray(rhs)),
        (n, n_b, m),
        batch,
    )


@scimba.jit
def _banded_columns(data: Any, columns: Any) -> Any:
    """``B^-1`` of each column of ``columns`` ``(n, w, k)``, one program per shape."""
    return scimba.vmap(lambda c: BandedLU.solve(data, c), in_axes=2, out_axes=2)(
        columns
    )


class BorderedBandedLU:
    """Banded LU of a block's interior, a small dense Schur complement on its border.

    A block ``[[B, C], [C^T, D]]`` (symmetric) whose ``D`` is a few DOFs coupled to
    most of the block (the DOFs of a C^1 pole, of an extraordinary vertex) is not
    banded in any order, while ``B`` alone is: ``B`` is factored by
    :class:`BandedLU`, ``W = B^-1 C`` and ``S = D - C^T W`` stored, and
    ``A^-1 r`` is ``z_B - W z_S`` with ``z_B = B^-1 r_B``, ``z_S = S^-1 (r_S - C^T
    z_B)``. The storage is ``3 w m + w k + k^2`` per block (``m`` the interior's
    half-bandwidth, ``k`` its border), not ``w^2``. Concrete blocks only.
    """

    name = "bordered"

    @staticmethod
    def factor(blocks: list, shared: np.ndarray) -> Any:
        """The factors of ``n`` symmetric blocks and their borders.

        Args:
            blocks: ``n`` sparse ``(w, w)`` blocks, padded slots an identity.
            shared: ``(n, w)`` booleans, the border slots of each block.

        Returns:
            ``(interior slots, border slots, banded LU, C, W, S^-1)``; the slot
            tables ``(n, wB)`` and ``(n, k)`` are padded with ``w``.
        """
        import scipy.sparse as sp

        n, w = len(blocks), blocks[0].shape[0]
        count = shared.sum(axis=1)
        k = max(1, int(count.max()))
        w_in = int((w - count).max())
        inner_slots = np.full((n, w_in), w, dtype=np.int64)
        border_slots = np.full((n, k), w, dtype=np.int64)
        interiors = []
        c = np.zeros((n, w_in, k))
        d = np.tile(np.eye(k), (n, 1, 1))
        for p, a in enumerate(blocks):
            a = sp.csr_matrix(a)
            inside = np.flatnonzero(~shared[p])
            border = np.flatnonzero(shared[p])
            inner_slots[p, : inside.size] = inside
            border_slots[p, : border.size] = border
            b = a[inside][:, inside]
            interiors.append(
                sp.block_diag([b, sp.identity(w_in - inside.size)], format="csr")
            )
            c[p, : inside.size, : border.size] = a[inside][:, border].toarray()
            d[p, : border.size, : border.size] = a[border][:, border].toarray()
        found = [BandedLU.ordering(b) for b in interiors]
        banded = BandedLU.factor(
            interiors, half=max(h for _, h in found), orders=[o for o, _ in found]
        )
        w_mat = np.asarray(_banded_columns(banded, c))  # B^-1 C, (n, w_in, k)
        schur = d - np.einsum("bnk,bnl->bkl", c, w_mat)
        return inner_slots, border_slots, banded, c, w_mat, np.linalg.inv(schur)

    @staticmethod
    def storage(data: Any) -> int:
        """Numbers held by the factors (the slot tables excluded).

        Args:
            data: What ``factor`` returned.

        Returns:
            The count.
        """
        return BandedLU.storage(data[2]) + sum(int(scimba.xp.size(a)) for a in data[3:])

    @staticmethod
    def solve(data: Any, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` for every block (symmetric: ``transpose`` is moot).

        Args:
            data: What ``factor`` returned.
            r: ``(n, w)``.
            transpose: Ignored.

        Returns:
            ``(n, w)``.
        """
        xp = scimba.xp
        inner, border, banded, c, w_mat, s_inv = (
            a if i == 2 else xp.asarray(a) for i, a in enumerate(data)
        )
        n, w = r.shape
        rows = xp.arange(n)[:, None]
        padded = xp.concatenate([r, xp.zeros((n, 1), r.dtype)], axis=1)
        z_in = BandedLU.solve(banded, padded[rows, inner])
        t = padded[rows, border] - xp.einsum("bnk,bn->bk", c, z_in)
        z_border = xp.einsum("bkl,bl->bk", s_inv, t)
        z_in = z_in - xp.einsum("bnk,bk->bn", w_mat, z_border)
        out = xp.zeros((n, w + 1), r.dtype)
        out = scimba.at(out)[rows, inner].set(z_in)
        out = scimba.at(out)[rows, border].set(z_border)
        return out[:, :w]


def summed_structure(triplets: tuple, n_dofs: int) -> tuple:
    """The operator's summed entries and their CSR structure (host, concrete).

    Args:
        triplets: ``(values, rows, cols)``, duplicates allowed.
        n_dofs: The number of rows.

    Returns:
        ``(unique_keys, segments, summed, indptr, columns)``: the sorted keys
        ``row * n + col``, each triplet's entry, the summed values with a zero
        appended (the padding's entry), the CSR row pointers with an empty
        scratch row (the padding slot ``n_dofs`` reads it) and the columns.
    """
    values, rows, cols = triplets
    rows, cols = np.asarray(rows), np.asarray(cols)
    unique_keys, segments = _summed_keys(rows.astype(np.int64) * n_dofs + cols)
    summed = np.zeros(unique_keys.size + 1, dtype=np.asarray(values).dtype)
    np.add.at(summed, segments, np.asarray(values))
    indptr = np.zeros(n_dofs + 2, dtype=np.int64)
    np.cumsum(np.bincount(unique_keys // n_dofs, minlength=n_dofs), out=indptr[1:-1])
    indptr[-1] = indptr[-2]
    return unique_keys, segments, summed, indptr, unique_keys % n_dofs


class SparsePatchPlan(NamedTuple):
    """The local problems' sparse structure, from the operator's (host).

    Attributes:
        gather: ``(n, stride)`` each local entry's place among the operator's
            summed entries extended by ``[0, 1]`` (``n_entries``: the zero of
            the padding to the stride, ``n_entries + 1``: the one on the
            diagonal of a padded slot).
        indptr: ``(n, w + 1)`` the local CSR row pointers.
        indices: ``(n, stride)`` the local CSR columns, unique in each row in
            the operator's order (``-1`` beyond ``nnz``).
        nnz: ``(n,)`` entries of each local problem.
    """

    gather: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    nnz: np.ndarray


def sparse_patch_plan(
    indptr: np.ndarray,
    columns: np.ndarray,
    idx: np.ndarray,
    mask: np.ndarray,
    n_dofs: int,
) -> SparsePatchPlan:
    """Where each entry of every patch's block ``R_i A R_i^T`` comes from.

    Structural (the operator's stored entries, whatever their values), so the
    set-up and every refresh read the same pattern. One vectorised pass over
    the patches' rows, no loop over patches.

    Args:
        indptr: The summed CSR's row pointers (:func:`summed_structure`).
        columns: Its columns.
        idx: ``(n, w)`` the patch table (padding ``n_dofs``).
        mask: ``(n, w)`` its real slots.
        n_dofs: The number of rows.

    Returns:
        The plan.
    """
    from scimba_jax.linear_approximation.solvers.schwarz.refresh import _slot_of

    n, w = idx.shape
    n_entries = int(columns.shape[0])
    real = np.asarray(mask).astype(bool)
    patch, slot = np.nonzero(real)
    row = idx[patch, slot]
    start = indptr[row]
    lengths = indptr[row + 1] - start
    total = int(lengths.sum())
    offsets = np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    entry = np.repeat(start, lengths) + offsets
    pp, aa = np.repeat(patch, lengths), np.repeat(slot, lengths)
    bb = _slot_of(idx, pp, columns[entry], n_dofs).astype(np.int64)
    keep = bb < w
    pad_patch, pad_slot = np.nonzero(~real)
    pp = np.concatenate([pp[keep], pad_patch])
    aa = np.concatenate([aa[keep], pad_slot])
    bb = np.concatenate([bb[keep], pad_slot])
    entry = np.concatenate([entry[keep], np.full(pad_patch.size, n_entries + 1)])
    # the real entries come by (patch, row) already, the padding's after them:
    # a stable sort of two sorted runs (linear); the columns of a row stay in
    # the operator's order (the analysis takes them in any order)
    order = np.argsort(pp * np.int64(w) + aa, kind="stable")
    pp, aa, bb, entry = pp[order], aa[order], bb[order], entry[order]
    nnz = np.bincount(pp, minlength=n)
    stride = max(1, int(nnz.max()))
    at = np.arange(pp.size) - np.repeat(np.cumsum(nnz) - nnz, nnz)
    gather = np.full((n, stride), n_entries, dtype=np.int64)
    gather[pp, at] = entry
    indices = np.full((n, stride), -1, dtype=np.int32)
    indices[pp, at] = bb
    counts = np.zeros((n, w + 1), dtype=np.int64)
    np.add.at(counts, (pp, aa + 1), 1)
    local_indptr = np.cumsum(counts, axis=1).astype(np.int32)
    index = np.int32 if n_entries + 2 < (1 << 31) else np.int64
    return SparsePatchPlan(gather.astype(index), local_indptr, indices, nnz)


class SparseLocal:
    """Sparse LU factors of the local problems (scimba-native), one solve call.

    The blocks are never made dense: their entries are gathered from the
    operator's (:func:`sparse_patch_plan`), each distinct pattern is analysed
    once (ordering, CSR to CSC map), and every patch is factored in one FFI
    call and solved in another (:class:`~..sparse_direct.PatchFactors`). For
    patches whose dense or banded factors would be larger than the sparse
    ones (subdomains of thousands of unknowns); ``local_solver="auto"``
    chooses it by that size (:meth:`cheaper`).
    """

    name = "sparse"

    @staticmethod
    def setup(plan: SparsePatchPlan, summed: np.ndarray, ordering: Any = "auto") -> Any:
        """Analyse the patterns and factor the set-up's values (host, eager).

        Args:
            plan: The patches' plan.
            summed: The operator's summed values, a zero appended.
            ordering: The column ordering of every pattern.

        Returns:
            The :class:`~..sparse_direct.PatchFactors`.
        """
        import scipy.sparse as sp

        from scimba_jax.linear_approximation.solvers import sparse_direct

        n, w = plan.indptr.shape[0], plan.indptr.shape[1] - 1
        module = sparse_direct.native()
        found, analyses = {}, np.zeros(n, dtype=np.int64)
        for p in range(n):
            k = int(plan.nnz[p])
            cols = plan.indices[p, :k]
            key = hashlib.blake2b(
                plan.indptr[p].tobytes() + cols.tobytes(), digest_size=16
            ).digest()
            if key not in found:
                # the plan's own column order: its values come in that order
                matrix = sp.csr_matrix((np.ones(k), cols, plan.indptr[p]), shape=(w, w))
                options = sparse_direct.ordering_of(matrix, ordering)
                found[key] = module.analyse(
                    w, plan.indptr[p], cols, options.permc_spec,
                    options.diag_pivot_thresh, options.symmetric_mode,
                )  # fmt: skip
            analyses[p] = found[key]
        kept = _Analyses(list(found.values()))
        extended = np.concatenate([np.asarray(summed, dtype=float), [1.0]])
        values = extended[plan.gather]
        slot = sparse_direct.FactorSlot()
        slot_ids = np.full(n, int(slot.slot), dtype=np.int64)
        owners = (slot.owner, sparse_direct._PatternOwner(kept))
        analyses_d = scimba.xp.asarray(analyses)
        slots_d = scimba.xp.asarray(slot_ids)
        values_d = scimba.xp.asarray(values)
        handles = _factor_patches_compiled(analyses_d, slots_d, values_d)
        return sparse_direct.PatchFactors(
            handles, analyses_d, values_d, slots_d, owners
        )

    @staticmethod
    def refreshed(old: Any, gather: Any, summed: Any) -> Any:
        """The factors of new summed values (traceable).

        Args:
            old: The set-up's :class:`~..sparse_direct.PatchFactors` (every patch).
            gather: The plan's gather table.
            summed: The new summed values, a zero appended.

        Returns:
            The new factors, same structure.
        """
        from scimba_jax.linear_approximation.solvers import sparse_direct

        extended = scimba.xp.concatenate(
            [summed, scimba.xp.ones(1, dtype=summed.dtype)]
        )
        values = extended[gather]
        handles = sparse_direct.factor_patches(old.analyses, old.slot_ids, values)
        return sparse_direct.PatchFactors(
            handles, old.analyses, values, old.slot_ids, old.owners
        )

    @staticmethod
    def solve(data: Any, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` (or ``A_i^-T r_i``) for every patch.

        Args:
            data: The :class:`~..sparse_direct.PatchFactors`.
            r: ``(n_patch, w)``.
            transpose: Apply the transposes.

        Returns:
            ``(n_patch, w)``.
        """
        return data.solve(r, transpose)

    @staticmethod
    def take(data: Any, rows: Any) -> Any:
        """The factor data of some patches.

        Args:
            data: The factors.
            rows: Patch indices.

        Returns:
            The same factors for those patches.
        """
        return data.take(rows)

    @staticmethod
    def cheaper(
        plan: SparsePatchPlan, factors: Any = None, dense_bytes: float | None = None
    ) -> bool:
        """Whether sparse factors beat stacked dense inverses (the ``auto`` rule).

        An application reads every stored factor once and is bound by memory
        traffic: a dense inverse reads ``8 w^2`` bytes per patch, a sparse LU
        12 bytes per entry of ``L + U`` (a value and an index). Before any
        factorisation the fill is at least the blocks' own entries; after it,
        it is SuperLU's count.

        Measured (JET k = 1 Schur matrix, restricted subdomains, the solve of
        the patches spread over XLA's threads): 4 subdomains of 2360 unknowns,
        sparse 0.06 GB / 0.9 ms against dense 0.13 GB / 1.4 ms; 32 of 2640,
        0.40 GB / 4.3 ms against 0.93 GB / 9.0 ms; the order of the bytes is
        the order of the times (NOTES).

        Args:
            plan: The patches' plan.
            factors: The sparse factors, once made (None: the lower bound).
            dense_bytes: What the dense inverses would store (default
                ``8 n w^2``; the restricted layout keeps the owned rows).

        Returns:
            True when the sparse factors are the smaller.
        """
        n, w = plan.indptr.shape[0], plan.indptr.shape[1] - 1
        dense = 8.0 * n * w * w if dense_bytes is None else float(dense_bytes)
        if factors is None:
            fill = float(plan.nnz.sum())
        else:
            from scimba_jax.linear_approximation.solvers import sparse_direct

            module = sparse_direct.native()
            fill = float(sum(module.fill(h) for h in np.asarray(factors.handles)))
        return 12.0 * fill < dense


class _Analyses:
    """Releases the patterns' analyses with the last factors that name them."""

    def __init__(self, ids: list):
        self.ids = ids

    def __del__(self) -> None:
        try:
            from scimba_jax.linear_approximation.solvers import sparse_direct

            module = sparse_direct.native()
            for i in self.ids:
                module.release_analysis(i)
        except Exception:  # noqa: BLE001 (interpreter shutdown)
            pass


@scimba.jit
def _factor_patches_compiled(analyses: Any, slot_ids: Any, values: Any) -> Any:
    from scimba_jax.linear_approximation.solvers import sparse_direct

    return sparse_direct.factor_patches(analyses, slot_ids, values)


LOCAL_SOLVERS = {
    "inverse": DenseInverse,
    "sparse": SparseLocal,
    "lu": DenseLU,
    "complex_inverse": DenseComplexInverse,
    "kronecker": KroneckerInverse,
    "banded": BandedLU,
    "bordered": BorderedBandedLU,
}


def in_precision(factor: Any, precision: str | None) -> Any:
    """The float leaves of a factor rounded to ``precision`` (None: unchanged).

    Args:
        factor: What a local solver's ``factor`` returned (numpy or traced).
        precision: ``"float32"``, or None.

    Returns:
        The same factor, its float leaves in ``precision``.
    """
    if precision is None:
        return factor

    def cast(leaf):
        if isinstance(leaf, np.ndarray):
            return leaf.astype(precision) if leaf.dtype.kind == "f" else leaf
        if scimba.xp.issubdtype(scimba.xp.result_type(leaf), scimba.xp.floating):
            return leaf.astype(scimba.xp.dtype(precision))
        return leaf

    return scimba.tree_util.tree_map(cast, factor)
