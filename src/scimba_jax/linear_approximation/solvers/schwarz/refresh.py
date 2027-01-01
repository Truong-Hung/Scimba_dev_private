"""New operator values on a fixed structure: the refresh of a Schwarz state.

The structure of a set-up (patches, colours, slots, the operator's sparsity,
the local rows' columns, the banded orders, the stored layout) is read once
on the host (:func:`layout_plan`). The values (the summed entries, the local
blocks and their factors, the local rows, the stars' factors) are recomputed
from new COO values by array operations only (:func:`refresh_layout`):
traceable, so one compiled program refreshes the state for every operator
of the same pattern. Every stored layout: the sweep by colour groups
(:class:`~.schwarz.SweepGroups`), the colours stacked, the patches flat
(additive), their owned rows (restricted); dense inverses, LU and banded
LU; the stars. Solvers NOTES, "Structure and values: the refresh".
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.schwarz import block_tridiagonal
from scimba_jax.linear_approximation.solvers.schwarz.local import (
    DenseInverse,
    _banded_columns,
    _summed_keys,
    gather_in_bounds,
    in_precision,
    row_cost,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, static


class LayoutPlan(ScimbaPytree):
    """The structure a refresh of a Schwarz state reads (integer tables, children).

    Args:
        segments: Each COO triplet's entry among the summed ones, ``(n_coo,)``.
        n_entries: The number of summed entries (static).
        groups: For the sweep by colour groups, per colour ``(scatter, pad,
            scale)``: the CSR positions of the rows at the slots ``(n, w,
            k)`` (``n_entries``: none) and where each entry goes in the
            colour's blocks (:func:`_scatter_plan`), the padding ``1 - mask``
            and the weights ``D_i``, ``(n, w)``; None otherwise.
        patches: For the other layouts, the patches' ``(scatter, pad,
            multiplicity)`` (dense factors) or ``(banded plan, pad,
            multiplicity)``, the multiplicity scaling or None; and the
            layout's selection, ``take`` (colours stacked) or ``slots``
            (owned rows) or None (flat). None for the groups.
        star: The stars' plan (:func:`_star_plan`), or None.
        static: ``(kind, solver, star kind and sizes, patches' banded
            sizes)``.
    """

    segments: Any = None
    n_entries: int = static(0)
    groups: Any = None
    patches: Any = None
    star: Any = None
    static: Any = static(None)

    def __init__(
        self,
        segments: Any,
        n_entries: int,
        groups: Any,
        patches: Any,
        star: Any,
        static: tuple,
    ):
        # device arrays before the fields are set: a numpy table would be
        # static, a constant of the compiled refresh (247 MB of HLO text at
        # r3, and its compilation ran out of memory at r4)
        device = _device_arrays
        self.segments = device(segments)
        self.n_entries = int(n_entries)
        self.groups = device(groups)
        self.patches = device(patches)
        self.star = device(star)
        self.static = static


def _device_arrays(tree: Any) -> Any:
    """The numpy leaves of plain containers as the backend's arrays."""
    return scimba.tree_util.tree_map(
        lambda a: scimba.xp.asarray(a) if isinstance(a, np.ndarray) else a, tree
    )


def _slot_of(idx: np.ndarray, patch: np.ndarray, columns: np.ndarray, n_dofs: int):
    """The slot of ``columns`` in patches ``patch`` of ``idx`` (``w``: not in it)."""
    n, w = idx.shape
    order = np.argsort(idx, axis=1, kind="stable")
    span = np.int64(n_dofs + 1)
    keys = (
        np.arange(n, dtype=np.int64)[:, None] * span
        + np.take_along_axis(idx, order, axis=1)
    ).reshape(-1)
    query = np.broadcast_to(patch, columns.shape).astype(np.int64) * span + columns
    at = np.minimum(np.searchsorted(keys, query), keys.size - 1)
    hit = (keys[at] == query) & (columns < n_dofs)
    out = np.where(hit, order[at // w, at % w], w)
    return out.astype(np.int16 if w < (1 << 15) else np.int32)


def _rows_plan(
    idx: np.ndarray, k: int, indptr: np.ndarray, columns: np.ndarray, n_dofs: int
) -> tuple:
    """``(rowpos, local, over)``: the rows of one patch table (a ``LayoutPlan``)."""
    n_entries = columns.size
    n, w = idx.shape
    lengths = np.diff(indptr)[idx]
    start = indptr[idx]
    valid = np.arange(k) < lengths[..., None]
    rowpos = np.where(valid, start[..., None] + np.arange(k), n_entries)
    col = np.where(valid, columns[np.minimum(rowpos, n_entries - 1)], n_dofs)
    local = _slot_of(idx, np.arange(n)[:, None, None], col, n_dofs)
    extra = np.maximum(lengths.reshape(-1) - k, 0)
    flat = np.repeat(np.arange(extra.size), extra)
    offset = np.arange(flat.size) - np.repeat(np.cumsum(extra) - extra, extra)
    entry = np.repeat(start.reshape(-1) + k, extra) + offset
    patch, row = flat // w, flat % w
    over = (
        patch.astype(np.int32),
        row.astype(np.int32),
        _slot_of(idx, patch, columns[entry], n_dofs).astype(np.int32),
        entry.astype(np.int32),
    )
    return rowpos.astype(np.int32), local, over


def _scatter_plan(rows_plan: tuple, w: int) -> tuple:
    """``(rowpos, flat, over_entry, over_flat, diagonal)``: where the rows go."""
    rowpos, local, (patch, row, slot, entry) = rows_plan
    n = rowpos.shape[0]
    dump = n * w * w
    base = (np.arange(n, dtype=np.int64)[:, None] * w + np.arange(w)) * w
    flat = np.where(local < w, base[..., None] + local, dump)
    over_flat = np.where(slot < w, base[patch, row] + slot, dump)
    diagonal = (base + np.arange(w)).reshape(-1)
    index = np.int32 if dump < (1 << 31) else np.int64
    return (
        rowpos,
        flat.astype(index),
        entry,
        over_flat.astype(index),
        diagonal.astype(index),
    )


def layout_plan(schwarz: Any, scheme: Any, matvec: Callable, state: Any) -> LayoutPlan:
    """The structure of a Schwarz state, read on the host.

    Args:
        schwarz: The :class:`~.schwarz.Schwarz` that set ``state`` up.
        scheme: The level's scheme.
        matvec: The level's operator, with concrete COO triplets.
        state: What ``schwarz.setup`` returned for the level.

    Returns:
        The plan.

    Raises:
        NotImplementedError: For local problems not made of the operator's
            entries (Robin transmission conditions, the Kronecker patch
            solves of factorised blocks), a local solver without a traced
            factorisation, or an operator without concrete triplets.
    """
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import (
        SweepGroups,
        _colour_groups,
        _owned_plan,
        _triplets,
        _width_classes,
    )

    sizes = state.sizes
    main = state.data[0] if len(sizes) == 3 else state.data
    solver = sizes[1]
    if schwarz.transmission is not None or solver not in REFRESHED_SOLVERS:
        raise NotImplementedError(
            "A refresh of the Schwarz values needs local problems made of the "
            "operator's entries, factored by "
            f"{sorted(REFRESHED_SOLVERS)} (this level: {solver!r}"
            f"{', Robin transmission' if schwarz.transmission is not None else ''})."
        )
    if len(sizes) == 3 and sizes[2] not in ("bordered", "inverse"):
        raise NotImplementedError(f"Stars solved by {sizes[2]!r}: no refresh.")
    triplets = _triplets(matvec)
    if triplets is None or scimba.is_tracing(triplets[0]):
        raise NotImplementedError("A refresh plan needs concrete COO triplets.")
    n_dofs = int(sizes[0])
    values, rows, cols = triplets
    rows, cols = np.asarray(rows), np.asarray(cols)
    unique_keys, segments = _summed_keys(rows.astype(np.int64) * n_dofs + cols)
    # the set-up's entries, summed (a banded order reads their nonzeros)
    summed = np.zeros(unique_keys.size + 1, dtype=np.asarray(values).dtype)
    np.add.at(summed, segments, np.asarray(values))
    indptr = np.zeros(n_dofs + 2, dtype=np.int64)
    np.cumsum(np.bincount(unique_keys // n_dofs, minlength=n_dofs), out=indptr[1:-1])
    indptr[-1] = indptr[-2]  # the scratch row (padding slots), empty
    columns = unique_keys % n_dofs
    patchset, _ = schwarz._topology(scheme, n_dofs)
    weight = schwarz._patch_weights(scheme, patchset)
    schwarz._sweep_colours(scheme, patchset)
    groups = patches = banded_sizes = None
    if isinstance(main, SweepGroups):
        kind = "groups"
        colours = patchset.sweep
        members = [np.flatnonzero(colours == c) for c in np.unique(colours)]
        if main.colours is not None:
            members = _width_classes(members, patchset.mask.sum(axis=1))[0]
        groups = []
        for m, (g_idx, inverse, g_rows) in zip(members, main.groups):
            w = int(inverse.shape[-1])
            idx = patchset.idx[m, :w]
            if not np.array_equal(idx, np.asarray(g_idx)):
                raise NotImplementedError("The state's colours are not the plan's.")
            k = int(g_rows[0].shape[-1]) if g_rows is not None else 1
            rows_plan = _rows_plan(idx, k, indptr, columns, n_dofs)
            mask = patchset.mask[m, :w]
            groups.append(
                (_scatter_plan(rows_plan, w), 1.0 - mask, mask * weight[m, None])
            )
        groups = tuple(groups)
    else:
        if len(main) == 4:
            kind = "owned"
            select = _owned_plan(solver, patchset, weight)[0]
        elif schwarz.combine == "multiplicative":
            kind = "grouped"
            select = np.maximum(_colour_groups(patchset), 0)
        else:
            kind, select = "flat", None
        idx, mask = patchset.idx, patchset.mask
        k, _ = row_cost(np.diff(indptr)[idx])
        rows_plan = _rows_plan(idx, k, indptr, columns, n_dofs)
        multiplicity = None
        if schwarz.scaling == "multiplicity" and schwarz.combine == "additive":
            m = np.maximum(patchset.multiplicity, 1).astype(float)
            root = np.concatenate([np.sqrt(m), [1.0]])  # the padding reads n_dofs
            multiplicity = np.where(mask, root[np.minimum(idx, n_dofs)], 1.0)
        if solver == "sparse":
            from scimba_jax.linear_approximation.solvers.schwarz.local import (
                sparse_patch_plan,
            )

            # every patch's analysis and slot, read at its first stored slot
            factor = main[-1]
            leaves = (factor.analyses, factor.slot_ids)
            if kind == "grouped":
                flat = select.reshape(-1)
                first = np.unique(flat, return_index=True)[1]
                leaves = tuple(np.asarray(a).reshape(-1)[first] for a in leaves)
            sparse_plan = sparse_patch_plan(indptr, columns, idx, mask, n_dofs)
            local = (sparse_plan.gather, *(np.asarray(a) for a in leaves))
        elif solver == "banded":
            if multiplicity is not None:
                raise NotImplementedError("A banded LU of scaled blocks: no refresh.")
            factor = [np.asarray(a) for a in main[-1]]
            if kind == "grouped":
                # each patch's own order, read at its first slot of the colours
                flat = select.reshape(-1)
                first = np.unique(flat, return_index=True)[1]
                factor = [a.reshape((-1,) + a.shape[2:])[first] for a in factor]
            n = idx.shape[0]
            inner = np.broadcast_to(np.arange(idx.shape[1]), idx.shape)
            arrays, banded_sizes, total = _banded_plan(
                rows_plan,
                summed,
                factor,
                inner,
                np.zeros((n, 0), dtype=np.int64),
                mask,
            )
            banded_sizes = (*banded_sizes, total, factor[4].shape[1] > 0)
            local = (*arrays, factor[0], factor[1])
        else:
            local = _scatter_plan(rows_plan, idx.shape[1])
        patches = ((local, 1.0 - mask, multiplicity), select)
    star = star_static = None
    if len(sizes) == 3:
        star_kind, star, *star_sizes = _star_plan(
            patchset.stars, state.data[1], indptr, columns, summed, sizes[2]
        )
        star_static = (star_kind, *star_sizes)
    static = (kind, solver, star_static, banded_sizes)
    return LayoutPlan(
        segments.astype(np.int32), unique_keys.size, groups, patches, star, static
    )


#: The local solvers whose factors a refresh recomputes on the device.
REFRESHED_SOLVERS = ("inverse", "lu", "banded", "complex_inverse", "sparse")


def _star_plan(
    stars: Any,
    data: tuple,
    indptr: np.ndarray,
    columns: np.ndarray,
    summed: np.ndarray,
    solver: str,
) -> tuple:
    """The stars' structure: where each entry of their rows goes in their factor."""
    idx, mask = stars.idx, stars.mask
    # the rows padded by the cost model, the long ones (a pole's, coupled to
    # the whole ring around it) spilled: padded to the longest, the table grew
    # as the square of the star's width
    k, _ = row_cost(np.diff(indptr)[idx])
    rows_plan = _rows_plan(idx, k, indptr, columns, stars.n_dofs)
    if solver != "bordered":
        return ("dense", (_scatter_plan(rows_plan, idx.shape[1]), 1.0 - mask))
    inner, border = np.asarray(data[2][0]), np.asarray(data[2][1])
    arrays, sizes, total = _banded_plan(
        rows_plan, summed, data[2][2], inner, border, mask
    )
    return ("bordered", arrays, sizes, total)


def _banded_plan(
    rows_plan: tuple,
    zero: np.ndarray,
    banded: tuple,
    inner: np.ndarray,
    border: np.ndarray,
    mask: Any,
) -> tuple:
    """Where each entry of the patches' rows goes in a (bordered) banded LU."""
    rowpos, local, over = rows_plan
    n, w = rowpos.shape[:2]
    mask = np.asarray(mask)
    position, perm = np.asarray(banded[0]), np.asarray(banded[1])
    n_b, m = int(banded[3].shape[1]), int(banded[3].shape[-1])
    w_in, n_border = inner.shape[1], border.shape[1]
    rows_n = np.arange(n)[:, None]
    # each star slot: its interior place q (banded order) or its border index
    place = np.full((n, w + 1), -1, dtype=np.int64)
    which = np.full((n, w + 1), -1, dtype=np.int64)
    real_in = inner < w
    place[np.broadcast_to(rows_n, inner.shape)[real_in], inner[real_in]] = position[
        real_in
    ]
    real_b = border < w
    which[np.broadcast_to(rows_n, border.shape)[real_b], border[real_b]] = np.nonzero(
        real_b
    )[1]
    sizes = (n_b, m, w_in, n_border)
    off_lower = n * n_b * m * m
    off_upper = off_lower + n * (n_b - 1) * m * m
    off_c = off_upper + n * (n_b - 1) * m * m
    off_d = off_c + n * w_in * n_border
    total = off_d + n * n_border * n_border
    # every stored entry of the patches' rows, padded part and overflow, flat
    real = rowpos < zero.size - 1
    p = np.broadcast_to(np.arange(n)[:, None, None], rowpos.shape)[real]
    a = np.broadcast_to(np.arange(w)[None, :, None], rowpos.shape)[real]
    b = local.astype(np.int64)[real]
    entry = rowpos[real]
    p = np.concatenate([p, over[0]]).astype(np.int64)
    a = np.concatenate([a, over[1]]).astype(np.int64)
    b = np.concatenate([b, over[2]]).astype(np.int64)
    entry = np.concatenate([entry, over[3]]).astype(np.int64)
    qa, qb = place[p, a], place[p, b]
    ka, kb = which[p, a], which[p, b]
    target = np.full(entry.shape, total, dtype=np.int64)
    both = (qa >= 0) & (qb >= 0)
    ia, ib = qa // m, qb // m
    ra, rb = qa % m, qb % m
    sel = both & (ia == ib)
    target[sel] = (((p * n_b + ia) * m + ra) * m + rb)[sel]
    sel = both & (ia == ib + 1)
    target[sel] = (off_lower + ((p * (n_b - 1) + ia - 1) * m + ra) * m + rb)[sel]
    sel = both & (ia + 1 == ib)
    target[sel] = (off_upper + ((p * (n_b - 1) + ia) * m + ra) * m + rb)[sel]
    outside = both & (np.abs(ia - ib) > 1)
    if np.any(outside):
        # the set-up's order read the nonzeros: an entry outside the band is
        # a structural zero (an eliminated Dirichlet coupling), dropped
        if np.any(zero[entry[outside]] != 0.0):
            raise NotImplementedError("An entry lies outside the banded blocks.")
    # C: interior row, border column; D: border row and column
    inner_index = np.full((n, w + 1), -1, dtype=np.int64)
    inner_index[np.broadcast_to(rows_n, inner.shape)[real_in], inner[real_in]] = (
        np.nonzero(real_in)[1]
    )
    ii = inner_index[p, a]
    sel = (ii >= 0) & (kb >= 0)
    target[sel] = (off_c + (p * w_in + ii) * n_border + kb)[sel]
    sel = (ka >= 0) & (kb >= 0)
    target[sel] = (off_d + (p * n_border + ka) * n_border + kb)[sel]
    # the identities: the padding of the banded order, of the interior table
    # and the star's padded slots; the border's padding in D
    slot_of_q = np.where(perm < w_in, inner[rows_n, np.minimum(perm, w_in - 1)], w)
    eye = (perm >= w_in) | (slot_of_q >= w)
    eye |= (
        np.concatenate([mask, np.zeros((n, 1))], axis=1)[
            rows_n, np.minimum(slot_of_q, w)
        ]
        == 0
    )
    eye_border = ~real_b
    kept = target < total  # dropped: outside the patch, or A_{B,I}
    arrays = (
        entry[kept].astype(np.int32),
        target[kept].astype(np.int32),
        eye.astype(float),
        eye_border.astype(float),
    )
    return arrays, sizes, total


def summed_values(plan: LayoutPlan, values: Any) -> Any:
    """The COO values summed per entry (the CSR's data), a zero appended."""
    summed = scimba.at(scimba.xp.zeros(plan.n_entries + 1, dtype=values.dtype))[
        plan.segments
    ].add(values)
    return summed


def _blocks(scatter: tuple, csr: Any, pad: Any) -> tuple:
    """``(blocks, row values, overflow values)`` of a patch table."""
    rowpos, flat, over_entry, over_flat, diagonal = scatter
    vals = gather_in_bounds(csr, rowpos)
    over_vals = gather_in_bounds(csr, over_entry)
    n, w, _ = vals.shape
    xp = scimba.xp
    buffer = xp.zeros(n * w * w + 1, dtype=csr.dtype)
    buffer = scimba.at(buffer)[flat].add(vals)
    buffer = scimba.at(buffer)[over_flat].add(over_vals)
    buffer = scimba.at(buffer)[diagonal].add(pad.reshape(-1).astype(csr.dtype))
    return buffer[: n * w * w].reshape(n, w, w), vals, over_vals


def _after(later: Any, earlier: Any) -> tuple:
    """``(later, earlier)``, ``later`` made to wait for ``earlier`` (JAX)."""
    if scimba.get_backend() != "jax":
        return later, earlier
    return scimba.lax.optimization_barrier((later, earlier))


def refresh_layout(
    plan: LayoutPlan, state: Any, values: Any, precision: str | None = None
) -> Any:
    """The Schwarz state for new COO values on the plan's structure.

    Args:
        plan: What :func:`layout_plan` returned.
        state: The state set up on the same structure.
        values: The operator's new COO values (in the triplets' order).
        precision: The local factors' precision (``Schwarz.precision``).

    Returns:
        A state of the same structure, its values those of the new operator.
    """
    from scimba_jax.linear_approximation.solvers.smoothers import SmootherState

    csr = summed_values(plan, values)
    sizes = state.sizes
    main = state.data[0] if len(sizes) == 3 else state.data
    if plan.groups is not None:
        main, csr = _refresh_groups(plan, main, csr, precision)
    else:
        main = (*main[:-1], _refresh_patches(plan, main[-1], csr, precision))
    data = main
    if len(sizes) == 3:
        data = (main, _refresh_star(plan, state.data[1], csr))
    return SmootherState(data, state.make_apply, extra=state.extra, sizes=sizes)


def _refresh_groups(plan: LayoutPlan, grouped: Any, csr: Any, precision: Any):
    """The sweep by colour groups: inverses (weighted) and local rows."""
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import SweepGroups

    groups = []
    for (scatter, pad, scale), (idx, _, rows) in zip(plan.groups, grouped.groups):
        blocks, vals, over_vals = _blocks(scatter, csr, pad)
        inverse = in_precision(DenseInverse.factor(blocks), precision)
        inverse = inverse * scale[:, :, None].astype(inverse.dtype)
        if rows is not None:
            cols, _, slot, over_cols, _ = rows
            rows = (cols, vals, slot, over_cols, over_vals)
        # one colour after the other: side by side XLA held every colour's
        # inversion workspace at once (r3: 530 against 211 MB of temporaries)
        csr, inverse = _after(csr, inverse)
        groups.append((idx, inverse, rows))
    return SweepGroups(groups, grouped.colours), csr


def _refresh_patches(plan: LayoutPlan, old: Any, csr: Any, precision: Any) -> Any:
    """Every patch factored, then put in the stored layout (``old``'s)."""
    from scimba_jax.linear_approximation.solvers.schwarz.local import LOCAL_SOLVERS

    kind, solver_name, _, banded_sizes = plan.static
    solver = LOCAL_SOLVERS[solver_name]
    (local, pad, multiplicity), select = plan.patches
    if solver_name == "sparse":
        # the patches' entries gathered from the summed ones, factored in one
        # call on their analysed patterns (float64 whatever `precision`)
        from scimba_jax.linear_approximation.solvers import sparse_direct

        gather, analyses, slot_ids = local
        owners = old.owners
        every = sparse_direct.PatchFactors(None, analyses, None, slot_ids, owners)
        factor = solver.refreshed(every, gather, csr)
    elif banded_sizes is not None:
        entry, target, eye, _, position, perm = local
        *sizes, total, keep = banded_sizes
        factor = _banded_factor(
            csr, entry, target, eye, tuple(sizes), total, (position, perm), keep
        )[0]
    else:
        blocks = _blocks(local, csr, pad)[0]
        if multiplicity is not None:
            blocks = blocks * multiplicity[:, :, None] * multiplicity[:, None, :]
        blocks = in_precision(blocks, precision)
        factor = solver.factor(blocks)
    if solver_name != "sparse":
        factor = in_precision(factor, precision)
    if kind == "owned":
        return solver.take_rows(factor, select)
    if kind == "grouped":
        taken = solver.take(factor, select.reshape(-1))
        return scimba.tree_util.tree_map(
            lambda a: a.reshape(select.shape + a.shape[1:]), taken
        )
    return factor


def _refresh_star(plan: LayoutPlan, data: tuple, csr: Any) -> tuple:
    """The stars' data (``(idx, mask, factor)``) for the new entries."""
    idx, mask, _ = data
    kind = plan.static[2][0]
    if kind == "dense":
        scatter, pad = plan.star
        blocks, _, _ = _blocks(scatter, csr, pad)
        return idx, mask, DenseInverse.factor(blocks)
    entry, target, eye, eye_border = plan.star
    _, sizes, total = plan.static[2]
    inner, border, banded = data[2][0], data[2][1], data[2][2]
    return (
        idx,
        mask,
        _bordered_factor(
            csr, entry, target, eye, eye_border, sizes, total, inner, border, banded
        ),
    )


def _banded_factor(
    csr: Any,
    entry: Any,
    target: Any,
    eye: Any,
    sizes: tuple,
    total: int,
    order: tuple,
    keep: bool,
) -> tuple:
    """:meth:`~.local.BandedLU.factor`'s algebra, from the patches' entries."""
    xp = scimba.xp
    n_b, m, _, _ = sizes
    position, perm = order
    n = position.shape[0]
    buffer = scimba.at(xp.zeros(total + 1, dtype=csr.dtype))[target].add(
        gather_in_bounds(csr, entry)
    )
    o1 = n * n_b * m * m
    o2 = o1 + n * (n_b - 1) * m * m
    o3 = o2 + n * (n_b - 1) * m * m
    diag = buffer[:o1].reshape(n, n_b, m, m)
    lower = buffer[o1:o2].reshape(n, n_b - 1, m, m)
    upper = buffer[o2:o3].reshape(n, n_b - 1, m, m)
    eye_q = eye.reshape(n, n_b, m)
    diag = diag + xp.eye(m, dtype=csr.dtype)[None, None] * eye_q[:, :, None, :]
    d_q = xp.abs(xp.einsum("bkii->bki", diag))
    s = xp.where(d_q > 0, 1.0 / xp.sqrt(xp.where(d_q > 0, d_q, 1.0)), 1.0)
    diag = diag * s[:, :, :, None] * s[:, :, None, :]
    lower = lower * s[:, 1:, :, None] * s[:, :-1, None, :]
    upper = upper * s[:, :-1, :, None] * s[:, 1:, None, :]
    inverses, multipliers, up = block_tridiagonal.factor(
        [diag[:, i] for i in range(n_b)],
        [lower[:, i] for i in range(n_b - 1)],
        [upper[:, i] for i in range(n_b - 1)],
    )
    multipliers = (
        xp.stack(multipliers, axis=1)
        if keep
        else xp.zeros((n, 0, m, m), dtype=csr.dtype)
    )
    factor = (
        position,
        perm,
        s.reshape(n, n_b * m),
        xp.stack(inverses, axis=1),
        multipliers,
        xp.stack(up, axis=1),
    )
    return factor, buffer[o3:]


def _bordered_factor(
    csr: Any,
    entry: Any,
    target: Any,
    eye: Any,
    eye_border: Any,
    sizes: tuple,
    total: int,
    inner: Any,
    border: Any,
    banded: tuple,
) -> tuple:
    """:meth:`~.local.BorderedBandedLU.factor`'s algebra, from the stars' entries."""
    xp = scimba.xp
    _, _, w_in, k = sizes
    n = inner.shape[0]
    keep = banded[4].shape[1] > 0
    factor, rest = _banded_factor(
        csr, entry, target, eye, sizes, total, (banded[0], banded[1]), keep
    )
    c = rest[: n * w_in * k].reshape(n, w_in, k)
    d = (
        rest[n * w_in * k : -1].reshape(n, k, k)
        + xp.eye(k, dtype=csr.dtype)[None] * eye_border[:, None, :]
    )
    w_mat = _banded_columns(factor, c)
    schur = d - xp.einsum("bnk,bnl->bkl", c, w_mat)
    return inner, border, factor, c, w_mat, xp.linalg.inv(schur)
