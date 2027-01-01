"""Block-structured CG-FEM glued C0: neighbouring patches share their interface DOFs.

Each patch keeps its structured ``Mesh`` and analytic mapping; the global vector
is gathered per patch, assembled, then scatter-added. Dirichlet is lifted before
the gather and re-imposed after the scatter, both globally.
"""

import copy
import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.dof_map import (
    BlockStructuredNodalDofMap,
    BlockStructuredVectorDofMap,
)
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    BlockStructuredHermiteDofMap,
)
from scimba_jax.linear_approximation.galerkin.block_structured_scheme import (
    BlockStructuredScheme,
    GroupedSchemes,
    _owning_pre_computation,
    _select,
    _with_pde,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    cell_products,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (
    EllipticFEschemeMonoSpace,
)
from scimba_jax.linear_approximation.galerkin.fem.stencil import dense_blocks
from scimba_jax.linear_approximation.galerkin.galerkin import (
    element_blocks,
    resolve_block_chunk,
)
from scimba_jax.linear_approximation.galerkin.nonlocal_boundary import (
    nonlocal_face_data,
    nonlocal_operator,
)
from scimba_jax.linear_approximation.galerkin.projection import ConformingProjector
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    physical_boundary_sides,
)
from scimba_jax.physical_models.abstract_weak_form import GlobalSpace, patch_fields
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    NonlocalBoundaryWeakForm,
)
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.padded_batch import bucket, is_concrete
from scimba_jax.utils.scimba_pytree import StaticRef, array_digest, stack_pytrees

__all__ = [
    "ConformingBlockStructuredFEscheme",
    "dirichlet_priority",
    "physical_boundary_sides",
]


def dirichlet_priority(schemes: Any) -> np.ndarray:
    """The master priority of a glued space: Dirichlet DOFs first (plan 2.8).

    For :func:`~scimba_jax.linear_approximation.basis.continuity.continuity_extraction`
    (``priority=``): 0 for the local DOFs on a Dirichlet side of their patch
    (nonzero ``boundary_scale``), 1 for the others, in the patches'
    concatenated local numbering. With it a Dirichlet DOF is a master, or a
    slave of Dirichlet masters only, as the container requires (decision
    Q6). Without it, measured on an L-shaped domain of three patches (cubic
    B-splines glued C^1, Dirichlet on the whole boundary): the re-entrant
    corner's Dirichlet DOFs were slaves of interior masters, and the
    container refused.

    Args:
        schemes: The patch schemes (``EllipticFEscheme``), with their models
            and ``boundary_scale``.

    Returns:
        ``(sum n_p,)`` the key, lower first.
    """
    keys = []
    for scheme in schemes:
        key = np.ones(int(scheme.variables.n_nodes_total))
        for name, condition in scheme.pde.boundary_conditions.items():
            if isinstance(condition, Dirichlet) and scheme.boundary_scale[name] != 0.0:
                local, _ = scheme._boundary_nodes(name)
                key[np.asarray(local, dtype=np.int64)] = 0.0
        keys.append(key)
    return np.concatenate(keys)


def _pad_last(value: np.ndarray, width: int, key: str) -> np.ndarray:
    """Pad the per-face function axis of nonlocal face data to ``width``."""
    value = np.asarray(value)
    if key not in ("rows", "trace", "tangent") or value.shape[-1] == width:
        return value
    pad = [(0, 0)] * (value.ndim - 1) + [(0, width - value.shape[-1])]
    return np.pad(value, pad)


#: Patterns of the summed patch triplets, per topology (see `_summed_pattern`).
_COO_PATTERNS = BoundedCache(64)


def _summed_pattern(rows: np.ndarray, cols: np.ndarray, n: int) -> tuple:
    """``(inverse, rows, cols)``: the distinct ``(row, col)`` pairs, cached."""
    key = ("sum", n, array_digest((rows, cols)))
    cached = _COO_PATTERNS.get(key)
    if cached is None:
        keys = rows.astype(np.int64) * n + cols
        unique, inverse = np.unique(keys, return_inverse=True)
        cached = (inverse.reshape(-1).astype(np.int32), unique // n, unique % n)
        _COO_PATTERNS[key] = cached
    return cached


def _summed(values: Any, inverse: np.ndarray, n_unique: int) -> Any:
    """Duplicates summed: ``values`` added into their distinct slots."""
    return scimba.at(scimba.xp.zeros((n_unique,), dtype=values.dtype))[
        scimba.xp.asarray(inverse)
    ].add(values)


def _spread_pattern(
    table: np.ndarray, plain: np.ndarray, out_dim: int, r: np.ndarray, c: np.ndarray
) -> tuple:
    """The pattern of ``E_p^T A_p E_p`` from the local one ``(r, c)``."""
    entry, slot_r, slot_c, g_r, g_c = _spread_terms(table, plain, out_dim, r, c)
    n = int(max(g_r.max(), g_c.max())) + 1
    return (entry, slot_r, slot_c, *_summed_pattern(g_r, g_c, n))


def _spread_terms(table, plain, out_dim, r, c) -> tuple:
    """The spread terms of :func:`_spread_pattern`, before their sum."""
    width = table.shape[1]
    r_node, r_comp = r // out_dim, r % out_dim
    c_node, c_comp = c // out_dim, c % out_dim
    entries, slots_r, slots_c = [], [], []
    for row_plain in (True, False):
        for col_plain in (True, False):
            pick = np.flatnonzero(
                (plain[r_node] == row_plain) & (plain[c_node] == col_plain)
            )
            if pick.size == 0:
                continue
            k_r = 1 if row_plain else width
            k_c = 1 if col_plain else width
            a, b = np.meshgrid(np.arange(k_r), np.arange(k_c), indexing="ij")
            entries.append(np.repeat(pick, k_r * k_c))
            slots_r.append(np.tile(a.reshape(-1), pick.size))
            slots_c.append(np.tile(b.reshape(-1), pick.size))
    entry = np.concatenate(entries)
    slot_r, slot_c = np.concatenate(slots_r), np.concatenate(slots_c)
    g_r = table[r_node[entry], slot_r] * out_dim + r_comp[entry]
    g_c = table[c_node[entry], slot_c] * out_dim + c_comp[entry]
    return (
        entry.astype(np.int32),
        slot_r.astype(np.int32),
        slot_c.astype(np.int32),
        g_r,
        g_c,
    )


def _spread_patterns(
    extraction: Any, members: tuple, out_dim: int, r: np.ndarray, c: np.ndarray
) -> list:
    """:func:`_spread_pattern` of a group's members (one local pattern), at once."""
    terms = [
        _spread_terms(
            extraction.row_table_parts(p)[0],
            extraction.signs[p].array != 0,
            out_dim,
            r,
            c,
        )
        for p in members
    ]
    n = int(max(max(t[3].max(), t[4].max()) for t in terms)) + 1
    keys = np.concatenate(
        [k * (n * n) + t[3].astype(np.int64) * n + t[4] for k, t in enumerate(terms)]
    )
    unique, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.reshape(-1)
    member, pair = unique // (n * n), unique % (n * n)
    first = np.searchsorted(member, np.arange(len(members) + 1))
    out, start = [], 0
    for k, t in enumerate(terms):
        stop = start + t[0].size
        out.append(
            (
                *t[:3],
                (inverse[start:stop] - first[k]).astype(np.int32),
                pair[first[k] : first[k + 1]] // n,
                pair[first[k] : first[k + 1]] % n,
            )
        )
        start = stop
    return out


def _concrete_scales(scheme_pytree: Any, plan: Any) -> np.ndarray | None:
    """The Dirichlet sites' scales read off concrete patches, or ``None``."""
    schemes = scheme_pytree.schemes
    patches = schemes._list if isinstance(schemes, GroupedSchemes) else list(schemes)
    if patches is None:
        return None
    scales = []
    for index, entry in enumerate(plan.groups):
        if not entry.names:
            continue
        slots = np.asarray(entry.scale_slots)
        for patch in scheme_pytree.group_members[index]:
            held = patches[patch].boundary_scale.values
            if scimba.is_tracing(held):
                return None
            scales.append(np.asarray(held)[slots])
    if not scales:
        return None
    return np.concatenate([np.reshape(s, (-1,)) for s in scales])[plan.scale_source]


def _joined_cell_products(
    scheme_pytree: Any, stacks: list, per_group: tuple, gathered: list
) -> list | None:
    """Every patch's ``K_p x_p`` (Dirichlet rows blended) by one cell product."""
    xp = scimba.xp
    if not all(hasattr(b, "ndim") for b in per_group) or any(
        getattr(s, "_nonlocal", ()) for s in stacks
    ):
        return None
    if len({tuple(b.shape[2:]) for b in per_group}) != 1 or any(
        tuple(g.shape[1:]) != tuple(scheme_pytree.schemes[m[0]].variables.dofsl.shape)
        for g, m in zip(gathered, scheme_pytree.group_members)
    ):
        return None  # a product layout (several blocks per node) is not one cell
    width = gathered[0].shape[-1]
    rows, starts = [], [0]
    for index, members in enumerate(scheme_pytree.group_members):
        n_m, n_p = gathered[index].shape[:2]
        connectivity = np.asarray(
            scheme_pytree.schemes[members[0]].variables.connectivity
        )
        offsets = starts[-1] + np.arange(n_m)[:, None, None] * n_p
        rows.append((offsets + connectivity[None]).reshape(-1, connectivity.shape[1]))
        starts.append(starts[-1] + n_m * n_p)
    rows = np.concatenate(rows)
    flat = xp.concatenate([xp.reshape(g, (-1, width)) for g in gathered])
    blocks = xp.concatenate([xp.reshape(b, (-1,) + b.shape[2:]) for b in per_group])
    local = cell_products(blocks, flat[rows])
    product = scimba.at(xp.zeros_like(flat))[rows.reshape(-1)].add(
        local.reshape(-1, width)
    )
    product = _joined_dirichlet_blend(scheme_pytree, stacks, flat, product, starts)
    return [
        xp.reshape(product[starts[index] : starts[index + 1]], g.shape)
        for index, g in enumerate(gathered)
    ]


def _joined_dirichlet_blend(
    scheme_pytree: Any, stacks: list, x: Any, out: Any, starts: list
) -> Any:
    """``EllipticFEscheme._dirichlet_blend`` of every patch, laid end to end."""
    xp = scimba.xp
    rows, patch, slot, scales, base = [], [], [], [], 0
    for index, (stacked, members) in enumerate(
        zip(stacks, scheme_pytree.group_members)
    ):
        n_m = len(members)
        n_p = (starts[index + 1] - starts[index]) // n_m
        held = stacked.boundary_scale
        scales.append(xp.reshape(held.values, (n_m, -1)))
        for key in stacked._dirichlet_keys(0):
            nodes = np.asarray(stacked._bnd_nodes[0][key][0])
            members_at = np.arange(n_m)[:, None]
            rows.append((starts[index] + members_at * n_p + nodes[None]).reshape(-1))
            patch.append(np.repeat(base + np.arange(n_m), nodes.size))
            slot.append(np.full(n_m * nodes.size, held.names.index(key)))
        base += n_m
    if not rows:
        return out
    scale = xp.concatenate(scales)[np.concatenate(patch), np.concatenate(slot)]
    keep = scimba.at(xp.ones((x.shape[0], 1), dtype=out.dtype))[
        np.concatenate(rows)
    ].multiply(scimba.lax.stop_gradient(1.0 - scale.astype(out.dtype))[:, None])
    return x - keep * (x - out)


def _on_host(per_group: tuple) -> tuple:
    """The groups' plain concrete blocks as numpy (sliced per patch on the host)."""
    return tuple(
        np.asarray(g) if hasattr(g, "ndim") and is_concrete(g) else g for g in per_group
    )


def _group_coo(scheme_pytree: Any, members: tuple, block: Any, shared: Any) -> Any:
    """The members' ``coo_from_blocks`` values and their summed pattern, at once."""
    first = _with_pde(scheme_pytree.schemes[members[0]], shared)
    if (
        not isinstance(block, np.ndarray)
        or first._nonlocal
        or first.n_spaces != 1
        or first.n_equations != 1
    ):
        return None
    rows, cols, held_dofs, keys = first._coo_pattern()
    values = block.reshape(len(members), -1)
    if held_dofs:
        n_dof = int(sum(first._dof_sizes))
        held = np.zeros((n_dof,), bool)
        for dofs in held_dofs:
            held[dofs] = True
        diag = np.flatnonzero(held)
        scales = np.array(
            [
                [np.asarray(scheme_pytree.schemes[p].boundary_scale[k]) for k in keys]
                for p in members
            ],
            dtype=float,
        ).reshape(len(members), len(keys))
        factor = np.ones((len(members), n_dof))
        at = np.arange(len(members))[:, None]
        for j, dofs in enumerate(held_dofs):
            np.multiply.at(factor, (at, dofs[None, :]), (1.0 - scales[:, j])[:, None])
        values = np.concatenate([values * factor[:, rows], 1 - factor[:, diag]], 1)
        rows, cols = np.concatenate([rows, diag]), np.concatenate([cols, diag])
    n_local = int(max(np.max(rows), np.max(cols))) + 1 if np.size(rows) else 1
    return values, _summed_pattern(rows, cols, n_local)


def _weighted_patch_terms(
    extraction: ExtractionOperator,
    patch: int,
    out_dim: int,
    v: Any,
    inverse: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    pattern: Any = None,
) -> tuple:
    """A patch's share of :func:`_weighted_triplets_of_patches` (numpy)."""
    table, base, weighted = extraction.row_table_parts(patch)
    if pattern is None:
        plain = extraction.signs[patch].array != 0
        key = ("spread", out_dim, array_digest((r, c, table, plain)))
        pattern = _COO_PATTERNS.get(key)
        if pattern is None:
            pattern = _spread_pattern(table, plain, out_dim, r, c)
            _COO_PATTERNS[key] = pattern
    entry, slot_r, slot_c, inverse_out, rows, cols = pattern
    k = table.shape[1]
    # Position of each row's k weights in [base (flat), weights[patch] (flat)]
    start = np.arange(table.shape[0], dtype=np.int64) * k
    start[weighted] = base.size + np.arange(weighted.size, dtype=np.int64) * k
    weights = (
        np.asarray(extraction.weights[patch]).reshape(-1)
        if weighted.size
        else np.zeros(0)
    )
    flat = np.concatenate([np.asarray(base, dtype=float).reshape(-1), weights])
    pos_r = start[r[entry] // out_dim] + slot_r
    pos_c = start[c[entry] // out_dim] + slot_c
    return (np.asarray(v), inverse, flat, entry, pos_r, pos_c, inverse_out, rows, cols)


#: Most triplet entries held for one call of :func:`_weighted_triplets_of_patches`.
TRIPLET_CHUNK = 1 << 23


def _at(slope: Any, index: Any) -> Any:
    """``slope[index]``, on the host when ``slope`` is a numpy array."""
    if isinstance(slope, np.ndarray):
        return slope[np.asarray(index)]
    return slope[scimba.xp.asarray(index)]


def _flush_weighted(batched: list, values: list, slope: Any) -> None:
    """The values of the patches ``batched`` holds, in one call, then emptied."""
    if batched:
        done = _weighted_triplets_of_patches(
            [t for _, t, _ in batched], [n for _, _, n in batched], slope
        )
        for (place, _, _), (v, _, _) in zip(batched, done):
            values[place] = scimba.xp.asarray(v)
        batched.clear()


def _weighted_triplets_of_patches(terms: list, sizes: list, slope: Any) -> list:
    """Each patch's triplets ``E_p^T A_p E_p`` times the column slopes, concrete."""
    n_mid = np.cumsum([0] + list(sizes))
    n_flat = np.cumsum([0] + [t[2].size for t in terms])
    n_out = np.cumsum([0] + [t[7].size for t in terms])

    def joined(i, offsets=None):
        parts = [
            t[i] if offsets is None else t[i] + offsets[p] for p, t in enumerate(terms)
        ]
        return np.concatenate(parts) if parts else np.zeros(0)

    v = joined(0)
    inverse = joined(1, n_mid)
    flat, entry = joined(2), joined(3, n_mid)
    pos_r, pos_c = joined(4, n_flat), joined(5, n_flat)
    inverse_out, cols = joined(6, n_out), joined(8)
    size_mid, size_out = bucket(int(n_mid[-1]) + 1), bucket(int(n_out[-1]) + 1)
    size_terms = bucket(entry.size)

    def padded(a, size, fill):
        out = np.full(size, fill, dtype=np.asarray(a).dtype)
        out[: np.size(a)] = a
        return out

    out = np.asarray(
        _weighted_patch_kernel(
            padded(v, bucket(v.size), 0.0),
            padded(inverse, bucket(v.size), int(n_mid[-1])),
            padded(flat, bucket(flat.size + 1), 0.0),
            padded(entry, size_terms, 0),
            padded(pos_r, size_terms, 0),
            padded(pos_c, size_terms, 0),
            padded(inverse_out, size_terms, int(n_out[-1])),
            slope,
            padded(cols, size_out, 0),
            size_mid,
            size_out,
        )
    )
    return [(out[n_out[p] : n_out[p + 1]], t[7], t[8]) for p, t in enumerate(terms)]


@functools.partial(scimba.jit, static_argnames=("size_mid", "size_out"))
def _weighted_patch_kernel(
    v, inverse, flat, entry, pos_r, pos_c, inverse_out, slope, cols,
    size_mid, size_out,
):  # fmt: skip
    """The values of :func:`_weighted_triplets_of_patches` (padded arrays)."""
    xp = scimba.xp
    distinct = scimba.at(xp.zeros((size_mid,), dtype=v.dtype))[inverse].add(v)
    terms = distinct[entry] * flat[pos_r] * flat[pos_c]
    out = scimba.at(xp.zeros((size_out,), dtype=v.dtype))[inverse_out].add(terms)
    return out * slope[cols]


def add_face_rows(
    faces: Any, stacks: list, coupling: list, parts: list, with_blocks: bool
) -> tuple:
    """Add the interface rows of ``faces.flux`` to the patches' local parts.

    ``faces`` holds ``traces``, ``group_members``, ``face_groups``,
    ``shared_pde`` and ``flux`` (a container, or one space's view of it);
    ``stacks[g]`` is ``(stacked, example)``; ``coupling[g]`` and ``parts[g]``
    are ``(n_members,) + dofsl.shape`` (the lifted local DOFs and the local
    rows). ``parts`` is updated in place.

    Args:
        faces: What reads the faces.
        stacks: Per group, its stacked patches and a representative.
        coupling: Per group, the patches' lifted local DOFs.
        parts: Per group, the patches' local rows.
        with_blocks: Also differentiate the rows: the face blocks.

    Returns:
        Per face group ``(ll, lr, rl, rr, slots_l, slots_r, cells_l, cells_r)``,
        or ``()`` without ``with_blocks``.
    """
    from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (  # noqa: E501
        BlockStructuredFEscheme,
    )

    out = []
    for (left, right), rows in faces.face_groups:
        if with_blocks:
            group, (rows_l, rows_r) = (
                BlockStructuredFEscheme._face_group_blocks_and_rows(
                    faces, stacks, left, right, rows, coupling
                )
            )
            out.append(group)
            slots_l, slots_r, cells_l, cells_r = group[4:]
        else:
            rows_l, rows_r, slots_l, slots_r, cells_l, cells_r = (
                BlockStructuredFEscheme._face_group_rows(
                    faces, stacks, left, right, rows, coupling
                )
            )
        sides = ((left, rows_l, slots_l, cells_l), (right, rows_r, slots_r, cells_r))
        for g, r, slots, cells in sides:
            parts[g] = BlockStructuredFEscheme._scatter(
                stacks[g][1], parts[g], slots, cells, r
            )
    return tuple(out)


def add_face_products(
    faces: Any, stacks: list, face_blocks: tuple, x: list, parts: list
) -> None:
    """Add the face blocks' product with ``x`` (per group, local) to ``parts``.

    Args:
        faces: What reads the faces (its ``face_groups``).
        stacks: Per group, its stacked patches and a representative.
        face_blocks: What :func:`add_face_rows` returned (or projected ones).
        x: Per group, the direction's lifted local DOFs.
        parts: Per group, the local rows, updated in place.
    """
    from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (  # noqa: E501
        BlockStructuredFEscheme as Fe,
    )

    for ((left, right), _), group in zip(faces.face_groups, face_blocks):
        ll, lr, rl, rr, slots_l, slots_r, cells_l, cells_r = group
        example_l, example_r = stacks[left][1], stacks[right][1]
        theta_l = scimba.vmap(lambda s, c: Fe._cell_dofs(example_l, x[left][s], c))(
            slots_l, cells_l
        )
        theta_r = scimba.vmap(lambda s, c: Fe._cell_dofs(example_r, x[right][s], c))(
            slots_r, cells_r
        )
        xp = scimba.xp
        rows_l = xp.einsum("fiajb,fjb->fia", ll, theta_l) + xp.einsum(
            "fiajb,fjb->fia", lr, theta_r
        )
        rows_r = xp.einsum("fiajb,fjb->fia", rl, theta_l) + xp.einsum(
            "fiajb,fjb->fia", rr, theta_r
        )
        parts[left] = Fe._scatter(example_l, parts[left], slots_l, cells_l, rows_l)
        parts[right] = Fe._scatter(example_r, parts[right], slots_r, cells_r, rows_r)


def stacked_row_tables(extraction: ExtractionOperator) -> tuple:
    """Every patch's rows of ``E_p`` laid end to end, ``k`` entries each.

    Args:
        extraction: The extraction.

    Returns:
        ``(cols (sum n_p, k) numpy, weights (sum n_p, k), starts (n_patches,))``.
    """
    tables, weights = [], []
    for patch in range(extraction.n_patches):
        table, weight = extraction.row_table(patch)
        tables.append(np.asarray(table))
        weights.append(weight)
    k = max(t.shape[1] for t in tables)
    xp = np if is_concrete(*weights) else scimba.xp  # set-up: on the host
    cols = np.concatenate([np.pad(t, ((0, 0), (0, k - t.shape[1]))) for t in tables])
    weights = xp.concatenate(
        [xp.pad(xp.asarray(w), ((0, 0), (0, k - w.shape[1]))) for w in weights]
    )
    starts = np.cumsum([0] + [t.shape[0] for t in tables])[:-1]
    return cols, weights, starts


def extracted_triplets(values: Any, rows: tuple, cols: tuple) -> tuple:
    """``E_r^T V E_c``: local triplets carried to a global numbering.

    ``rows = (nodes, components, tables, out_dim, offset)``: the local entries'
    nodes in the stacked numbering of :func:`stacked_row_tables`, their
    components, the tables it returned, the components per node and the
    global offset of the space; ``cols`` likewise.

    Args:
        values: ``(m,)``.
        rows: The rows' side.
        cols: The columns' side.

    Returns:
        ``(values, rows, cols)``, ``m k_r k_c`` triplets, duplicates allowed.
    """
    (n_r, a_r, (t_r, w_r, _), o_r, s_r) = rows
    (n_c, a_c, (t_c, w_c, _), o_c, s_c) = cols
    # concrete: on the host (eager, one program per operation and shape)
    xp = np if is_concrete(values, w_r, w_c) else scimba.xp
    v = (
        xp.asarray(values)[:, None, None]
        * xp.asarray(w_r)[xp.asarray(n_r)][:, :, None]
        * xp.asarray(w_c)[xp.asarray(n_c)][:, None, :]
    )
    g_r = s_r + t_r[n_r] * o_r + a_r[:, None]
    g_c = s_c + t_c[n_c] * o_c + a_c[:, None]
    shape = v.shape
    return (
        v.reshape(-1),
        np.broadcast_to(g_r[:, :, None], shape).reshape(-1),
        np.broadcast_to(g_c[:, None, :], shape).reshape(-1),
    )


def face_triplets(faces: Any, stacks: list, face_blocks: tuple, sides: tuple) -> tuple:
    """The face blocks as global triplets (:func:`extracted_triplets`).

    Args:
        faces: What reads the faces (``face_groups``, ``group_members``).
        stacks: Per group, its stacked patches and a representative.
        face_blocks: Per face group, the blocks.
        sides: ``(tables, out_dim, offset)`` of the space.

    Returns:
        ``(values, rows, cols)``.
    """
    from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (  # noqa: E501
        BlockStructuredFEscheme as Fe,
    )

    tables, out_dim, offset = sides
    starts = tables[2]
    values, rows, cols = [], [], []
    for ((left, right), _), group in zip(faces.face_groups, face_blocks):
        *blocks, slots_l, slots_r, cells_l, cells_r = group
        local = []
        for g, slots, cells in ((left, slots_l, cells_l), (right, slots_r, cells_r)):
            members = np.asarray(faces.group_members[g])
            patches = members[np.asarray(slots)]
            dofs = np.stack(
                [Fe._cell_dof_indices(stacks[g][1], int(c)) for c in np.asarray(cells)]
            )
            local.append((starts[patches][:, None] + dofs // out_dim, dofs % out_dim))
        for block, (i, j) in zip(blocks, ((0, 0), (0, 1), (1, 0), (1, 1))):
            n_f, n_r, n_c = block.shape[0], local[i][0].shape[1], local[j][0].shape[1]
            shape = (n_f, n_r, n_c)
            pick_r = [
                np.broadcast_to(a[:, :, None], shape).reshape(-1) for a in local[i]
            ]
            pick_c = [
                np.broadcast_to(a[:, None, :], shape).reshape(-1) for a in local[j]
            ]
            v, r, c = extracted_triplets(
                block.reshape(-1),
                (*pick_r, tables, out_dim, offset),
                (*pick_c, tables, out_dim, offset),
            )
            values.append(v)
            rows.append(r)
            cols.append(c)
    if not values:
        empty = np.zeros(0, dtype=np.int64)
        return np.zeros(0), empty, empty
    xp = np if all(isinstance(v, np.ndarray) for v in values) else scimba.xp
    return xp.concatenate(values), np.concatenate(rows), np.concatenate(cols)


def project_face_blocks(face_blocks: tuple, sides: tuple) -> tuple:
    """``P_l^T F P_r`` per face, on the parents of its two fine cells.

    Args:
        face_blocks: The fine face blocks, per face group.
        sides: Per face group ``(P_l, P_r, parents_l, parents_r)``: the local
            prolongations of the faces' fine cells, ``(n_f, out_dim, k, k)``,
            and their coarse cells.

    Returns:
        The coarse face blocks (one per fine face, on the parent cells).
    """
    out = []
    for group, (p_l, p_r, parents_l, parents_r) in zip(face_blocks, sides):
        ll, lr, rl, rr, slots_l, slots_r, _, _ = group
        xp = scimba.xp

        def project(block, p_row, p_col):
            return xp.einsum("faiI,fiajb,fbjJ->fIaJb", p_row, block, p_col)

        out.append(
            (
                project(ll, p_l, p_l),
                project(lr, p_l, p_r),
                project(rl, p_r, p_l),
                project(rr, p_r, p_r),
                slots_l,
                slots_r,
                xp.asarray(parents_l),
                xp.asarray(parents_r),
            )
        )
    return tuple(out)


def _face_prolongations(fine: Any, face_blocks: tuple, prolongations: list) -> tuple:
    """Per face group, its faces' cell prolongations and parent cells."""
    local, parents = [], []
    for ((left, right), _), group in zip(fine.face_groups, face_blocks):
        sides = []
        for g, slots, cells in ((left, *group[4::2]), (right, *group[5::2])):
            patches = np.asarray(fine.group_members[g])[np.asarray(slots)]
            cells = np.asarray(cells)
            p_local = np.stack(
                [np.asarray(prolongations[q][0][c]) for q, c in zip(patches, cells)]
            )
            parent = tuple(
                int(np.asarray(prolongations[q][1])[c]) for q, c in zip(patches, cells)
            )
            sides.append((scimba.xp.asarray(p_local), parent))
        local.append((sides[0][0], sides[1][0]))
        parents.append((sides[0][1], sides[1][1]))
    return tuple(local), tuple(parents)


class ConformingFaceProjector(ConformingProjector):
    """:class:`ConformingProjector` and the face blocks of an interface flux.

    Args:
        members: As :class:`ConformingProjector`.
        coarse_zeros: As :class:`ConformingProjector`.
        sources: As :class:`ConformingProjector`.
        local: Per face group, the faces' local prolongations ``(P_l, P_r)``.
        parents: Per face group, the faces' coarse cells (integers).
    """

    local: Any = None

    def __init__(
        self,
        members: list,
        coarse_zeros: Any,
        sources: Any,
        local: tuple,
        parents: tuple,
    ):
        super().__init__(members, coarse_zeros, sources)
        self.local = local
        self.parents = parents

    def __call__(self, fine_blocks: tuple) -> tuple:
        """The coarse ``(flat, blocks_per_group, face_blocks)``."""
        zeros, per_group = super().__call__(fine_blocks[:2])
        sides = [(*p, *c) for p, c in zip(self.local, self.parents)]
        return zeros, per_group, project_face_blocks(fine_blocks[2], sides)


def _lifted_patch(scheme: Any, dofs: scimba.xp.ndarray) -> Any:
    """A patch reading its Dirichlet data from DOFs the container already lifted."""
    seen = copy.copy(scheme)
    seen.given_dirichlet_dofs = dofs
    return seen


class _GroupDirichlet:
    """One patch group's Dirichlet rows, the same for every member (numpy).

    Args:
        names: The Dirichlet conditions, in the model's order.
        local: Per condition, the patch's constrained DOFs (all of them; the
            rows an extraction leaves out are dropped afterwards).
        scale_slots: Per condition, its slot in the patch's ``boundary_scale``.
        classes: ``None`` (the variables take their data condition by
            condition), or per datum structure ``(names, pair_owner,
            pair_row, pair_of_row, slot_of_row)``: the (condition, point)
            pairs whose jets are taken, the row of the group each pair reads
            its point from, and per row of the class (conditions in order)
            its pair and slot.
        order: The permutation from the classes' rows back to the group's
            (``None``: the identity).
    """

    def __init__(
        self,
        names: tuple,
        local: tuple,
        scale_slots: tuple,
        classes: tuple | None,
        order: np.ndarray | None,
    ):
        self.names = names
        self.local = local
        self.scale_slots = scale_slots
        self.classes = classes
        self.order = order

    @property
    def n_rows(self) -> int:
        """The rows of one member."""
        return int(sum(np.asarray(rows).shape[0] for rows in self.local))

    @classmethod
    def build(cls, scheme: Any) -> "_GroupDirichlet":
        """The rows of a group from its representative patch (seen with its model).

        Args:
            scheme: The representative.

        Returns:
            The group's rows.
        """
        names = tuple(
            name
            for name, condition in scheme.pde.boundary_conditions.items()
            if isinstance(condition, Dirichlet)
        )
        local = tuple(np.asarray(scheme._boundary_nodes(name)[0]) for name in names)
        scale_slots = tuple(scheme.boundary_scale.names.index(name) for name in names)
        variables = scheme.variables
        keys_of = getattr(variables, "dirichlet_point_keys", None)
        layout = [None if keys_of is None else keys_of(rows) for rows in local]
        if not names or any(entry is None for entry in layout):
            return cls(names, local, scale_slots, None, None)
        offsets = np.cumsum([0] + [rows.shape[0] for rows in local])
        # Conditions whose datum has the same structure share one vmap.
        structures: dict = {}
        for position, name in enumerate(names):
            condition = scheme.pde.boundary_conditions[name]
            leaves, treedef = scimba.tree_util.tree_flatten(condition)
            key = (treedef, tuple(scimba.xp.shape(leaf) for leaf in leaves))
            structures.setdefault(key, []).append(position)
        classes, order = [], []
        for positions in structures.values():
            owner, key, slot, row = [], [], [], []
            for slot_in_class, position in enumerate(positions):
                keys, slots = layout[position]
                n = np.asarray(keys).shape[0]
                owner.append(np.full(n, slot_in_class, dtype=np.int64))
                key.append(np.asarray(keys, dtype=np.int64))
                slot.append(np.asarray(slots, dtype=np.int64))
                row.append(offsets[position] + np.arange(n))
            owner, key = np.concatenate(owner), np.concatenate(key)
            slot, row = np.concatenate(slot), np.concatenate(row)
            # One pair per (condition, point): a corner read by two sides of
            # the same datum is still two pairs (their data may differ).
            pairs = np.stack([owner, key], axis=1)
            _, first, inverse = np.unique(
                pairs, axis=0, return_index=True, return_inverse=True
            )
            classes.append(
                (
                    tuple(names[p] for p in positions),
                    owner[first],
                    row[first],
                    inverse.reshape(-1),
                    slot,
                )
            )
            order.append(row)
        order = np.argsort(np.concatenate(order), kind="stable")
        if np.array_equal(order, np.arange(order.size)):
            order = None
        return cls(names, local, scale_slots, tuple(classes), order)


def _member_dirichlet_values(scheme: Any, entry: _GroupDirichlet) -> Any:
    """One patch's Dirichlet data, every condition, rows as in ``entry``."""
    xp = scimba.xp
    variables = scheme.variables
    conditions = scheme.pde.boundary_conditions
    nodes = [scheme._boundary_nodes(name) for name in entry.names]
    if entry.classes is None:
        parts = [
            variables.dirichlet_values(
                conditions[name].value, positions, indices=np.asarray(local)
            )
            for name, (local, positions) in zip(entry.names, nodes)
        ]
        return parts[0] if len(parts) == 1 else xp.concatenate(parts)
    coordinates = [
        variables.dirichlet_point_coordinates(positions, np.asarray(local))
        for local, positions in nodes
    ]
    coordinates = (
        coordinates[0] if len(coordinates) == 1 else xp.concatenate(coordinates)
    )
    parts = []
    for names, pair_owner, pair_row, pair_of_row, slot_of_row in entry.classes:
        points = coordinates[pair_row]
        if len(names) == 1:
            value = conditions[names[0]].value
            jets = scimba.vmap(
                lambda x, _v=value: variables.dirichlet_point_jets(_v, x)
            )(points)
        else:
            owners = stack_pytrees(*[conditions[name] for name in names])

            def one(slot, x, _owners=owners):
                return variables.dirichlet_point_jets(_select(_owners, slot).value, x)

            jets = scimba.vmap(one)(xp.asarray(pair_owner), points)
        parts.append(jets[pair_of_row, slot_of_row])
    values = parts[0] if len(parts) == 1 else xp.concatenate(parts)
    return values if entry.order is None else values[entry.order]


#: Entries of an extraction row below this fraction of the row's largest are
#: rounding, not a read of the DOF.
_ROUNDING_FILL = 1e-9


class _DirichletPlan:
    """Every Dirichlet row of a container, topology only (numpy).

    The rows are in the order the sites were defined (patch, condition, DOF):
    the lifting rewrites a node site after site, the last held one wins.

    Args:
        groups: One :class:`_GroupDirichlet` per patch group.
        nodes: Per row, its global node.
        source: Per row, where it reads its data among the groups' members'
            rows (flattened, groups concatenated).
        scale_source: Per row, its scale among the groups' members' scales.
        factor: Per row, the factor of its datum (``None``: all +1).
        scaled: ``None`` or ``(rows, patches, slots, positions)``: the rows
            whose factor is ``1 / w``, ``w`` read from the extraction's
            weights of ``scaled_patches[patches]``.
        scaled_patches: The patches those weights belong to.
        partners: The rows sharing a node, by multiplicity
            (:func:`_later_rows`).
    """

    def __init__(
        self,
        groups: tuple,
        nodes: np.ndarray,
        source: np.ndarray,
        scale_source: np.ndarray,
        factor: np.ndarray | None,
        scaled: tuple | None,
        scaled_patches: tuple,
        partners: np.ndarray,
    ):
        self.groups = groups
        self.nodes = nodes
        self.source = source
        self.scale_source = scale_source
        self.factor = factor
        self.scaled = scaled
        self.scaled_patches = scaled_patches
        self.partners = partners

    @classmethod
    def build(cls, container: Any) -> "_DirichletPlan | None":
        """The plan of a container.

        Args:
            container: The container (its schemes, groups and extraction).

        Returns:
            The plan, or ``None`` without a Dirichlet row.
        """
        shared = container.shared_pde
        groups = tuple(
            _GroupDirichlet.build(_with_pde(container.schemes[members[0]], shared))
            for members in container.group_members
        )
        row_base, scale_base = [], []
        rows_total = scales_total = 0
        for entry, members in zip(groups, container.group_members):
            row_base.append(rows_total)
            scale_base.append(scales_total)
            rows_total += len(members) * entry.n_rows
            scales_total += len(members) * len(entry.names)
        nodes, source, scale_source, factors = [], [], [], []
        scaled_rows, scaled_patch, scaled_slot, scaled_position = [], [], [], []
        any_factor, n = False, 0
        for patch in range(len(container.schemes)):
            group = container.group_of_patch[patch]
            entry, members = groups[group], container.group_members[group]
            member = members.index(patch)
            offset = 0
            for position, local in enumerate(entry.local):
                kept, index, factor, scaled = container._local_rows(patch, local)
                taken = np.flatnonzero(kept)
                nodes.append(np.asarray(index, dtype=np.int64))
                source.append(row_base[group] + member * entry.n_rows + offset + taken)
                scale_source.append(
                    np.full(
                        taken.size,
                        scale_base[group] + member * len(entry.names) + position,
                        dtype=np.int64,
                    )
                )
                any_factor = any_factor or factor is not None
                factors.append(
                    np.ones(taken.size) if factor is None else np.asarray(factor)
                )
                if scaled is not None:
                    rows, slot, pos = scaled
                    scaled_rows.append(n + rows)
                    scaled_patch.append(np.full(rows.size, patch, dtype=np.int64))
                    scaled_slot.append(slot)
                    scaled_position.append(pos)
                offset += np.asarray(local).shape[0]
                n += taken.size
        if n == 0:
            return None
        nodes = np.concatenate(nodes)
        scaled, scaled_patches = None, ()
        if scaled_rows:
            patches = np.concatenate(scaled_patch)
            scaled_patches, inverse = np.unique(patches, return_inverse=True)
            scaled = (
                np.concatenate(scaled_rows),
                inverse.reshape(-1),
                np.concatenate(scaled_slot),
                np.concatenate(scaled_position),
            )
            scaled_patches = tuple(int(p) for p in scaled_patches)
        return cls(
            groups,
            nodes,
            np.concatenate(source),
            np.concatenate(scale_source),
            np.concatenate(factors) if any_factor else None,
            scaled,
            scaled_patches,
            _later_rows(nodes),
        )


def _dirichlet_projection(container: Any) -> tuple | None:
    """The held global DOFs as a linear map of every Dirichlet row's datum."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    plan = container._dirichlet_plan()
    if plan is None:
        return None
    groups, nodes = plan.groups, plan.nodes
    row_base, total = [], 0
    for entry, members in zip(groups, container.group_members):
        row_base.append(total)
        total += len(members) * entry.n_rows
    extraction = container.extraction
    equations, sources, any_collocation = [], [], False
    for patch, scheme in enumerate(container.schemes):
        group = container.group_of_patch[patch]
        entry, members = groups[group], container.group_members[group]
        member = members.index(patch)
        variables = scheme.variables
        collocate = getattr(variables, "dirichlet_collocation", None)
        matrix = None
        offset = 0
        for name, local in zip(entry.names, entry.local):
            local = np.asarray(local)
            base = row_base[group] + member * entry.n_rows + offset
            offset += local.shape[0]
            scale = float(np.asarray(scheme.boundary_scale[name]))
            if scale == 0.0 or local.size == 0:
                continue
            values = None if collocate is None else collocate(local)
            if values is not None:
                any_collocation = True
            elif scale != 1.0:
                continue
            if scale != 1.0:
                raise NotImplementedError(
                    f"boundary_scale {scale} on the Dirichlet condition {name!r} "
                    f"of patch {patch}: the collocated Dirichlet data hold a "
                    "site entirely or not at all."
                )
            if matrix is None:
                matrix = extraction.patch_matrix(patch)
            rows = matrix[local] if values is None else sp.csr_matrix(values) @ matrix
            equations.append(sp.csr_matrix(rows))
            sources.append(base + np.arange(local.size))
    if not any_collocation:
        return None
    system = sp.vstack(equations).tocsr()
    sources = np.concatenate(sources)
    # rounding-level fill reads nothing (as in `_check_redundant`)
    scale = np.repeat(abs(system).max(axis=1).toarray().ravel(), np.diff(system.indptr))
    system.data[np.abs(system.data) <= _ROUNDING_FILL * scale] = 0.0
    system.eliminate_zeros()
    held = np.unique(nodes)
    read = np.unique(system.indices)
    free = np.setdiff1d(read, held)
    if free.size:
        raise NotImplementedError(
            f"the trace of a Dirichlet side reads global DOFs no Dirichlet site "
            f"holds (e.g. {int(free[0])}): the datum cannot be collocated."
        )
    columns = system[:, read].tocsc()
    n_blocks, label = connected_components(
        (columns.T @ columns).astype(bool), directed=False
    )
    row_label = label[np.asarray(abs(columns).argmax(axis=1)).ravel()]
    position_of = np.full(int(extraction.n_global), -1, dtype=np.int64)
    position_of[read] = np.arange(read.size)
    blocks = []
    for block in range(n_blocks):
        cols = np.flatnonzero(label == block)
        eqs = np.flatnonzero(row_label == block)
        dense = columns[eqs][:, cols].toarray()
        sv = np.linalg.svd(dense, compute_uv=False)
        if sv[-1] <= 1e-10 * sv[0] or dense.shape[0] < dense.shape[1]:
            raise ValueError(
                f"the collocation of the Dirichlet data does not determine "
                f"{cols.size} held DOFs (singular values {sv[0]:.2e} to "
                f"{sv[-1]:.2e})."
            )
        inverse = np.linalg.pinv(dense)
        local_of = np.full(read.size, -1, dtype=np.int64)
        local_of[cols] = np.arange(cols.size)
        plan_rows = np.flatnonzero(local_of[np.maximum(position_of[nodes], 0)] >= 0)
        plan_rows = plan_rows[position_of[nodes[plan_rows]] >= 0]
        blocks.append(
            (
                sources[eqs],
                inverse,
                plan_rows,
                local_of[position_of[nodes[plan_rows]]],
            )
        )
    return tuple(blocks)


def _later_rows(nodes: np.ndarray) -> tuple:
    """The rows sharing a node, grouped by how many share it."""
    n = nodes.shape[0]
    if n == 0:
        return ()
    order = np.argsort(nodes, kind="stable")  # increasing rows within a node
    sorted_nodes = nodes[order]
    starts = np.flatnonzero(np.r_[True, sorted_nodes[1:] != sorted_nodes[:-1]])
    lengths = np.diff(np.r_[starts, n])
    classes = []
    for m in np.unique(lengths):
        if m < 2:
            continue
        first = starts[lengths == m]
        classes.append((int(m), order[first[:, None] + np.arange(m)]))
    return tuple(classes)


class ConformingBlockStructuredFEscheme(BlockStructuredScheme):
    """CG-FEM on patches that share their interface DOFs.

    Nodal spaces (Lagrange) share their interface nodes; vector elements (RT,
    Nédélec, one structured face or edge map per patch) share their interface
    moments, each patch reading them with a sign (``patch_signs``).

    Args:
        block_mesh: The patches and their macro-mesh adjacency.
        schemes: One :class:`EllipticFEschemeMonoSpace` per patch, in patch order,
            with boundary conditions on :func:`physical_boundary_sides` only.
        order: The Q_k degree, one or one per patch; ``None`` reads ``nb_basis``.
            Nodal spaces only: a vector element's numbering reads its spaces.
        extraction: The patch-to-global map ``c_p = E_p g``
            (:class:`~...basis.extraction.ExtractionOperator`, e.g. a C^1 one
            from ``basis.continuity``); ``None`` builds the block DOF table of
            the space (a signed permutation). On product patches (a section
            times Fourier modes or a 1D factor, ``tensor_mesh`` of a block
            mesh), the section's operator times the factor's
            (``E.kron(n_modes)``, ``E.kron(F)``).
        groups: The patch groups, when another container decides them (a
            multi-space container's space containers); ``None`` sorts them.
        flux: Interface terms on top of the gluing (a ``TangentialSIPGFlux``
            on a divergence-conforming velocity), or ``None``. Its face blocks
            join the element blocks: ``(flat, blocks_per_group, face_blocks)``.

    Attributes:
        extraction: The :class:`~...basis.extraction.ExtractionOperator`
            (on product patches, its explicit rows, which the setup paths and
            the solvers read).
        apply_extraction: The operator the residual and the operator products
            apply: ``extraction``, or the product as given (``kron``, no
            product table).
        dof_table: The :class:`~...basis.dof_map.BlockDofTable` (global
            numbering), ``None`` when the extraction has weighted rows.
        n_nodes_global: Number of nodes after fusion.
        out_dim: Components per node, the second dimension of ``dofsl``.

    Raises:
        ValueError: If a patch carries a broken space, the patches mix nodal
            and vector elements or disagree on ``out_dim``, an interface is
            non-conforming, or a given extraction does not match the patches.
    """

    #: Strong gluing: no interface face term.
    _glues_weakly = False

    #: The Dirichlet rows' topology, handed to the containers a flatten rebuilds.
    _scimba_static_caches = ("_scimba_dirichlet_plan",)

    def __init__(
        self,
        block_mesh: Any,
        schemes: Any,
        order: Any | None = None,
        extraction: ExtractionOperator | None = None,
        groups: tuple | None = None,
        flux: Any = None,
    ):
        schemes = list(schemes)
        super().__init__(block_mesh, schemes, flux=flux, groups=groups)

        for patch, scheme in enumerate(self.schemes):
            # A space whose cells share DOFs carries a `connectivity`.
            if not hasattr(scheme.variables, "connectivity"):
                raise ValueError(
                    f"patch {patch} carries a BROKEN space ("
                    f"{type(scheme.variables).__name__}): its cells own their "
                    "DOFs privately, so there is nothing to share with a "
                    "neighbouring patch and a C0 numbering means nothing. A "
                    "discontinuous space is glued by its flux -- use "
                    "BlockStructuredDGscheme."
                )

        product = None
        if extraction is not None and extraction.is_product:
            # Applied as given (the section's tables on rows of the factor's
            # coefficients); its explicit rows serve the setup paths.
            product = extraction
            if product.masters is None:
                product = product.with_left_inverse()
            extraction = extraction.expanded()
        self._product = product
        if extraction is not None:
            table = self._given_extraction(extraction)
        elif self._is_vector_element(self.schemes):
            table = BlockStructuredVectorDofMap(
                block_mesh, [scheme.variables for scheme in self.schemes]
            ).build()
        else:
            table = self._nodal_table(block_mesh, order)

        if extraction is not None and extraction.masters is None:
            # No determining set (vertex frames with betas): a left inverse by
            # small solves reads the global DOFs back (gather_global, MG).
            extraction = extraction.with_left_inverse()

        out_dims = {int(s.variables.dofsl.shape[1]) for s in self.schemes}
        if len(out_dims) > 1:
            raise ValueError(
                f"the patches carry different numbers of components per node "
                f"({sorted(out_dims)}). Sharing a DOF between two patches means "
                "they agree on what it holds."
            )
        self.out_dim = out_dims.pop()
        self.dof_table = table
        # Integer tables in the aux_data; weights (if any) are children. A
        # block table is a signed permutation: the gathers of the table itself.
        self.extraction = (
            extraction
            if extraction is not None
            else ExtractionOperator.from_block_table(table)
        )
        self.n_nodes_global = int(self.extraction.n_global)
        self._boundary_node_indices = self._constrained_nodes()
        self._dirichlet_plan()
        # Integer tables in the aux_data, the pseudo-inverses children.
        projection = _dirichlet_projection(self) or ()
        self._dirichlet_projection_index = tuple(
            (sources, rows, positions) for sources, _, rows, positions in projection
        )
        self._dirichlet_projection_matrices = tuple(
            scimba.xp.asarray(matrix) for _, matrix, _, _ in projection
        )
        self._nonlocal = self._global_nonlocal_operators()
        #: When set (``pin_operator``), the blocks of a block linearisation
        #: (what :meth:`linearisation_blocks_and_residual` returns) for an
        #: operator fixed across solves: a solve then assembles the residual
        #: only (:meth:`_stored_or`).
        self.stored_blocks = None
        #: With :attr:`stored_blocks`, ``F(0)`` of the problem without its
        #: source (the conditions): ``F(u) = F(0) + J u - source_rhs``, no
        #: assembly at all.
        self.stored_residual = None
        #: A source given as its load vector ``b`` (global, the constrained
        #: rows zero), subtracted from the residual: a source in the space's
        #: own functions, ``b = E^T M c``.
        self.source_rhs = None

    def _given_extraction(self, extraction: ExtractionOperator) -> Any:
        """Check a given extraction; its block table if it is a permutation."""
        if extraction.n_patches != len(self.schemes):
            raise ValueError(
                f"the extraction has {extraction.n_patches} patches, the container "
                f"{len(self.schemes)}."
            )
        for patch, scheme in enumerate(self.schemes):
            expected = int(scheme.variables.n_nodes_total)
            if extraction.sizes[patch] != expected:
                raise ValueError(
                    f"patch {patch} has {expected} DOFs, the extraction maps "
                    f"{extraction.sizes[patch]} for it."
                )
        return extraction.block_table() if extraction.is_permutation else None

    def _permutation_only(self, what: str) -> None:
        """Refuse a path that reads the block tables when ``E`` has weighted rows."""
        if not self.extraction.is_permutation:
            raise NotImplementedError(
                f"{what}: one global DOF per local DOF (a block DOF table) does "
                "not exist for a weighted extraction (C^1 gluing, vertex "
                "frames), where a local DOF is a combination of several global "
                "ones. Read the rows of E instead: "
                "`extraction.patch_matrix(p)` (scipy), `extraction.row_table(p)` "
                "(columns and weights), `extraction.apply` / `transpose_apply`; "
                "`owner` gives the masters when E has them (plan "
                "notes/gk_multipatch_plan.md, S6)."
            )

    @property
    def extraction(self) -> ExtractionOperator:
        """The patch-to-global map ``c_p = E_p g``.

        Returns:
            The :class:`~...basis.extraction.ExtractionOperator`.
        """
        held = self._extraction
        return held.value if isinstance(held, StaticRef) else held

    @extraction.setter
    def extraction(self, operator: ExtractionOperator) -> None:
        """Hold ``E``: boxed whole in the aux_data when it has no weight (see NOTES).

        Args:
            operator: The extraction.
        """
        self._extraction = StaticRef(operator) if operator.weights is None else operator

    def with_geometry(
        self, extraction: ExtractionOperator | None = None, mappings: Any = None
    ) -> "ConformingBlockStructuredFEscheme":
        """The same container on another geometry of the same topology.

        For a geometry that is differentiated or batched (plan 3.2, Q5): the
        weights of ``E`` (``extraction``, e.g. ``E.with_weights(...)`` or a
        :class:`~...basis.traced_continuity.TracedContinuityExtraction`'s
        result) and the patch maps (``mappings``, per patch ``None``, an
        array of coefficients as the macro-mesh's
        ``mappings[p].coefficients``, or a map of the macro-mesh map's
        structure, e.g. a ``FunctionQuadMapping`` with other parameters)
        are values, possibly traced; everything else (tables, masters,
        cells, quadrature) is this container's. Every occurrence of an old
        array of the macro-mesh maps in the pytree is replaced (the patch
        meshes and the macro-mesh share them). The container must not pre-compute its
        geometry: build it with ``storage=False`` on the block mesh and
        ``assembly="general"`` on the patches (a stored Jacobian or a
        sum-factorisation plan would keep the reference geometry), and its
        Dirichlet data must not depend on the geometry (homogeneous data).

        Args:
            extraction: The new ``E`` (same topology), or ``None``.
            mappings: Per patch the new map coefficients, a new map, or ``None``.

        Returns:
            The container.

        Raises:
            NotImplementedError: For a product extraction (``kron``).
            ValueError: If a new map's structure is not the reference's.
        """
        if getattr(self, "_product", None) is not None:
            raise NotImplementedError(
                "with_geometry on a product extraction: replace the section's "
                "E and kron it again."
            )
        out = copy.copy(self)
        if extraction is not None:
            out.extraction = extraction
        if mappings is None:
            return out
        macro = self.block_mesh.macro
        substitute = {}
        for patch, coefficients in enumerate(mappings):
            if coefficients is None:
                continue
            if not scimba.is_array(coefficients) and not isinstance(
                coefficients, np.ndarray
            ):
                # a map of the reference's structure: its leaves replace the
                # reference map's, one by one
                old_leaves = scimba.tree_leaves(macro.mappings[patch])
                new_leaves = scimba.tree_leaves(coefficients)
                if len(old_leaves) != len(new_leaves):
                    raise ValueError(
                        f"patch {patch}: the new map has {len(new_leaves)} "
                        f"leaves, the reference's {len(old_leaves)}."
                    )
                for o, n in zip(old_leaves, new_leaves):
                    substitute[id(o)] = n
                continue
            old = macro.mappings[patch].coefficients
            substitute[id(old)] = scimba.xp.reshape(
                scimba.xp.asarray(coefficients), old.shape
            )
        # by identity: through the plain list of patches (the grouped form
        # flattens to stacked copies, which no old array is the identity of)
        out.schemes = list(out.schemes)
        out = scimba.tree_util.tree_map(
            lambda leaf: substitute.get(id(leaf), leaf), out
        )
        out.schemes = GroupedSchemes(out.schemes, out.group_members)
        return out

    @property
    def apply_extraction(self) -> ExtractionOperator:
        """The operator the traced paths apply: the product as given, or ``E``.

        Returns:
            The :class:`~...basis.extraction.ExtractionOperator`.
        """
        product = getattr(self, "_product", None)
        return self.extraction if product is None else product

    @property
    def patch_to_global(self) -> tuple:
        """One ``(n_p,)`` global index per patch DOF (signed permutations only).

        Returns:
            The gathers of the block table.
        """
        self._permutation_only("patch_to_global")
        return tuple(t.array for t in self.extraction.index)

    @property
    def patch_signs(self) -> tuple | None:
        """``None`` (nodal), or one ``(n_p,)`` int8 ``+-1`` per patch (permutations).

        Returns:
            The signs of the block table.
        """
        self._permutation_only("patch_signs")
        signs = self.extraction.signs
        return None if signs is None else tuple(s.array for s in signs)

    @patch_signs.setter
    def patch_signs(self, signs: Any) -> None:
        """Replace the signs of a signed permutation (rebuilds the extraction).

        Args:
            signs: ``None``, or one ``(n_p,)`` array of ``+-1`` per patch.
        """
        self._permutation_only("patch_signs")
        old = self.extraction
        self.extraction = ExtractionOperator(
            index=old.index,
            n_global=old.n_global,
            masters=old.masters,
            signs=None if signs is None else [np.asarray(s) for s in signs],
        )

    @property
    def owner(self) -> np.ndarray:
        """``(n_nodes_global,)`` concatenation index of each DOF's master.

        Without masters (a vertex frame: every derivative row carries its
        factor), the row that reads the DOF alone, ``c_l = w g_j``: the
        first such row, patch by patch (a scaled master; ``g_j = c_l / w``,
        ``w`` read off ``E``). Topology only.

        Returns:
            The masters of the extraction, or the scaled masters.

        Raises:
            NotImplementedError: If some global DOF is read by no row of one
                entry (a triangular frame, ``n >= 2``: its higher frame
                vectors are read together with the lower ones).
        """
        extraction = self.extraction
        if extraction.masters is not None:
            return extraction.masters.array
        owner = np.full(extraction.n_global, -1, dtype=np.int64)
        offset = 0
        for patch in range(extraction.n_patches):
            n_p = extraction.sizes[patch]
            sign = (
                np.ones(n_p, dtype=np.int8)
                if extraction.signs is None
                else extraction.signs[patch].array
            )
            gathers = np.flatnonzero(sign != 0)
            candidates = [(gathers, extraction.index[patch].array[gathers])]
            if extraction.rows is not None:
                m = extraction.n_weighted[patch]
                live = extraction.pattern[patch].array[:m].astype(bool)
                single = np.flatnonzero(live.sum(axis=1) == 1)
                column = extraction.cols[patch].array[:m][
                    single, np.argmax(live[single], axis=1)
                ]
                candidates.append((extraction.rows[patch].array[:m][single], column))
            for rows, cols in candidates:
                free = owner[cols] < 0
                owner[cols[free]] = offset + rows[free]
            offset += n_p
        if np.any(owner < 0):
            raise NotImplementedError(
                f"{int(np.sum(owner < 0))} global DOFs of this extraction are "
                "read by no row of one entry (a triangular frame couples the "
                "frame vectors of a vertex), so they have no owner. They are "
                "read back by `extraction.left_inverse` (small solves per "
                "vertex, `with_left_inverse`)."
            )
        return owner

    def _local_rows(self, patch: int, local: Any) -> tuple:
        """:meth:`_local_to_global` in numpy, the scaled rows' factors as references."""
        extraction = self.extraction
        local = np.asarray(local)
        index = extraction.index[patch].array[local]
        if extraction.signs is None:
            return np.ones(local.shape[0], dtype=bool), index, None, None
        sign = extraction.signs[patch].array[local]
        kept = sign != 0
        rows, slots, positions = extraction.single_entry_rows(patch)
        scaled = np.isin(local, rows) & ~kept
        if not scaled.any():
            return kept, index[kept], sign[kept].astype(float), None
        slot_of = np.full(extraction.sizes[patch], -1, dtype=np.int64)
        slot_of[rows] = np.arange(rows.size)
        which = slot_of[local[scaled]]
        slot, position = slots[which], positions[which]
        index = index.copy()
        index[scaled] = extraction.cols[patch].array[slot, position]
        kept = kept | scaled
        factor = sign.astype(float)[kept]
        return kept, index[kept], factor, (np.flatnonzero(scaled[kept]), slot, position)

    def _local_to_global(self, patch: int, local: Any) -> tuple:
        """``(kept, global indices, factors or None)`` of a patch's Dirichlet rows."""
        kept, index, factor, scaled = self._local_rows(patch, local)
        if scaled is None:
            return kept, index, factor
        rows, slot, position = scaled
        weights = self.extraction.weights[patch]
        return (
            kept,
            index,
            scimba.at(scimba.xp.asarray(factor))[rows].set(
                1.0 / weights[slot, position]
            ),
        )

    def _check_redundant(self, patch: int, local: Any, constrained: Any) -> None:
        """Refuse a weighted Dirichlet row that a constrained DOF does not carry."""
        extraction = self.extraction
        if extraction.signs is None:
            return
        local = np.asarray(local)
        kept, _, _ = self._local_to_global(patch, local)
        weighted = local[~kept]
        if weighted.size == 0:
            return
        reads = extraction.patch_matrix(patch)[weighted].tocsr()
        # Rounding-level fill of a row (``1e-14`` next to a unit weight, left
        # by the solves that built a continuity extraction when its snapping
        # to a permutation was refused) reads a DOF only to rounding: it
        # cannot carry a datum, so it is not a read. A genuine weight is O(1)
        # relative to its row.
        scale = np.repeat(
            abs(reads).max(axis=1).toarray().ravel(), np.diff(reads.indptr)
        )
        significant = np.abs(reads.data) > _ROUNDING_FILL * scale
        free = np.setdiff1d(np.unique(reads.indices[significant]), constrained)
        if free.size:
            raise NotImplementedError(
                f"patch {patch}: a Dirichlet DOF is a weighted row of the "
                "extraction that reads global DOFs no Dirichlet site constrains "
                f"(e.g. {int(free[0])}), so no single global DOF carries the "
                "datum. Refused until a case needs the affine lifting "
                "c = E g + L d (plan section 2.8, decision Q6)."
            )

    def _global_nonlocal_operators(self) -> tuple:
        """One operator per nonlocal condition, over every patch's faces."""
        model = self.pde
        operators = []
        for name, condition in model.boundary_conditions.items():
            if not isinstance(condition, NonlocalBoundaryWeakForm):
                continue
            if self._is_vector_element(self.schemes):
                raise NotImplementedError(
                    "a nonlocal boundary term on a vector element: not assembled"
                )
            parts = []
            for patch, scheme in enumerate(self.schemes):
                scale = float(np.asarray(scheme.boundary_scale[name]))
                if scale == 0.0:
                    continue
                if scale != 1.0:
                    raise NotImplementedError(
                        f"boundary_scale {scale} on the nonlocal condition "
                        f"{name!r} of patch {patch}: a container assembles 0 "
                        "or 1 (an interior or a physical side)."
                    )
                data = nonlocal_face_data(scheme.variables, name)
                parts.append(self._nonlocal_to_global(patch, data))
            if not parts:
                continue
            width = max(part["rows"].shape[1] for part in parts)
            merged = {
                key: np.concatenate(
                    [_pad_last(part[key], width, key) for part in parts]
                )
                for key in parts[0]
            }
            dim = int(self.schemes[0].variables.mesh.dim)
            operators.append(nonlocal_operator(condition, name, merged, dim))
        if operators:
            # The patches' own (patch-local) operators are replaced.
            for scheme in self.schemes:
                scheme._nonlocal = ()
        return tuple(operators)

    def _nonlocal_to_global(self, patch: int, data: dict) -> dict:
        """A patch's nonlocal face data with its rows in the global numbering."""
        table, weights = self.extraction.row_table(patch)
        weights = np.asarray(weights)
        local = np.asarray(data["rows"])
        n_faces, m = local.shape
        k = table.shape[1]
        out = dict(data)
        out["rows"] = table[local].reshape(n_faces, m * k)
        for key in ("trace", "tangent"):
            value = np.asarray(data[key])  # (F, nq, m)
            spread = value[..., None] * weights[local][:, None, :, :]
            out[key] = spread.reshape(value.shape[0], value.shape[1], m * k)
        return out

    @staticmethod
    def _add_nonlocal(scheme_pytree: Any, lifted: Any, res: Any) -> Any:
        """Add every global nonlocal operator applied to ``lifted``."""
        for op in scheme_pytree._nonlocal:
            res = res + op.apply(lifted)
        return res

    @staticmethod
    def _is_vector_element(schemes: list) -> bool:
        """Whether the patches carry a vector element (a declared ``dof_layout``)."""
        layouts = [
            getattr(s.variables.trial_basis, "dof_layout", None) is not None
            for s in schemes
        ]
        if len(set(layouts)) > 1:
            raise ValueError(
                "some patches carry a vector element (RT, Nedelec) and others a "
                "nodal one: a shared DOF must mean the same thing on both sides."
            )
        return layouts[0]

    def _nodal_table(self, block_mesh: Any, order: Any):
        """The C0 table of a nodal space, checked against the patches' counts."""
        orders = self._patch_orders(order)
        hermite = {
            getattr(s.variables.trial_basis, "hermite_order", None)
            for s in self.schemes
        }
        if hermite != {None}:
            if len(hermite) != 1:
                raise ValueError(
                    "the patches must all carry Hermite-Bezier spaces of the same "
                    f"order to share their vertex DOFs, got orders {hermite}."
                )
            frames = {
                getattr(s.variables.trial_basis, "hermite_frame", None)
                for s in self.schemes
            }
            if "parametric" in frames:
                raise ValueError(
                    "parametric-frame Hermite-Bezier patches: a vertex DOF is a "
                    "derivative along each patch's own logical axes, so two "
                    "patches do not name the same DOF by vertex alone. Pass "
                    "`extraction=` (basis.continuity.continuity_extraction)."
                )
            table = BlockStructuredHermiteDofMap(block_mesh, hermite.pop()).build()
        else:
            table = BlockStructuredNodalDofMap(block_mesh, orders).build()
        for patch, scheme in enumerate(self.schemes):
            expected = int(scheme.variables.n_nodes_total)
            got = len(table.patch_to_global[patch])
            if expected != got:
                raise ValueError(
                    f"patch {patch} has {expected} nodes but the block numbering "
                    f"built {got} for it. The two count from different things -- "
                    "the variables from their basis, the numbering from the "
                    f"patch's cells and order {orders[patch]} -- so they disagree "
                    "when the basis is not the nodal Q_k this class glues. Pass "
                    "`order=` explicitly, or use BlockStructuredFEscheme, which "
                    "does not need the two to line up."
                )
        return table

    def _constrained_nodes(self) -> np.ndarray:
        """The global DOFs on Dirichlet sides with a nonzero ``boundary_scale``."""
        constrained, sites = [], []
        for patch, scheme in enumerate(self.schemes):
            scale = scheme.boundary_scale
            pde = self.shared_pde if self.shared_pde is not None else scheme.pde
            for name, condition in pde.boundary_conditions.items():
                if not isinstance(condition, Dirichlet) or scale[name] == 0.0:
                    continue
                local, _ = scheme._boundary_nodes(name)
                sites.append((patch, local))
                constrained.append(self._local_to_global(patch, local)[1])
        if not constrained:
            return np.zeros(0, dtype=np.int64)
        constrained = np.unique(np.concatenate(constrained)).astype(np.int64)
        for patch, local in sites:
            self._check_redundant(patch, local, constrained)
        return constrained

    def _patch_orders(self, order: Any | None) -> list[int]:
        """The degree of each patch, declared or inferred from ``nb_basis``."""
        if order is not None:
            n = len(self.schemes)
            return (
                [int(order)] * n if isinstance(order, int) else [int(o) for o in order]
            )
        return [
            round(
                scheme.variables.trial_basis.nb_basis
                ** (1.0 / scheme.variables.mesh.dim)
            )
            - 1
            for scheme in self.schemes
        ]

    # ── The shape of the vector ───────────────────────────────────────────

    @property
    def n_dofs(self) -> int:
        """Scalar DOFs of the system, counted on the global (fused) nodes."""
        return self.n_nodes_global * self.out_dim

    def split(self, flat: scimba.xp.ndarray) -> list[scimba.xp.ndarray]:
        """The global vector gathered per patch (shared DOFs appear in each patch).

        Args:
            flat: The global dofs, ``(n_dofs,)``.

        Returns:
            A block ``(n_nodes_p, out_dim)`` per patch.
        """
        shape = (self.n_nodes_global, self.out_dim)
        extraction = self.apply_extraction
        if is_concrete(flat):  # the host product of `apply`: no eager reshape
            values = np.reshape(scimba.to_numpy(flat), shape)
            if extraction._concrete_matrix(values) is not None:
                return extraction.apply(values)
        return extraction.apply(scimba.xp.reshape(flat, shape))

    def gather_global(self):
        """The global vector read back from the patches' masters, ``(n_dofs,)``.

        Returns:
            The global dofs.
        """
        parts = [scheme.variables.dofsl for scheme in self.schemes]
        if is_concrete(parts):  # on the host: eager, a program per size
            stacked = np.concatenate(
                [np.reshape(scimba.to_numpy(d), (-1, self.out_dim)) for d in parts]
            )
            out = self.apply_extraction.left_inverse(stacked)
            return scimba.xp.asarray(np.reshape(scimba.to_numpy(out), -1))
        stacked = scimba.xp.concatenate([d.reshape(-1, self.out_dim) for d in parts])
        return self.apply_extraction.left_inverse(stacked).reshape(-1)

    # ── Known fields on the global DOFs ─────────────────────────────────────

    @property
    def known_space(self) -> GlobalSpace:
        """The space of a known field given as a global vector ``g``.

        A weak form reads it with ``self.known_field(container.known_space, g)``;
        on each patch it is ``E_p g``, gathered per group like the unknown.

        Returns:
            The :class:`~...abstract_weak_form.GlobalSpace` of this numbering.
        """
        return GlobalSpace(
            self.n_nodes_global,
            self.out_dim,
            self.schemes[0].variables.trial_basis.basis_type,
            key=(len(self.schemes), self.block_shapes),
        )

    @staticmethod
    def _on_patch(
        scheme_pytree: Any, members: tuple, patch: Any, slot: Any, fn: Any
    ) -> Any:
        """``fn()`` with ``patch`` (slot ``slot`` of the group ``members``) current."""
        extraction = scheme_pytree.apply_extraction
        shape = (scheme_pytree.n_nodes_global, scheme_pytree.out_dim)

        def localise(g: Any) -> Any:
            gathered = extraction.gather(scimba.xp.reshape(g, shape), members)
            return _select(gathered, slot)

        with patch_fields(scheme_pytree.known_space, patch.variables, localise):
            return fn()

    # ── Dirichlet, globally ─────────────────────────────────────────────────

    def _dirichlet_plan(self) -> "_DirichletPlan | None":
        """The Dirichlet rows of every patch and condition, topology only (numpy)."""
        if "_scimba_dirichlet_plan" not in self.__dict__:
            self.__dict__["_scimba_dirichlet_plan"] = _DirichletPlan.build(self)
        return self.__dict__["_scimba_dirichlet_plan"]

    @classmethod
    def _dirichlet_data(
        cls, scheme_pytree: Any, stacks: Any = None, with_values: bool = True
    ) -> tuple | None:
        """Every Dirichlet row with its scale and data, one batched call per group."""
        plan = scheme_pytree._dirichlet_plan()
        if plan is None:
            return None
        xp = scimba.xp
        if not with_values and stacks is None:
            concrete = _concrete_scales(scheme_pytree, plan)
            if concrete is not None:
                return plan.nodes, xp.asarray(concrete), None, plan.partners
        shared = scheme_pytree.shared_pde
        scales, values = [], []
        for index, entry in enumerate(plan.groups):
            if not entry.names:
                continue
            stacked = (
                cls._group(scheme_pytree, index)[0] if stacks is None else stacks[index]
            )

            def member(sch, _entry=entry):
                sch = _with_pde(sch, shared)
                held = sch.boundary_scale
                own = held.values[np.asarray(_entry.scale_slots)]
                if not with_values:
                    return own
                return own, _member_dirichlet_values(sch, _entry)

            if with_values:
                own, data = scimba.vmap(member)(stacked)
            else:  # the scales only: a gather of the stacked weights
                held = stacked.boundary_scale.values
                own = xp.reshape(held, (-1, held.shape[-1]))[
                    :, np.asarray(entry.scale_slots)
                ]
            scales.append(xp.reshape(own, (-1,)))
            if with_values:
                values.append(xp.reshape(data, (-1, data.shape[-1])))
        scales = scales[0] if len(scales) == 1 else xp.concatenate(scales)
        scales = scales[plan.scale_source]
        if not with_values:
            return plan.nodes, scales, None, plan.partners
        values = values[0] if len(values) == 1 else xp.concatenate(values)
        data = values[plan.source]
        if plan.factor is not None:
            factor = xp.asarray(plan.factor)
            if plan.scaled is not None:
                rows, patches, slots, positions = plan.scaled
                held = [
                    scheme_pytree.extraction.weights[p] for p in plan.scaled_patches
                ]
                # concrete weights are stacked on the host (a constant of the
                # program); xp.stack of constants is one equation or more per
                # patch on the JAX versions that do not fold them
                weights = (
                    xp.stack(held)
                    if any(scimba.is_tracing(w) for w in held)
                    else xp.asarray(np.stack([np.asarray(w) for w in held]))
                )
                factor = scimba.at(factor)[rows].set(
                    1.0 / weights[patches, slots, positions]
                )
            data = data * factor[:, None]
        for (sources, rows, positions), matrix in zip(
            scheme_pytree._dirichlet_projection_index,
            scheme_pytree._dirichlet_projection_matrices,
        ):
            # the held DOFs collocating the data of every held row, the
            # factors included in the pseudo-inverse (fem NOTES, "Dirichlet
            # data collocated in the glued space")
            held = matrix @ values[sources]
            data = scimba.at(data)[rows].set(held[positions])
        return plan.nodes, scales, data, plan.partners

    @classmethod
    def _keep(
        cls, scheme_pytree: Any, like: scimba.xp.ndarray, sites: Any = None
    ) -> scimba.xp.ndarray:
        """``prod (1 - s)`` over the Dirichlet sites holding each node, one scatter."""
        if sites is None:
            sites = cls._dirichlet_data(scheme_pytree, with_values=False)
        host = isinstance(like, np.ndarray)  # set-up: no eager op per level
        keep = np.ones_like(like) if host else scimba.xp.ones_like(like)
        if sites is None:
            return keep
        nodes, scales = sites[0], sites[1]
        if host:
            np.multiply.at(keep, np.asarray(nodes), (1.0 - np.asarray(scales))[:, None])
            return keep
        # A scatter-multiply with repeated indices has no derivative in its
        # updates; the scales are structure (which sides are held), never a
        # parameter, so none is asked of them (a geometry is differentiated
        # with the scheme: plan Q5)
        # in the vector's precision (a float32 multigrid level)
        return scimba.at(keep)[nodes].multiply(
            scimba.lax.stop_gradient(1.0 - scales)[:, None].astype(keep.dtype)
        )

    @staticmethod
    def _lift_offset(sites: Any, like: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The lifting of zero: ``sum_r w_r d_r`` per node, one scatter."""
        zeros = scimba.xp.zeros_like(like)
        if sites is None:
            return zeros
        nodes, scales, data, partners = sites
        weight = scales
        for _, rows in partners:
            # the product over the later rows: a reverse exclusive cumprod
            rest = 1.0 - scales[rows][:, ::-1]
            later = scimba.xp.cumprod(rest, axis=1)[:, :-1][:, ::-1]
            later = scimba.xp.concatenate(
                [later, scimba.xp.ones((rows.shape[0], 1))], 1
            )
            weight = scimba.at(weight)[rows].set(scales[rows] * later)
        return scimba.at(zeros)[nodes].add(weight[:, None] * data)

    @classmethod
    def _lift_global(
        cls, scheme_pytree: Any, values: scimba.xp.ndarray, sites: Any = None
    ) -> scimba.xp.ndarray:
        """Substitute the Dirichlet datum into the constrained DOFs."""
        if sites is None:
            sites = cls._dirichlet_data(scheme_pytree)
        return cls._keep(scheme_pytree, values, sites) * values + cls._lift_offset(
            sites, values
        )

    @classmethod
    def _impose_global(
        cls,
        scheme_pytree: Any,
        res: scimba.xp.ndarray,
        dofs: scimba.xp.ndarray,
        sites: Any = None,
    ) -> scimba.xp.ndarray:
        """Rewrite the constrained rows after the scatter-add."""
        if sites is None:
            sites = cls._dirichlet_data(scheme_pytree)
        keep = cls._keep(scheme_pytree, res, sites)
        return keep * res + (1.0 - keep) * dofs - cls._lift_offset(sites, res)

    # ── The system ───────────────────────────────────────────────────────────

    @classmethod
    def _stacks(cls, scheme_pytree: Any) -> list:
        """Every group's patches, stacked (once per trace, read by all)."""
        return [
            cls._group(scheme_pytree, index)[0]
            for index in range(len(scheme_pytree.group_members))
        ]

    @staticmethod
    def _patch_residual(scheme: Any, dofs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The patch residual, as if the patch were alone."""
        return EllipticFEschemeMonoSpace._assembly_scheme_pure(scheme, dofs)

    def _pre_computation_dofs(self, flat: scimba.xp.ndarray) -> list:
        """The lifted global vector, gathered per patch."""
        values = scimba.xp.reshape(flat, (self.n_nodes_global, self.out_dim))
        return self.split(type(self)._lift_global(self, values).reshape(-1))

    @classmethod
    @_owning_pre_computation
    def _assembly_scheme_pure(
        cls, scheme_pytree: Any, flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Global residual: lift, gather, assemble per group, scatter, impose."""
        out_dim = scheme_pytree.out_dim
        dofs = scimba.xp.reshape(flat, (scheme_pytree.n_nodes_global, out_dim))
        # Patches of a group share their shapes, so their tables stack.
        stacks = cls._stacks(scheme_pytree)
        sites = cls._dirichlet_data(scheme_pytree, stacks)
        lifted = cls._lift_global(scheme_pytree, dofs, sites)
        shared = scheme_pytree.shared_pde

        extraction = scheme_pytree.apply_extraction
        res = scimba.xp.zeros_like(dofs)
        groups = scheme_pytree.group_members
        all_parts = []
        for index, (members, blocks) in enumerate(
            zip(groups, extraction.gather_groups(lifted, groups))
        ):
            parts = scimba.vmap(
                lambda sch, d, slot, _m=members: cls._on_patch(
                    scheme_pytree,
                    _m,
                    sch,
                    slot,
                    lambda: cls._patch_residual(
                        _lifted_patch(_with_pde(sch, shared), d), d
                    ),
                )
            )(stacks[index], blocks, scimba.xp.arange(len(members))).reshape(
                blocks.shape
            )
            all_parts.append(parts)
        if scheme_pytree.flux is not None:
            gathered = extraction.gather_groups(lifted, groups)
            add_face_rows(
                scheme_pytree, cls._examples(scheme_pytree, stacks), gathered,
                all_parts, False,
            )  # fmt: skip
        res = extraction.scatter_add_groups(res, all_parts, groups)
        res = cls._add_nonlocal(scheme_pytree, lifted, res)
        residual = scimba.xp.reshape(
            cls._impose_global(scheme_pytree, res, dofs, sites), (-1,)
        )
        rhs = getattr(scheme_pytree, "source_rhs", None)
        return residual if rhs is None else residual - rhs

    @classmethod
    def element_matrices(cls, scheme_pytree: Any, flat: scimba.xp.ndarray) -> tuple:
        """The Jacobian at ``flat`` in blocks: one stack of element matrices per group.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise.

        Returns:
            ``(flat, blocks_per_group)``.
        """
        return element_blocks(cls, scheme_pytree, flat)

    @classmethod
    @_owning_pre_computation
    def element_matrices_and_residual(cls, scheme_pytree: Any, flat: scimba.xp.ndarray):
        """The blocks of :meth:`element_matrices` and the residual, from one trace.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise, and where the residual is taken.

        Returns:
            ``((flat, blocks_per_group), residual)``.
        """
        return cls._stored_or(
            scheme_pytree,
            flat,
            lambda: cls._group_blocks_and_residual(
                scheme_pytree,
                flat,
                EllipticFEschemeMonoSpace.element_matrices_and_residual,
            ),
        )

    @classmethod
    @_owning_pre_computation
    def linearisation_blocks_and_residual(
        cls, scheme_pytree: Any, flat: scimba.xp.ndarray
    ) -> tuple:
        """What a block linearisation stores: a tensor patch's blocks factorised.

        The patches of a group share one stable plan (``use_stable_plan``):
        their ``SumFactorisedOperator`` stacks like element matrices, and
        :meth:`_block_apply` applies it patch by patch (sum_factorisation.py).

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise, and where the residual is taken.

        Returns:
            ``((flat, blocks_per_group), residual)``.
        """
        return cls._stored_or(
            scheme_pytree,
            flat,
            lambda: cls._group_blocks_and_residual(
                scheme_pytree,
                flat,
                EllipticFEschemeMonoSpace.linearisation_blocks_and_residual,
            ),
        )

    @classmethod
    def _stored_or(cls, scheme_pytree: Any, flat: Any, compute: Any) -> tuple:
        """``(stored_blocks, residual)`` when the blocks are pinned, else ``compute()``.

        The operator of a linear problem does not change across solves: with
        :attr:`stored_blocks` a solve assembles its residual alone (the
        source, the conditions), not the element matrices again.
        """
        stored = getattr(scheme_pytree, "stored_blocks", None)
        if stored is None:
            return compute()
        at_zero = getattr(scheme_pytree, "stored_residual", None)
        if at_zero is None:
            return stored, cls._assembly_scheme_pure(scheme_pytree, flat)
        residual = at_zero + cls._block_apply(scheme_pytree, stored, flat).reshape(-1)
        rhs = getattr(scheme_pytree, "source_rhs", None)
        return stored, residual if rhs is None else residual - rhs

    @classmethod
    def _group_blocks_and_residual(
        cls, scheme_pytree: Any, flat: scimba.xp.ndarray, patch_fn: Any
    ) -> tuple:
        """Blocks per group (``patch_fn`` on every patch) and the residual."""
        out_dim = scheme_pytree.out_dim
        dofs = scimba.xp.reshape(flat, (scheme_pytree.n_nodes_global, out_dim))
        stacks = cls._stacks(scheme_pytree)
        sites = cls._dirichlet_data(scheme_pytree, stacks)
        lifted = cls._lift_global(scheme_pytree, dofs, sites)
        shared = scheme_pytree.shared_pde
        extraction = scheme_pytree.apply_extraction
        blocks, all_parts = [], []
        res = scimba.xp.zeros_like(dofs)
        groups = scheme_pytree.group_members
        coupling = extraction.gather_groups(lifted, groups)
        for index, (members, gathered) in enumerate(zip(groups, coupling)):
            # The group's patches are assembled side by side: they share the
            # batch (3.1 GB of working memory against 0.17 GB for four 3D
            # product patches, and faster).
            chunk = cls._group_chunk(scheme_pytree.schemes[members[0]], len(members))
            group_blocks, parts = scimba.vmap(
                lambda sch, d, slot, _c=chunk, _m=members: cls._on_patch(
                    scheme_pytree,
                    _m,
                    sch,
                    slot,
                    lambda: patch_fn(_lifted_patch(_with_pde(sch, shared), d), d, _c),
                )
            )(stacks[index], gathered, scimba.xp.arange(len(members)))
            blocks.append(group_blocks)
            all_parts.append(parts.reshape(gathered.shape))
        faces = None
        if scheme_pytree.flux is not None:
            faces = add_face_rows(
                scheme_pytree, cls._examples(scheme_pytree, stacks), coupling,
                all_parts, True,
            )  # fmt: skip
        res = extraction.scatter_add_groups(res, all_parts, groups)
        res = cls._add_nonlocal(scheme_pytree, lifted, res)
        residual = scimba.xp.reshape(
            cls._impose_global(scheme_pytree, res, dofs, sites), (-1,)
        )
        rhs = getattr(scheme_pytree, "source_rhs", None)
        if rhs is not None:
            residual = residual - rhs
        if faces is None:
            return (flat, tuple(blocks)), residual
        return (flat, tuple(blocks), faces), residual

    @classmethod
    def _examples(cls, scheme_pytree: Any, stacks: list) -> list:
        """``(stacked, representative)`` per group, what the face routines read."""
        return [
            (stacked, cls._group_example(scheme_pytree, index))
            for index, stacked in enumerate(stacks)
        ]

    @staticmethod
    def _group_example(scheme_pytree: Any, index: int) -> Any:
        """A group's first patch, with the container's model."""
        example = scheme_pytree.schemes[scheme_pytree.group_members[index][0]]
        if scheme_pytree.shared_pde is not None:
            example = copy.copy(example)
            example.pde = scheme_pytree.shared_pde
        return example

    @staticmethod
    def _group_chunk(scheme: Any, n_members: int) -> int | None:
        """Cells per batch of one patch when ``n_members`` are vmapped together."""
        variables = getattr(scheme, "variables", None)
        if variables is None or not hasattr(scheme, "BLOCK_COLUMNS"):
            return None
        width = int(variables.trial_basis.nb_basis) * int(scheme.out_dim)
        return resolve_block_chunk(
            scheme,
            width,
            int(variables.mesh.n_cells_total),
            scheme.block_column_bytes(variables),
            parallel=n_members,
        )

    @classmethod
    def galerkin_projector(
        cls,
        fine_blocks: tuple,
        prolongations: list,
        coarse_container: Any,
        fine_scheme: Any = None,
    ) -> ConformingProjector:
        """The projector ``P^T A_h P``, patch by patch.

        Args:
            fine_blocks: What :meth:`element_matrices` returned on the fine container.
            prolongations: One ``local_prolongation()`` per patch.
            coarse_container: The coarse container.
            fine_scheme: The fine container; its patches are handed to a vector
                element's projector (which projects their boundary rows).

        Returns:
            A :class:`~scimba_jax.linear_approximation.galerkin.projection.
            ConformingProjector`.
        """
        per_group = dense_blocks(fine_blocks[1])
        # read for their kind only: sliced on the host (an eager slice per
        # patch compiled one program per patch shape)
        per_group = _on_host(per_group)
        multiplicity = cls._vector_multiplicity(fine_scheme)
        # Where each patch's fine blocks are: the fine container groups its
        # patches by structure, which differs from the coarse grouping when
        # patches are coarsened differently.
        sources = None
        if (
            fine_scheme is not None
            and hasattr(fine_scheme, "group_members")
            and fine_scheme.group_members != coarse_container.group_members
        ):
            sources = [
                [
                    (
                        fine_scheme.group_of_patch[patch],
                        fine_scheme.group_members[
                            fine_scheme.group_of_patch[patch]
                        ].index(patch),
                    )
                    for patch in patches
                ]
                for patches in coarse_container.group_members
            ]
        members = []
        for group_index, patches in enumerate(coarse_container.group_members):
            members.append(
                [
                    EllipticFEschemeMonoSpace.galerkin_projector(
                        scimba.tree_util.tree_map(
                            lambda a,
                            _s=(
                                slot
                                if sources is None
                                else sources[group_index][slot][1]
                            ): a[_s],
                            per_group[
                                group_index
                                if sources is None
                                else sources[group_index][slot][0]
                            ],
                        ),
                        prolongations[patch],
                        coarse_container.schemes[patch],
                        None if fine_scheme is None else fine_scheme.schemes[patch],
                        None if multiplicity is None else multiplicity[patch],
                    )
                    for slot, patch in enumerate(patches)
                ]
            )
        if len(fine_blocks) == 3:
            return ConformingFaceProjector(
                members,
                coarse_container._initial_dofs(),
                sources,
                *_face_prolongations(fine_scheme, fine_blocks[2], prolongations),
            )
        layouts = [
            (
                coarse_container.schemes[patches[0]]._stencil_layout
                if getattr(coarse_container.schemes[patches[0]], "block_format", "")
                == "stencil"
                else None
            )
            for patches in coarse_container.group_members
        ]
        return ConformingProjector(
            members,
            coarse_container._initial_dofs(),
            sources,
            layouts if any(layout is not None for layout in layouts) else None,
        )

    @staticmethod
    def _vector_multiplicity(container: Any) -> list | None:
        """Per patch, the cells of all patches sharing each DOF (vector elements)."""
        if (
            container is None
            or not container.extraction.is_permutation
            or container.patch_signs is None
        ):
            return None
        per_patch = [
            np.asarray(g)[np.asarray(s.variables.connectivity)]
            for g, s in zip(container.patch_to_global, container.schemes)
        ]
        counts = np.bincount(
            np.concatenate([c.reshape(-1) for c in per_patch]),
            minlength=container.n_nodes_global,
        )
        return [counts[np.asarray(g)] for g in container.patch_to_global]

    @classmethod
    def galerkin_level_scheme(cls, coarse_scheme: Any) -> Any:
        """The container a Galerkin-coarsened level carries.

        A vector element's projected blocks already hold the boundary rows: its
        patches are released (zero boundary scales), so neither they nor the
        global lifting and imposition, which read those scales, re-impose them.

        Args:
            coarse_scheme: The coarse container as built.

        Returns:
            The container itself (nodal), or a copy with released patches.
        """
        if (
            not coarse_scheme.extraction.is_permutation
            or coarse_scheme.patch_signs is None
        ):
            return coarse_scheme
        released = copy.copy(coarse_scheme)
        released.schemes = [
            type(patch).galerkin_level_scheme(patch) for patch in coarse_scheme.schemes
        ]
        return released

    @classmethod
    def galerkin_blocks(
        cls,
        fine_blocks: tuple,
        prolongations: list,
        coarse_container: Any,
        fine_scheme: Any = None,
    ) -> tuple:
        """The coarse blocks: :meth:`galerkin_projector` applied.

        Args:
            fine_blocks: What :meth:`element_matrices` returned on the fine container.
            prolongations: One ``local_prolongation()`` per patch.
            coarse_container: The coarse container.
            fine_scheme: The fine container, unused.

        Returns:
            ``(flat, blocks_per_group)`` in the coarse layout, at zero.
        """
        return cls.galerkin_projector(
            fine_blocks, prolongations, coarse_container, fine_scheme
        )(fine_blocks)

    @classmethod
    def block_operator(cls, scheme_pytree: Any, flat: scimba.xp.ndarray):
        """The Jacobian at ``flat``, assembled once in blocks, as ``x -> J x``.

        Args:
            scheme_pytree: The container, as JAX hands it back.
            flat: Where to linearise.

        Returns:
            ``x -> J x`` on flat vectors of the global layout.
        """
        blocks = getattr(scheme_pytree, "stored_blocks", None)
        if blocks is None:
            blocks = cls.element_matrices(scheme_pytree, flat)
        return lambda x: cls._block_apply(scheme_pytree, blocks, x)

    @classmethod
    def coo_from_blocks(cls, scheme_pytree: Any, blocks: tuple) -> tuple:
        """The Jacobian as ``(values, rows, cols)`` triplets, in the global numbering.

        Args:
            scheme_pytree: The container.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            ``(values, rows, cols)``, duplicates allowed.
        """
        flat, per_group = blocks[:2]
        per_group = dense_blocks(per_group)  # the entries: the element matrices
        out_dim = scheme_pytree.out_dim
        shape = (scheme_pytree.n_nodes_global, out_dim)
        # concrete: the lifting's linear part on the host (op by op, a dozen
        # programs per level, NOTES "Set-up programs independent of the level")
        dofs = (
            np.reshape(np.asarray(flat), shape)
            if is_concrete(flat)
            else scimba.xp.reshape(flat, shape)
        )
        shared = scheme_pytree.shared_pde
        # The linear parts of the lifting and the imposition.
        keep = cls._keep(scheme_pytree, dofs)
        slope = row_factor = keep.reshape(-1)
        identity = (1.0 - keep).reshape(-1)
        values, rows, cols, batched = [], [], [], []
        per_group = _on_host(per_group)
        # a permutation's triplets on the host when concrete: eager, every
        # patch's sum and scale compiled per shape (22 programs on a wall
        # mesh's Lagrange level, galerkin NOTES)
        host_slope = np.asarray(slope) if is_concrete(slope) else None
        # once, not per patch (a walk of every patch's weights each time)
        host_weights = not scheme_pytree.extraction.is_permutation and is_concrete(
            slope, scheme_pytree.extraction.weights
        )
        for index, members in enumerate(scheme_pytree.group_members):
            group = _group_coo(scheme_pytree, members, per_group[index], shared)
            spread = (
                _spread_patterns(
                    scheme_pytree.extraction, members, out_dim, *group[1][1:]
                )
                if group is not None and host_weights
                else None
            )
            for slot, patch in enumerate(members):
                if group is not None:
                    v, (inverse, r, c) = group[0][slot], group[1]
                else:
                    scheme = _with_pde(scheme_pytree.schemes[patch], shared)
                    own = scimba.tree_util.tree_map(
                        lambda a, _s=slot: a[_s], per_group[index]
                    )
                    v, r, c = EllipticFEschemeMonoSpace.coo_from_blocks(scheme, own)
                    # The cells' duplicates summed first: the weighted rows then
                    # spread the patch's distinct entries, not every cell's
                    # (54.9M triplets against 2.3M on the 3D spline product).
                    n_local = int(max(np.max(r), np.max(c))) + 1 if np.size(r) else 1
                    inverse, r, c = _summed_pattern(
                        np.asarray(r), np.asarray(c), n_local
                    )
                if host_weights and is_concrete(v):
                    # every patch in one compiled call, below (NOTES)
                    terms = _weighted_patch_terms(
                        scheme_pytree.extraction,
                        patch,
                        out_dim,
                        v,
                        inverse,
                        r,
                        c,
                        None if spread is None else spread[slot],
                    )
                    batched.append((len(values), terms, r.size))
                    values.append(None)
                    rows.append(terms[7])
                    cols.append(terms[8])
                    if sum(t[3].size for _, t, _ in batched) > TRIPLET_CHUNK:
                        _flush_weighted(batched, values, slope)
                    continue
                if scheme_pytree.extraction.is_permutation and (
                    host_slope is not None and is_concrete(v)
                ):
                    v = np.bincount(inverse, weights=np.asarray(v), minlength=r.size)
                else:
                    v = _summed(v, inverse, r.size)
                if not scheme_pytree.extraction.is_permutation:
                    v, r_global, c_global = cls._weighted_triplets(
                        scheme_pytree.extraction, patch, out_dim, v, r, c
                    )
                    values.append(v * _at(slope, c_global))
                    rows.append(r_global)
                    cols.append(c_global)
                    continue
                nodes = np.asarray(scheme_pytree.patch_to_global[patch])
                to_global = (nodes[:, None] * out_dim + np.arange(out_dim)).reshape(-1)
                r_global, c_global = to_global[np.asarray(r)], to_global[np.asarray(c)]
                if scheme_pytree.patch_signs is not None:
                    sign = np.repeat(scheme_pytree.patch_signs[patch], out_dim)
                    sign = sign[np.asarray(r)] * sign[np.asarray(c)]
                    v = v * (
                        sign if isinstance(v, np.ndarray) else scimba.xp.asarray(sign)
                    )
                if isinstance(v, np.ndarray):
                    values.append(v * host_slope[c_global])
                else:
                    values.append(v * _at(slope, c_global))
                rows.append(r_global)
                cols.append(c_global)
        _flush_weighted(batched, values, slope)
        for op in scheme_pytree._nonlocal:
            v, r, c = op.coo(out_dim)
            values.append(v * _at(slope, c))
            rows.append(r)
            cols.append(c)
        if len(blocks) == 3:
            stacks = cls._examples(scheme_pytree, cls._stacks(scheme_pytree))
            tables = stacked_row_tables(scheme_pytree.extraction)
            v, r, c = face_triplets(
                scheme_pytree, stacks, blocks[2], (tables, out_dim, 0)
            )
            values.append(v * _at(slope, c))
            rows.append(r)
            cols.append(c)
        rows_all, cols_all = np.concatenate(rows), np.concatenate(cols)
        diag = np.arange(int(scheme_pytree.n_dofs))
        if host_slope is not None and all(is_concrete(v) for v in values):
            values_all = np.concatenate([np.asarray(v) for v in values])
            values_all = values_all * host_slope[rows_all]
            return (
                scimba.xp.asarray(np.concatenate([values_all, np.asarray(identity)])),
                np.concatenate([rows_all, diag]),
                np.concatenate([cols_all, diag]),
            )
        values_all = scimba.xp.concatenate(values) * _at(row_factor, rows_all)
        return (
            scimba.xp.concatenate([values_all, identity]),
            np.concatenate([rows_all, diag]),
            np.concatenate([cols_all, diag]),
        )

    @staticmethod
    def _weighted_triplets(
        extraction: ExtractionOperator, patch: int, out_dim: int, v: Any, r: Any, c: Any
    ) -> tuple:
        """A patch's triplets in the global numbering: ``E_p^T A_p E_p``."""
        table, weights = extraction.row_table(patch)
        r, c = np.asarray(r), np.asarray(c)
        plain = extraction.signs[patch].array != 0
        key = ("spread", out_dim, array_digest((r, c, table, plain)))
        pattern = _COO_PATTERNS.get(key)
        if pattern is None:
            pattern = _spread_pattern(table, plain, out_dim, r, c)
            _COO_PATTERNS[key] = pattern
        entry, slot_r, slot_c, inverse, rows, cols = pattern
        k = weights.shape[1]
        flat = scimba.xp.reshape(weights, (-1,))
        node_r = scimba.xp.asarray(r // out_dim)
        node_c = scimba.xp.asarray(c // out_dim)
        entry = scimba.xp.asarray(entry)
        w_r = flat[node_r[entry] * k + scimba.xp.asarray(slot_r)]
        w_c = flat[node_c[entry] * k + scimba.xp.asarray(slot_c)]
        values = _summed(v[entry] * w_r * w_c, inverse, rows.size)
        return values, rows, cols

    @classmethod
    def _block_apply(cls, scheme_pytree: Any, blocks: tuple, x: scimba.xp.ndarray):
        """``J x`` from :meth:`element_matrices`: gather, patch products, scatter."""
        flat, per_group = blocks[:2]
        out_dim = scheme_pytree.out_dim
        dofs = scimba.xp.reshape(flat, (scheme_pytree.n_nodes_global, out_dim))
        shared = scheme_pytree.shared_pde
        x = scimba.xp.reshape(x, dofs.shape)
        stacks = cls._stacks(scheme_pytree)
        # The lifting is affine: its action on a direction is its linear
        # part, the data never enter the product.
        keep = cls._keep(
            scheme_pytree,
            dofs,
            cls._dirichlet_data(scheme_pytree, stacks, with_values=False),
        )
        x_lifted = keep * x
        extraction = scheme_pytree.apply_extraction
        out = scimba.xp.zeros_like(dofs)
        groups = scheme_pytree.group_members
        gathered = extraction.gather_groups(x_lifted, groups)
        joined = _joined_cell_products(scheme_pytree, stacks, per_group, gathered)
        if joined is None:
            joined = [
                scimba.vmap(
                    lambda sch, b, v: EllipticFEschemeMonoSpace._block_apply(
                        _with_pde(sch, shared), b, v
                    )
                )(stacks[index], per_group[index], gathered[index])
                for index in range(len(groups))
            ]
        if len(blocks) == 3:
            joined = [j.reshape(g.shape) for j, g in zip(joined, gathered)]
            add_face_products(
                scheme_pytree, cls._examples(scheme_pytree, stacks), blocks[2],
                gathered, joined,
            )  # fmt: skip
        out = extraction.scatter_add_groups(out, joined, groups)
        out = cls._add_nonlocal(scheme_pytree, x_lifted, out)
        # Likewise the imposition, affine in (res, dofs).
        out = keep * out + (1.0 - keep) * x
        return scimba.xp.reshape(out, (-1,))
