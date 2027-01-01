"""Fast diagonalisation per patch of a conforming container, plus an interface closure.

A conforming container (``ConformingBlockStructuredFEscheme``) has no global
tensor grid, but each patch is a tensor space. The smoother splits the
global DOFs in two (solvers NOTES, "Containers: fast diagonalisation per
patch"):

- the interior of each patch: the global DOFs that one local DOF alone
  reads, through a row of ``E_p`` with one entry (``+-1`` or a weight ``w``,
  the betas of a vertex frame), and that no Dirichlet condition holds. On
  them ``A`` is ``W A_p[L, L] W`` (``A_p`` the patch operator, ``L`` the
  local DOFs, ``W = diag(w)``), inverted approximately by the fast
  diagonalisation of the patch: the Kronecker sum of its 1D mass and
  stiffness (read off factorised blocks, or fitted to dense element
  matrices), the held local DOFs as decoupled rows, the diagonal scaling of
  Montardini, Sangalli and Tani. The held local DOFs (interface strips,
  Dirichlet sides) must be whole lines of the patch's tensor grid, which
  they are on patches glued side by side; a container with a patch where
  they are not, or without a tensor layout, takes the fallback. On product
  patches (``E = E_section x F``, a section times a 1D factor glued by its
  own extraction or Fourier modes) the factor axis is taken in global
  coordinates, ``F^T M F`` and ``F^T K F``: the interior is the section's
  interior times every factor DOF, and a periodic seam is solved with the
  rest of the patch;
- the rest (interface and vertex DOFs, Dirichlet DOFs): dense blocks (the
  closure). ``closure="strips"`` (the default) takes one block per
  interface strip (the DOFs read by the same patches; a vertex group
  joins every strip it touches; a strip above :data:`STRIP_CAP` DOFs is
  cut into chunks with one layer of overlap), ``"interface"`` one block
  per cell restricted to the rest, ``"cells"`` the whole closure of every
  cell touching the rest.

Each part is damped by ``1 / lambda_max(B_i A)`` when that exceeds one (a
power iteration at setup). The parts combine additively (``B = B_int +
B_Gamma``) or as the symmetric product ``B_int, B_Gamma, B_int``
(``combine="multiplicative"``, two operator products more per
application); either is the inner preconditioner of a Chebyshev smoother.

Batch rule (CLAUDE.md, "Solveurs : tout se batche"): the topology (interior
sets, held lines, closure blocks) is numpy, computed once per container
structure and cached; every value (models, eigenvectors, scalings, closure
inverses, dampings, the weights of ``E``) is computed in the trace from the
level's blocks, so a vmapped relinearisation sets one smoother up per
member.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.tensor_product import mode_products

#: Topology per container structure (treedef) and closure rule.
_PLANS = BoundedCache(16)

CLOSURES = ("strips", "interface", "cells")
COMBINES = ("additive", "multiplicative")

#: Largest closure block of the ``"strips"`` rule before it is cut in chunks.
STRIP_CAP = 400
#: Power iterations of the damping estimate, and its safety factor.
POWER_ITERATIONS = 12
POWER_SAFETY = 1.05


class _GroupPlan:
    """The static part of the fast diagonalisation of one group of patches.

    Args:
        members: The patch indices (of one container group) with a model.
        slots: Their slots in the container group.
        layout: Their common tensor layout.
        grid: The grid of the solve: the layout's, the factor axis (last)
            replaced by the factor's global size on a product.
        gidx: ``(P, *grid)`` global DOF of each grid point, ``n_dofs`` on the
            held ones.
        sections: ``(P, *grid[:-1])`` (product) or ``(P, *grid)``: the local
            section DOF of each grid point (for the weights).
        lines: Per axis ``(P, N_a)`` floats, 1 on the held lines.
        fit_mask: ``(P, n_cells)`` cells the model is fitted on.
        weight_rows: Per patch ``None`` or ``(local section rows, slots,
            positions)`` of the free single-entry weighted rows.
    """

    def __init__(
        self,
        members: Any,
        slots: Any,
        layout: Any,
        grid: tuple,
        gidx: np.ndarray,
        sections: np.ndarray,
        lines: tuple,
        fit_mask: np.ndarray,
        weight_rows: list,
    ):
        self.members = tuple(members)
        self.slots = tuple(slots)
        self.layout = layout
        self.grid = tuple(grid)
        self.gidx = gidx
        self.sections = sections
        self.lines = lines
        self.fit_mask = fit_mask
        self.weight_rows = weight_rows


class PatchPlan:
    """Topology of the patchwise smoother of a container (numpy, cached).

    Args:
        n_dofs: Global DOFs.
        groups: One :class:`_GroupPlan` per container group.
        closure: Per width class ``(idx, mask)``.
        n_interior: Global DOFs solved by a patch fast diagonalisation.
        n_factor: The factor's global size on product patches (else 1).

    Attributes:
        n_dofs: Global DOFs.
        groups: One :class:`_GroupPlan` per container group with a model.
        closure: Per width class ``(idx, mask)``: ``(n_blocks, width)``
            closure blocks padded with ``n_dofs``, and their real slots.
        n_interior: Global DOFs solved by a patch fast diagonalisation.
        n_factor: The factor's global size on product patches (else 1).
    """

    def __init__(
        self, n_dofs: int, groups: Any, closure: Any, n_interior: int, n_factor: int
    ):
        self.n_dofs = int(n_dofs)
        self.groups = tuple(groups)
        self.closure = tuple(closure)
        self.n_interior = int(n_interior)
        self.n_factor = int(n_factor)


def _is_container(scheme: Any) -> bool:
    return (
        getattr(scheme, "extraction", None) is not None
        and getattr(scheme, "schemes", None) is not None
        and hasattr(scheme, "group_members")
    )


def _patch_dirichlet(scheme: Any) -> np.ndarray:
    """The local flat DOFs a patch's own Dirichlet sides hold (scale > 0)."""
    held = []
    held_dofs, keys = scheme._held_dofs()
    for dofs, key in zip(held_dofs, keys):
        if float(np.asarray(scheme.boundary_scale[key])) > 0.0:
            held.append(np.asarray(dofs))
    if not held:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(held))


def _factor_of(container: Any) -> tuple:
    """``(section E, factor E or None, n_F local, N_F global)`` of the container."""
    applied = container.apply_extraction
    if not applied.is_product:
        return applied, None, 1, 1
    section = applied.section
    if applied.factor is not None:
        factor = applied.factor
        return section, factor, factor.sizes[0], factor.n_global
    return section, None, applied.n_b, applied.n_b


def build_plan(container: Any, closure: str = "strips") -> PatchPlan | None:
    """The topology of the patchwise smoother, or ``None`` if no patch has a model.

    Concrete only (it reads the patches' tensor layouts); cached by the
    container's structure, so a traced relinearisation of the same
    container reads it back.

    Args:
        container: A conforming container, scalar (``out_dim == 1``).
        closure: One of :data:`CLOSURES` (module docstring).

    Returns:
        The :class:`PatchPlan`, or ``None``.

    Raises:
        ValueError: On an unknown closure rule.
    """
    if closure not in CLOSURES:
        raise ValueError(f"closure={closure!r}: expected one of {CLOSURES}")
    key = (scimba.tree_util.tree_structure(container), closure)
    plan = _PLANS.get(key)
    if plan is not None:
        return plan
    plan = _build_plan(container, closure)
    _PLANS[key] = plan
    return plan


def _section_interior(section: Any, constrained: np.ndarray) -> tuple:
    """Per patch the free section rows and their global DOFs; the patterns."""
    n_global = section.n_global
    patterns = [section.patch_pattern(p) for p in range(section.n_patches)]
    col_count = np.zeros(n_global, dtype=np.int64)
    for pattern in patterns:
        col_count += np.bincount(pattern.indices, minlength=n_global)
    out = []
    for pattern in patterns:
        nnz = np.diff(pattern.indptr)
        first = pattern.indices[np.minimum(pattern.indptr[:-1], pattern.nnz - 1)]
        free = (nnz == 1) & (col_count[first] == 1) & ~constrained[first]
        out.append((free, first))
    return out, patterns


def _weight_rows(section: Any, patch: int, free: np.ndarray) -> tuple | None:
    """``(rows, slots, positions)`` of the free single-entry weighted rows."""
    if section.signs is None:
        return None
    weighted = free & (section.signs[patch].array == 0)
    if not weighted.any():
        return None
    rows, slots, positions = section.single_entry_rows(patch)
    order = np.argsort(rows)
    pick = order[np.searchsorted(rows[order], np.flatnonzero(weighted))]
    return np.flatnonzero(weighted), slots[pick], positions[pick]


def _build_plan(container: Any, closure: str) -> PatchPlan | None:
    from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
        held_grid_lines,
        tensor_layout,
    )
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        _patch_cell_dofs,
    )
    from scimba_jax.linear_approximation.solvers.schwarz.patches import (
        PatchSet,
        constrained_dofs,
    )

    if int(getattr(container, "out_dim", 1)) != 1 or container._nonlocal:
        return None
    n_dofs = int(container.n_dofs)
    section, _, n_f, big_f = _factor_of(container)
    constrained = np.zeros(n_dofs, dtype=bool)
    constrained[constrained_dofs(container)] = True
    # a section DOF held when any of its products is (Dirichlet sides of the
    # section hold every factor DOF)
    constrained_section = constrained.reshape(section.n_global, big_f).any(axis=1)
    rows, _ = _section_interior(section, constrained_section)

    interior = np.zeros(n_dofs, dtype=bool)
    per_patch = {}
    for p, scheme in enumerate(container.schemes):
        layout = tensor_layout(scheme.variables, stable=True)
        if layout is None:
            continue
        free, first = rows[p]
        free = free.copy()
        dirichlet = _patch_dirichlet(scheme)
        free[np.unique(dirichlet // n_f)] = False
        tensor = layout.tensor_to_flat.array.reshape(layout.n_global)
        if n_f > 1:
            # the product numbering: local l = l_section n_F + l_factor, the
            # factor along the last axis
            if layout.n_global[-1] != n_f or not np.array_equal(
                tensor % n_f,
                np.broadcast_to(np.arange(n_f), tensor.shape),
            ):
                continue
            section_grid = tensor[..., 0] // n_f
        else:
            section_grid = tensor
        held = held_grid_lines(~free[section_grid])
        held = None if held is None else tuple(h.astype(np.float64) for h in held)
        if held is None or not free.any():
            continue
        grid = tuple(section_grid.shape) + ((big_f,) if n_f > 1 else ())
        g_section = np.where(free[section_grid], first[section_grid], -1)
        if n_f > 1:
            g = g_section[..., None] * big_f + np.arange(big_f)
            g = np.where(g_section[..., None] >= 0, g, n_dofs)
            lines = held + (np.zeros(big_f),)
        else:
            g = np.where(g_section >= 0, g_section, n_dofs)
            lines = held
        conn = np.asarray(scheme.variables.connectivity)
        touches = np.isin(conn, dirichlet).any(axis=1)
        fit = ~touches if (~touches).any() else np.ones_like(touches)
        interior[g[g < n_dofs]] = True
        per_patch[p] = (
            layout,
            grid,
            g,
            section_grid,
            lines,
            fit.astype(np.float64),
            _weight_rows(section, p, free),
        )
    if len(per_patch) < len(container.schemes):
        # A patch without a model would go to the closure whole (dense
        # chunks, damped by their overlap): measured worse than the cell
        # closures it replaces (physical-frame HB on rotated patches).
        return None

    groups = []
    for members in container.group_members:
        kept = [p for p in members if p in per_patch]
        if not kept:
            continue
        if len({(per_patch[p][0], per_patch[p][1]) for p in kept}) != 1:
            return None  # one layout per group (equal treedefs give one)
        slot_of = {p: s for s, p in enumerate(members)}
        first_patch = per_patch[kept[0]]
        groups.append(
            _GroupPlan(
                kept,
                [slot_of[p] for p in kept],
                first_patch[0],
                first_patch[1],
                np.stack([per_patch[p][2] for p in kept]),
                np.stack([per_patch[p][3] for p in kept]),
                tuple(
                    np.stack([per_patch[p][4][a] for p in kept])
                    for a in range(len(first_patch[4]))
                ),
                np.stack([per_patch[p][5] for p in kept]),
                [per_patch[p][6] for p in kept],
            )
        )
    if not groups:
        return None

    rest = ~interior
    cell_tables = _patch_cell_dofs(container, container.schemes)
    if closure == "strips":
        patterns = [
            container.extraction.patch_pattern(p) for p in range(len(container.schemes))
        ]
        blocks = _strip_blocks(rest & ~constrained, patterns, cell_tables, n_dofs)
        blocks += [np.array([g]) for g in np.flatnonzero(rest & constrained)]
    else:
        blocks, seen = [], set()
        for table in cell_tables:
            for row in table:
                dofs = np.unique(row)
                if not rest[dofs].any():
                    continue
                if closure == "interface":
                    dofs = dofs[rest[dofs]]
                key = dofs.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                blocks.append(dofs)
    # One table per width class: the Dirichlet singletons and the strips
    # padded to one width cost a dense product of the widest per singleton.
    buckets: dict = {}
    for dofs in blocks:
        width = 1 << int(np.ceil(np.log2(max(1, dofs.size))))
        buckets.setdefault(width, []).append(dofs)
    tables = []
    for width in sorted(buckets):
        patchset = PatchSet(buckets[width], n_dofs, cover=False)
        tables.append((patchset.idx, patchset.mask))
    return PatchPlan(n_dofs, groups, tuple(tables), int(interior.sum()), big_f)


def _strip_blocks(rest: np.ndarray, patterns: list, cell_tables: list, n_dofs: int):
    """Closure blocks of the ``"strips"`` rule: one per interface strip."""
    import scipy.sparse
    import scipy.sparse.csgraph

    dofs = np.flatnonzero(rest)
    if dofs.size == 0:
        return []
    pairs_g, pairs_p = [], []
    for p, pattern in enumerate(patterns):
        g = np.unique(pattern.indices)
        g = g[rest[g]]
        pairs_g.append(g)
        pairs_p.append(np.full(g.size, p))
    pairs_g, pairs_p = np.concatenate(pairs_g), np.concatenate(pairs_p)
    order = np.lexsort((pairs_p, pairs_g))
    pairs_g, pairs_p = pairs_g[order], pairs_p[order]
    starts = np.flatnonzero(np.r_[True, pairs_g[1:] != pairs_g[:-1]])
    groups: dict = {}
    for begin, end in zip(starts, np.r_[starts[1:], pairs_g.size]):
        groups.setdefault(tuple(pairs_p[begin:end].tolist()), []).append(
            int(pairs_g[begin])
        )
    keys = list(groups)
    merged = {key: list(groups[key]) for key in keys}
    for key in keys:
        for other in keys:
            if len(other) > len(key) and set(key) <= set(other):
                merged[key].extend(groups[other])
    rows, cols = [], []
    for table in cell_tables:
        for row in table:
            u = np.unique(row)
            u = u[rest[u]]
            if u.size > 1:
                rows.append(np.repeat(u, u.size))
                cols.append(np.tile(u, u.size))
    if rows:
        r, c = np.concatenate(rows), np.concatenate(cols)
    else:
        r = c = np.zeros(0, dtype=np.int64)
    adjacency = scipy.sparse.csr_matrix(
        (np.ones(r.size, dtype=np.int8), (r, c)), shape=(n_dofs, n_dofs)
    )
    blocks = []
    for key in keys:
        group = np.unique(np.asarray(merged[key], dtype=np.int64))
        if group.size <= STRIP_CAP:
            blocks.append(group)
            continue
        sub = adjacency[group][:, group].tocsr()
        visited, sequence = np.zeros(group.size, dtype=bool), []
        for start in range(group.size):
            if visited[start]:
                continue
            visit = scipy.sparse.csgraph.breadth_first_order(
                sub, start, directed=False, return_predecessors=False
            )
            visited[visit] = True
            sequence.append(visit)
        sequence = np.concatenate(sequence)
        size = STRIP_CAP // 2
        for begin in range(0, sequence.size, size):
            chunk = sequence[begin : begin + size]
            grown = np.unique(np.concatenate([chunk, sub[chunk].indices]))
            blocks.append(group[grown])
    return blocks


# ── Values (traced) ─────────────────────────────────────────────────────────


def _masked_fit(
    layout: Any, tables: Any, blocks: Any, mask: Any, model: str = "constant"
) -> tuple:
    """``(mass, stiff, coef)``: the Kronecker sum nearest the element matrices.

    ``model="constant"``: constant coefficients on the 1D matrices
    (``kronecker_sum_fit``); ``"separable"``: weighted 1D matrices, exact on a
    separable metric (``separable_kronecker_fit``, a polar sector).
    """
    from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
        kronecker_sum_fit,
        separable_kronecker_fit,
    )

    cells = np.arange(layout.n_elements)
    if model == "separable":
        return separable_kronecker_fit(layout, tables, blocks, cells, mask)
    mass, stiff, coef = kronecker_sum_fit(layout, tables, blocks, cells, mask)
    # A positive model whatever the fit: no negative mass term (the fit of
    # a pulled-back Laplacian gives one on a polar patch, whose radial and
    # angular coefficients vary as r and 1 / r), stiffness along every axis.
    top = scimba.xp.max(coef[1:])
    coef = scimba.xp.concatenate(
        [scimba.xp.maximum(coef[:1], 0.0), scimba.xp.maximum(coef[1:], 1e-3 * top)]
    )
    return tuple(mass), tuple(stiff), coef


def _factor_matrix(factor: Any, n_f: int, big_f: int, dtype: Any) -> Any:
    """The factor's extraction as a dense ``(n_F, N_F)`` array (traced weights)."""
    if factor is None:
        return scimba.xp.eye(n_f, dtype=dtype)
    table, weights = factor.row_table(0)
    rows = np.repeat(np.arange(n_f), table.shape[1])
    return scimba.at(scimba.xp.zeros((n_f, big_f), dtype=dtype))[
        rows, table.reshape(-1)
    ].add(scimba.xp.reshape(weights, (-1,)).astype(dtype))


def _group_data(
    container: Any,
    group: _GroupPlan,
    blocks: Any,
    diag: Any,
    n_f: int,
    big_f: int,
    model: str = "constant",
) -> tuple:
    """The fast-diagonalisation data of one group, stacked over its patches."""
    from scimba_jax.linear_approximation.galerkin.fem.stencil import dense_blocks
    from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
        SumFactorisedOperator,
        _global_fd_data,
        _jitted_axis_tables,
    )

    layout = group.layout
    slots = np.asarray(group.slots)
    own = dense_blocks(scimba.tree_util.tree_map(lambda a: a[slots], blocks))
    exact = False
    if isinstance(own, SumFactorisedOperator):
        model = scimba.vmap(lambda op: op._separable_model())(own)
        plan = own.plan
        exact = bool(
            plan.kronecker
            and all(e[1] == e[3] for e in plan.kept)
            and own.extra_cells is None
        )
    else:
        tables = [
            _jitted_axis_tables(container.schemes[p].variables.mesh, layout, 1)
            for p in group.members
        ]
        tables = scimba.tree_util.tree_map(lambda *t: scimba.xp.stack(t), *tables)
        model = scimba.vmap(lambda t, b, m: _masked_fit(layout, t, b, m, model))(
            tables, own, scimba.xp.asarray(group.fit_mask)
        )
    mass, stiff, coef = model
    if n_f > 1:
        # the factor axis in global coordinates: F^T M F, F^T K F
        _, factor, _, _ = _factor_of(container)
        f = _factor_matrix(factor, n_f, big_f, mass[-1].dtype)
        mass = mass[:-1] + (scimba.xp.einsum("ia,pij,jb->pab", f, mass[-1], f),)
        stiff = stiff[:-1] + (scimba.xp.einsum("ia,pij,jb->pab", f, stiff[-1], f),)
    winv = _inverse_weights(container, group)
    if n_f > 1:
        winv = winv[..., None] * scimba.xp.ones((big_f,), dtype=winv.dtype)
    gidx = scimba.xp.asarray(group.gidx)
    padded = scimba.xp.concatenate([diag, scimba.xp.ones((1,), dtype=diag.dtype)])
    # the local operator is W^-1 A W^-1 on the interior: its diagonal
    local_diag = scimba.xp.where(gidx < diag.shape[0], padded[gidx] * winv * winv, 1.0)
    lines = tuple(scimba.xp.asarray(line) for line in group.lines)
    vectors, denominator, free, scale = scimba.vmap(
        lambda mo, li, di: _global_fd_data(mo, li, di, not exact)
    )((mass, stiff, coef), lines, local_diag)
    return gidx, winv, vectors, denominator, free, scale


def _inverse_weights(container: Any, group: _GroupPlan) -> Any:
    """``(P, *section grid)``: ``1 / w`` on the free section rows, 0 elsewhere."""
    section, _, _, _ = _factor_of(container)
    out = []
    for slot, (p, rows) in enumerate(zip(group.members, group.weight_rows)):
        n_p = section.sizes[p]
        sign = (
            np.ones(n_p)
            if section.signs is None
            else section.signs[p].array.astype(np.float64)
        )
        base = np.where(sign != 0, 1.0 / np.where(sign != 0, sign, 1.0), 0.0)
        winv = scimba.xp.asarray(base)
        if rows is not None:
            local, slots, positions = rows
            w = section.weights[p][slots, positions]
            winv = scimba.at(winv)[local].set(1.0 / w)
        out.append(winv[group.sections[slot]])
    return scimba.xp.stack(out)


def _diagonal(triplets: tuple, n_dofs: int) -> Any:
    """``diag(A)`` from its triplets (the pattern static, the values traced)."""
    values, rows, cols = triplets
    on = np.flatnonzero(np.asarray(rows) == np.asarray(cols))
    return scimba.at(scimba.xp.zeros((n_dofs,), dtype=values.dtype))[
        np.asarray(rows)[on]
    ].add(values[on])


def setup_data(
    container: Any, plan: PatchPlan, matvec: Any, model: str = "constant"
) -> tuple:
    """Every value of the smoother, from the level's blocks (traceable).

    Args:
        container: The level's container.
        plan: Its :class:`PatchPlan`.
        matvec: The level's ``BlockMatvec`` (blocks and triplets).
        model: The patch model fitted to dense blocks (:func:`_masked_fit`).

    Returns:
        ``(groups, closure)``: per group the fast-diagonalisation data, and
        per width class ``(idx, mask, inverses)`` of the closure blocks.

    Raises:
        ValueError: If the operator has no triplets, or a concrete model is
            not positive.
    """
    from scimba_jax.linear_approximation.solvers.schwarz.local import (
        LOCAL_SOLVERS,
        dense_blocks_from_coo,
    )
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import (
        _device,
        _pad_identity,
    )

    triplets = matvec.coo()
    if triplets is None:
        raise ValueError("the patchwise smoother needs the operator's triplets.")
    diag = _diagonal(triplets, plan.n_dofs)
    _, per_group = matvec.blocks
    _, _, n_f, big_f = _factor_of(container)
    groups = []
    for group in plan.groups:
        index = next(
            g
            for g, members in enumerate(container.group_members)
            if set(group.members) <= set(members)
        )
        data = _group_data(container, group, per_group[index], diag, n_f, big_f, model)
        if not scimba.is_tracing(data[3]):
            if not float(scimba.xp.min(data[3])) > 0.0:
                raise ValueError("a patch model is not positive definite.")
        groups.append(data)
    closure = []
    for idx, mask in plan.closure:
        local = dense_blocks_from_coo(triplets, idx, idx.shape[1], plan.n_dofs)
        local = _pad_identity(local, mask)
        factor = LOCAL_SOLVERS["inverse"].factor(local)
        closure.append(
            (scimba.xp.asarray(idx), scimba.xp.asarray(mask), _device(factor))
        )
    return tuple(groups), tuple(closure)


# ── Application ─────────────────────────────────────────────────────────────


def _apply_group(data: tuple, padded: Any) -> Any:
    """``z (P, *grid)``: the patch solves of one group on the padded residual."""
    gidx, winv, vectors, denominator, free, scale = data
    t = mode_products(vectors, padded[gidx] * winv * scale, transpose=True)
    t = mode_products(vectors, t / denominator)
    return t * scale * free * winv


def _interior_apply(groups: tuple, n_dofs: int, r: Any) -> Any:
    padded = scimba.xp.concatenate([r, scimba.xp.zeros(1, dtype=r.dtype)])
    out = scimba.xp.zeros(n_dofs + 1, dtype=r.dtype)
    for data in groups:
        z = _apply_group(data, padded)
        out = scimba.at(out)[data[0].reshape(-1)].add(z.reshape(-1).astype(r.dtype))
    return out[:n_dofs]


def _closure_apply(closure: tuple, n_dofs: int, r: Any) -> Any:
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import _apply_patches

    out = scimba.xp.zeros_like(r)
    for table in closure:
        out = out + _apply_patches(table, (n_dofs, "inverse"), r)
    return out


def make_apply(data: tuple, sizes: tuple) -> Callable:
    """``r -> B r`` of the patchwise smoother (module level: a stable identity).

    Args:
        data: ``(groups, closure, dampings, matvec)`` (``matvec`` read by the
            multiplicative combination only).
        sizes: ``(n_dofs, combine)``.

    Returns:
        The action, flat to flat.
    """
    groups, closure, omegas, matvec = data
    n_dofs, combine = sizes

    def interior(r):
        return omegas[0] * _interior_apply(groups, n_dofs, r)

    def rest(r):
        return omegas[1] * _closure_apply(closure, n_dofs, r)

    if combine == "additive":
        return lambda r: interior(r) + rest(r)

    def symmetric(r):
        z = interior(r)
        z = z + rest(r - matvec(z))
        return z + interior(r - matvec(z))

    return symmetric


def _damping(apply: Callable, matvec: Callable, n_dofs: int) -> Any:
    """``1 / lambda_max(B_i A)`` when it exceeds 1, else 1 (an array, traceable)."""

    def iterate(start):
        def step(v, _):
            product = apply(matvec(v))
            norm = scimba.xp.linalg.norm(product)
            return product / scimba.xp.where(norm > 0, norm, 1.0), norm

        _, norms = scimba.lax.scan(step, start, None, length=POWER_ITERATIONS)
        return norms[-1]

    start = scimba.random.normal(scimba.random.key(1), (n_dofs,))
    start = start / scimba.xp.linalg.norm(start)
    traced = any(
        scimba.is_tracing(leaf)
        for leaf in scimba.tree_util.tree_leaves(matvec)
        if isinstance(leaf, scimba.Array)
    )
    estimate = (iterate(start) if traced else scimba.jit(iterate)(start)) * POWER_SAFETY
    return scimba.xp.where(estimate > 1.0, 1.0 / estimate, 1.0)


def patch_fd_state(
    container: Any,
    matvec: Any,
    closure: str = "strips",
    combine: str = "multiplicative",
    model: str = "constant",
) -> tuple | None:
    """``(data, sizes)`` of :func:`make_apply` for a container level, or ``None``.

    Args:
        container: The level's scheme.
        matvec: Its ``BlockMatvec``.
        closure: One of :data:`CLOSURES`.
        combine: One of :data:`COMBINES`.
        model: ``"constant"`` or ``"separable"`` (:func:`_masked_fit`).

    Returns:
        The state's data and sizes, or ``None`` where the smoother does not
        apply (not a scalar conforming container, no patch with a tensor
        model, an operator without blocks or triplets, a model that is not
        positive).

    Raises:
        ValueError: On an unknown combination.
    """
    if combine not in COMBINES:
        raise ValueError(f"combine={combine!r}: expected one of {COMBINES}")
    if not _is_container(container) or not hasattr(matvec, "blocks"):
        return None
    try:
        plan = build_plan(container, closure)
    except (TypeError, scimba.errors.ConcretizationTypeError):
        return None  # a layout the setup cannot read (a traced geometry)
    if plan is None:
        return None
    try:
        groups, rest = setup_data(container, plan, matvec, model)
    except ValueError:
        return None
    n = plan.n_dofs
    omegas = scimba.xp.stack(
        [
            _damping(lambda r: _interior_apply(groups, n, r), matvec, n),
            _damping(lambda r: _closure_apply(rest, n, r), matvec, n)
            if rest
            else scimba.xp.ones(()),
        ]
    )
    kept = matvec if combine == "multiplicative" else None
    return (groups, rest, omegas, kept), (n, combine)
