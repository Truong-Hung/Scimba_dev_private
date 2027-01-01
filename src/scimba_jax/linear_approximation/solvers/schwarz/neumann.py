"""Local problems assembled on the patch cells: Neumann, and Robin (ORAS).

The Dirichlet extraction ``R_i A R_i^T`` (``local.py``) is the local problem
with the artificial boundary held at zero. Summing instead the element
matrices of the patch's own cells gives the Neumann problem ``A_i^N`` (the
cells outside contribute nothing), and adding ``p int_Gamma u v`` on the
artificial boundary ``Gamma_i`` gives the Robin problem of the optimised
Schwarz methods (ORAS). ``A_i^N`` is also the left side of GenEO's local
eigenproblems (``coarse.py``). Constrained (Dirichlet) rows are identity
rows, as in the global operator; their columns are already zero (the element
matrices are those of the lifted residual).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.galerkin.fem.stencil import dense_blocks
from scimba_jax.linear_approximation.solvers.preconditioners import (
    _face_neighbours,
    _space_cell_dofs,
)


def cell_blocks(scheme: Any, dofsl: Any = None) -> tuple:
    """The element matrices of a one-space FE scheme and their DOF table.

    Args:
        scheme: An ``EllipticFEscheme`` on one space.
        dofsl: The linearisation point (zero by default).

    Returns:
        ``(table, blocks)``: ``(n_cells, kk)`` global flat DOFs (numpy) and
        ``(n_cells, kk, kk)`` matrices (traced inside a trace).

    Raises:
        NotImplementedError: For several spaces.
    """
    if _is_conforming_container(scheme):
        return _container_cell_blocks(scheme, dofsl)
    if len(getattr(scheme, "variables_list", [None])) != 1:
        raise NotImplementedError("local Neumann problems on one space only")
    point = scheme._initial_dofs() if dofsl is None else dofsl
    # The scheme's compiled, cached block assembly (called directly,
    # `element_matrices` ran op by op outside a trace: 474 compilations, 4.2 s
    # for an 8 x 8 Helmholtz ORAS freeze); inline when traced.
    blocks = type(scheme)._make_element_matrices_fn()(scheme, scimba.xp.asarray(point))
    if getattr(type(scheme), "element_matrices_and_residual", None) is not None:
        blocks = blocks[0]  # (blocks, residual)
    while not hasattr(blocks, "ndim"):
        # DG (cells, couplings), and nested (equation, space) pairs: the
        # first space's cell blocks
        blocks = blocks[0]
    n_cells = blocks.shape[0]
    size = math.prod(blocks.shape[1:3])
    table = _space_cell_dofs(scheme.variables, 0)
    return table, blocks.reshape(n_cells, size, size)


def _is_conforming_container(scheme: Any) -> bool:
    return getattr(scheme, "extraction", None) is not None and hasattr(
        scheme, "schemes"
    )


#: The compiled ``element_matrices`` of each container class.
_CONTAINER_BLOCKS: dict = {}


def _container_spread(scheme: Any) -> list:
    """Per patch ``(patch, table, x)``: each cell's global row and its ``X_c``."""
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        _cell_dofs,
        _patch_cell_dofs,
    )

    rows = _patch_cell_dofs(scheme, scheme.schemes)
    width = max(r.shape[1] for r in rows)
    out_dim = int(scheme.out_dim)
    extraction = scheme.extraction
    out = []
    for patch in range(len(scheme.schemes)):
        table = np.pad(
            rows[patch], ((0, 0), (0, width - rows[patch].shape[1])), mode="edge"
        )
        local = _cell_dofs(scheme.schemes[patch], 0)  # (n_cells, size) flat
        n_cells, size = local.shape
        node, comp = local // out_dim, local % out_dim
        cols, weights = extraction.row_table(patch)  # (n_p, k)
        wanted = cols[node] * out_dim + comp[..., None]  # (n_cells, size, k)
        # the first occurrence of each global DOF in its cell's row
        position = np.zeros(wanted.shape, dtype=np.int64)
        for cell in range(n_cells):
            unique, first = np.unique(table[cell], return_index=True)
            found = np.searchsorted(unique, wanted[cell])
            found = np.minimum(found, unique.size - 1)
            position[cell] = first[found]
        weight = scimba.xp.asarray(weights)[node]  # (n_cells, size, k)
        c_idx = np.broadcast_to(np.arange(n_cells)[:, None, None], wanted.shape)
        i_idx = np.broadcast_to(np.arange(size)[None, :, None], wanted.shape)
        x = scimba.at(scimba.xp.zeros((n_cells, size, width), dtype=weight.dtype))[
            c_idx, i_idx, position
        ].add(weight)
        out.append((patch, table, x))
    return out


def _container_cell_blocks(scheme: Any, dofsl: Any = None) -> tuple:
    """A conforming container's cell blocks in the global numbering."""
    cls = type(scheme)
    fn = _CONTAINER_BLOCKS.get(cls)
    if fn is None:
        fn = scimba.jit(lambda sp, d: cls.element_matrices(sp, d))
        _CONTAINER_BLOCKS[cls] = fn
    point = scheme._initial_dofs() if dofsl is None else dofsl
    _, per_group = fn(scheme, scimba.xp.reshape(scimba.xp.asarray(point), (-1,)))
    per_group = dense_blocks(per_group)  # the entries of a stencil
    where = {
        patch: (group, slot)
        for group, members in enumerate(scheme.group_members)
        for slot, patch in enumerate(members)
    }
    tables, blocks = [], []
    for patch, table, x in _container_spread(scheme):
        group, slot = where[patch]
        element = per_group[group][slot]
        n_cells = element.shape[0]
        size = math.prod(element.shape[1:3])
        element = scimba.xp.reshape(element, (n_cells, size, size))
        x = x.astype(element.dtype)
        tables.append(table)
        blocks.append(scimba.xp.einsum("cia,cij,cjb->cab", x, element, x))
    return np.concatenate(tables), scimba.xp.concatenate(blocks)


def _container_cut_masses(
    scheme: Any, patch_cells: list, table: np.ndarray, coupling: Any
) -> list:
    """Per core patch, the Robin masses of its cut faces on a conforming container."""
    spread = _container_spread(scheme)
    offsets = np.concatenate([[0], np.cumsum([t.shape[0] for _, t, _ in spread])])
    n_cells = int(offsets[-1])
    # every candidate (own global cell, mass) face once: interior faces of
    # each patch, both sides, then the interface faces, both sides
    own_cells, other_cells, masses = [], [], []
    for patch, _, x in spread:
        sub = scheme.schemes[patch]
        mesh = sub.variables.mesh
        left, right = _face_neighbours(mesh)
        left, right = np.asarray(left), np.asarray(right)
        if not left.size:
            continue
        face_ids = np.asarray(mesh.internal_faces_idx)
        for side, own, other in (("left", left, right), ("right", right, left)):
            m = _face_mass(sub, face_ids, own, side, coupling)
            xo = x[own].astype(m.dtype)
            own_cells.append(offsets[patch] + own)
            other_cells.append(offsets[patch] + other)
            masses.append(scimba.xp.einsum("fia,fij,fjb->fab", xo, m, xo))
    block = scheme.block_mesh
    if int(getattr(block, "n_interface_faces", 0)):
        # interface faces are boundary faces of each patch's mesh: their
        # masses there, from the interior cell (topology only: the traced
        # geometry of a solve is read by the patch's own face quadrature)
        pairs = np.asarray(block.interface_pairs)
        patch_l, patch_r, cell_l, cell_r = block.interface_topology()
        patch_l, patch_r = np.asarray(patch_l), np.asarray(patch_r)
        cell_l, cell_r = np.asarray(cell_l), np.asarray(cell_r)
        x_of = {patch: x for patch, _, x in spread}
        sides = (
            (patch_l, pairs[:, 1], cell_l, patch_r, cell_r),
            (patch_r, pairs[:, 3], cell_r, patch_l, cell_l),
        )
        for patches, faces, cells, other_p, other_c in sides:
            for patch in np.unique(patches):
                pick = np.flatnonzero((patches == patch) & (faces >= 0))
                if not pick.size:
                    continue
                sub = scheme.schemes[int(patch)]
                m = _face_mass(sub, faces[pick], cells[pick], "interior", coupling)
                xo = x_of[int(patch)][cells[pick]].astype(m.dtype)
                own_cells.append(offsets[patch] + cells[pick])
                other_cells.append(offsets[other_p[pick]] + other_c[pick])
                masses.append(scimba.xp.einsum("fia,fij,fjb->fab", xo, m, xo))
    own = np.concatenate(own_cells)
    other = np.concatenate(other_cells)
    stacked = scimba.xp.concatenate(masses)
    out = []
    for cells in patch_cells:
        inside = np.zeros(n_cells, dtype=bool)
        inside[np.asarray(cells)] = True
        cut = np.flatnonzero(inside[own] & ~inside[other])
        out.append((own[cut], stacked[cut]))
    return out


#: The compiled ``interior_face_blocks`` of each DG scheme class.
_FACE_BLOCKS: dict = {}


def dg_face_blocks(scheme: Any, dofsl: Any = None) -> tuple | None:
    """A DG scheme's interior-face blocks ``LL, LR, RL, RR``, ``(n_faces, kk, kk)``.

    In the order of ``_face_neighbours``; None for a continuous space.

    Args:
        scheme: A one-space scheme.
        dofsl: The linearisation point (zero by default).

    Returns:
        ``(ll, lr, rl, rr)``, or None.
    """
    face_blocks = getattr(type(scheme), "interior_face_blocks", None)
    if hasattr(scheme.variables, "connectivity") or face_blocks is None:
        return None
    fn = _FACE_BLOCKS.get(type(scheme))
    if fn is None:
        fn = scimba.jit(lambda sp, d: face_blocks(sp, d)[2:])
        _FACE_BLOCKS[type(scheme)] = fn
    point = scheme._initial_dofs() if dofsl is None else dofsl
    from_left, from_right = fn(scheme, scimba.xp.asarray(point))
    if from_left is None:
        return None
    (ll, lr), (rl, rr) = from_left, from_right
    size = math.prod(ll.shape[1:3])
    return tuple(b.reshape(b.shape[0], size, size) for b in (ll, lr, rl, rr))


def complex_robin(beta_re: float, beta_im: float) -> np.ndarray:
    """The transmission ``d_n u + (beta_re + i beta_im) u`` on ``(u_Re, u_Im)``.

    The 2 x 2 matrix of ``ComplexRobin`` in the sign convention of
    ``HelmholtzWeakForm`` (``-(beta u) v``): the impedance condition of a
    Helmholtz ORAS is ``complex_robin(0, -k)`` (``d_n u - i k u``, the
    ``Sommerfeld`` condition on the artificial boundary).

    Args:
        beta_re: Real part of ``beta``.
        beta_im: Imaginary part of ``beta``.

    Returns:
        ``(2, 2)``, for ``Schwarz(transmission=...)``.
    """
    return -np.array([[beta_re, -beta_im], [beta_im, beta_re]], dtype=float)


#: The traces a Robin term of a vector element can pair.
TRACES = (None, "normal", "tangential")


def _face_mass(
    scheme: Any,
    faces: np.ndarray,
    cells: np.ndarray,
    side: str,
    coupling: Any,
    trace: str | None = None,
) -> Any:
    """``int_F phi_i phi_j`` (x) ``coupling`` on each face, from ``cells``' side."""
    variables = scheme.variables
    mesh, basis = variables.mesh, variables.trial_basis
    unit = getattr(mesh, "wants_unit_cell_points", False)
    vector = getattr(basis, "dof_layout", None) is not None
    signs = getattr(variables, "signs", None) if vector else None

    def one(face, cell):
        w, x = mesh._local_weights_points_interface(face)
        x_hat = mesh.face_unit_cell_points(face, side) if unit else None

        def at(xq, xh):
            return basis_values(basis, cell, xq, xh)[0]  # (nb, components)

        if x_hat is None:
            phi = scimba.vmap(lambda xq: at(xq, None))(x)
        else:
            phi = scimba.vmap(at)(x, x_hat)
        if not vector:
            phi = phi[:, :, 0]
            return scimba.xp.einsum("q,qi,qj->ij", w, phi, phi)
        normal = scimba.xp.broadcast_to(
            scimba.xp.asarray(mesh._local_unit_normals_interface(face)).reshape(
                -1, phi.shape[-1]
            ),
            (phi.shape[0], phi.shape[-1]),
        )
        if trace == "normal":
            phi = scimba.xp.einsum("qid,qd->qi", phi, normal)[..., None]
        elif trace == "tangential":
            if phi.shape[-1] == 2:  # u x n, a scalar in 2D
                phi = (
                    phi[..., 0] * normal[:, None, 1] - phi[..., 1] * normal[:, None, 0]
                )[..., None]
            else:
                phi = scimba.xp.cross(phi, normal[:, None, :])
        mass = scimba.xp.einsum("q,qic,qjc->ij", w, phi, phi)
        if signs is not None:
            s = signs[cell]
            mass = mass * s[:, None] * s[None, :]
        return mass

    mass = scimba.vmap(one)(scimba.xp.asarray(faces), scimba.xp.asarray(cells))
    out_dim = int(variables.dofsl.shape[-1])
    # the components coupled by `coupling`, in the (node, component) order
    return scimba.xp.einsum("fij,ab->fiajb", mass, scimba.xp.asarray(coupling)).reshape(
        mass.shape[0], mass.shape[1] * out_dim, mass.shape[2] * out_dim
    )


def local_problems(
    scheme: Any,
    patch_cells: list,
    patchset: Any,
    robin: Any = 0.0,
    constrained: np.ndarray | None = None,
    dofsl: Any = None,
    trace: str | None = None,
    patches: tuple | None = None,
    shared: dict | None = None,
    robin_scale: Any = None,
) -> np.ndarray:
    """``A_i^N + p M_Gamma_i`` on each core patch, in its padded slots.

    Args:
        scheme: A one-space FE scheme.
        patch_cells: The cells of each core patch (``Subdomains.cells``).
        patchset: The ``PatchSet`` of the same patches (closure DOFs).
        robin: ``p`` (a float, every component alike) or an ``(out_dim,
            out_dim)`` matrix coupling the components (``complex_robin``);
            0 or None is the Neumann problem.
        constrained: The constrained DOFs (identity rows).
        dofsl: The linearisation point.
        trace: For a vector element, the trace the Robin term pairs:
            ``"normal"`` (H(div)), ``"tangential"`` (H(curl)) or None (the
            whole vectors).
        patches: ``(first, last)``: only the core patches ``first <= i <
            last`` (a slice of the result in memory ``(last - first) *
            width^2``, for set-ups that factor the patches a few at a time).
        shared: A dict the caller keeps across the calls of one set-up: the
            element matrices (and DG face blocks) are computed once and stored
            in it.
        robin_scale: A scalar multiplying ``p`` (traced or not), or None:
            ``robin_scale * p`` is the transmission. The Robin masses are
            linear in ``p``, so a value that varies over a batch (``p = k``
            per frequency) is a leaf, and ``p`` itself the static unit.

    Returns:
        ``(n_core, width, width)`` (``(last - first, ...)`` with ``patches``);
        padded slots carry the identity, traced
        when the element matrices are. A patch cell with a DOF outside its
        patch (not the closure rule) raises in ``_slots``.

    """
    shared = {} if shared is None else shared
    if "cells" not in shared:
        shared["cells"] = cell_blocks(scheme, dofsl)
    table, blocks = shared["cells"]
    width = patchset.width
    first, last = (0, len(patch_cells)) if patches is None else patches
    constrained = (
        np.zeros(0, dtype=np.int64) if constrained is None else np.asarray(constrained)
    )
    coupling = None
    container_masses = None
    if _is_conforming_container(scheme):
        # CG patches glued through E: no face term; the Robin masses of the
        # cut faces from each cell's own patch, spread through E
        faces = None
        left = right = face_ids = None
        if robin is not None and np.any(np.asarray(robin) != 0):
            coupling = np.asarray(robin, dtype=float)
            if coupling.ndim == 0:
                coupling = float(coupling) * np.eye(int(scheme.out_dim))
            if "container_masses" not in shared:
                shared["container_masses"] = _container_cut_masses(
                    scheme, patch_cells, table, coupling
                )
            container_masses = shared["container_masses"]
            coupling = None  # the cut faces below are the container's
    else:
        # DG: the cell blocks hold the LL / RR of every face of the cell; a
        # cut face's is taken away (no flux through the artificial
        # boundary), the faces inside the patch add their LR / RL
        if "faces" not in shared:
            shared["faces"] = dg_face_blocks(scheme, dofsl)
        faces = shared["faces"]
        mesh = scheme.variables.mesh
        left, right = _face_neighbours(mesh)
        face_ids = np.asarray(mesh.internal_faces_idx)
        out_dim = int(scheme.variables.dofsl.shape[-1])
        if robin is not None and np.any(np.asarray(robin) != 0):
            coupling = np.asarray(robin, dtype=float)
            if coupling.ndim == 0:
                coupling = float(coupling) * np.eye(out_dim)
    # Index structure in numpy (static); the values of every patch in ONE
    # scatter (a loop of one scatter per patch unrolls, under the solve's
    # trace, into a graph that grows with the number of patches).
    n_core = last - first
    # Per cell (or cut face) of each patch, its slots: `(n, k)` int32 tables,
    # constants of the compiled solve; the `(n, k, k)` (row, column) pairs are
    # broadcast inside the computation, k times lighter than tabulating them.
    patch_of, slot_rows, sources = [], [], []
    face_patch, face_slot_rows, face_keys = [], [], []
    pair_patch, pair_rows, pair_cols, pair_faces = [], [], [], []
    held = np.zeros((n_core, width), dtype=bool)
    for i in range(first, last):
        cells = np.asarray(patch_cells[i])
        dofs = patchset.idx[i][patchset.mask[i] > 0]
        i -= first
        patch_of.append(np.full(len(cells), i, dtype=np.int32))
        slot_rows.append(_slots(dofs, table[cells]).astype(np.int32))
        sources.append(cells)
        if coupling is not None or faces is not None:
            inside = np.zeros(table.shape[0], dtype=bool)
            inside[cells] = True
            for s_index, (own, other) in enumerate(((left, right), (right, left))):
                cut = np.flatnonzero(inside[own] & ~inside[other])
                if not len(cut):
                    continue
                face_patch.append(np.full(len(cut), i, dtype=np.int32))
                face_slot_rows.append(_slots(dofs, table[own[cut]]).astype(np.int32))
                face_keys.append(np.stack([cut, np.full(len(cut), s_index)], 1))
            if faces is not None:
                both = np.flatnonzero(inside[left] & inside[right])
                pair_patch.append(np.full(len(both), i, dtype=np.int32))
                pair_rows.append(_slots(dofs, table[left[both]]).astype(np.int32))
                pair_cols.append(_slots(dofs, table[right[both]]).astype(np.int32))
                pair_faces.append(both)
        held[i, np.flatnonzero(np.isin(dofs, constrained))] = True
        held[i, len(dofs) :] = True
    out = _scatter_blocks(
        scimba.xp.zeros((n_core, width, width)),
        np.concatenate(patch_of),
        np.concatenate(slot_rows),
        blocks[np.concatenate(sources)],
    )
    if container_masses is not None:
        cut_patch, cut_rows, cut_values = [], [], []
        for i in range(first, last):
            cells, values = container_masses[i]
            if not len(cells):
                continue
            dofs = patchset.idx[i][patchset.mask[i] > 0]
            cut_patch.append(np.full(len(cells), i - first, dtype=np.int32))
            cut_rows.append(_slots(dofs, table[cells]).astype(np.int32))
            cut_values.append(values)
        if cut_patch:
            values = scimba.xp.concatenate(cut_values).astype(out.dtype)
            if robin_scale is not None:
                values = robin_scale * values
            out = _scatter_blocks(
                out,
                np.concatenate(cut_patch),
                np.concatenate(cut_rows),
                values,
            )
    if faces is not None and face_keys:
        # the cut faces' own-side diagonal blocks, taken away
        ll, lr, rl, rr = faces
        keys = np.concatenate(face_keys)
        own_blocks = scimba.xp.where(
            scimba.xp.asarray(keys[:, 1] == 0)[:, None, None],
            ll[keys[:, 0]],
            rr[keys[:, 0]],
        )
        out = _scatter_blocks(
            out,
            np.concatenate(face_patch),
            np.concatenate(face_slot_rows),
            -own_blocks,
        )
    if faces is not None and pair_faces:
        ll, lr, rl, rr = faces
        both = np.concatenate(pair_faces)
        patch = np.concatenate(pair_patch)
        rows, cols = np.concatenate(pair_rows), np.concatenate(pair_cols)
        out = _scatter_pairs(out, patch, rows, cols, lr[both])
        out = _scatter_pairs(out, patch, cols, rows, rl[both])
    if coupling is not None and face_keys:
        keys = np.concatenate(face_keys)
        # each cut (face, side) of ALL the patches once (the masses are small
        # and shared by the calls of a set-up), gathered for the patches here
        if "masses" not in shared:
            shared["masses"] = _cut_masses(
                scheme, patch_cells, table, (left, right), face_ids, coupling, trace
            )
        codes, stacked = shared["masses"]
        found = np.searchsorted(codes, keys[:, 0] * 2 + keys[:, 1])
        masses = stacked[found]
        if robin_scale is not None:
            masses = robin_scale * masses
        out = _scatter_blocks(
            out,
            np.concatenate(face_patch),
            np.concatenate(face_slot_rows),
            masses,
        )
    # identity rows: the constrained DOFs and the padding
    return scimba.xp.where(
        scimba.xp.asarray(held)[:, :, None], scimba.xp.eye(width)[None], out
    )


def _cut_masses(
    scheme: Any,
    patch_cells: list,
    table: np.ndarray,
    neighbours: tuple,
    face_ids: np.ndarray,
    coupling: np.ndarray,
    trace: str | None,
) -> tuple:
    """The Robin masses of every face some patch cuts, one per (face, side)."""
    left, right = neighbours
    codes = []
    for cells in patch_cells:
        inside = np.zeros(table.shape[0], dtype=bool)
        inside[np.asarray(cells)] = True
        for s_index, (own, other) in enumerate(((left, right), (right, left))):
            codes.append(np.flatnonzero(inside[own] & ~inside[other]) * 2 + s_index)
    unique = np.unique(np.concatenate(codes))
    masses, positions = [], []
    for s_index, side, own in ((0, "left", left), (1, "right", right)):
        where = np.flatnonzero(unique % 2 == s_index)
        pick = unique[where] // 2
        masses.append(
            _face_mass(scheme, face_ids[pick], own[pick], side, coupling, trace)
        )
        positions.append(where)
    order = np.concatenate(positions)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return unique, scimba.xp.concatenate(masses)[rank]


def _scatter_blocks(out: Any, patch: np.ndarray, slots: np.ndarray, values: Any):
    """``out[p, slots_i, slots_j] += values`` for each ``(n, k, k)`` block."""
    return _scatter_pairs(out, patch, slots, slots, values)


def _scatter_pairs(out: Any, patch: Any, rows: Any, cols: Any, values: Any):
    """``out[p, rows_i, cols_j] += values`` for each ``(n, k, k)`` block."""
    n = rows.shape[0]
    step = 1 << max(0, n.bit_length() - 4)
    extra = -n % step
    if extra:
        patch = np.concatenate([np.asarray(patch), np.zeros(extra, np.int32)])
        rows = np.concatenate([rows, np.zeros((extra,) + rows.shape[1:], rows.dtype)])
        cols = np.concatenate([cols, np.zeros((extra,) + cols.shape[1:], cols.dtype)])
        values = scimba.xp.concatenate(
            [values, scimba.xp.zeros((extra,) + tuple(values.shape[1:]), values.dtype)]
        )
    return _scatter_pairs_jit(out, patch, rows, cols, values)


@scimba.jit
def _scatter_pairs_jit(out: Any, patch: Any, rows: Any, cols: Any, values: Any):
    """The scatter of :func:`_scatter_pairs` (one program per shape)."""
    n, k = rows.shape
    p = scimba.xp.broadcast_to(scimba.xp.asarray(patch)[:, None, None], (n, k, k))
    r = scimba.xp.broadcast_to(scimba.xp.asarray(rows)[:, :, None], (n, k, k))
    c = scimba.xp.broadcast_to(scimba.xp.asarray(cols)[:, None, :], (n, k, k))
    return scimba.at(out)[p, r, c].add(values)


def _slots(dofs: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Positions of ``wanted`` DOFs among a patch's sorted ``dofs``."""
    slots = np.searchsorted(dofs, wanted)
    clipped = np.minimum(slots, len(dofs) - 1)
    if np.any(dofs[clipped] != wanted):
        raise ValueError(
            "a local Neumann problem needs the closure rule: every DOF of the "
            "patch's cells in the patch"
        )
    return clipped
