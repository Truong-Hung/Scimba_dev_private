"""One Schwarz method for smoothers, preconditioners and solvers.

``M^-1 = sum_i R_i^T D_i A_i^-1 R_i`` over patches ``i`` given by a rule
(``patches.py``), with the local blocks ``A_i = R_i A R_i^T`` (``local.py``)
solved by a local solver, combined additively, restricted (RAS: ``D_i`` the
0/1 partition of the owner) or multiplicatively (colour by colour, two
patches of a colour disjoint). The same object serves as a multigrid
smoother (``setup`` / ``smooth``, the ``AbstractSmoother`` contract), as a
Krylov preconditioner (``build``, with its transpose for the adjoint), and as
a stationary solver (``solve``). notes/schwarz_dd_plan.md.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import os
import threading
from typing import Any, Callable

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

import scimba
from scimba_jax.linear_approximation.solvers.preconditioners import (
    _batched,
    coupling_edges,
    refuse_frozen_in_batch,
)
from scimba_jax.linear_approximation.solvers.schwarz.local import (
    BANDED_MAX_SHARE,
    BANDED_MIN_WIDTH,
    LOCAL_SOLVERS,
    BandedLU,
    BorderedBandedLU,
    DenseInverse,
    SparseLocal,
    batched_matvec,
    dense_blocks_from_coo,
    gather_in_bounds,
    in_precision,
    local_product,
    patch_rows,
    probe_colours,
    probe_dense_blocks,
    row_cost,
    row_lengths,
    scatter_add_in_bounds,
    sparse_blocks_from_coo,
    sparse_patch_plan,
    summed_structure,
    symmetric_rows,
)
from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
    TRACES,
    local_problems,
)
from scimba_jax.linear_approximation.solvers.schwarz.patches import (
    PatchSet,
    Subdomains,
    _cell_graph,
    _cell_table,
    cells_per_dof,
    constrained_dofs,
    dofs_of_cells,
    grow,
    value_key,
)
from scimba_jax.linear_approximation.solvers.smoothers import (
    AbstractSmoother,
    SmootherState,
    face_patches,
)
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.host_graph import padded_groups
from scimba_jax.utils.memory import release_freed_memory
from scimba_jax.utils.scimba_pytree import ScimbaPytree, array_digest

#: Floor of the default chunk budget, in real bytes of local blocks assembled
#: and inverted at a time (the default ``chunk``): a chunk's transients are a
#: few times this.
CHUNK_BYTES = 512 << 20
#: Share of the available memory a chunk may use, transients included.
CHUNK_RAM_FRACTION = 0.25
#: Measured peak of a chunk over its real blocks (2 to 6 times): the budget is
#: the memory share divided by this.
CHUNK_TRANSIENT_FACTOR = 4
#: Ceiling of the default chunk budget.
CHUNK_BYTES_MAX = 2 << 30
#: Environment variable fixing the chunk budget, in MB (read at each set-up).
CHUNK_ENV = "SCIMBA_SCHWARZ_CHUNK_MB"


def available_memory() -> int | None:
    """Bytes of memory available now (``psutil`` if installed, else Linux), or None."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) << 10  # kB
    except (OSError, ValueError, IndexError):
        pass
    return None


def chunk_bytes() -> int:
    """The chunk budget: real bytes of local blocks handled at a time.

    ``SCIMBA_SCHWARZ_CHUNK_MB`` when set; otherwise ``CHUNK_RAM_FRACTION`` (a
    quarter) of the available memory divided by ``CHUNK_TRANSIENT_FACTOR``
    (a chunk peaks at 2 to 6 times its blocks), capped at
    ``CHUNK_BYTES_MAX`` (2 GB) and never below ``CHUNK_BYTES`` (512 MB, also
    the value when the available memory cannot be read). A bigger budget is
    faster only while the set-up still fits in memory: more subdomains with a
    coarse space usually cost less than a bigger chunk.

    Returns:
        The budget in bytes.
    """
    given = os.environ.get(CHUNK_ENV)
    if given:
        return max(1, int(float(given) * (1 << 20)))
    available = available_memory()
    if available is None:
        return CHUNK_BYTES
    share = int(CHUNK_RAM_FRACTION * available) // CHUNK_TRANSIENT_FACTOR
    return max(CHUNK_BYTES, min(CHUNK_BYTES_MAX, share))


COMBINES = ("additive", "restricted", "multiplicative")
COARSE_MODES = ("additive", "hybrid")
SWEEP_COLOURS = ("overlap", "coupling")

#: Patch topology per (rule, coupling, scheme class, mesh, size): what a
#: relinearisation under a jit cannot recompute, read back from the eager setup.
_TOPOLOGY = BoundedCache(32)
#: The probing colouring of the same levels, computed only by the probing path.
_PROBING = BoundedCache(32)


#: The operator's triplets, held for the duration of one set-up of this thread:
#: the patches and the stars both read them (one assembly of the entries).
_SCRATCH = threading.local()


@contextlib.contextmanager
def _sharing_triplets():
    """Within it, :func:`_triplets` assembles an operator's entries once."""
    outer = getattr(_SCRATCH, "open", False)
    _SCRATCH.open = True
    try:
        yield
    finally:
        if not outer:
            _SCRATCH.open = False
            _SCRATCH.held = None


def _triplets(matvec: Callable) -> Any:
    """``matvec.coo()``, kept for the other readers of the same set-up."""
    held = getattr(_SCRATCH, "held", None)
    if held is not None and held[0] is matvec:
        return held[1]
    triplets = matvec.coo() if hasattr(matvec, "coo") else None
    if getattr(_SCRATCH, "open", False):
        _SCRATCH.held = (matvec, triplets)
    return triplets


def _apply_patches(data: tuple, sizes: tuple, r: Any, transpose: bool = False) -> Any:
    """``sum_i R_i^T D_i A_i^-1 R_i r`` over the patches in ``data``."""
    if len(sizes) == 3:
        # the patches and the stars of the singular points, each its own solver
        main, stars = data
        return _apply_patches(main, sizes[:2], r, transpose) + _apply_patches(
            stars, (sizes[0], sizes[2]), r, transpose
        )
    n_dofs, solver = sizes
    solver = LOCAL_SOLVERS[solver]
    padded = scimba.xp.concatenate([r, scimba.xp.zeros(1, dtype=r.dtype)])
    if len(data) == 4:
        idx, rows_idx, scale, rows = data
        if transpose:
            z = solver.solve(rows, padded[rows_idx] * scale, transpose=True)
            target = idx
        else:
            z = solver.solve(rows, padded[idx]) * scale
            target = rows_idx
    else:
        idx, scale, factor = data
        target = idx
        if transpose:
            z = solver.solve(factor, padded[idx] * scale, transpose=True)
        else:
            z = solver.solve(factor, padded[idx]) * scale
    out = scimba.xp.zeros(n_dofs + 1, dtype=z.dtype)
    return scimba.at(out)[target].add(z)[:n_dofs]


def _owned_plan(
    solver_name: str, patchset: PatchSet, weight: np.ndarray
) -> tuple | None:
    """Which rows of each inverse the restricted layout keeps."""
    solver = LOCAL_SOLVERS[solver_name]
    if getattr(solver, "take_rows", None) is None:
        return None
    unit = solver.row_unit
    owned = patchset.partition("owner") > 0  # (n_patch, width)
    if unit > 1:
        groups = owned.reshape(owned.shape[0], -1, unit)
        if np.any(groups.any(-1) != groups.all(-1)):
            return None  # a node's components owned by different patches
        owned = groups[..., 0]  # by node
    counts = owned.sum(axis=1)
    n_rows = max(1, int(counts.max()))
    if n_rows * unit >= patchset.width:
        return None
    rank = np.cumsum(owned, axis=1) - 1
    slots = np.zeros((owned.shape[0], n_rows), dtype=np.int64)
    real = np.zeros((owned.shape[0], n_rows), dtype=bool)
    patch, slot = np.nonzero(owned)
    slots[patch, rank[patch, slot]] = slot
    real[patch, rank[patch, slot]] = True
    # the owned DOFs, component by component for a node
    dof_slots = (slots[:, :, None] * unit + np.arange(unit)).reshape(len(slots), -1)
    real = np.repeat(real, unit, axis=1)
    rows_idx = np.where(
        real, np.take_along_axis(patchset.idx, dof_slots, axis=1), patchset.n_dofs
    )
    return slots, rows_idx, real * weight[:, None]


def _owned_rows(
    solver_name: str,
    patchset: PatchSet,
    factor: Any,
    weight: np.ndarray,
    placed: bool = False,
) -> tuple | None:
    """The restricted layout: each patch's owned rows of its inverse."""
    plan = _owned_plan(solver_name, patchset, weight)
    if plan is None:
        return None
    slots, rows_idx, scale = plan
    rows = factor if placed else LOCAL_SOLVERS[solver_name].take_rows(factor, slots)
    return (
        scimba.xp.asarray(patchset.idx),
        scimba.xp.asarray(rows_idx),
        scimba.xp.asarray(scale),
        _device(rows),
    )


def _colour_groups(patchset: PatchSet) -> np.ndarray:
    """``(n_groups, widest)`` patch indices of each sweep colour, padded with -1."""
    colours = patchset.sweep
    groups = [np.flatnonzero(colours == c) for c in np.unique(colours)]
    mean = -(-sum(len(g) for g in groups) // len(groups))
    if max(len(g) for g in groups) > 2 * mean:
        groups = [g[k : k + mean] for g in groups for k in range(0, len(g), mean)]
    owner = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    return padded_groups(owner, (np.concatenate(groups),), len(groups), (-1,))[0]


#: :func:`_width_classes` splits a colour when the split stores at most this
#: share of its padded entries.
WIDTH_SPLIT_SHARE = 0.75


def _width_classes(members: list, lengths: np.ndarray) -> list:
    """Each colour's patches in at most two groups by width."""
    out, colour_of = [], []
    for colour, m in enumerate(members):
        width = np.maximum(lengths[m], 1)
        order = np.argsort(-width, kind="stable")
        sorted_w = width[order].astype(float)
        n = len(m)
        if n < 2:
            out.append(m)
            colour_of.append(colour)
            continue
        k = np.arange(1, n)
        cost = k * sorted_w[0] ** 2 + (n - k) * sorted_w[1:] ** 2
        best = int(np.argmin(cost))
        if cost[best] > WIDTH_SPLIT_SHARE * n * sorted_w[0] ** 2:
            out.append(m)
            colour_of.append(colour)
            continue
        out.append(np.sort(m[order[: best + 1]]))
        out.append(np.sort(m[order[best + 1 :]]))
        colour_of += [colour, colour]
    return out, colour_of


def _make_apply(data: tuple, sizes: tuple) -> Callable:
    """``r -> M^-1 r`` (module level: a stable identity for the state)."""
    return lambda r: _apply_patches(data, sizes, r)


def _flat(grouped: tuple) -> tuple:
    """The colour-grouped data as flat patches (padding rows weigh zero)."""
    return scimba.tree_util.tree_map(
        lambda a: a.reshape((-1,) + tuple(a.shape[2:])), grouped
    )


def _make_apply_grouped(data: tuple, sizes: tuple) -> Callable:
    """``r -> M^-1 r`` (additive) from the data grouped by colour."""
    main = data[0] if len(sizes) == 3 else data
    if isinstance(main, SweepGroups):
        n_dofs = sizes[0]

        def apply(r):
            out = main.apply(r, n_dofs)
            if len(sizes) == 3:
                out = out + _apply_patches(data[1], (n_dofs, sizes[2]), r)
            return out

        return apply
    if len(sizes) == 3:  # with the stars, kept flat
        return lambda r: _apply_patches((_flat(data[0]), data[1]), sizes, r)
    return lambda r: _apply_patches(_flat(data), sizes, r)


class SweepGroups(ScimbaPytree):
    """The multiplicative sweep's data, one entry per colour, each its own arrays.

    Per colour ``(idx, inverse, rows)``: the colour's patches only, padded to
    the colour's widest patch (not to the widest of all), their dense
    inverses with the weights ``D_i`` folded into their rows (``D_i A_i^-1``:
    a product after the reduction made XLA fuse it into the scatter, twice as
    long), and, when the sweep reads its residuals locally, the operator's
    rows at every slot (:func:`~.local.patch_rows`; None otherwise).
    Separate arrays per colour, not one stacked array sliced per colour:
    XLA on the CPU copies a slice of a stacked array (and runs the
    product on it single-threaded), 1.8 against 0.4 ms per colour on JET's Q2
    level (solvers NOTES, "Sweep by colour groups").

    Args:
        groups: The per-group tuples.
        colours: The colour of each group (:func:`_width_classes` cuts a
            colour in two); None: one group per colour.
    """

    groups: Any = None
    colours: tuple | None = None

    def __init__(self, groups: tuple, colours: tuple | None = None):
        self.groups = tuple(groups)
        self.colours = None if colours is None else tuple(int(c) for c in colours)

    @property
    def local(self) -> bool:
        """Whether the colours carry the operator's rows (local residuals)."""
        return self.groups[0][2] is not None

    def apply(self, r: Any, n_dofs: int, transpose: bool = False) -> Any:
        """``sum_i R_i^T D_i A_i^-1 R_i r`` over every patch (the additive operator)."""
        padded = scimba.xp.concatenate([r, scimba.xp.zeros(1, dtype=r.dtype)])
        out = scimba.xp.zeros(n_dofs + 1, dtype=r.dtype)
        for idx, inverse, _ in self.groups:
            z = _group_solve(inverse, padded[idx], transpose)
            out = scimba.at(out)[idx].add(z)
        return out[:n_dofs]


def _group_solve(inverse: Any, r: Any, transpose: bool) -> Any:
    """``D_i A_i^-1 r_i`` (or ``A_i^-T D_i r_i``) of a colour's patches."""
    low = r.astype(inverse.dtype)  # in the factors' precision, back after
    return batched_matvec(inverse, low, transpose).astype(r.dtype)


class _GroupsPlan:
    """Host plan of :class:`SweepGroups`: the colours' patches, widths and rows.

    Args:
        members: Per group, its patch indices.
        widths: Per group, its widest patch.
        matrix: The operator's CSR for local residuals, or None.
        colours: The colour of each group, or None (one group per colour).
    """

    def __init__(
        self, members: list, widths: list, matrix: Any, colours: list | None = None
    ):
        self.members = members
        self.widths = widths
        self.matrix = matrix
        self.colours = colours
        n = sum(len(m) for m in members)
        self.group_of = np.empty(n, dtype=np.int64)
        self.position = np.empty(n, dtype=np.int64)
        for g, m in enumerate(members):
            self.group_of[m] = g
            self.position[m] = np.arange(len(m))


def _make_apply_transpose(data: tuple, sizes: tuple) -> Callable:
    """``r -> M^-T r``."""
    return lambda r: _apply_patches(data, sizes, r, transpose=True)


def _dim_of(scheme: Any) -> int:
    """The space dimension of a scheme or container (2 by default)."""
    for owner in (scheme, getattr(scheme, "schemes", [None])[0]):
        dim = getattr(
            getattr(getattr(owner, "variables", None), "mesh", None), "dim", None
        )
        if dim is not None:
            return int(dim)
    return 2


def _with_shared_block(blocks: list, n_dofs: int, dim: int) -> list:
    """``blocks`` and one more: the DOFs held by more blocks than a regular vertex."""
    if not blocks:
        return blocks
    count = np.bincount(
        np.concatenate([np.asarray(b, dtype=np.int64).reshape(-1) for b in blocks]),
        minlength=n_dofs,
    )
    shared = np.flatnonzero(count > 2**dim)
    width = max(np.asarray(b).size for b in blocks)
    if 0 < shared.size <= width:
        return [*blocks, shared]
    return blocks


def _star_blocks(scheme: Any, blocks: list, n_dofs: int, rule: Subdomains) -> list:
    """The stars of the singular points: DOF sets of the cells around them."""
    count = np.bincount(
        np.concatenate([np.asarray(b, dtype=np.int64).reshape(-1) for b in blocks]),
        minlength=n_dofs,
    )
    shared = count > 2 ** _dim_of(scheme)
    if not shared.any():
        return []
    table = _cell_table(scheme)
    holding = np.flatnonzero(shared[table].any(axis=1))
    # clusters: shared DOFs joined by a cell holding both
    rows, cols = np.nonzero(shared[table[holding]])
    dof = table[holding][rows, cols]
    ids = np.unique(dof, return_inverse=True)
    graph = scipy.sparse.coo_matrix(
        (np.ones(rows.size), (rows, ids[1])), shape=(holding.size, ids[0].size)
    ).tocsr()
    _, label = scipy.sparse.csgraph.connected_components(
        graph.T @ graph, directed=False
    )
    cell_graph = _cell_graph(scheme)
    everywhere = cells_per_dof(table) if rule.rule == "interior" else None
    out = []
    for cluster in range(label.max() + 1):
        members = np.zeros(ids[0].size, dtype=bool)
        members[label == cluster] = True
        seed = holding[np.unique(rows[members[ids[1]]])]
        cells = grow(seed, cell_graph, int(rule.overlap))
        out.append(dofs_of_cells(table, cells, rule.rule, everywhere))
    return out


def _multiplicity_scaled(source: Callable, patchset: PatchSet) -> Callable:
    """``source`` with each local block ``A_i`` made ``W_i^-1 A_i W_i^-1``."""
    import scipy.sparse as sp

    m = np.maximum(patchset.multiplicity, 1).astype(float)
    root = np.concatenate([np.sqrt(m), [1.0]])  # the padding reads n_dofs
    slots = np.where(
        patchset.mask, root[np.minimum(patchset.idx, patchset.n_dofs)], 1.0
    )

    def scaled(first, last):
        local = source(first, last)
        s = slots[first:last]
        factor = s[:, :, None] * s[:, None, :]
        if scimba.is_tracing(local):
            return local * scimba.xp.asarray(factor)
        return np.asarray(local) * factor

    sparse = getattr(source, "sparse", None)
    if sparse is not None:

        def scaled_sparse(first, last):
            out = []
            for block, s in zip(sparse(first, last), slots[first:last]):
                d = sp.diags(s)
                out.append((d @ block @ d).tocsr())
            return out

        scaled.sparse = scaled_sparse
    return scaled


def _pad_identity(local: Any, mask: np.ndarray) -> Any:
    """A 1 on the diagonal of the padded slots (discarded on scatter)."""
    pad = 1.0 - mask
    if scimba.is_tracing(local):
        eye = scimba.xp.eye(mask.shape[1])
        return local + eye[None] * scimba.xp.asarray(pad)[:, None, :]
    local = np.asarray(local)
    if local.base is not None or not local.flags.writeable:
        local = local.copy()  # a view of a cached array: not in place
    # in place on a fresh array: a second copy of every block was the
    # set-up's peak (solvers NOTES, "Set-up memory of the sweep")
    diagonal = np.arange(mask.shape[1])
    local[:, diagonal, diagonal] += pad
    return local


def _mesh_fingerprint(mesh: Any) -> str | None:
    """The bytes of an unstructured mesh's cells and nodes, as a cache key."""
    cells = getattr(mesh, "cells", None)
    if cells is None:
        return None
    nodes = getattr(mesh, "nodes", None)
    if nodes is not None and scimba.is_tracing(nodes):
        return "traced nodes " + array_digest((getattr(cells, "array", cells),))
    tables = [cells] if nodes is None else [cells, nodes]
    return array_digest(getattr(t, "array", t) for t in tables)


def _numbering_fingerprint(scheme: Any) -> str | None:
    """The bytes of a level's DOF tables (connectivities, extraction), a key."""
    tables = []
    for patch in getattr(scheme, "schemes", [scheme]):
        # a multi-space scheme has no single `variables`: every space's table
        spaces = getattr(patch, "variables_list", None)
        for variables in spaces or [getattr(patch, "variables", None)]:
            static = getattr(variables, "_connectivity_static", None)
            table = getattr(static, "array", None)
            if table is None:
                table = getattr(variables, "connectivity", None)
            if table is None:
                return None
            tables.append(table)
    extraction = getattr(scheme, "extraction", None)
    if extraction is not None:
        tables.extend(t.array for t in extraction.index)
        if extraction.signs is not None:
            tables.extend(t.array for t in extraction.signs)
    if any(scimba.is_tracing(table) for table in tables):
        return None
    return array_digest(tables)


def _device(data: Any) -> Any:
    """Numpy leaves to the backend's arrays (one transfer each, no compile)."""
    return scimba.tree_util.tree_map(
        lambda a: (
            scimba.xp.asarray(np.ascontiguousarray(a))
            if isinstance(a, np.ndarray)
            else a
        ),
        data,
    )


def _model_matvec(model: Any, dofsl: Any = None) -> Callable:
    """``v -> A v`` of a scheme at ``dofsl`` (zero by default), by JVP."""
    point = model._initial_dofs().reshape(-1) if dofsl is None else dofsl.reshape(-1)
    assemble = type(model)._assembly_scheme_pure

    def matvec(v):
        return scimba.jvp(lambda d: assemble(model, d), (point,), (v,))[1]

    return matvec


def _transposed(matvec: Callable, example: Any) -> Callable:
    """``v -> A^T v``: the operator's own ``transpose``, else its linear transpose."""
    own = getattr(matvec, "transpose", None)
    if own is not None:
        return own
    at = scimba.linear_transpose(matvec, example)
    return lambda v: at(v)[0]


class SchwarzOperator:
    """``M^-1`` as a Krylov solver receives it, with its transpose (the adjoint).

    Args:
        forward: ``r -> M^-1 r``.
        backward: ``r -> M^-T r``.
        symmetric: When ``M^-1`` is not symmetric (a multiplicative sweep),
            its symmetrised form, another ``SchwarzOperator``; a Krylov method
            that needs a symmetric preconditioner (CG, MINRES) takes it
            (:func:`~..krylov.preconditioner_for`). None: ``M^-1`` serves every
            method.
    """

    def __init__(self, forward: Callable, backward: Callable, symmetric: Any = None):
        self.forward = forward
        self.backward = backward
        self.symmetric = symmetric

    def __call__(self, r: Any) -> Any:
        """``M^-1 r``.

        Args:
            r: The residual, flat.

        Returns:
            The correction, flat.
        """
        return self.forward(r)

    def transpose(self, r: Any) -> Any:
        """``M^-T r``.

        Args:
            r: The residual, flat.

        Returns:
            The correction, flat.
        """
        return self.backward(r)


class Schwarz(AbstractSmoother):
    """Patches solved exactly, combined additively, restricted or multiplicatively.

    Args:
        patches: ``scheme -> tuple of DOF index arrays`` (``face_patches``,
            ``cell_patches``, ``Subdomains(...)``...); the DOFs it leaves out
            become damped singletons.
        combine: ``"additive"`` (``sum_i R_i^T A_i^-1 R_i``), ``"restricted"``
            (RAS: each DOF prolonged by the patch that owns it) or
            ``"multiplicative"`` (a sweep over the colours).
        local_solver: ``"inverse"`` (dense inverses), ``"lu"``,
            ``"complex_inverse"`` (a complex problem on ``(u_Re, u_Im)``:
            the inverses of the complex blocks, half the cost and memory),
            ``"kronecker"`` (exact patch inverses read off a factorised
            Kronecker operator, cell-closure patches only; raises where they
            do not apply), ``"sparse"`` (sparse LU factors of every patch,
            scimba-native on the CPU, the blocks never dense; dense inverses
            where it does not apply) or ``"auto"`` (``"kronecker"`` where it
            applies; for wide patches the sparse factors when their ``L + U``
            reads fewer bytes than the dense inverses,
            :meth:`~.local.SparseLocal.cheaper`, else the banded LU when it
            fits; dense inverses otherwise).
        omega: Damping of a sweep (1 for the multiplicative one; the additive
            one needs less as a smoother).
        coupling: ``scheme -> (rows, cols)``, the pairs of DOFs the operator
            can couple (for the probing colouring); must not understate it.
        diagonal_damping: Damping of the singleton patches.
        nonlinear: Sweep on ``b - F(u)`` (FAS), the blocks from ``J`` at the
            level's linearisation point.
        fuse_residual: Return the sweeps' final residual from the same traced
            operator (see :meth:`AbstractSmoother.smooth_and_residual`).
        coarse: A coarse space (``GeometricCoarse``), or None (one level).
            Read by :meth:`build` (the preconditioner); a smoother has the
            multigrid's coarse levels instead.
        coarse_mode: ``"additive"`` (``M^-1 = Q + M_1^-1``) or ``"hybrid"``
            (``Q + (I - Q A) M_1^-1 (I - A Q)``), ``Q = Z E^-1 Z^T``.
        sweep_colours: The colours of the multiplicative sweep:
            ``"overlap"`` (two patches of a colour share no DOF; they may be
            coupled through ``A``, a block Jacobi inside the colour) or
            ``"coupling"`` (they share no coupling: a true Gauss-Seidel over
            the patches, more colours).
        transmission: The local problems' condition on the artificial
            boundary: None (Dirichlet, the extraction ``R_i A R_i^T``) or
            ``p``: the patch's own cells assembled (Neumann), plus ``p int_Gamma
            u v`` on the artificial boundary (Robin; with
            ``combine="restricted"`` the ORAS of St-Cyr, Gander and Thomas).
            ``p`` is a float or an ``(out_dim, out_dim)`` matrix
            (``complex_robin(0, -k)``: the impedance condition of Helmholtz).
            Needs a rule with ``cells`` (``Subdomains``, closure DOFs) and a
            one-space FE scheme.
        model: A (linear) scheme whose operator the preconditioner is built
            on instead of the solved one, e.g. the shifted Laplacian of a
            Helmholtz problem; read by :meth:`build` only.
        precision: ``"float32"`` stores the local factors and runs the local
            solves in single precision (the residual and the correction keep
            the solver's); None: the solver's precision.
        trace: For a vector element (RT, Nedelec), the trace the Robin
            transmission pairs: ``"normal"`` (H(div)), ``"tangential"``
            (H(curl)), or None (the whole vectors).
        chunk: The number of patches whose local blocks are assembled,
            inverted and stored at a time when the set-up is concrete (not
            under a trace); None: as many as keep the real blocks of a chunk
            under :func:`chunk_bytes` (a quarter of the available memory, at
            least 512 MB; ``SCIMBA_SCHWARZ_CHUNK_MB`` fixes it). The peak of
            the set-up is the stored factors plus a chunk's transient (a few
            times the budget), not several copies of every block; the
            factors are the same. When the memory is short, prefer more
            subdomains with a coarse space to a bigger chunk: the local
            blocks (and the set-up) shrink as the square of the width.
        scaling: ``"multiplicity"``: an additive combination applies
            ``W (sum_i R_i^T A_i^-1 R_i) W``, ``W = diag(m^-1/2)``, ``m`` the
            number of patches holding each DOF (symmetric, made by factoring
            ``W_i^-1 A_i W_i^-1``: no cost per application). A DOF held by
            many patches (a pole, an extraordinary vertex) no longer counts
            many times (solvers NOTES, "Multiplicity-scaled additive
            Schwarz"). None (default): unscaled. Other combinations ignore
            it.
        stars: With ``scaling="multiplicity"``, an additive combination and a
            :class:`~.patches.Subdomains` rule: add the star of each singular
            point (the cells around a DOF held by more than ``2^dim``
            subdomains, grown by the rule's overlap) as one more subdomain,
            solved on its own (a banded interior and a small Schur complement
            on the singular DOFs, :class:`~.local.BorderedBandedLU`; dense
            when the blocks are traced or not symmetric). Without any such
            DOF nothing changes. ``False``: those DOFs form one block, as
            before (solvers NOTES, "Star blocks").
        local_residual: The multiplicative sweep reads each colour's
            residual on its patches' rows, ``b_i - A_{i,:} u`` (one gather of
            the operator's rows, stored at set-up), instead of applying the
            operator to the whole iterate at every colour. Only where it is
            exact and cheaper: a linear sweep, concrete symmetric triplets
            (the rows then serve the adjoint sweep too), dense local inverses,
            and rows shorter in all than one operator application per colour.
            The sweep then smooths the operator it was set up on, whatever
            operator the caller hands (the final residual still uses the
            caller's). ``False``: the operator at every colour (solvers NOTES,
            "Sweep by colour groups").
        linear_updates: The nonlinear sweeps evaluate ``F`` at their start only
            and update the residual by ``J`` (the level's, at its linearisation
            point) from sweep to sweep, and from colour to colour: a product
            instead of an assembly. The fixed point is unchanged (there, every
            update is zero).

    Raises:
        ValueError: On an unknown ``combine``, ``local_solver`` or
            ``coarse_mode`` or ``sweep_colours``.
    """

    combine: str = "multiplicative"
    local_solver: str = "inverse"
    precision: str | None = None
    trace: str | None = None
    chunk: int | None = None
    scaling: str | None = None
    stars: bool = True
    local_residual: bool = True
    diagonal_damping: float = 2.0 / 3.0
    #: A scalar multiplying ``transmission`` (a leaf: one value per member of
    #: a batch, e.g. ``k`` per frequency), or None; see
    #: :meth:`with_transmission_scale`.
    transmission_scale: Any = None
    #: Wants the operator a preconditioner receives (its COO triplets).
    wants_operator = True

    def with_transmission_scale(self, scale: Any) -> "Schwarz":
        """This Schwarz with ``scale * transmission`` on the artificial boundary.

        The configuration (``transmission``, the unit) stays static, ``scale``
        is a pytree leaf: a batch whose transmission varies by a factor (the
        impedance ``complex_robin(0, -1)`` times ``k`` per frequency) is one
        program, and a new value compiles nothing.

        Args:
            scale: A scalar, traced or not.

        Returns:
            A copy carrying it.
        """
        out = copy.copy(self)
        out.transmission_scale = scimba.xp.asarray(scale)
        return out

    @property
    def sets_up_on_solved_scheme(self) -> bool:
        """:meth:`build` sets the patches up on the operator of the solve.

        Inside a batch of solves each member gets its own local factors and
        coarse space (tested: vmap equal to the loop, no recompilation);
        ``per_solve`` hands it back as it is. Not with a fixed ``model``,
        whose operator is the same for every member.

        Returns:
            Whether no ``model`` is set.
        """
        return self.model is None

    def per_solve_refusal(self) -> str | None:
        """Why ``per_solve`` cannot use this Schwarz, or ``None``.

        Returns:
            The reason (a fixed ``model``), or ``None``.
        """
        if self.model is None:
            return None
        return (
            "Schwarz(model=...) is set up on a fixed model (a shifted operator), "
            "the same for every solve of a batch: build it without model on the "
            "solved operator, or one Schwarz per member's model."
        )

    def _eq_key(self) -> tuple:
        """The base key, plus the rule, coupling and combination."""
        return super()._eq_key() + (
            self.patches,
            self.coupling,
            self.combine,
            self.local_solver,
            self.diagonal_damping,
            self.coarse,
            self.coarse_mode,
            self.sweep_colours,
            None
            if self.transmission is None
            else tuple(np.asarray(self.transmission, dtype=float).reshape(-1)),
            value_key(self.model),
            self.precision,
            self.trace,
            self.scaling,
            self.stars,
            self.local_residual,
            self.linear_updates,
        )

    def __init__(
        self,
        patches: Callable = face_patches,
        combine: str = "multiplicative",
        local_solver: str = "inverse",
        omega: float = 1.0,
        coupling: Callable = coupling_edges,
        diagonal_damping: float = 2.0 / 3.0,
        nonlinear: bool = False,
        fuse_residual: bool = True,
        coarse: Any = None,
        coarse_mode: str = "hybrid",
        sweep_colours: str = "overlap",
        transmission: Any = None,
        model: Any = None,
        precision: str | None = None,
        trace: str | None = None,
        chunk: int | None = None,
        scaling: str | None = None,
        stars: bool = True,
        local_residual: bool = True,
        linear_updates: bool = False,
    ):
        self.linear_updates = bool(linear_updates)
        self.stars = bool(stars)
        self.local_residual = bool(local_residual)
        if scaling not in (None, "multiplicity"):
            raise ValueError(f"scaling={scaling!r}: expected None or 'multiplicity'")
        self.scaling = scaling
        if sweep_colours not in SWEEP_COLOURS:
            raise ValueError(
                f"sweep_colours={sweep_colours!r}: expected one of {SWEEP_COLOURS}"
            )
        if coarse_mode not in COARSE_MODES:
            raise ValueError(
                f"coarse_mode={coarse_mode!r}: expected one of {COARSE_MODES}"
            )
        if combine not in COMBINES:
            raise ValueError(f"combine={combine!r}: expected one of {COMBINES}")
        if local_solver not in LOCAL_SOLVERS and local_solver != "auto":
            raise ValueError(
                f"local_solver={local_solver!r}: expected 'auto' or one of "
                f"{tuple(LOCAL_SOLVERS)}"
            )
        self.patches = patches
        self.combine = combine
        self.local_solver = local_solver
        self.omega = omega
        self.coupling = coupling
        self.diagonal_damping = diagonal_damping
        self.nonlinear = nonlinear
        self.fuse_residual = fuse_residual
        self.coarse = coarse
        self.coarse_mode = coarse_mode
        self.sweep_colours = sweep_colours
        self.transmission = transmission
        if trace not in TRACES:
            raise ValueError(f"trace={trace!r}: expected one of {TRACES}")
        self.trace = trace
        self.chunk = None if chunk is None else max(1, int(chunk))
        self.model = model
        self.precision = (
            None
            if precision is None
            else str(scimba.xp.dtype(precision)).removeprefix("torch.")
        )

    def prepare(self, scheme: Any) -> None:
        """Set the patch rule up on a concrete scheme, for set-ups inside traces.

        A coordinate bisection reads the mesh nodes, which are tracers when
        the preconditioner is built inside a solve (``build``, a batch, a
        differentiated solve): computed here and cached by the cell table,
        it is read back there. ``solve_pure`` and ``solve_pure_batch`` call
        it; nothing to do for a Cartesian mesh, a container or labels.

        Args:
            scheme: The scheme to be solved (or ignored with a ``model``).
        """
        target = scheme if self.model is None else self.model
        mesh = getattr(getattr(target, "variables", None), "mesh", None)
        nodes = getattr(mesh, "nodes", None)
        if nodes is None or scimba.is_tracing(nodes):
            return
        # the coarse space's rule too (GenEO's, maybe another split)
        for rule in (self.patches, getattr(self.coarse, "patches", None)):
            seeds = getattr(rule, "seeds", None)
            if seeds is not None:
                seeds(target)

    # -- the level's patches and local factors --------------------------------

    def _topology(self, scheme: Any, n_dofs: int) -> PatchSet:
        """The patch set of a level, cached by (rule, coupling, mesh, size)."""
        spaces = getattr(scheme, "variables_list", None)
        space = spaces[0] if spaces else getattr(scheme, "variables", None)
        mesh = getattr(space, "mesh", None)
        cells = getattr(mesh, "n_cells", None)
        # several spaces: the held DOFs too (two schemes of one numbering may
        # hold different ones, and the rules leave them out)
        held = None
        if spaces and len(spaces) > 1:
            held = array_digest((constrained_dofs(scheme),))
        key = (
            held,
            self.patches,
            self.coupling,
            self.scaling,
            self.stars and self.combine == "additive",
            type(scheme).__name__,
            None
            if cells is None
            else tuple(int(c) for c in np.asarray(cells).reshape(-1)),
            n_dofs,
            _mesh_fingerprint(mesh),
            _numbering_fingerprint(scheme),
        )
        patchset = _TOPOLOGY.get(key)
        if patchset is None:
            owners = getattr(self.patches, "owners", None)
            blocks = list(self.patches(scheme))
            stars = []
            if self.scaling == "multiplicity":
                if (
                    self.stars
                    and self.combine == "additive"
                    and isinstance(self.patches, Subdomains)
                ):
                    stars = _star_blocks(scheme, blocks, n_dofs, self.patches)
                if not stars:
                    blocks = _with_shared_block(blocks, n_dofs, _dim_of(scheme))
            patchset = PatchSet(
                blocks,
                n_dofs,
                owner=None if owners is None else owners(scheme),
            )
            if stars:
                # the stars are not scaled: the symmetric scaling of the
                # stacks is not a contraction on a block as ill-conditioned
                # as a pole's (thin cells), the plain principal block is
                patchset.stars = PatchSet(stars, n_dofs, cover=False)
                count = np.bincount(
                    np.concatenate([np.asarray(b).reshape(-1) for b in blocks]),
                    minlength=n_dofs,
                )
                patchset.stars.border = count > 2 ** _dim_of(scheme)
            elif self.combine == "multiplicative" and hasattr(self.patches, "stars"):
                # the rule's own stars (its DOFs set apart and their cells),
                # one more step of the sweep (NOTES, "Stars of a rule")
                rule_stars, border = self.patches.stars(scheme)
                if len(rule_stars):
                    patchset.stars = PatchSet(list(rule_stars), n_dofs, cover=False)
                    patchset.stars.border = np.zeros(n_dofs, dtype=bool)
                    patchset.stars.border[np.asarray(border, dtype=np.int64)] = True
            _TOPOLOGY[key] = patchset
        return patchset, key

    def _star_group(
        self, scheme: Any, matvec: Callable, patchset: PatchSet
    ) -> tuple | None:
        """``(data, solver name)`` of the stars of the singular points, or None."""
        stars = patchset.stars
        if stars is None:
            return None
        n = stars.n_patches
        source = self._extraction(scheme, matvec, stars, ("stars",))
        sparse = getattr(source, "sparse", None)
        solver, factor = "inverse", None
        if sparse is not None:
            blocks = sparse(0, n)
            if all(abs(a - a.T).max() <= 1e-13 * abs(a).max() for a in blocks):
                real = stars.mask > 0
                border = stars.border[np.minimum(stars.idx, stars.n_dofs - 1)] & real
                solver, factor = "bordered", BorderedBandedLU.factor(blocks, border)
        if factor is None:
            factor = DenseInverse.factor(source(0, n))
        data = (
            scimba.xp.asarray(stars.idx),
            scimba.xp.asarray(stars.mask),
            _device(factor),
        )
        return data, solver

    def local_blocks(self, scheme: Any, matvec: Callable) -> tuple:
        """The patches and their blocks ``A_i = R_i A R_i^T``, before factoring.

        Args:
            scheme: The scheme of the level (the rule reads its mesh).
            matvec: ``v -> A v``, flat (its ``coo()`` triplets when it has them).

        Returns:
            ``(patchset, blocks)``: the blocks ``(n_patch, width, width)``, the
            padded slots set to the identity.
        """
        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        patchset, _ = self._topology(scheme, n_dofs)
        if self.transmission is not None and patchset.n_core == patchset.n_patches:
            # every patch gets its Robin problem: no extraction to throw away
            return patchset, None
        return patchset, self._extraction(scheme, matvec, patchset)(
            0, patchset.n_patches
        )

    def _extraction(
        self, scheme: Any, matvec: Callable, patchset: PatchSet, suffix: tuple = ()
    ):
        """``(first, last) -> `` the blocks ``R_i A R_i^T`` of those patches."""
        n_dofs, idx, width = patchset.n_dofs, patchset.idx, patchset.width
        direct = matvec.patch_blocks(idx) if hasattr(matvec, "patch_blocks") else None
        triplets = _triplets(matvec) if direct is None else None
        if direct is not None:
            # Factorised blocks give the patch blocks themselves (Kronecker).
            blocks = lambda first, last: direct[first:last]  # noqa: E731
        elif triplets is not None:
            # The operator carries its entries: blocks by indexing, no probe.
            blocks = lambda first, last: dense_blocks_from_coo(  # noqa: E731
                triplets, idx, width, n_dofs, (first, last)
            )
        else:
            _, key = self._topology(scheme, n_dofs)
            probing = self._coupling_colours(scheme, patchset, key + suffix)
            probed = probe_dense_blocks(matvec, probing, idx, width, n_dofs)
            blocks = lambda first, last: probed[first:last]  # noqa: E731

        def padded(first, last):
            return _pad_identity(blocks(first, last), patchset.mask[first:last])

        if triplets is not None and not scimba.is_tracing(triplets[0]):
            # the banded LU reads the blocks' sparsity, no dense block made
            padded.sparse = lambda first, last: sparse_blocks_from_coo(
                triplets, idx, patchset.mask, n_dofs, (first, last)
            )

            def take(members, w):
                # some patches at a width of their own (the real slots come
                # first: the slots beyond w are padding)
                return _pad_identity(
                    dense_blocks_from_coo(triplets, idx[members, :w], w, n_dofs),
                    patchset.mask[members, :w],
                )

            padded.take = take
            # the sparse local solver gathers the blocks' entries itself
            padded.triplets = triplets
        return padded

    def _coupling_colours(self, scheme: Any, patchset: PatchSet, key: tuple):
        """Patches of a colour share no coupling (cached per topology)."""
        colours = _PROBING.get(key)
        if colours is None:
            colours = probe_colours(
                self.coupling(scheme),
                patchset.table,
                patchset.n_patches,
                patchset.n_dofs,
            )
            _PROBING[key] = colours
        return colours

    def _fast_diagonalisation(self, scheme: Any, matvec: Callable) -> tuple:
        """``(patchset, data)`` of the Kronecker local solver, data None if none."""
        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        patchset, _ = self._topology(scheme, n_dofs)
        method = getattr(matvec, "patch_fast_diagonalisation", None)
        data = None
        if (
            self.local_solver in ("auto", "kronecker")
            and self.transmission is None
            and method is not None
            and patchset.n_core == patchset.n_patches
        ):
            data = method(patchset.idx)
        if data is None and self.local_solver == "kronecker":
            raise ValueError(
                "local_solver='kronecker' needs cell-closure patches of a "
                "factorised Kronecker operator (constant diagonal coefficients, "
                "Dirichlet on whole sides); use 'auto' to fall back on dense "
                "inverses."
            )
        return patchset, data

    def _factors(
        self,
        scheme: Any,
        matvec: Callable,
        dofsl: Any = None,
        layout: str | None = None,
    ) -> tuple:
        """The patch set, the factored local blocks and the patch weights."""
        patchset, fast = self._fast_diagonalisation(scheme, matvec)
        if fast is not None:
            patchset.solver = "kronecker"
            factor = in_precision(fast, self.precision)
            weight = np.ones(patchset.n_patches)
            self._sweep_colours(scheme, patchset)
            return patchset, factor, weight, patchset.n_dofs, None
        patchset.solver = (
            "inverse" if self.local_solver == "auto" else self.local_solver
        )
        weight = self._patch_weights(scheme, patchset)
        self._sweep_colours(scheme, patchset)
        source = self._local_source(scheme, matvec, dofsl, patchset)
        if self.scaling == "multiplicity" and self.combine == "additive":
            source = _multiplicity_scaled(source, patchset)
        factor, placed = self._factor_chunks(source, patchset, weight, layout)
        return patchset, factor, weight, patchset.n_dofs, placed

    def _patch_weights(self, scheme: Any, patchset: PatchSet) -> np.ndarray:
        """The patch weights: 1 for a patch, the damping for a singleton."""
        weight = np.ones(patchset.n_patches)
        weight[patchset.n_core :] = self.diagonal_damping
        if patchset.n_core < patchset.n_patches:
            singles = patchset.idx[patchset.n_core :, 0]
            exact = np.isin(singles, constrained_dofs(scheme))
            weight[patchset.n_core :][exact] = 1.0
        return weight

    def _local_source(
        self, scheme: Any, matvec: Callable, dofsl: Any, patchset: PatchSet
    ) -> Callable:
        """``(first, last) ->`` the local problems of those patches (padded)."""
        if self.transmission is None:
            return self._extraction(scheme, matvec, patchset)
        shared: dict = {}
        cells = self.patches.cells(scheme)
        constrained = constrained_dofs(scheme)

        def robin(first, last):
            return local_problems(
                scheme,
                cells,
                patchset,
                robin=self.transmission,
                constrained=constrained,
                dofsl=dofsl,
                trace=self.trace,
                patches=(first, last),
                shared=shared,
                robin_scale=self.transmission_scale,
            )

        if patchset.n_core == patchset.n_patches:
            return robin
        # the singletons (Jacobi entries) keep the extraction's blocks
        tail = self._extraction(scheme, matvec, patchset)(0, patchset.n_patches)
        tail = scimba.xp.asarray(tail)[patchset.n_core :]
        n_core = patchset.n_core

        def mixed(first, last):
            parts = []
            if first < n_core:
                parts.append(robin(first, min(last, n_core)))
            if last > n_core:
                parts.append(tail[max(first, n_core) - n_core : last - n_core])
            return parts[0] if len(parts) == 1 else scimba.xp.concatenate(parts)

        return mixed

    def _chunk_size(self, patchset: PatchSet) -> int:
        """Patches per chunk of the concrete set-up."""
        if self.chunk is not None:
            return self.chunk
        return max(1, chunk_bytes() // (8 * patchset.width**2))

    def _placement(self, patchset: PatchSet, weight: np.ndarray, layout: str | None):
        """``(kind, slots, n_slots, select)`` of the stored factors."""
        n = patchset.n_patches
        if isinstance(layout, _GroupsPlan):
            return "groups", None, None, None
        if layout == "grouped":
            groups = _colour_groups(patchset)
            slots = np.empty(n, dtype=np.int64)
            widest = groups.shape[1]
            for colour, group in enumerate(groups):
                members = group[group >= 0]
                slots[members] = colour * widest + np.arange(len(members))
            return "grouped", slots, groups.size, None
        if layout == "owned":
            plan = _owned_plan(patchset.solver, patchset, weight)
            if plan is not None:
                take_rows = LOCAL_SOLVERS[patchset.solver].take_rows
                return (
                    "owned",
                    np.arange(n),
                    n,
                    lambda f, first, last: take_rows(f, plan[0][first:last]),
                )
        return None, np.arange(n), n, None

    def _factor_chunks(
        self, source: Callable, patchset: PatchSet, weight: np.ndarray, layout: Any
    ) -> tuple:
        """Invert the local problems a chunk of patches at a time."""
        solver = LOCAL_SOLVERS[patchset.solver]
        n = patchset.n_patches
        step = self._chunk_size(patchset)
        kind, slots, n_slots, select = self._placement(patchset, weight, layout)
        if kind == "groups":
            return self._factor_groups(source, patchset, layout, step)
        if solver is SparseLocal or self._try_sparse(patchset, layout):
            # what the dense inverses would store: every row, or the owned ones
            rows = patchset.width
            if kind == "owned":
                rows = _owned_plan("inverse", patchset, weight)[0].shape[1]
            dense_bytes = 8.0 * n * rows * patchset.width
            sparse = self._sparse(source, patchset, solver is SparseLocal, dense_bytes)
            if sparse is not None:
                if kind == "grouped":
                    # colour by colour, the padding slots reading patch 0
                    patch_of = np.zeros(n_slots, dtype=np.int64)
                    patch_of[slots] = np.arange(n)
                    sparse = SparseLocal.take(sparse, patch_of)
                # float64 factors whatever `precision`; restricted: the flat
                # layout weighted by the owners (no rows of a sparse factor)
                return sparse, None if kind == "owned" else kind
            solver = LOCAL_SOLVERS[patchset.solver]
        if solver is BandedLU or self._try_banded(patchset, layout):
            banded = self._banded(source, patchset, solver is BandedLU)
            if banded is not None:
                if kind == "grouped":
                    # colour by colour, the padding slots reading patch 0
                    patch_of = np.zeros(n_slots, dtype=np.int64)
                    patch_of[slots] = np.arange(n)
                    banded = BandedLU.take(banded, patch_of)
                return in_precision(banded, self.precision), kind
            solver = LOCAL_SOLVERS[patchset.solver]
        leaves = treedef = None
        for first in range(0, n, step):
            last = min(first + step, n)
            local = source(first, last)
            if scimba.is_tracing(local):
                # traced values: one program for every patch, no chunks
                local = in_precision(source(0, n), self.precision)
                return in_precision(solver.factor(local), self.precision), None
            # factored in the factors' precision (an inversion in single
            # precision is twice as fast), checked afterwards for LU's pivots
            local = in_precision(local, self.precision)
            part = in_precision(solver.factor(local), self.precision)
            del local
            if select is not None:
                part = select(part, first, last)
            flat, treedef = scimba.tree_util.tree_flatten(part)
            if leaves is None:
                leaves = [
                    np.zeros((n_slots,) + tuple(np.shape(x)[1:]), np.asarray(x).dtype)
                    for x in flat
                ]
            for store, x in zip(leaves, flat):
                store[slots[first:last]] = np.asarray(x)
            del part, flat
        if kind == "grouped":
            # the padding slots read patch 0's factors (their weight is zero)
            pad = np.setdiff1d(np.arange(n_slots), slots)
            for store in leaves:
                store[pad] = store[slots[0]]
        release_freed_memory()  # the chunks' transients
        return scimba.tree_util.tree_unflatten(treedef, leaves), kind

    def _groups_plan(self, scheme: Any, matvec: Callable) -> _GroupsPlan | None:
        """The :class:`SweepGroups` plan of this level, or None (stacked colours)."""
        if self.transmission is not None or self.local_solver not in (
            "auto",
            "inverse",
        ):
            return None
        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        patchset, _ = self._topology(scheme, n_dofs)
        if self.local_solver == "auto" and patchset.width >= BANDED_MIN_WIDTH:
            return None  # the banded LU's territory
        self._sweep_colours(scheme, patchset)
        colours = patchset.sweep
        members = [np.flatnonzero(colours == c) for c in np.unique(colours)]
        lengths = patchset.mask.sum(axis=1).astype(np.int64)
        widths = [max(1, int(lengths[m].max())) for m in members]
        n_colours = len(members)
        colour_of = None
        matrix = None
        if self.local_residual and not self.nonlinear:
            matrix = symmetric_rows(_triplets(matvec), n_dofs)
        if matrix is not None:
            classes, split_colours = _width_classes(members, lengths)
            class_widths = [max(1, int(lengths[m].max())) for m in classes]
            rows = row_lengths(matrix)  # the scratch row included, empty
            cost = sum(
                row_cost(rows[patchset.idx[m, :w]])[1]
                for m, w in zip(classes, class_widths)
            )
            if cost >= n_colours * matrix.nnz:
                matrix = None
            elif len(classes) > n_colours:
                members, widths, colour_of = classes, class_widths, split_colours
        if matrix is None and n_colours > self.UNROLL_COLOURS:
            return None
        return _GroupsPlan(members, widths, matrix, colour_of)

    def _factor_groups(
        self, source: Callable, patchset: PatchSet, plan: _GroupsPlan, step: int
    ) -> tuple:
        """The dense inverses written colour by colour, each at its colour's width."""
        n = patchset.n_patches
        stores = [np.zeros((len(m), w, w)) for m, w in zip(plan.members, plan.widths)]
        take = getattr(source, "take", None)
        if take is not None:
            # each group's blocks made and inverted at its own width: a narrow
            # group of a level with wide patches costs w^3, not widest^3; the
            # next chunk's blocks are extracted (one thread) while this one is
            # inverted (threaded LAPACK): two chunks alive, half the budget each
            budget = chunk_bytes() // 2
            chunks = []
            for g, (members, w) in enumerate(zip(plan.members, plan.widths)):
                count = self.chunk or max(1, budget // (8 * w * w))
                for first in range(0, len(members), count):
                    chunks.append((g, first, members[first : first + count], w))
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                ahead = (
                    pool.submit(take, chunks[0][2], chunks[0][3]) if chunks else None
                )
                for k, (g, first, rows, w) in enumerate(chunks):
                    local = ahead.result()
                    if k + 1 < len(chunks):
                        ahead = pool.submit(take, chunks[k + 1][2], chunks[k + 1][3])
                    part = in_precision(
                        DenseInverse.factor(local, overwrite=True), self.precision
                    )
                    del local
                    if stores[g].dtype != part.dtype:
                        stores[g] = stores[g].astype(part.dtype)
                    stores[g][first : first + len(rows)] = part
                    del part
            release_freed_memory()
            return stores, "groups"
        for first in range(0, n, step):
            last = min(first + step, n)
            local = source(first, last)
            if scimba.is_tracing(local):
                local = in_precision(source(0, n), self.precision)
                return in_precision(DenseInverse.factor(local), self.precision), None
            part = in_precision(
                DenseInverse.factor(local, overwrite=True), self.precision
            )
            del local
            groups = plan.group_of[first:last]
            for g in np.unique(groups):
                rows = np.flatnonzero(groups == g)
                w = plan.widths[g]
                if stores[g].dtype != part.dtype:
                    stores[g] = stores[g].astype(part.dtype)
                stores[g][plan.position[first + rows]] = part[rows][:, :w, :w]
            del part
        release_freed_memory()
        return stores, "groups"

    def _sweep_groups(
        self,
        patchset: PatchSet,
        inverses: list,
        weight: np.ndarray,
        plan: _GroupsPlan,
        rows: list | None = None,
    ) -> SweepGroups:
        """The :class:`SweepGroups` of the plan and its inverses."""
        groups = []
        for g, (m, w, inverse) in enumerate(zip(plan.members, plan.widths, inverses)):
            idx = patchset.idx[m, :w]
            scale = patchset.mask[m, :w] * weight[m, None]
            inverse *= scale[:, :, None].astype(inverse.dtype)  # D_i A_i^-1, in place
            group_rows = None if rows is None else rows[g]
            if group_rows is None and plan.matrix is not None:
                group_rows = patch_rows(plan.matrix, idx, patchset.n_dofs)
            groups.append(_device((idx, inverse, group_rows)))
        return SweepGroups(groups, plan.colours)

    def _side_work(self, scheme: Any, matvec: Callable, plan: Any) -> Any:
        """The groups' operator rows and the star group, in a thread, or None."""
        if plan is None or not scimba.outside_traces():
            return None
        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        patchset, _ = self._topology(scheme, n_dofs)

        def work():
            rows = None
            if plan.matrix is not None:
                rows = [
                    patch_rows(plan.matrix, patchset.idx[m, :w], patchset.n_dofs)
                    for m, w in zip(plan.members, plan.widths)
                ]
            return rows, self._star_group(scheme, matvec, patchset)

        import concurrent.futures

        pool = concurrent.futures.ThreadPoolExecutor(1)
        future = pool.submit(work)
        pool.shutdown(wait=False)  # the thread ends with its one job
        return future

    def _banded(self, source: Callable, patchset: PatchSet, forced: bool) -> Any:
        """The :class:`BandedLU` factors of every patch, or None."""
        get = getattr(source, "sparse", None) or source
        n, width = patchset.n_patches, patchset.width
        if scimba.is_tracing(get(0, 1)):
            patchset.solver = "inverse"
            return None
        # every patch's order first: one block size m for all of them
        blocks = [scipy.sparse.csr_matrix(get(p, p + 1)[0]) for p in range(n)]
        found = [BandedLU.ordering(a) for a in blocks]
        half = max(h for _, h in found)
        stored = 3 * (-(-width // half)) * half**2
        if not forced and stored > BANDED_MAX_SHARE * width**2:
            patchset.solver = "inverse"
            return None
        patchset.solver = BandedLU.name
        return BandedLU.factor(blocks, half=half, orders=[o for o, _ in found])

    def _sparse(
        self, source: Callable, patchset: PatchSet, forced: bool, dense_bytes: float
    ) -> Any:
        """The :class:`SparseLocal` factors of every patch, or None.

        None (dense inverses) without the native backend on the CPU, without
        concrete triplets (a traced set-up, Robin problems, scaled blocks) or,
        for ``"auto"``, when :meth:`SparseLocal.cheaper` prefers dense inverses.
        """
        from scimba_jax.linear_approximation.solvers import sparse_direct

        triplets = getattr(source, "triplets", None)
        usable = (
            sparse_direct.backend_of() == "ffi" and sparse_direct.platform() == "cpu"
        )
        if triplets is None or not usable:
            patchset.solver = "inverse"
            return None
        _, _, summed, indptr, columns = summed_structure(triplets, patchset.n_dofs)
        plan = sparse_patch_plan(
            indptr, columns, patchset.idx, patchset.mask, patchset.n_dofs
        )
        if not forced and not SparseLocal.cheaper(plan, dense_bytes=dense_bytes):
            return None  # dense blocks: no sparse factorisation tried
        factors = SparseLocal.setup(plan, summed)
        if not forced and not SparseLocal.cheaper(plan, factors, dense_bytes):
            return None
        patchset.solver = SparseLocal.name
        return factors

    def _try_sparse(self, patchset: PatchSet, layout: str | None) -> bool:
        """Whether ``"auto"`` tries sparse factors (the banded LU's territory)."""
        return (
            self.local_solver == "auto"
            and patchset.solver == "inverse"
            and patchset.width >= BANDED_MIN_WIDTH
        )

    def _try_banded(self, patchset: PatchSet, layout: str | None) -> bool:
        """Whether ``"auto"`` tries the banded LU on these patches."""
        return (
            self.local_solver == "auto"
            and patchset.solver == "inverse"
            and patchset.width >= BANDED_MIN_WIDTH
            and layout != "owned"
        )

    def _sweep_colours(self, scheme: Any, patchset: PatchSet) -> None:
        """The colours of the multiplicative sweep, onto ``patchset.sweep``."""
        if self.combine != "multiplicative":
            patchset.sweep = None
        elif self.sweep_colours == "coupling":
            _, key = self._topology(scheme, patchset.n_dofs)
            patchset.sweep = self._coupling_colours(scheme, patchset, key)
        else:
            patchset.sweep = patchset.colours

    def _data(
        self,
        patchset: PatchSet,
        factor: Any,
        weight: np.ndarray,
        placed: str | None = None,
    ) -> tuple:
        """The flat data of the additive or restricted application."""
        if self.combine == "restricted":
            owned = _owned_rows(
                patchset.solver, patchset, factor, weight, placed == "owned"
            )
            if owned is not None:
                return owned
        kind = "owner" if self.combine == "restricted" else "none"
        return (
            scimba.xp.asarray(patchset.idx),
            scimba.xp.asarray(patchset.partition(kind) * weight[:, None]),
            _device(factor),
        )

    def _grouped(
        self,
        patchset: PatchSet,
        factor: Any,
        weight: np.ndarray,
        placed: str | None = None,
    ) -> tuple:
        """The data stacked colour by colour, padded to one shape."""
        rows = _colour_groups(patchset)
        real = rows >= 0
        take = np.maximum(rows, 0)
        idx = np.where(real[..., None], patchset.idx[take], patchset.n_dofs)
        mask = patchset.mask[take] * real[..., None]
        if placed == "grouped":
            grouped_factor = factor  # written colour by colour already
        else:
            solver = LOCAL_SOLVERS[patchset.solver]
            # numpy indices: a numpy factor is gathered in numpy (no eager op)
            grouped_factor = solver.take(factor, take.reshape(-1))
        grouped_factor = scimba.tree_util.tree_map(
            lambda a: a.reshape(take.shape + a.shape[1:]), grouped_factor
        )
        return (
            scimba.xp.asarray(idx),
            scimba.xp.asarray(mask * (weight[take] * real)[..., None]),
            _device(grouped_factor),
        )

    # -- the smoother contract ------------------------------------------------

    def build_inverse(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ) -> Callable:
        """The additive (or restricted) operator over every patch.

        Args:
            scheme_pytree: The scheme of the level.
            dofsl: Linearisation point (unused: the blocks come from ``matvec``).
            residual_fn: Unused.
            matvec: ``v -> J v``, flat.

        Returns:
            ``r -> M^-1 r``.
        """
        with _sharing_triplets():
            return self._build_inverse(scheme_pytree, dofsl, matvec)

    def _build_inverse(self, scheme_pytree: Any, dofsl: Any, matvec: Callable):
        """:meth:`build_inverse` once the operator's triplets are shared."""
        patchset, factor, weight, n_dofs, placed = self._factors(
            scheme_pytree,
            matvec,
            dofsl,
            "owned" if self.combine == "restricted" else None,
        )
        data, sizes = (
            self._data(patchset, factor, weight, placed),
            (
                n_dofs,
                patchset.solver,
            ),
        )
        star = self._star_group(scheme_pytree, matvec, patchset)
        if star is not None:
            data, sizes = (data, star[0]), (*sizes, star[1])
        return _make_apply(data, sizes)

    def setup(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Callable | None = None,
        matvec: Callable | None = None,
    ) -> SmootherState:
        """Extract and factor every patch block of this level, and colour them.

        Args:
            scheme_pytree: The scheme of this level (the rule reads its mesh).
            dofsl: Unused; the blocks come from ``matvec``.
            residual_fn: Unused.
            matvec: ``v -> J v``, flat.

        Returns:
            A state whose ``apply`` is the additive (or restricted) operator;
            for the multiplicative sweep its data are grouped by colour (the
            sweep reads them, ``apply`` flattens them).

        Raises:
            ValueError: If ``matvec`` is missing.
        """
        if matvec is None:
            raise ValueError("A Schwarz smoother needs matvec: its blocks use it.")
        with _sharing_triplets():
            return self._setup(scheme_pytree, dofsl, matvec)

    def _setup(self, scheme_pytree: Any, dofsl: Any, matvec: Callable):
        """:meth:`setup` once the operator's triplets are shared."""
        multiplicative = self.combine == "multiplicative"
        plan = self._groups_plan(scheme_pytree, matvec) if multiplicative else None
        side = self._side_work(scheme_pytree, matvec, plan)
        patchset, factor, weight, n_dofs, placed = self._factors(
            scheme_pytree,
            matvec,
            dofsl,
            plan
            if plan is not None
            else "grouped"
            if multiplicative
            else "owned"
            if self.combine == "restricted"
            else None,
        )
        sizes = (n_dofs, patchset.solver)
        # Only the layout the combination reads: the sweep the grouped one,
        # the others the flat one (both held every factor twice).
        if multiplicative:
            # the grouped layout serves the sweep and, flattened in the
            # trace, the additive application
            rows, star = side.result() if side is not None else (None, False)
            if placed == "groups":
                grouped = self._sweep_groups(patchset, factor, weight, plan, rows)
            else:
                grouped = self._grouped(patchset, factor, weight, placed)
            if star is False:
                star = self._star_group(scheme_pytree, matvec, patchset)
            if star is not None:
                grouped, sizes = (grouped, star[0]), (*sizes, star[1])
            return SmootherState(grouped, _make_apply_grouped, sizes=sizes)
        flat = self._data(patchset, factor, weight, placed)
        star = self._star_group(scheme_pytree, matvec, patchset)
        if star is not None:
            flat, sizes = (flat, star[0]), (*sizes, star[1])
        return SmootherState(flat, _make_apply, sizes=sizes)

    #: Colours up to which a sweep is unrolled rather than scanned.
    UNROLL_COLOURS = 8

    def _sweep(self, grouped: tuple, sizes: tuple, reverse: bool, transpose: bool):
        """One pass over the colours, ``u, b, A -> u``."""
        if len(sizes) == 3:
            grouped, star = grouped
            star_sizes, sizes = (sizes[0], sizes[2]), sizes[:2]
            colours = self._sweep(grouped, sizes, reverse, transpose)
            omega = self.omega

            def with_star(current, b, residual, from_zero=False):
                def star_step(u, first):
                    r = b if first else b - residual(u)
                    return u + omega * _apply_patches(star, star_sizes, r, transpose)

                if reverse:
                    current = star_step(current, from_zero)
                    return colours(current, b, residual)
                current = colours(current, b, residual, from_zero)
                return star_step(current, False)

            return with_star
        if isinstance(grouped, SweepGroups):
            return self._group_sweep(grouped, sizes[0], reverse, transpose)
        n_colours = grouped[0].shape[0]
        order = range(n_colours - 1, -1, -1) if reverse else range(n_colours)
        omega = self.omega

        def colour_data(c):
            return scimba.tree_util.tree_map(lambda a: a[c], grouped)

        def relax(current, c, b, residual, from_zero=False):
            # from zero (the sweep as a preconditioner) the first residual is
            # b itself: one operator application saved per sweep
            r = b if from_zero else b - residual(current)
            return current + omega * _apply_patches(
                colour_data(c), sizes, r, transpose=transpose
            )

        def sweep(current, b, residual, from_zero=False):
            if n_colours <= self.UNROLL_COLOURS:
                for i, c in enumerate(order):
                    current = relax(current, c, b, residual, from_zero and i == 0)
                return current
            order_list = list(order)
            if from_zero:
                current = relax(current, order_list[0], b, residual, True)
                order_list = order_list[1:]
            colours = scimba.xp.asarray(np.asarray(order_list))

            def visit(u, c):
                return relax(u, c, b, residual), None

            current, _ = scimba.lax.scan(visit, current, colours)
            return current

        return sweep

    def _group_sweep(
        self, data: SweepGroups, n_dofs: int, reverse: bool, transpose: bool
    ) -> Callable:
        """One pass over the colours of :class:`SweepGroups`, unrolled."""
        omega = self.omega
        groups = data.groups
        colour_of = data.colours or tuple(range(len(groups)))
        order = range(len(groups) - 1, -1, -1) if reverse else range(len(groups))
        # the groups of one colour (width classes) side by side: every one reads
        # its residual from the colour's start, as one padded group would
        steps = []
        for g in order:
            if steps and colour_of[steps[-1][0]] == colour_of[g]:
                steps[-1].append(g)
            else:
                steps.append([g])
        local = data.local
        xp = scimba.xp

        def sweep(current, b, residual, from_zero=False):
            zero = xp.zeros(1, dtype=current.dtype)
            u = xp.concatenate([current, zero])
            b_pad = xp.concatenate([b, zero.astype(b.dtype)])
            for i, step in enumerate(steps):
                full = None
                updates = []
                for g in step:
                    idx, inverse, rows = groups[g]
                    if from_zero and i == 0:
                        r = gather_in_bounds(b_pad, idx)
                    elif local:
                        r = gather_in_bounds(b_pad, idx) - local_product(rows, u)
                    else:
                        if full is None:
                            full = xp.concatenate([b - residual(u[:n_dofs]), zero])
                        r = full[idx]
                    updates.append((idx, _group_solve(inverse, r, transpose)))
                for idx, z in updates:
                    u = scatter_add_in_bounds(u, idx, omega * z)
            return u[:n_dofs]

        return sweep

    def refresh_plan(self, scheme_pytree: Any, matvec: Callable, state: Any) -> Any:
        """The state's structure for :meth:`refresh` (:func:`.refresh.layout_plan`).

        Args:
            scheme_pytree: The level's scheme.
            matvec: The level's operator, concrete triplets.
            state: What :meth:`setup` returned on it.

        Returns:
            The plan.
        """
        from scimba_jax.linear_approximation.solvers.schwarz.refresh import (
            layout_plan,
        )

        with _sharing_triplets():
            return layout_plan(self, scheme_pytree, matvec, state)

    def refresh(
        self,
        plan: Any,
        state: Any,
        scheme_pytree: Any,
        dofsl: Any,
        matvec: Callable,
    ) -> Any:
        """The state's values for a new operator (:func:`.refresh.refresh_layout`).

        Args:
            plan: What :meth:`refresh_plan` returned.
            state: The current state.
            scheme_pytree: The level's scheme (unused: the plan holds the
                structure).
            dofsl: Unused.
            matvec: The new operator, its COO values traced.

        Returns:
            The new state, of the same structure.
        """
        from scimba_jax.linear_approximation.solvers.schwarz.refresh import (
            refresh_layout,
        )

        return refresh_layout(plan, state, matvec.coo()[0], self.precision)

    def smooth(
        self,
        state: SmootherState,
        u: Any,
        b: Any,
        nu: int,
        residual: Callable | None = None,
    ) -> Any:
        """``nu`` sweeps: a pass over the colours each, or one application.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate, flat.
        """
        if self._updates_linearly(residual):
            return self._linear_updates(state, u, b, nu, residual, False)[0]
        if self.combine != "multiplicative":
            return super().smooth(state, u, b, nu, residual)
        return self._sweeps(state, u, b, nu, residual, reverse=False)

    def post_smooth(
        self,
        state: SmootherState,
        u: Any,
        b: Any,
        nu: int,
        residual: Callable | None = None,
    ) -> Any:
        """After the coarse correction: the adjoint sweep, so the V-cycle is symmetric.

        Multiplicative: the colours in reverse, the same local solves (see
        NOTES, "Post-smoothing of a non-symmetric operator"). Additive and
        restricted: as :meth:`smooth`.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate, flat.
        """
        if self._updates_linearly(residual):
            return self._linear_updates(state, u, b, nu, residual, True)[0]
        if self.combine != "multiplicative":
            return super().post_smooth(state, u, b, nu, residual)
        return self._sweeps(state, u, b, nu, residual, reverse=True)

    def _linear_updates(
        self,
        state: SmootherState,
        u: Any,
        b: Any,
        nu: int,
        residual: Any,
        reverse: bool,
    ) -> tuple:
        """``nu`` nonlinear sweeps, ``F`` evaluated once (or given), ``J`` between."""
        # `residual`: the level's, with its `matvec` (J) and, when the caller knows
        # it, `b - F(u)` at the start. The residual returned beside `u` is the
        # linearly updated one, exact at the fixed point (every update is zero).
        r = getattr(residual, "start", None)
        r = b - residual(u) if r is None else r
        matvec, omega = residual.matvec, self.omega
        stacked = len(state.sizes) == 2 and not isinstance(state.data, SweepGroups)
        if self.combine != "multiplicative" or not stacked:
            for _ in range(nu):
                z = omega * state.apply(r)
                u, r = u + z, r - matvec(z)
            return u, r
        grouped, sizes = state.data, state.sizes
        n_colours = grouped[0].shape[0]
        order = range(n_colours - 1, -1, -1) if reverse else range(n_colours)
        colours = scimba.xp.asarray(np.tile(np.asarray(list(order)), nu))

        def visit(carry, c):
            u, r = carry
            data = scimba.tree_util.tree_map(lambda a: a[c], grouped)
            z = omega * _apply_patches(data, sizes, r)
            return (u + z, r - matvec(z)), None

        (u, r), _ = scimba.lax.scan(visit, (u, r), colours)
        return u, r

    def _updates_linearly(self, residual: Any) -> bool:
        """Whether a nonlinear sweep updates its residual by ``J``."""
        linear = self.nonlinear and self.linear_updates
        return linear and getattr(residual, "matvec", None) is not None

    def _sweeps(self, state, u, b, nu, residual, reverse: bool) -> Any:
        """``nu`` multiplicative sweeps, the colours forward or in reverse."""
        sweep = self._sweep(state.data, state.sizes, reverse, False)

        def body(current, _):
            return sweep(current, b, residual), None

        u, _ = scimba.lax.scan(body, u, None, length=nu)
        return u

    def smooth_from_zero(
        self, state: SmootherState, b: Any, nu: int, residual: Callable | None = None
    ) -> Any:
        """The sweeps from zero: the first colour reads ``b``.

        Args:
            state: What :meth:`setup` returned.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            The smoothed iterate, flat.
        """
        if nu == 0 or self.nonlinear or self.combine != "multiplicative":
            return super().smooth_from_zero(state, b, nu, residual)
        sweep = self._sweep(state.data, state.sizes, False, False)
        first = sweep(scimba.xp.zeros_like(b), b, residual, True)
        return self.smooth(state, first, b, nu - 1, residual)

    def smooth_from_zero_and_residual(
        self, state: SmootherState, b: Any, nu: int, residual: Callable | None = None
    ) -> tuple:
        """:meth:`smooth_from_zero` and the residual it ends on.

        Args:
            state: What :meth:`setup` returned.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            ``(u, b - R(u))``, both flat.
        """
        if nu == 0 or self.nonlinear or self.combine != "multiplicative":
            return super().smooth_from_zero_and_residual(state, b, nu, residual)
        smoothed = self.smooth_from_zero(state, b, nu, residual)
        return smoothed, b - residual(smoothed)

    def smooth_and_residual(
        self,
        state: SmootherState,
        u: Any,
        b: Any,
        nu: int,
        residual: Callable | None = None,
    ) -> tuple:
        """The sweeps and their final residual.

        Args:
            state: What :meth:`setup` returned.
            u: Current iterate, flat.
            b: Right-hand side, flat.
            nu: Number of sweeps.
            residual: The level's operator ``u -> R(u)``, flat.

        Returns:
            ``(u, b - R(u))``, both flat.
        """
        if self._updates_linearly(residual):
            return self._linear_updates(state, u, b, nu, residual, False)
        if self.combine != "multiplicative":
            return super().smooth_and_residual(state, u, b, nu, residual)
        smoothed = self.smooth(state, u, b, nu, residual)
        return smoothed, b - residual(smoothed)

    # -- the preconditioner contract ------------------------------------------

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any = None,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> SchwarzOperator:
        """``M^-1`` (and ``M^-T``) at a linearisation point, for a Krylov solver.

        Multiplicative: one forward sweep from zero (its transpose is the
        backward sweep with the transposed local solves). That operator is
        not symmetric; CG and MINRES take its ``symmetric`` form instead, the
        forward sweep followed by the adjoint one (twice the cost per
        application), as the V-cycle does with its pre- and post-sweeps.

        Args:
            scheme_pytree: The scheme (the rule reads its mesh).
            dofsl: The linearisation point.
            residual_fn: Unused.
            jvp_fn: ``(dofsl, v) -> J v``.
            operator: The linearised operator, if the solver hands one (its
                COO triplets spare the probing).

        Returns:
            The operator.

        Raises:
            ValueError: With a fixed ``model`` inside a batch whose operators
                vary.
        """
        if self.model is not None:
            if _batched(getattr(operator, "blocks", None)) and not _batched(self.model):
                raise ValueError(self.per_solve_refusal())
            scheme_pytree, dofsl = self.model, None
            matvec = _model_matvec(self.model)
        elif operator is not None:
            matvec = operator
        else:

            def matvec(v):
                return jvp_fn(dofsl, v)

        state = self.setup(scheme_pytree, dofsl, None, matvec)
        coarse = (
            None if self.coarse is None else self.coarse.setup(scheme_pytree, matvec)
        )
        return self._compose(state, coarse, matvec)

    def freeze(
        self,
        scheme: Any,
        dofsl: Any = None,
        matvec: Callable | None = None,
        shared_in_batch: bool = False,
    ) -> "FrozenSchwarz":
        """Set up once, outside any solve: a preconditioner carrying its data.

        Its patches, factors and coarse space are pytree leaves, handed to
        the solve as arguments: no setup per solve (a time loop's stages),
        no constant in the compiled program, no recompilation for new data of
        the same shapes. For an operator that does not change (linear, or
        the ``model``); a Newton that moves the operator wants :meth:`build`.

        Args:
            scheme: The scheme (or ignored with a ``model``).
            dofsl: The linearisation point (zero by default).
            matvec: ``v -> A v``; the scheme's JVP at ``dofsl`` by default.
            shared_in_batch: Knowingly shared by every member of a batch whose
                operators vary (a reference preconditioner); without it the
                frozen preconditioner refuses such a batch (``per_solve(self)``
                sets the patches up on each member instead).

        Returns:
            The frozen preconditioner.
        """
        target = scheme if self.model is None else self.model
        point = dofsl if self.model is None else None
        # The topology in numpy first (it reads the concrete mesh), cached;
        # then the numeric part in ONE compiled call: run op by op, the
        # probing, factorisations and grouping compiled 246 small programs
        # (3.3 s for a 64^2 two-level Schwarz).
        n_dofs = int(scimba.xp.size(target._initial_dofs()))
        patchset, key = self._topology(target, n_dofs)
        constrained_dofs(target)
        # Robin problems on every patch and no coarse space: the set-up reads
        # no operator (assembling it for its triplets cost 1.7 s at 206k DOFs)
        needs_operator = (
            self.transmission is None
            or self.coarse is not None
            or patchset.n_core < patchset.n_patches
        )
        if matvec is None and not needs_operator:
            matvec = _model_matvec(target, point)
        if matvec is None:
            from scimba_jax.linear_approximation.transfer.hierarchy import (
                level_from_scheme,
            )

            blocks = level_from_scheme(target, point).matvec
            if hasattr(blocks, "coo") and blocks.coo() is not None:
                # The element matrices carry the entries: the blocks by
                # indexing, inverted and grouped in numpy (no probing)
                matvec = blocks
        if matvec is None:
            # no triplets: probed, with the coupling colours (cached now)
            self._coupling_colours(target, patchset, key)
            state, coarse = _frozen_setup(self, target, point)
        else:
            state = self.setup(target, point, None, matvec)
            coarse = None if self.coarse is None else self.coarse.setup(target, matvec)
        # The model's operator is read by the sweeps and the hybrid coarse
        # correction only; a restricted one without it would carry the model's
        # leaves (another treedef: one more compilation of the same solve).
        reads_model = self.combine == "multiplicative" or coarse is not None
        model = self.model if reads_model else None
        return FrozenSchwarz(
            self._apply_config(), state, coarse, model, shared_in_batch
        )

    def _apply_config(self) -> "Schwarz":
        """The configuration an application reads, for the frozen static part."""
        config = copy.copy(self)
        config.patches = None
        config.coupling = None
        config.transmission = None
        config.transmission_scale = None
        config.trace = None
        config.model = None
        config.coarse = None
        config.sweep_colours = "overlap"
        return config

    def _compose(self, state: Any, coarse: Any, matvec: Callable) -> SchwarzOperator:
        """``M^-1`` and ``M^-T`` from a set-up state (and coarse state)."""
        if self.combine != "multiplicative":
            one = SchwarzOperator(
                state.apply, _make_apply_transpose(state.data, state.sizes)
            )
        else:
            forward = self._sweep(state.data, state.sizes, False, False)
            backward = self._sweep(state.data, state.sizes, True, True)

            def symmetric(r, operator):
                # the forward sweep, then the adjoint one (colours reversed,
                # local solves transposed) from its result: S = F + B (I - A F)
                u = forward(scimba.xp.zeros_like(r), r, operator, True)
                return backward(u, r, operator)

            one = SchwarzOperator(
                lambda r: forward(scimba.xp.zeros_like(r), r, matvec, True),
                lambda r: backward(
                    scimba.xp.zeros_like(r), r, _transposed(matvec, r), True
                ),
                # S^T is the same construction on A^T (schwarz NOTES,
                # "Symmetric sweep as a CG preconditioner")
                SchwarzOperator(
                    lambda r: symmetric(r, matvec),
                    lambda r: symmetric(r, _transposed(matvec, r)),
                ),
            )
        if coarse is None:
            return one
        two = self._two_level(one, coarse, matvec)
        if one.symmetric is not None:
            two.symmetric = self._two_level(one.symmetric, coarse, matvec)
        return two

    def _two_level(self, one: SchwarzOperator, coarse: Any, matvec: Callable):
        """The one-level operator with the coarse correction ``Q``."""
        if self.coarse_mode == "additive":
            return SchwarzOperator(
                lambda r: one(r) + coarse.apply(r),
                lambda r: one.transpose(r) + coarse.apply(r, transpose=True),
            )

        def hybrid(r):
            # Q r + (I - Q A) M_1 (I - A Q) r
            q = coarse.apply(r)
            t = one(r - matvec(q))
            return q + t - coarse.apply(matvec(t))

        def hybrid_transpose(r):
            # Q^T r + (I - Q^T A^T) M_1^T (I - A^T Q^T) r: the factors of the
            # hybrid in reverse order (they were swapped, NOTES)
            at = _transposed(matvec, r)
            q = coarse.apply(r, transpose=True)
            t = one.transpose(r - at(q))
            return q + t - coarse.apply(at(t), transpose=True)

        return SchwarzOperator(hybrid, hybrid_transpose)

    # -- the stationary solver ------------------------------------------------

    def solve(
        self,
        state: SmootherState,
        b: Any,
        operator: Callable,
        u0: Any = None,
        tol: float = 1e-10,
        max_iter: int = 100,
    ) -> tuple:
        """Sweep until ``||b - operator(u)|| <= tol``.

        Args:
            state: What :meth:`setup` returned.
            b: The right-hand side, flat.
            operator: ``u -> A u`` (or ``F(u)`` for a nonlinear smoother).
            u0: The starting iterate (zero).
            tol: Stopping threshold on the residual norm.
            max_iter: Ceiling on the sweeps.

        Returns:
            ``(u, n_iter, residual_norm)``.
        """
        u = scimba.xp.zeros_like(b) if u0 is None else u0
        step = scimba.jit(lambda x: self.smooth(state, x, b, 1, operator))
        norm = scimba.xp.linalg.norm(b - operator(u))
        count = 0
        while count < max_iter and norm > tol:
            u = step(u)
            norm = scimba.xp.linalg.norm(b - operator(u))
            count += 1
        return u, count, norm


@functools.partial(scimba.jit, static_argnums=(0,))
def _frozen_setup(schwarz: Schwarz, target: Any, dofsl: Any) -> tuple:
    """``Schwarz.setup`` and the coarse setup at the scheme's JVP, compiled."""
    matvec = _model_matvec(target, dofsl)
    state = schwarz.setup(target, dofsl, None, matvec)
    coarse = None if schwarz.coarse is None else schwarz.coarse.setup(target, matvec)
    return state, coarse


class FrozenSchwarz(ScimbaPytree):
    """A Schwarz preconditioner set up once (:meth:`Schwarz.freeze`).

    The configuration is static (equal by value); the set-up state, the
    coarse state and the model are children: arrays handed to the compiled
    solve as arguments.

    In a batch of solves whose operators vary (a ``vmap`` over parameters)
    it refuses to precondition every member with the operator it was set up
    on, unless built with ``shared_in_batch=True``; the Schwarz itself
    (``per_solve(schwarz)``) sets the patches up on each member.

    Args:
        schwarz: The configuration.
        state: What :meth:`Schwarz.setup` returned.
        coarse: The coarse state, or None.
        model: The model scheme, or None.
        shared_in_batch: See :meth:`Schwarz.freeze`.
    """

    #: Takes the linearised operator a Krylov solver hands (for the sweeps).
    wants_operator = True
    #: ``build`` reads itself and that operator only: the Krylov loop and the
    #: preconditioner can run as one compile site (``newton.krylov_solve``).
    builds_from_operator = True

    def __init__(
        self,
        schwarz: Schwarz,
        state: Any,
        coarse: Any,
        model: Any,
        shared_in_batch: bool = False,
    ):
        self.schwarz = schwarz
        self.state = state
        self.coarse = coarse
        self.model = model
        self.shared_in_batch = bool(shared_in_batch)

    def per_solve_refusal(self) -> str:
        """Why ``per_solve`` cannot rebuild it: its rule was dropped at freezing.

        Returns:
            The reason.
        """
        return (
            "a FrozenSchwarz is set up once and keeps only what its application "
            "reads: give per_solve the Schwarz itself (its build sets the "
            "patches up on each solved operator)."
        )

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any = None,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> SchwarzOperator:
        """``M^-1`` and ``M^-T`` from the stored state, nothing set up.

        The operator is needed by the multiplicative and hybrid forms only.

        Args:
            scheme_pytree: Unused.
            dofsl: The linearisation point (for ``jvp_fn``).
            residual_fn: Unused.
            jvp_fn: ``(dofsl, v) -> J v``.
            operator: The linearised operator, if the solver hands one.

        Returns:
            The operator.
        """
        if not self.shared_in_batch:
            refuse_frozen_in_batch((self.state, self.coarse), operator, "Schwarz")
        if self.model is not None:
            matvec = _model_matvec(self.model)
        elif operator is not None:
            matvec = operator
        else:

            def matvec(v):
                return jvp_fn(dofsl, v)

        return self.schwarz._compose(self.state, self.coarse, matvec)

    def refreshed(self, plan: Any, operator: Any, in_place: bool = False):
        """The same preconditioner for new operator values, one compiled call.

        ``plan`` is the Schwarz's own (``schwarz.refresh_plan(scheme,
        operator, frozen.state)``, read once on the host); the local factors
        are recomputed from ``operator``'s COO values on it (solvers NOTES,
        "Structure and values: the refresh").

        Args:
            plan: What :meth:`Schwarz.refresh_plan` returned for this state.
            operator: The new operator, a ``BlockMatvec`` of the same pattern.
            in_place: Donate this state (it is unusable afterwards).

        Returns:
            A :class:`FrozenSchwarz` of the same structure.

        Raises:
            NotImplementedError: With a coarse space or a model.
        """
        if self.coarse is not None or self.model is not None:
            raise NotImplementedError(
                "A refresh of a frozen Schwarz with a coarse space or a model: "
                "freeze it again."
            )
        from scimba_jax.linear_approximation.solvers.sparse_direct import keep_owners

        run = _frozen_refreshed_in_place if in_place else _frozen_refreshed
        state = keep_owners(run(self.schwarz, self.state, plan, operator), self.state)
        return FrozenSchwarz(self.schwarz, state, None, None, self.shared_in_batch)


def _frozen_refresh_body(schwarz: Any, state: Any, plan: Any, operator: Any) -> Any:
    """:meth:`FrozenSchwarz.refreshed`'s state, compiled once per structure."""
    return schwarz.refresh(plan, state, None, None, operator)


_frozen_refreshed = scimba.jit(_frozen_refresh_body, static_argnums=(0,))
_frozen_refreshed_in_place = scimba.jit(
    _frozen_refresh_body, static_argnums=(0,), donate_argnums=(1,), keep_unused=True
)
