"""Schwarz blocks of a quadrilateral cell list: strips along the cells' short sides.

A strip runs from cell to cell through opposite faces along each cell's
shorter direction, the direction of strong coupling of a Laplacian on
anisotropic cells; it is cut in pieces of a few cells, each grown by layers of
face neighbours (the halo). :class:`CellStrips` is the block rule of
:class:`~.schwarz.Schwarz` (multiplicative) on every level of a hierarchy of
``UnstructuredMesh`` levels: the blocks are read off the level's faces and
nodes. Design and measurements: Schwarz NOTES, "Strips of thin cells".
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scimba_jax.utils.scimba_pytree import KeyEquality

#: About the DOFs of a block: the dense local factors of a level are then
#: ``n_blocks x BLOCK_DOFS^2``, linear in the cells whatever the degree.
BLOCK_DOFS = 100

#: Cells above which a DOF leaves the strips (:class:`CellStrips` ``apart``):
#: twice the cells around a regular vertex of a quadrilateral mesh.
APART_CELLS = 8

#: :class:`CellStrips` default ``overlap_length``: a piece goes on along its
#: strip past each cut until the cells it took measure this share of their
#: across length.
OVERLAP_LENGTH = 0.05

#: :class:`CellStrips` default ``overlap_cells``: at most this many cells taken
#: past each cut (the halo's cell not counted).
OVERLAP_CELLS = 4


class CellStrips(KeyEquality):
    """Schwarz blocks of a cell list: strips along the cells' short sides.

    The strips of :func:`strips`, cut in pieces of ``max_cells`` cells, each
    grown by ``halo`` layers of face neighbours (the pieces then overlap
    through the halo). Where the cells are thin along the strip, a piece also
    goes on past each of its cuts until the cells it took measure
    ``overlap_length`` times their across length (at most ``overlap_cells``
    cells), and a closed strip (a ring) is cut like an open one, its seam
    overlapped: an overlap of one cell carries nothing between pieces of cells
    of aspect ratio 30 or more.

    Args:
        max_cells: Cells per piece; None: :data:`BLOCK_DOFS` over ``3 q^2``
            (a piece with its halo holds about ``3 q^2`` DOFs per cell), at
            most 8.
        turn: Axis-0 strips (``thin=False``) only: follow a strip into a
            neighbour of another orientation rather than end it there.
        thin: Strips along each cell's shorter direction (else axis 0).
        halo: Layers of face neighbours added to each piece.
        apart: The DOFs read by more than :data:`APART_CELLS` cells (a pole)
            leave the strips and come back as one star block each
            (:meth:`stars`, a step of the multiplicative sweep).
        overlap_length: The length a piece goes on past its cuts, as a share
            of the cells' across length; 0: the cut pieces of the strip only.
        overlap_cells: At most this many cells past a cut.
    """

    def __init__(
        self,
        max_cells: int | None = None,
        turn: bool = False,
        thin: bool = True,
        halo: int = 1,
        apart: bool = True,
        overlap_length: float = OVERLAP_LENGTH,
        overlap_cells: int = OVERLAP_CELLS,
    ):
        self.max_cells = None if max_cells is None else int(max_cells)
        self.turn = bool(turn)
        self.thin = bool(thin)
        self.halo = int(halo)
        self.apart = bool(apart)
        self.overlap_length = float(overlap_length)
        self.overlap_cells = int(overlap_cells)

    def _eq_key(self) -> tuple:
        return (
            self.max_cells,
            self.turn,
            self.thin,
            self.halo,
            self.apart,
            self.overlap_length,
            self.overlap_cells,
        )

    def __call__(self, scheme: Any) -> tuple:
        """The blocks of a scheme on one level.

        Args:
            scheme: A nodal scheme on an ``UnstructuredMesh``, or a conforming
                container on a segment block mesh (:func:`container_cells`:
                the strips cross the interfaces; no DOF is set apart).

        Returns:
            One sorted array of DOF indices per block.
        """
        from scimba_jax.linear_approximation.solvers.preconditioners import _cell_dofs

        if hasattr(scheme, "schemes"):  # a block-structured container
            across, sides, dofs = container_cells(scheme)
            q = int(round(np.sqrt(dofs.shape[1]))) - 1
            neighbours = across[:, :, 0]
            apart_ok = False  # a smooth spline DOF is read by (p + 1)^2 cells
        else:
            mesh = scheme.variables.mesh
            dofs = _cell_dofs(scheme, 0)
            q = int(mesh.order)
            across, sides, neighbours, apart_ok = None, None, None, self.apart
        cells = self.max_cells or int(min(8, max(2, BLOCK_DOFS // (3 * q * q))))
        # with a halo the pieces overlap through it: the strips' pieces do not
        if across is None:
            blocks = strips(
                mesh,
                cells,
                self.turn,
                self.thin,
                0 if self.halo else 1,
                overlap_length=self.overlap_length,
                overlap_cells=self.overlap_cells,
            )
        else:
            blocks = strips_of_cells(
                across,
                sides,
                cells,
                self.turn,
                self.thin,
                0 if self.halo else 1,
                overlap_length=self.overlap_length,
                overlap_cells=self.overlap_cells,
            )
        owner = np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])
        cells = np.concatenate(blocks).astype(np.int64)
        if self.halo:
            if neighbours is None:
                neighbours = face_neighbours(mesh)
            owner, cells = _grown(owner, cells, neighbours, self.halo)
        # every block's DOFs at once: the (block, DOF) pairs, sorted and unique
        width = dofs.shape[1]
        owner = np.repeat(owner, width)
        dof = dofs[cells].reshape(-1).astype(np.int64)
        apart = apart_dofs(dofs) if apart_ok else np.zeros(0, dtype=np.int64)
        if len(apart):
            keep = ~np.isin(dof, apart)
            owner, dof = owner[keep], dof[keep]
        out = _split_unique(owner, dof, int(dofs.max()) + 1)
        return tuple(out) + tuple(np.array([d]) for d in apart)

    def seeds(self, scheme: Any) -> None:
        """Read the cells' sides on a concrete scheme (``Schwarz.prepare``).

        Args:
            scheme: A nodal scheme on an ``UnstructuredMesh``, concrete.
        """
        if hasattr(scheme, "schemes"):
            container_cells(scheme)
        elif self.thin or self.overlap_length > 0:
            cell_sides(scheme.variables.mesh)

    def stars(self, scheme: Any) -> tuple:
        """Each DOF set apart, its star: the cells reading it grown by ``halo``.

        Read by :class:`~.schwarz.Schwarz` (a rule's ``stars``): one more
        block per such DOF, solved after the strips' colours in the
        multiplicative sweep (before them in the adjoint sweep) by the
        bordered banded LU, the DOF itself the border.

        Args:
            scheme: A nodal scheme on an ``UnstructuredMesh``.

        Returns:
            ``(blocks, border)``: one sorted DOF array per star, and the DOFs
            set apart (the borders); both empty without ``apart``.
        """
        from scimba_jax.linear_approximation.solvers.preconditioners import _cell_dofs

        empty = np.zeros(0, dtype=np.int64)
        if not self.apart or hasattr(scheme, "schemes"):
            return (), empty
        dofs = _cell_dofs(scheme, 0)
        apart = apart_dofs(dofs)
        neighbours = face_neighbours(scheme.variables.mesh) if self.halo else None
        out = []
        for d in apart:
            cells = np.flatnonzero(np.any(dofs == d, axis=1))
            for _ in range(self.halo):  # grown like the strips
                near = neighbours[cells].reshape(-1)
                cells = np.unique(np.concatenate([cells, near[near >= 0]]))
            out.append(np.unique(dofs[cells].reshape(-1)))
        return tuple(out), apart


def _grown(owner: np.ndarray, cells: np.ndarray, neighbours: np.ndarray, layers: int):
    """``(owner, cell)`` pairs grown by ``layers`` of face neighbours, unique."""
    n_cells = neighbours.shape[0]
    for _ in range(layers):
        near = neighbours[cells]
        near_owner = np.repeat(owner, near.shape[1])
        near = near.reshape(-1)
        real = near >= 0
        keys = np.unique(
            np.concatenate(
                [owner * n_cells + cells, near_owner[real] * n_cells + near[real]]
            )
        )
        owner, cells = keys // n_cells, keys % n_cells
    return owner, cells


def _split_unique(owner: np.ndarray, values: np.ndarray, size: int) -> list:
    """Per owner (in order, empty ones dropped), its sorted unique values."""
    keys = np.unique(owner * size + values)
    owner, values = keys // size, keys % size
    cuts = np.flatnonzero(np.diff(owner)) + 1
    return np.split(values, cuts)


#: :func:`apart_dofs` by DOF table (the blocks and the stars of a level read
#: the same): ``key -> DOFs``, a few entries.
_APART = {}


def apart_dofs(dofs: np.ndarray) -> np.ndarray:
    """The DOFs read by more than :data:`APART_CELLS` distinct cells.

    Args:
        dofs: ``(n_cells, n_local)`` DOF indices of each cell.

    Returns:
        The DOF indices.
    """
    table = np.ascontiguousarray(dofs)
    key = (table.shape, hash(table.tobytes()))
    found = _APART.get(key)
    if found is not None:
        return found
    size = int(dofs.max()) + 1
    cell = np.repeat(np.arange(dofs.shape[0], dtype=np.int64), dofs.shape[1])
    pairs = np.unique(cell * size + dofs.ravel().astype(np.int64))
    cells_of = np.bincount(pairs % size, minlength=size)
    found = np.flatnonzero(cells_of > APART_CELLS)
    if len(_APART) > 8:
        _APART.clear()
    _APART[key] = found
    return found


def face_neighbours(mesh: Any) -> np.ndarray:
    """``(n_cells, 4)``: the neighbour across each local face, -1 on the boundary.

    Args:
        mesh: An ``UnstructuredMesh`` (its face table).

    Returns:
        The table.
    """
    faces = mesh._faces()
    left, right = np.asarray(faces["faces_left"]), np.asarray(faces["faces_right"])
    out = np.full((int(mesh.n_cells_total), 4), -1)
    inner = right >= 0
    out[left[inner], np.asarray(faces["faces_left_edge"])[inner]] = right[inner]
    out[right[inner], np.asarray(faces["faces_right_edge"])[inner]] = left[inner]
    return out


#: :func:`cell_sides` of the meshes seen with concrete nodes, keyed by their
#: cell table: a preconditioner set up inside a solve sees traced nodes
#: (``Schwarz.prepare`` calls :meth:`CellStrips.seeds` before, outside).
_SIDES = {}


def _cells_key(mesh: Any) -> tuple:
    cells = np.ascontiguousarray(np.asarray(mesh.cells))
    return cells.shape, hash(cells.tobytes())


def cell_sides(mesh: Any) -> np.ndarray:
    """``(n_cells, 2)``: per cell of an ``UnstructuredMesh``, its two side lengths.

    Column ``a``: the two corner-to-corner sides along reference axis ``a``,
    summed. Traced nodes: the sides computed last for the same cells.

    Args:
        mesh: The mesh.

    Returns:
        The lengths.

    Raises:
        ValueError: Traced nodes of cells not seen concrete before.
    """
    from scimba import is_tracing

    key = _cells_key(mesh)
    if is_tracing(mesh.nodes):
        if key not in _SIDES:
            raise ValueError(
                "cell_sides on traced nodes: call CellStrips.seeds(scheme) (or "
                "Schwarz.prepare) on the concrete scheme first."
            )
        return _SIDES[key]
    q = int(mesh.order)
    c = np.asarray(mesh.nodes)[
        np.asarray(mesh.cells)[:, [0, q, q * (q + 1), (q + 1) ** 2 - 1]]
    ]
    along_0 = np.linalg.norm(c[:, 2] - c[:, 0], axis=1) + np.linalg.norm(
        c[:, 3] - c[:, 1], axis=1
    )
    along_1 = np.linalg.norm(c[:, 1] - c[:, 0], axis=1) + np.linalg.norm(
        c[:, 3] - c[:, 2], axis=1
    )
    out = np.stack([along_0, along_1], axis=1)
    if len(_SIDES) > 64:
        _SIDES.clear()
    _SIDES[key] = out
    return out


def thin_axes(mesh: Any) -> np.ndarray:
    """Per cell of an ``UnstructuredMesh``, its shorter reference direction (0 or 1).

    The direction of strong coupling of the Laplacian: the long faces are
    across it (:func:`cell_sides`).

    Args:
        mesh: The mesh.

    Returns:
        ``(n_cells,)`` axes.
    """
    sides = cell_sides(mesh)
    return (sides[:, 1] < sides[:, 0]).astype(int)


def strips(
    mesh: Any,
    max_cells: int,
    turn: bool = False,
    thin: bool = True,
    overlap: int = 1,
    overlap_length: float = 0.0,
    overlap_cells: int = OVERLAP_CELLS,
) -> list:
    """Cells of an ``UnstructuredMesh`` in strips (lines), cut in pieces.

    A strip runs through opposite faces along each cell's shorter direction
    (``thin``, :func:`thin_axes`) or along reference axis 0 everywhere; it
    goes on into a neighbour whose own direction is the one it is entered
    by. With ``overlap_length > 0`` each piece goes on past its cuts until the
    cells past the cut measure ``overlap_length`` times their largest across
    length, at most ``overlap_cells`` cells (with ``overlap=0`` the cell next
    to the cut counts but is not taken: a halo adds it); a closed strip (a
    ring) is then cut like an open one with its seam overlapped the same way.

    Args:
        mesh: The mesh (its face table, and its nodes for the lengths).
        max_cells: Cells per piece (before the overlap past the cuts).
        turn: Axis 0 strips only: go on into a neighbour entered through an
            axis-1 face.
        thin: Each cell's shorter direction rather than axis 0.
        overlap: Cells shared by consecutive pieces of a strip.
        overlap_length: The length taken past a cut, as a share of the
            across length; 0: none.
        overlap_cells: At most this many cells taken past a cut.

    Returns:
        A list of cell index arrays.
    """
    n_cells = int(mesh.n_cells_total)
    faces = mesh._faces()
    left, right = np.asarray(faces["faces_left"]), np.asarray(faces["faces_right"])
    left_edge = np.asarray(faces["faces_left_edge"])
    right_edge = np.asarray(faces["faces_right_edge"])
    across = np.full((n_cells, 4, 2), -1)  # (neighbour, its face)
    inner = right >= 0
    across[left[inner], left_edge[inner]] = np.stack(
        [right[inner], right_edge[inner]], 1
    )
    across[right[inner], right_edge[inner]] = np.stack(
        [left[inner], left_edge[inner]], 1
    )
    extend = overlap_length > 0 and overlap_cells > 0
    sides = cell_sides(mesh) if (thin or extend) else None
    return strips_of_cells(
        across, sides, max_cells, turn, thin, overlap, overlap_length, overlap_cells
    )


def strips_of_cells(
    across: np.ndarray,
    sides: np.ndarray | None,
    max_cells: int,
    turn: bool = False,
    thin: bool = True,
    overlap: int = 1,
    overlap_length: float = 0.0,
    overlap_cells: int = OVERLAP_CELLS,
) -> list:
    """:func:`strips` on a cell topology given as arrays (any quadrilateral cells).

    Args:
        across: ``(n_cells, 4, 2)``: per local face ``2 * axis + far`` the
            neighbour across it and the face it enters by, ``-1`` on the
            boundary.
        sides: ``(n_cells, 2)`` side lengths along each reference axis
            (:func:`cell_sides`), or None (``thin=False`` and no overlap in
            length).
        max_cells: Cells per piece (before the overlap past the cuts).
        turn: See :func:`strips`.
        thin: See :func:`strips`.
        overlap: See :func:`strips`.
        overlap_length: See :func:`strips`.
        overlap_cells: See :func:`strips`.

    Returns:
        A list of cell index arrays.
    """
    n_cells = int(across.shape[0])
    if thin:
        axis = (sides[:, 1] < sides[:, 0]).astype(int)
    else:
        axis = np.zeros(n_cells, int)
    extend = overlap_length > 0 and overlap_cells > 0
    if extend:
        rows = np.arange(n_cells)
        along, width = sides[rows, axis], sides[rows, 1 - axis]

    def goes_on(nxt, enter):
        if nxt < 0:
            return False
        if thin:
            return enter // 2 == axis[nxt]
        return enter < 2 or turn

    free = 1 if overlap == 0 else 0  # the halo adds the cell next to a cut

    def past(seq, i, step, closed):
        """Cells taken past a cut from ``seq[i]`` on (a halo's cell not counted)."""
        m, length, wide, counted = len(seq), 0.0, 0.0, 0
        while counted <= overlap_cells and (closed or 0 <= i < m):
            c = seq[i % m]
            counted += 1
            length += along[c]
            wide = max(wide, width[c])
            if length >= overlap_length * wide:
                break
            i += step
        return min(max(counted - free, 0), overlap_cells)

    seen = np.zeros(n_cells, bool)
    out = []
    step = max(max_cells - overlap, 1)
    for start in range(n_cells):
        if seen[start]:
            continue
        cell, face = start, 2 * axis[start]  # back to the strip's first cell
        for _ in range(n_cells):
            nxt, enter = across[cell, face]
            if not goes_on(nxt, enter) or nxt == start or seen[nxt]:
                break
            cell, face = nxt, enter ^ 1
        strip, face = [cell], face ^ 1
        members = {cell}
        while True:
            nxt, enter = across[cell, face]
            if not goes_on(nxt, enter) or seen[nxt] or nxt in members:
                break
            strip.append(int(nxt))
            members.add(int(nxt))
            cell, face = nxt, enter ^ 1
        seen[strip] = True
        if not extend:
            for first in range(0, max(len(strip) - overlap, 1), step):
                out.append(np.asarray(strip[first : first + max_cells]))
            continue
        seq = np.asarray(strip)
        m = len(seq)
        nxt, enter = across[cell, face]
        closed = goes_on(nxt, enter) and nxt == seq[0] and m > max_cells
        for first in range(0, max(m - overlap, 1), step):
            last = min(first + max_cells, m)
            low, high = first, last
            if closed or first > 0:
                low -= past(seq, first - 1, -1, closed)
            if closed or last < m:
                high += past(seq, last, 1, closed)
            if closed:
                out.append(np.unique(seq[np.arange(low, high) % m]))
            else:
                out.append(seq[low:high])
    return out


#: :func:`container_cells` per block mesh structure (concrete maps): a
#: preconditioner set up inside a solve sees traced maps.
_CONTAINERS = {}

#: The local face ``2 * axis + far`` of each macro side (south, east, north,
#: west: ``mapping/macro_mesh.py``).
SIDE_FACE = (2, 1, 3, 0)


def _side_cells(n_cells: tuple, side: int, k: np.ndarray) -> np.ndarray:
    """Cell indices (``i * n_1 + j``) of the cells along a side, by tangential index."""
    n0, n1 = n_cells
    if side == 0:
        return k * n1
    if side == 1:
        return (n0 - 1) * n1 + k
    if side == 2:
        return k * n1 + (n1 - 1)
    return k


def container_cells(scheme: Any) -> tuple:
    """The cells of a conforming container as one quadrilateral cell topology.

    Cells are stacked patch after patch (the numbering of the Schwarz cell
    tables), ``i * n_1 + j`` inside a patch. Faces inside a patch join the grid
    neighbours; the faces of a segment (``block_mesh.segment_faces``, a
    self-segment included) join the two patches, so a strip goes on through
    the interfaces (the thin flux-aligned layers: core, X-point layer, SOL).
    The side lengths come from the patch maps at the cell corners.

    Args:
        scheme: A container on a segment block mesh (``MacroMesh.from_segments``).

    Returns:
        ``(across, sides, dofs)``: :func:`strips_of_cells`' topology and side
        lengths, and ``(n_cells, k)`` DOFs of every cell.

    Raises:
        NotImplementedError: Without segments.
        ValueError: Traced maps of a structure not seen concrete before.
    """
    from scimba import is_tracing
    from scimba_jax.linear_approximation.solvers.schwarz.patches import _cell_table
    from scimba_jax.mapping.mapping import mapped_points

    block = scheme.block_mesh
    macro = block.macro
    if getattr(block, "segment_faces", None) is None:
        raise NotImplementedError(
            "strips on a container need a segment block mesh (MacroMesh.from_segments)."
        )
    shapes = [tuple(int(n) for n in np.atleast_1d(m.n_cells)) for m in block.meshes]
    key = (
        tuple(shapes),
        None
        if block.breaks is None
        else hash(b"".join(b.tobytes() for per in block.breaks for b in per)),
        np.asarray(macro.segments).tobytes(),
    )
    dofs = _cell_table(scheme)
    found = _CONTAINERS.get(key)
    if found is not None:
        return found[0], found[1], dofs
    starts = np.cumsum([0] + [a * b for a, b in shapes])
    n_cells = int(starts[-1])
    across = np.full((n_cells, 4, 2), -1, dtype=np.int64)
    sides = np.zeros((n_cells, 2))
    for q, ((n0, n1), mesh) in enumerate(zip(shapes, block.meshes)):
        grid = starts[q] + np.arange(n0 * n1).reshape(n0, n1)
        for face, (sl_from, sl_to, enter) in enumerate(
            (
                ((slice(1, None), slice(None)), (slice(None, -1), slice(None)), 1),
                ((slice(None, -1), slice(None)), (slice(1, None), slice(None)), 0),
                ((slice(None), slice(1, None)), (slice(None), slice(None, -1)), 3),
                ((slice(None), slice(None, -1)), (slice(None), slice(1, None)), 2),
            )
        ):
            across[grid[sl_from].reshape(-1), face, 0] = grid[sl_to].reshape(-1)
            across[grid[sl_from].reshape(-1), face, 1] = enter
        mapping = mesh.mapping
        u, v = np.meshgrid(
            np.linspace(0.0, 1.0, n0 + 1), np.linspace(0.0, 1.0, n1 + 1), indexing="ij"
        )
        x = mapped_points(mapping, np.stack([u.ravel(), v.ravel()], 1))
        if is_tracing(x):
            raise ValueError(
                "container_cells on traced maps: call CellStrips.seeds(container) "
                "(or Schwarz.prepare) on the concrete container first."
            )
        x = np.asarray(x)
        x = x[:, :2].reshape(n0 + 1, n1 + 1, 2)
        along_0 = np.linalg.norm(x[1:, :-1] - x[:-1, :-1], axis=-1) + np.linalg.norm(
            x[1:, 1:] - x[:-1, 1:], axis=-1
        )
        along_1 = np.linalg.norm(x[:-1, 1:] - x[:-1, :-1], axis=-1) + np.linalg.norm(
            x[1:, 1:] - x[1:, :-1], axis=-1
        )
        sides[starts[q] : starts[q + 1]] = np.stack(
            [along_0.reshape(-1), along_1.reshape(-1)], 1
        )
    for row, (cells_a, cells_b) in zip(np.asarray(macro.segments), block.segment_faces):
        pa, sa, pb, sb = int(row[0]), int(row[1]), int(row[4]), int(row[5])
        if len(cells_a) != len(cells_b):
            continue  # nested breaks: no one-to-one neighbour, strips stop here
        ca = starts[pa] + _side_cells(shapes[pa], sa, np.asarray(cells_a))
        cb = starts[pb] + _side_cells(shapes[pb], sb, np.asarray(cells_b))
        fa, fb = SIDE_FACE[sa], SIDE_FACE[sb]
        across[ca, fa, 0], across[ca, fa, 1] = cb, fb
        across[cb, fb, 0], across[cb, fb, 1] = ca, fa
    if len(_CONTAINERS) > 16:
        _CONTAINERS.clear()
    _CONTAINERS[key] = (across, sides)
    return across, sides, dofs
