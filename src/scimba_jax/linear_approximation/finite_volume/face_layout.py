r"""Host face tables of a finite-volume mesh, and the two ways to use them.

A cell-centred scheme reads two things from the topology: the two cells of
each interior face (to give the flux its states) and the faces of each cell
(to add the fluxes back). :class:`FVFaceLayout` holds them as numpy tables,
built once from the mesh, and offers both operations in one of two forms:

* **structured** (a Cartesian ``Mesh``, checked against its own face
  tables): the interior faces normal to axis ``a`` are the grid of cells
  shifted by one along ``a``, so the states are two slices of the cell array
  and the accumulation is two shifted adds; no indexed gather or scatter;
* **faces** (any other mesh): the states are gathered from the two cell
  tables, and the accumulation is one gather per cell from a padded table
  of its faces with a sign (``+1`` when the cell is the left one), a
  deterministic segment sum.

It also numbers the face sides of each cell (its "slots"), which the MUSCL
reconstruction uses to work cell by cell: on a structured mesh slot
``2 a + 1`` is the upper face along axis ``a`` and ``2 a`` the lower one.

Topology only: integers, compared by value (a digest of the tables), so the
layout sits in the scheme's ``aux_data`` and two identical rebuilds share
their compiled programs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import KeyEquality, array_digest


def _shift(axis: int, ndim: int, start: int | None, stop: int | None) -> tuple:
    """The index ``[..., start:stop (on axis), ...]`` of an ``ndim`` array."""
    return tuple(slice(start, stop) if k == axis else slice(None) for k in range(ndim))


def cartesian_grid(mesh: Any, left: np.ndarray, right: np.ndarray) -> tuple | None:
    """The cell grid of a Cartesian mesh, if its interior faces follow it.

    Args:
        mesh: The mesh.
        left: Left cell of each interior face, in ``internal_faces_idx`` order.
        right: Right cell of each interior face.

    Returns:
        ``n_cells`` per axis when the interior faces are, axis after axis, the
        pairs ``(cell, cell + e_a)`` of the grid in C order (cells numbered
        ``ravel_multi_index`` on that shape), else None.
    """
    from scimba_jax.linear_approximation.meshes.mesh import Mesh

    if not isinstance(mesh, Mesh):
        return None
    shape = tuple(int(n) for n in np.asarray(mesh.n_cells).reshape(-1))
    if int(np.prod(shape)) != int(mesh.n_cells_total):
        return None
    cells = np.arange(int(np.prod(shape)), dtype=np.intp).reshape(shape)
    ndim = len(shape)
    want_left = [cells[_shift(a, ndim, None, -1)].ravel() for a in range(ndim)]
    want_right = [cells[_shift(a, ndim, 1, None)].ravel() for a in range(ndim)]
    want_left = np.concatenate(want_left) if ndim else np.zeros(0, np.intp)
    want_right = np.concatenate(want_right) if ndim else np.zeros(0, np.intp)
    if not (np.array_equal(want_left, left) and np.array_equal(want_right, right)):
        return None
    return shape


def _boundary_axis_sides(mesh: Any, grid: tuple, faces: np.ndarray, inside: np.ndarray):
    """Slot ``2 a + is_max`` of each boundary face of a structured mesh, or None."""
    from scimba_jax.linear_approximation.meshes.mesh import side_name

    slots = np.full(faces.shape, -1, dtype=np.intp)
    position = {int(f): k for k, f in enumerate(faces)}
    cells = np.arange(int(np.prod(grid)), dtype=np.intp).reshape(grid)
    for axis in range(len(grid)):
        for is_max in (False, True):
            group = mesh.boundary_groups.get(side_name(axis, is_max))
            if group is None:
                return None
            index = [position.get(int(f), -1) for f in np.asarray(group)]
            if min(index, default=0) < 0:
                return None
            index = np.asarray(index, dtype=np.intp)
            expected = np.take(cells, -1 if is_max else 0, axis=axis).ravel()
            if not np.array_equal(inside[index], expected):
                return None
            slots[index] = 2 * axis + int(is_max)
    return slots if np.all(slots >= 0) else None


class FVFaceLayout(KeyEquality):
    """Face tables of a mesh (host numpy), structured or indexed.

    Args:
        mesh: A mesh with ``face_neighbors_numpy``, ``internal_faces_idx`` and
            ``external_faces_idx``.
        structured: None to use the structured form whenever the mesh is a
            Cartesian ``Mesh`` whose face tables follow its grid, False to
            force the indexed form (an oracle for the structured one).
    """

    def __init__(self, mesh: Any, structured: bool | None = None):
        interior = np.asarray(mesh.internal_faces_idx, dtype=np.intp)
        exterior = np.asarray(mesh.external_faces_idx, dtype=np.intp)
        n_cells = int(mesh.n_cells_total)
        left, right = (
            np.asarray(a, dtype=np.intp) for a in _neighbours(mesh, interior)
        )
        b_left, b_right = (
            np.asarray(a, dtype=np.intp) for a in _neighbours(mesh, exterior)
        )
        self.n_cells = n_cells
        self.left, self.right = left, right
        self.exterior = exterior
        #: The cell behind each boundary face, in ``external_faces_idx`` order.
        self.inside = np.where(b_left < 0, b_right, b_left).astype(np.intp)
        #: ``-1`` where the boundary face's normal points into its cell.
        self.outward_sign = np.where(b_left < 0, -1.0, 1.0)
        self.grid = None if structured is False else cartesian_grid(mesh, left, right)
        boundary_slots = None
        if self.grid is not None:
            boundary_slots = _boundary_axis_sides(
                mesh, self.grid, exterior, self.inside
            )
            if boundary_slots is None:
                self.grid = None
        n_if = left.size
        # The face sides, in this order: interior left, interior right, boundary.
        side_cell = np.concatenate([left, right, self.inside])
        if self.grid is not None:
            dim = len(self.grid)
            counts = [
                int(np.prod(self.grid)) // self.grid[a] * (self.grid[a] - 1)
                for a in range(dim)
            ]
            axis = np.repeat(np.arange(dim), counts).astype(np.intp)
            side_slot = np.concatenate([2 * axis + 1, 2 * axis, boundary_slots])
            n_slots = 2 * dim
        else:
            order = np.argsort(side_cell, kind="stable")
            degree = np.bincount(side_cell, minlength=n_cells)
            start = np.concatenate([[0], np.cumsum(degree)[:-1]]).astype(np.intp)
            side_slot = np.empty_like(side_cell)
            side_slot[order] = np.arange(side_cell.size) - start[side_cell[order]]
            n_slots = max(int(degree.max()) if degree.size else 0, 1)
        self.side_cell, self.side_slot, self.n_slots = side_cell, side_slot, n_slots
        present = np.zeros((n_cells, n_slots), dtype=bool)
        present[side_cell, side_slot] = True
        #: Which slots of each cell hold a face side (a padded slot does not).
        self.slot_present = present
        if self.grid is None:
            # Faces of each cell: interior face ``f`` with +1 on its left cell,
            # -1 on its right one; padded with ``n_if`` (a zero row), sign 0.
            interior_sides = slice(0, 2 * n_if)
            cell_of = side_cell[interior_sides]
            face_of = np.concatenate([np.arange(n_if), np.arange(n_if)])
            sign_of = np.concatenate([np.ones(n_if), -np.ones(n_if)])
            order = np.argsort(cell_of, kind="stable")
            degree = np.bincount(cell_of, minlength=n_cells)
            width = max(int(degree.max()) if degree.size else 0, 1)
            start = np.concatenate([[0], np.cumsum(degree)[:-1]]).astype(np.intp)
            rank = np.arange(cell_of.size) - start[cell_of[order]]
            table = np.full((n_cells, width), n_if, dtype=np.intp)
            signs = np.zeros((n_cells, width))
            table[cell_of[order], rank] = face_of[order]
            signs[cell_of[order], rank] = sign_of[order]
            self.cell_faces, self.cell_signs = table, signs
        else:
            self.cell_faces = self.cell_signs = None
        self._key = (
            n_cells,
            self.grid,
            n_slots,
            array_digest([left, right, exterior, self.inside, side_slot]),
        )

    def _eq_key(self) -> Any:
        return self._key

    @property
    def structured(self) -> bool:
        """Whether the shifts of the Cartesian grid are used."""
        return self.grid is not None

    @property
    def n_interior(self) -> int:
        """The number of interior faces."""
        return int(self.left.size)

    # -- Interior faces: the two states ---------------------------------------

    def interior_pairs(self, values: Any) -> tuple:
        """``(values[left], values[right])`` of every interior face.

        Args:
            values: Per-cell values, ``(n_cells, ...)``.

        Returns:
            Two ``(n_interior, ...)`` arrays, in ``internal_faces_idx`` order.
        """
        if self.grid is None:
            return values[self.left], values[self.right]
        grid, ndim = self.grid, len(self.grid)
        tail = tuple(values.shape[1:])
        cells = values.reshape(grid + tail)
        lows, highs = [], []
        for a in range(ndim):
            lows.append(cells[_shift(a, ndim, None, -1)].reshape((-1,) + tail))
            highs.append(cells[_shift(a, ndim, 1, None)].reshape((-1,) + tail))
        if ndim == 1:
            return lows[0], highs[0]
        return scimba.xp.concatenate(lows), scimba.xp.concatenate(highs)

    def accumulate(self, fluxes: Any) -> Any:
        """``+F`` on the left cell and ``-F`` on the right one of each face.

        Args:
            fluxes: One row per interior face, ``(n_interior, ...)``.

        Returns:
            ``(n_cells, ...)``, the sum over the faces of each cell.
        """
        tail = tuple(fluxes.shape[1:])
        if self.grid is None:
            padded = scimba.xp.concatenate(
                [fluxes, scimba.xp.zeros((1,) + tail, dtype=fluxes.dtype)]
            )
            signs = scimba.xp.asarray(self.cell_signs, dtype=fluxes.dtype)
            signs = signs.reshape(signs.shape + (1,) * len(tail))
            return scimba.xp.sum(signs * padded[self.cell_faces], axis=1)
        grid, ndim = self.grid, len(self.grid)
        total = None
        offset = 0
        for a in range(ndim):
            shape = tuple(n - 1 if k == a else n for k, n in enumerate(grid))
            count = int(np.prod(shape))
            block = fluxes[offset : offset + count].reshape(shape + tail)
            offset += count
            if count == 0:
                continue
            width = [(0, 0)] * (ndim + len(tail))
            after, before = list(width), list(width)
            after[a], before[a] = (0, 1), (1, 0)
            term = scimba.xp.pad(block, after) - scimba.xp.pad(block, before)
            total = term if total is None else total + term
        if total is None:
            return scimba.xp.zeros((self.n_cells,) + tail, dtype=fluxes.dtype)
        return total.reshape((self.n_cells,) + tail)

    # -- Face sides of each cell (the MUSCL slots) -----------------------------

    def interior_slot_states(self, cell_values: Any) -> tuple:
        """The left and right side values of every interior face.

        Args:
            cell_values: ``(n_cells, n_slots, ...)``, one row per cell slot.

        Returns:
            Two ``(n_interior, ...)`` arrays: the left cell's value on its slot
            of the face, and the right cell's.
        """
        if self.grid is None:
            flat = cell_values.reshape((-1,) + tuple(cell_values.shape[2:]))
            n_if = self.n_interior
            index = self.side_cell * self.n_slots + self.side_slot
            return flat[index[:n_if]], flat[index[n_if : 2 * n_if]]
        grid, ndim = self.grid, len(self.grid)
        tail = tuple(cell_values.shape[2:])
        cells = cell_values.reshape(grid + (self.n_slots,) + tail)
        lows, highs = [], []
        every = (slice(None),) * ndim
        for a in range(ndim):
            upper = cells[every + (2 * a + 1,)]
            lower = cells[every + (2 * a,)]
            lows.append(upper[_shift(a, ndim, None, -1)].reshape((-1,) + tail))
            highs.append(lower[_shift(a, ndim, 1, None)].reshape((-1,) + tail))
        if ndim == 1:
            return lows[0], highs[0]
        return scimba.xp.concatenate(lows), scimba.xp.concatenate(highs)

    def boundary_slot_states(self, cell_values: Any, positions: np.ndarray) -> Any:
        """The inside values of some boundary faces.

        Args:
            cell_values: ``(n_cells, n_slots, ...)``.
            positions: Positions of the faces in ``external_faces_idx``.

        Returns:
            ``(len(positions), ...)``.
        """
        flat = cell_values.reshape((-1,) + tuple(cell_values.shape[2:]))
        sides = 2 * self.n_interior + np.asarray(positions, dtype=np.intp)
        return flat[self.side_cell[sides] * self.n_slots + self.side_slot[sides]]

    def positions(self, faces: Any) -> np.ndarray:
        """Positions of boundary faces in ``external_faces_idx`` (host).

        Args:
            faces: Boundary face indices.

        Returns:
            Their positions.

        Raises:
            ValueError: If a face is not a boundary face.
        """
        faces = np.asarray(faces, dtype=np.intp)
        order = np.argsort(self.exterior, kind="stable")
        found = order[
            np.clip(np.searchsorted(self.exterior[order], faces), 0, order.size - 1)
        ]
        if faces.size and not np.array_equal(self.exterior[found], faces):
            raise ValueError("a face of this boundary part is not a boundary face")
        return found


def _neighbours(mesh: Any, faces: np.ndarray) -> tuple:
    """``mesh.face_neighbors_numpy`` on an empty selection too."""
    if faces.size == 0:
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    return mesh.face_neighbors_numpy(faces)


def face_layout_of(mesh: Any) -> FVFaceLayout | None:
    """The layout of a mesh with host face tables, else None.

    Args:
        mesh: The mesh.

    Returns:
        An :class:`FVFaceLayout`, or None for a mesh without
        ``face_neighbors_numpy``.
    """
    if mesh is None or not hasattr(mesh, "face_neighbors_numpy"):
        return None
    return FVFaceLayout(mesh)
