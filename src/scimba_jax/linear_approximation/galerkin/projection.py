"""Galerkin coarsening of assembled blocks, ``A_H = P^T A_h P``, as projectors.

The pattern (which fine block lands where) is read once off concrete blocks and
kept static; the application is ``einsum`` and scatter-adds on traced values.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.fem.stencil import dense_blocks
from scimba_jax.utils.scimba_pytree import (
    ScimbaPytree,
    _HashableArray,
    stack_pytrees,
    take_slot,
)


def _static(array: Any) -> _HashableArray:
    """An index array as a hashable static argument, wrapped at call time."""
    return array if isinstance(array, _HashableArray) else _HashableArray(array)


def _sandwich(
    left: scimba.xp.ndarray, block: scimba.xp.ndarray, right: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``P_l^T A P_r`` on a stack of blocks, component by component."""
    return scimba.xp.einsum("cami,cmanb,cbnj->ciajb", left, block, right)


@functools.partial(scimba.jit, static_argnums=(3, 4))
def _project_cells(
    left: scimba.xp.ndarray,
    right: scimba.xp.ndarray,
    cells: scimba.xp.ndarray,
    parent: Any,
    n_coarse: int,
) -> scimba.xp.ndarray:
    """``A_H[C] = sum_{c in C} P_c^T A_c Q_c``: the cell blocks, coarsened."""
    projected = _sandwich(left, cells, right)
    shape = (n_coarse,) + projected.shape[1:]
    return scimba.at(scimba.xp.zeros(shape))[parent.array].add(projected)


@functools.partial(scimba.jit, static_argnums=(4, 5))
def _project_cells_free(
    left: scimba.xp.ndarray,
    right: scimba.xp.ndarray,
    column_scale: scimba.xp.ndarray,
    cells: scimba.xp.ndarray,
    parent: Any,
    n_coarse: int,
) -> scimba.xp.ndarray:
    """``_project_cells`` with the coarse constrained columns scaled out."""
    return _project_cells(left, right * column_scale, cells, parent, n_coarse)


@functools.partial(scimba.jit, static_argnums=(5,))
def _project_all(
    per_group: tuple,
    rows: Any,
    lefts: tuple,
    rights: tuple,
    parent: Any,
    splits: tuple,
) -> tuple:
    """The ``_project_cells`` of every patch at once."""
    xp = scimba.xp
    fine = xp.concatenate([xp.reshape(b, (-1,) + b.shape[2:]) for b in per_group])
    projected = _sandwich(xp.concatenate(lefts), fine[rows], xp.concatenate(rights))
    total = sum(m * n for m, n in splits)
    coarse = scimba.at(xp.zeros((total,) + projected.shape[1:]))[parent].add(projected)
    out, start = [], 0
    for m, n in splits:
        out.append(xp.reshape(coarse[start : start + m * n], (m, n) + coarse.shape[1:]))
        start += m * n
    return tuple(out)


@functools.partial(scimba.jit, static_argnums=(4, 5, 6))
def _project_blended_cells(
    prolongation: scimba.xp.ndarray,
    cells: scimba.xp.ndarray,
    local_scale: scimba.xp.ndarray,
    local_weight: scimba.xp.ndarray,
    parent: Any,
    n_coarse: int,
    out_dim: int,
) -> scimba.xp.ndarray:
    """``P^T (M K + (I - M)) P`` cell by cell: the blended fine rows, projected."""
    blended = cells * (1.0 - local_scale)[:, :, None, None, None]
    projected = _sandwich(prolongation, blended, prolongation)
    eye = scimba.xp.eye(out_dim)
    identity = scimba.xp.einsum(
        "cm,cami,cbmj,ab->ciajb", local_weight, prolongation, prolongation, eye
    )
    shape = (n_coarse,) + projected.shape[1:]
    return scimba.at(scimba.xp.zeros(shape))[parent.array].add(projected + identity)


@functools.partial(scimba.jit, static_argnums=(4, 5))
def _project_row_blended_cells(
    left: scimba.xp.ndarray,
    right: scimba.xp.ndarray,
    cells: scimba.xp.ndarray,
    local_scale: scimba.xp.ndarray,
    parent: Any,
    n_coarse: int,
) -> scimba.xp.ndarray:
    """``P_l^T M K P_r``: blended rows of a pair whose rows hold no identity."""
    blended = cells * (1.0 - local_scale)[:, :, None, None, None]
    return _project_cells(left, right, blended, parent, n_coarse)


@functools.partial(scimba.jit, static_argnums=(4, 5, 6, 7))
def _project_dg(
    left: scimba.xp.ndarray,
    right: scimba.xp.ndarray,
    cells: scimba.xp.ndarray,
    coupling_blocks: tuple,
    parent: Any,
    pattern: tuple,
    inside: tuple,
    n_coarse: int,
) -> tuple:
    """The values of a :class:`DGPairProjector`, in one executable."""
    cells_coarse = _project_cells(left, right, cells, parent, n_coarse)
    crossing = []
    for block, (rows, cols, same, cross), target in zip(
        coupling_blocks, pattern, inside
    ):
        projected = _sandwich(left[rows.array], block, right[cols.array])
        cells_coarse = scimba.at(cells_coarse)[target.array].add(projected[same.array])
        crossing.append(projected[cross.array])
    return cells_coarse, tuple(crossing)


class CellProjector(ScimbaPytree):
    """Element matrices on a connectivity: ``P^T K P`` cell by cell.

    A nodal space keeps the plain projection (the coarse scheme re-imposes
    its constrained rows; ``column_scale`` scales its constrained columns as
    the rediscretised blocks do, NOTES "Galerkin levels: constrained
    columns"); a vector element projects the blended fine rows
    (``local_scale`` set).

    Args:
        left: The rows' prolongation, ``(n_fine_cells, o, k_f, k_c)``.
        right: The columns' prolongation.
        parent: Fine cells' parents, numpy.
        n_coarse: Number of coarse cells.
        local_scale: Per ``(cell, local DOF)`` Dirichlet scale, or ``None``.
        local_weight: The scale split between the cells sharing the DOF, or
            ``None`` (a pair off the diagonal: blended rows, no identity).
        out_dim: Components per DOF.
        column_scale: ``(n_fine_cells, o, 1, k_c)``, the factor ``prod (1 - s)``
            of each parent's DOF (0 on a Dirichlet DOF), or ``None``.
    """

    left: Any = None
    right: Any = None
    local_scale: Any = None
    local_weight: Any = None
    column_scale: Any = None

    def __init__(
        self,
        left: scimba.xp.ndarray,
        right: scimba.xp.ndarray,
        parent: np.ndarray,
        n_coarse: int,
        local_scale: Any = None,
        local_weight: Any = None,
        out_dim: int = 1,
        column_scale: Any = None,
    ):
        self.left = left
        self.right = right
        self.column_scale = column_scale
        self.parent = np.asarray(parent)
        self.n_coarse = int(n_coarse)
        self.local_scale = local_scale
        self.local_weight = local_weight
        self.out_dim = int(out_dim)

    def __call__(self, fine_blocks: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The coarse element matrices."""
        fine_blocks = dense_blocks(fine_blocks)
        parent = _static(self.parent)
        if self.local_scale is None and self.column_scale is not None:
            return _project_cells_free(
                self.left,
                self.right,
                self.column_scale,
                fine_blocks,
                parent,
                self.n_coarse,
            )
        if self.local_scale is None:
            return _project_cells(
                self.left, self.right, fine_blocks, parent, self.n_coarse
            )
        if self.local_weight is None:
            return _project_row_blended_cells(
                self.left,
                self.right,
                fine_blocks,
                self.local_scale,
                parent,
                self.n_coarse,
            )
        return _project_blended_cells(
            self.left,
            fine_blocks,
            self.local_scale,
            self.local_weight,
            parent,
            self.n_coarse,
            self.out_dim,
        )


class DGPairProjector(ScimbaPytree):
    """One DG block pair ``(cells, couplings)``: ``P^T A_h Q``.

    A fine coupling lands in the parent's cell block when both cells share it,
    in a coarse coupling otherwise.

    Args:
        left: The rows' prolongation, ``(n_fine_cells, o, k_f, k_c)``.
        right: The columns' prolongation.
        couplings: The fine ``(rows, cols, block)`` couplings, concrete.
        parent: Fine cells' parents, numpy.
        n_coarse: Number of coarse cells.
    """

    left: Any = None
    right: Any = None

    def __init__(
        self,
        left: scimba.xp.ndarray,
        right: scimba.xp.ndarray,
        couplings: tuple,
        parent: np.ndarray,
        n_coarse: int,
    ):
        self.left = left
        self.right = right
        parent = np.asarray(parent)
        self.parent = parent
        self.n_coarse = int(n_coarse)
        pattern, inside, across = [], [], []
        for rows, cols, _ in couplings:
            rows_np, cols_np = np.asarray(rows), np.asarray(cols)
            same = parent[rows_np] == parent[cols_np]
            pattern.append(
                (rows_np, cols_np, np.flatnonzero(same), np.flatnonzero(~same))
            )
            inside.append(parent[rows_np[same]])
            across.append((parent[rows_np[~same]], parent[cols_np[~same]]))
        self.pattern = tuple(pattern)
        self.inside = tuple(inside)
        # The coarse couplings' indices: topology, numpy in the aux_data.
        self.across = tuple(across)

    def __call__(self, fine_pair: tuple) -> tuple:
        """The coarse ``(cells, couplings)``."""
        cells, couplings = fine_pair
        cells_coarse, crossing = _project_dg(
            self.left,
            self.right,
            cells,
            tuple(block for _, _, block in couplings),
            _static(self.parent),
            tuple(tuple(_static(a) for a in entry) for entry in self.pattern),
            tuple(_static(a) for a in self.inside),
            self.n_coarse,
        )
        couplings_coarse = tuple(
            (rows, cols, block)
            for (rows, cols), block in zip(self.across, crossing)
            if int(rows.shape[0])
        )
        return cells_coarse, couplings_coarse


class MultiSpaceProjector(ScimbaPytree):
    """A grid of projectors, one per ``(equation, space)`` pair.

    Args:
        grid: ``grid[eq][t]``, :class:`CellProjector` or :class:`DGPairProjector`.
        kind: ``"fem"`` (``blocks[eq][t]``) or ``"dg"`` (``(cells, couplings)``).
    """

    grid: Any = None

    def __init__(self, grid: list, kind: str):
        self.grid = tuple(tuple(row) for row in grid)
        self.kind = str(kind)

    def __call__(self, fine_blocks: Any) -> Any:
        """The coarse blocks in the scheme's own layout."""
        fine_blocks = dense_blocks(fine_blocks)
        if self.kind == "fem":
            return tuple(
                tuple(projector(block) for projector, block in zip(row, blocks))
                for row, blocks in zip(self.grid, fine_blocks)
            )
        cells_all, couplings_all = fine_blocks
        cells_coarse, couplings_coarse = [], []
        for row, cells_row, couplings_row in zip(self.grid, cells_all, couplings_all):
            pairs = [
                projector((cells, couplings))
                for projector, cells, couplings in zip(row, cells_row, couplings_row)
            ]
            cells_coarse.append(tuple(c for c, _ in pairs))
            couplings_coarse.append(tuple(k for _, k in pairs))
        return tuple(cells_coarse), tuple(couplings_coarse)


class ContainerProjector(ScimbaPytree):
    """A block-structured container: patches per group, interface faces sandwiched.

    Args:
        members: Per group, one patch projector per member.
        faces: Per face group ``(p_l, p_r, slots_l, slots_r, cells_l, cells_r)``.
        coarse_zeros: The coarse container's zero DOFs (its linearisation point).
    """

    members: Any = None
    faces: Any = None
    coarse_zeros: Any = None

    def __init__(self, members: list, faces: list, coarse_zeros: scimba.xp.ndarray):
        self.members = tuple(tuple(group) for group in members)
        self.faces = tuple(faces)
        self.coarse_zeros = coarse_zeros

    def __call__(self, fine_blocks: tuple) -> tuple:
        """The coarse ``(dofsl, patch_blocks, face_blocks)``."""
        _, patch_blocks, face_blocks = dense_blocks(fine_blocks)
        patch_blocks_coarse = []
        for projectors, stacked in zip(self.members, patch_blocks):
            per_member = [
                projector(take_slot(stacked, slot))
                for slot, projector in enumerate(projectors)
            ]
            patch_blocks_coarse.append(stack_pytrees(*per_member))
        face_blocks_coarse = []
        for (p_l, p_r, slots_l, slots_r, cells_l, cells_r), group in zip(
            self.faces, face_blocks
        ):
            ll, lr, rl, rr = group[:4]
            face_blocks_coarse.append(
                (
                    _sandwich(p_l, ll, p_l),
                    _sandwich(p_l, lr, p_r),
                    _sandwich(p_r, rl, p_l),
                    _sandwich(p_r, rr, p_r),
                    slots_l,
                    slots_r,
                    cells_l,
                    cells_r,
                )
            )
        return self.coarse_zeros, tuple(patch_blocks_coarse), tuple(face_blocks_coarse)


class ConformingProjector(ScimbaPytree):
    """A C0 container: the patches' element matrices, group by group.

    Args:
        members: Per group, one :class:`CellProjector` per member.
        coarse_zeros: The coarse container's zero DOFs.
        sources: Per group and member, ``(fine group, slot in it)`` of the
            fine patch whose blocks it projects; ``None`` when the fine
            container is grouped like the coarse one (every patch coarsened
            alike). Patches coarsened differently (one direction halved, the
            other kept) fall into other groups on the two levels.
        stencil_layouts: Per coarse group, the tensor layout of its patches
            when they store a stencil (``block_format="stencil"``), else
            ``None``: the projected element matrices are folded into it, so
            that the coarse products read a stencil too.
    """

    members: Any = None
    coarse_zeros: Any = None

    def __init__(
        self,
        members: list,
        coarse_zeros: scimba.xp.ndarray,
        sources: Any = None,
        stencil_layouts: Any = None,
    ):
        from scimba_jax.linear_approximation.galerkin.block_structured_scheme import (
            grouped_by_structure,
        )

        # each group's projectors stacked: a few leaves in a solve (NOTES)
        self.members = tuple(grouped_by_structure(group) for group in members)
        self.coarse_zeros = coarse_zeros
        self.sources = (
            None
            if sources is None
            else tuple(tuple((int(g), int(k)) for g, k in group) for group in sources)
        )
        self.stencil_layouts = (
            None if stencil_layouts is None else tuple(stencil_layouts)
        )

    def __call__(self, fine_blocks: tuple) -> tuple:
        """The coarse ``(flat, blocks_per_group)``."""
        flat, blocks = self._dense_call(fine_blocks)
        return flat, self._stencils(blocks)

    def _stencils(self, per_group: tuple) -> tuple:
        """Each group with a stencil layout as a ``StencilBlock`` of its patches."""
        if self.stencil_layouts is None:
            return per_group
        from scimba_jax.linear_approximation.galerkin.fem.stencil import (
            StencilBlock,
            stencil_values_program,
        )

        out = []
        for dense, layout in zip(per_group, self.stencil_layouts):
            if layout is None or not hasattr(dense, "ndim"):
                out.append(dense)
                continue
            # one program per layout (eager, op by op: a dozen per level)
            values = scimba.vmap(stencil_values_program(layout))(dense)
            out.append(StencilBlock(dense, layout, values))
        return tuple(out)

    def _dense_call(self, fine_blocks: tuple) -> tuple:
        """The coarse ``(flat, blocks_per_group)``, element matrices."""
        _, per_group = dense_blocks(fine_blocks)
        joined = self._joined(per_group)
        if joined is not None:
            return self.coarse_zeros, joined
        blocks = []
        for index, projectors in enumerate(self.members):
            parts = []
            for slot, p in enumerate(projectors):
                group, at = (
                    (index, slot) if self.sources is None else self.sources[index][slot]
                )
                # a factorised fine group (sum_factorisation.py) is a pytree
                parts.append(
                    p(
                        scimba.tree_util.tree_map(
                            lambda a, _s=at: a[_s], per_group[group]
                        )
                    )
                )
            blocks.append(scimba.xp.stack(parts))
        return self.coarse_zeros, tuple(blocks)

    def _joined(self, per_group: tuple) -> tuple | None:
        """Every member's cells in one :func:`_project_all` call, or None."""
        members = [
            (g, slot, p)
            for g, group in enumerate(self.members)
            for slot, p in enumerate(group)
        ]
        if not members or any(
            getattr(p, "local_scale", None) is not None or not hasattr(p, "left")
            for _, _, p in members
        ):
            return None
        if any(not hasattr(b, "ndim") for b in per_group):
            return None
        sides = {
            (tuple(p.left.shape[1:]), tuple(p.right.shape[1:])) for *_, p in members
        }
        if len({tuple(b.shape[2:]) for b in per_group}) != 1 or len(sides) != 1:
            return None
        # rows of each member's fine cells in the groups laid end to end
        starts = np.cumsum([0] + [int(b.shape[0] * b.shape[1]) for b in per_group])
        rows, parents, offset = [], [], 0
        for g, slot, p in members:
            group, at = (g, slot) if self.sources is None else self.sources[g][slot]
            n_cells = int(per_group[group].shape[1])
            rows.append(starts[group] + at * n_cells + np.arange(n_cells))
            parents.append(np.asarray(p.parent) + offset)
            offset += p.n_coarse
        splits = tuple((len(group), group[0].n_coarse) for group in self.members)
        return _project_all(
            tuple(per_group),
            np.concatenate(rows),
            tuple(p.left for _, _, p in members),
            tuple(p.right for _, _, p in members),
            np.concatenate(parents),
            splits,
        )
