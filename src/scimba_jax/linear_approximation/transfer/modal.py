"""Transfer on a broken (DG) space: cell by cell, with nothing shared.

``CellwiseTransfer`` interpolates a nodal basis with the ``2**dim`` child matrices
of :mod:`.nested`; ``CellwiseL2Transfer`` does the local L2 projection, valid
for any basis.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.linear_approximation.transfer.nested import (
    _child_weights,
    _injection_pairs,
    child_interpolation_matrices,
)


class CellwiseTransfer(AbstractTransfer):
    """Prolongation between two broken (DG) spaces on nested cells.

    Args:
        coarse: Coarse ``VariablesDG``.
        fine: Fine ``VariablesDG``, same degree.
        children_of: ``(n_coarse_cells, 2**dim)`` fine cells of each coarse
            cell, in the ``2a+b`` order (``4a+2b+c`` in 3D):
            :func:`structured_children` on a Cartesian mesh,
            ``MeshHierarchy.children_of`` on a nested hierarchy.

    Raises:
        NotImplementedError: If the basis is not a tensor nodal basis of the
            declared degree (a modal basis is a different transfer).
        ValueError: If the degrees differ or the child table does not match.
    """

    # Interpolation matrices (floats) are children; integer tables static.
    matrices: tuple
    children: tuple = ()
    injection_child: tuple = ()
    injection_local: tuple = ()

    def __init__(self, coarse: Any, fine: Any, children_of: np.ndarray):
        super().__init__(coarse, fine)

        dim = int(fine.mesh.dim)
        order = round(coarse.trial_basis.nb_basis ** (1.0 / dim)) - 1
        if round(fine.trial_basis.nb_basis ** (1.0 / dim)) - 1 != order:
            raise ValueError(
                "CellwiseTransfer is an h-transfer: both levels need the same degree."
            )
        # Only a tensor nodal basis is interpolated; a modal one is refused.
        if coarse.trial_basis.nb_basis != (order + 1) ** dim:
            raise NotImplementedError(
                f"{coarse.trial_basis.nb_basis} DOFs per cell is not a tensor "
                f"nodal basis of degree {order}. A modal basis is transferred by "
                "the local L2 projection (M_K^-1 per cell): use "
                "CellwiseL2Transfer (this module)."
            )
        children_of = np.asarray(children_of)
        n_coarse_cells = coarse.dofsl.shape[0]
        if children_of.shape != (n_coarse_cells, 2**dim):
            raise ValueError(
                f"children_of should be ({n_coarse_cells}, {2**dim}), got "
                f"{children_of.shape}."
            )

        self.matrices = scimba.xp.asarray(child_interpolation_matrices(order, dim))
        self.children = scimba.xp.asarray(children_of)
        child_idx, local_idx = _injection_pairs(order, dim)
        self.injection_child = scimba.xp.asarray(child_idx)
        self.injection_local = scimba.xp.asarray(local_idx)

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Interpolate each coarse cell into its children (a linear scatter-add).

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            The interpolated field on :attr:`fine`, shaped like ``fine.dofsl``.
        """
        out = scimba.xp.zeros_like(self.fine.dofsl)
        for child in range(self.matrices.shape[0]):
            values = scimba.xp.einsum("ij,cjv->civ", self.matrices[child], dofs_coarse)
            out = scimba.at(out)[self.children[:, child]].add(values)
        return out

    def local_prolongation(self) -> tuple:
        """The child matrix of each fine cell, and its parent.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        parent, slot = _parent_and_slot(np.asarray(self.children))
        out_dim = int(self.coarse.dofsl.shape[-1])
        # One jit (nested.py's), not a gather and a broadcast per level.
        return _child_weights(out_dim, self.matrices, slot), parent

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Read the fine solution at the coarse cells' own nodes (a gather).

        Args:
            dofs_fine: DOFs on :attr:`fine`, shaped like ``fine.dofsl``.

        Returns:
            The fine solution read at the coarse cells, shaped like
            ``coarse.dofsl``.
        """
        cells = self.children[:, self.injection_child]  # (n_coarse, nb_basis)
        return dofs_fine[cells, self.injection_local[None, :], :]


def _parent_and_slot(children_of: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert a child table: the parent of each fine cell and its slot in the row."""
    n_fine = int(children_of.max()) + 1
    parent = np.zeros(n_fine, dtype=np.int64)
    slot = np.zeros(n_fine, dtype=np.int64)
    for position in range(children_of.shape[1]):
        parent[children_of[:, position]] = np.arange(children_of.shape[0])
        slot[children_of[:, position]] = position
    return parent, slot


def structured_children_nd(n_cells_coarse: Any, refine: Any = 2) -> np.ndarray:
    """Which fine cells each coarse cell splits into, on a Cartesian grid (any dim).

    Children in C order of their offsets, the ``2a+b`` (``4a+2b+c``) order the
    child matrices assume.

    Args:
        n_cells_coarse: Coarse cell counts per direction.
        refine: Refinement ratio, or one per direction (a patch refined more
            along one axis than the other).

    Returns:
        ``(n_coarse_cells, prod(refine))``.
    """
    counts = tuple(int(n) for n in np.atleast_1d(n_cells_coarse))
    dim = len(counts)
    ratios = tuple(int(r) for r in np.broadcast_to(np.asarray(refine), (dim,)))
    fine_counts = tuple(r * n for r, n in zip(ratios, counts))

    coarse_index = np.array(np.unravel_index(np.arange(int(np.prod(counts))), counts)).T
    children = np.zeros((coarse_index.shape[0], int(np.prod(ratios))), dtype=np.int64)
    for slot, offset in enumerate(itertools.product(*(range(r) for r in ratios))):
        fine_index = coarse_index * np.array(ratios) + np.array(offset)
        children[:, slot] = np.ravel_multi_index(
            tuple(fine_index[:, d] for d in range(dim)), fine_counts
        )
    return children


class CellwiseL2Transfer(AbstractTransfer):
    """DG transfer by local L2 projection, valid for any basis.

    Prolongation ``P_c = M_c^-1 B_c`` with
    ``B_c[i,k] = int_{K_c} phi^h_{c,i} phi^H_{p,k}``; restriction of a solution
    ``M_coarse^-1 B^T`` summed over the children. Built once: rebuild it if a
    learned basis moves.

    Args:
        coarse: The coarse space, a ``VariablesDG``.
        fine: The fine space, a ``VariablesDG``. The degree may differ.
        children_of: ``(n_coarse_cells, refine**dim)``, the child cells of each
            coarse cell, in any order.

    Raises:
        ValueError: If the child table does not cover the fine mesh exactly.
    """

    # Floats, hence children (they grow like `n_cells * nb^2`).
    coupling: tuple = ()
    minv_fine: tuple = ()
    minv_coarse: tuple = ()
    parent: tuple = ()

    def __init__(self, coarse: Any, fine: Any, children_of: np.ndarray):
        super().__init__(coarse, fine)

        from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG

        children_of = np.asarray(children_of)
        n_coarse = int(coarse.dofsl.shape[0])
        n_fine = int(fine.dofsl.shape[0])
        if children_of.shape[0] != n_coarse:
            raise ValueError(
                f"children_of should have {n_coarse} rows, got {children_of.shape[0]}."
            )
        flat = np.sort(children_of.reshape(-1))
        if scimba.xp.size(flat) != n_fine or not np.array_equal(
            flat, np.arange(n_fine)
        ):
            raise ValueError(
                f"children_of must cover each of the {n_fine} fine cells exactly "
                f"once; it lists {scimba.xp.size(flat)} of them."
            )

        parent = np.zeros(n_fine, dtype=np.int64)
        for coarse_cell, kids in enumerate(children_of):
            parent[kids] = coarse_cell
        parent_j = scimba.xp.asarray(parent)

        def coupling_of(fine_cell: int) -> scimba.xp.ndarray:
            """``B[v,i,k] = sum_q w_q phi^h_i(x_q) phi^H_k(x_q)`` on one fine cell.

            The coarse basis is read on the parent at the child's quadrature points.

            Args:
                fine_cell: A fine cell index (one per fine cell under vmap).

            Returns:
                The coupling tensor ``B`` for that cell, shaped
                ``(out_dim, n_fine_basis, n_coarse_basis)`` (what ``prolong``
                reads).
            """
            weights, points = fine.mesh._local_weights_points(fine_cell)
            basis_fine = fine.trial_basis(fine_cell, points)
            basis_coarse = coarse.trial_basis(parent_j[fine_cell], points)
            return scimba.xp.einsum("q,qiv,qkv->vik", weights, basis_fine, basis_coarse)

        self.coupling = scimba.vmap(coupling_of)(scimba.xp.arange(n_fine))
        self.minv_fine = scimba.xp.linalg.inv(VariablesDG._local_mass_matrices(fine))
        self.minv_coarse = scimba.xp.linalg.inv(
            VariablesDG._local_mass_matrices(coarse)
        )
        self.parent = parent_j

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``M_c^-1 B_c`` applied to the parent cell of each fine cell.

        Args:
            dofs_coarse: ``(n_coarse, nb_coarse, out_dim)``.

        Returns:
            ``(n_fine, nb_fine, out_dim)``.
        """
        source = dofs_coarse[self.parent]
        rhs = scimba.xp.einsum("cvik,ckv->civ", self.coupling, source)
        return scimba.xp.einsum("cvij,cjv->civ", self.minv_fine, rhs)

    def local_prolongation(self) -> tuple:
        """``M_c^-1 B_c`` per fine cell, and its parent.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        per_cell = scimba.xp.einsum("cvij,cvjk->cvik", self.minv_fine, self.coupling)
        return per_cell, np.asarray(self.parent)

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The L2 projection of the fine solution onto the coarse space.

        Not the transpose of :meth:`prolong`: the children's contributions are summed
        over the coarse cell, then its mass is inverted.

        Args:
            dofs_fine: ``(n_fine, nb_fine, out_dim)``.

        Returns:
            ``(n_coarse, nb_coarse, out_dim)``.
        """
        contribution = scimba.xp.einsum("cvik,civ->ckv", self.coupling, dofs_fine)
        gathered = scimba.at(scimba.xp.zeros_like(self.coarse.dofsl))[self.parent].add(
            contribution
        )
        return scimba.xp.einsum("pvkl,plv->pkv", self.minv_coarse, gathered)


#: The 2D name, kept: the same table in any dimension.
structured_children = structured_children_nd
