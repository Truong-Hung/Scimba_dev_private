"""Transfer on a nested hierarchy: ``2**dim`` child matrices, and no search.

Every cell is split into ``2**dim`` in reference space (4 quads, 8 hexahedra),
so the interpolation weights are ``2**dim`` matrices shared by every cell. The
scatter is an ``add`` weighted by the inverse multiplicity, so the adjoint is
exactly ``P^T``.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.utils.indexing import rows_add_in_bounds, rows_in_bounds


def child_interpolation_matrices(
    order: int, dim: int = 2, ratio: int = 2
) -> np.ndarray:
    """The ``(nb_basis, nb_basis)`` matrices of a 1-to-``ratio**dim`` split.

    Row ``i`` of the matrix of child ``a = (a_0, ..., a_{dim-1})`` (flat index
    with ``a_0`` slowest, ``2a+b`` in 2D for ``ratio = 2``) holds the parent
    shape functions at ``(a + s_i) / ratio``; nodes in tensor order, first
    axis slowest.

    Args:
        order: Polynomial degree ``p``.
        dim: Cell dimension.
        ratio: Children per direction.

    Returns:
        ``(ratio**dim, (p+1)^dim, (p+1)^dim)``.
    """
    local = lagrange.multi_indices(order, dim) / order
    children = lagrange.multi_indices(ratio - 1, dim)  # range(ratio)^dim
    return np.stack(
        [lagrange.tensor_rows(order, (bits + local) / ratio) for bits in children]
    )


def _injection_pairs(order: int, dim: int = 2, ratio: int = 2):
    """For each coarse local node, which child and which of its local nodes."""
    n_1d = order + 1
    children, locals_ = [], []
    for multi in itertools.product(range(n_1d), repeat=dim):
        # coarse node k / p sits at fine lattice index ratio k (step 1 / (ratio p))
        # (a node on a children's common side: the first of them)
        bits = [
            0 if k == 0 else min((ratio * k - 1) // order, ratio - 1) for k in multi
        ]
        children.append(int(np.ravel_multi_index(bits, (ratio,) * dim)))
        fine = [ratio * k - b * order for k, b in zip(multi, bits)]
        locals_.append(int(np.ravel_multi_index(fine, (n_1d,) * dim)))
    return np.array(children), np.array(locals_)


@functools.partial(scimba.jit, static_argnums=0)
def _child_weights(
    out_dim: int, matrices: scimba.xp.ndarray, slot: np.ndarray
) -> scimba.xp.ndarray:
    """Each fine cell's child matrix, broadcast over the components, in one call."""
    per_cell = matrices[slot]
    return scimba.xp.broadcast_to(
        per_cell[:, None], (per_cell.shape[0], out_dim) + per_cell.shape[1:]
    )


class NestedTransfer(AbstractTransfer):
    """Prolongation on a 1-to-``k**dim`` nested hierarchy of quads or hexahedra.

    ``k`` (children per direction, 2 for the usual split) is read off
    ``children_of``.

    Args:
        coarse: Coarse ``VariablesFE`` on the coarse level of the hierarchy.
        fine: Fine ``VariablesFE`` on the next level.
        children_of: ``(n_coarse_cells, k**dim)`` fine cells of each coarse
            cell, in the ``k a + b`` order (``2a+b``, ``4a+2b+c`` in 3D for
            ``k = 2``), i.e. ``MeshHierarchy.children_of(level)``.

    Raises:
        ValueError: If the two spaces do not share a degree, or if
            ``children_of`` does not match the two cell counts.
    """

    # Interpolation matrices (floats) are children; integer connectivity static.
    matrices: tuple
    children: tuple = ()
    conn_coarse: tuple = ()
    conn_fine: tuple = ()
    inv_multiplicity: tuple
    injection: tuple = ()

    def __init__(self, coarse: Any, fine: Any, children_of: np.ndarray):
        super().__init__(coarse, fine)

        dim = int(coarse.mesh.dim)
        n_given = int(np.asarray(children_of).shape[-1])
        ratio = max(int(round(n_given ** (1.0 / dim))), 2)
        n_children = ratio**dim
        order = round(coarse.trial_basis.nb_basis ** (1.0 / dim)) - 1
        if round(fine.trial_basis.nb_basis ** (1.0 / dim)) - 1 != order:
            raise ValueError(
                "NestedTransfer is an h-transfer: both levels need the same "
                "degree. Changing the degree is a p-transfer (transfer/modal.py)."
            )

        children_of = np.asarray(children_of)
        conn_coarse = np.asarray(coarse.connectivity)
        conn_fine = np.asarray(fine.connectivity)
        if children_of.shape != (conn_coarse.shape[0], n_children):
            raise ValueError(
                f"children_of should be ({conn_coarse.shape[0]}, {n_children}), "
                f"got {children_of.shape}."
            )
        if int(children_of.max()) >= conn_fine.shape[0]:
            raise ValueError(
                f"children_of names cell {int(children_of.max())} but the fine "
                f"level has {conn_fine.shape[0]} cells."
            )

        self.matrices = scimba.xp.asarray(
            child_interpolation_matrices(order, dim, ratio)
        )
        self.children = scimba.xp.asarray(children_of)
        self.conn_coarse = scimba.xp.asarray(conn_coarse)
        self.conn_fine = scimba.xp.asarray(conn_fine)

        # How many (cell, child, local node) triples write each fine DOF.
        counts = np.bincount(
            conn_fine[children_of].reshape(-1), minlength=fine.dofsl.shape[0]
        ).astype(float)
        self.inv_multiplicity = scimba.xp.asarray(
            np.where(counts > 0, 1.0 / counts, 0.0)
        )

        # One fine DOF per coarse DOF, for injection.
        child_idx, local_idx = _injection_pairs(order, dim, ratio)
        injection = np.zeros(coarse.dofsl.shape[0], dtype=np.int64)
        injection[conn_coarse] = conn_fine[
            children_of[:, child_idx], local_idx[None, :]
        ]
        self.injection = scimba.xp.asarray(injection)

    def local_prolongation(self) -> tuple:
        """The child matrix of each fine cell, and its parent (exact for ``P``).

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        from scimba_jax.linear_approximation.transfer.modal import _parent_and_slot

        parent, slot = _parent_and_slot(np.asarray(self.children))
        out_dim = int(self.coarse.dofsl.shape[-1])
        return _child_weights(out_dim, self.matrices, slot), parent

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Interpolate onto the fine level, one child at a time.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            The interpolated field on :attr:`fine`, shaped like ``fine.dofsl``.
        """
        out_dim = dofs_coarse.shape[-1]
        out = scimba.xp.zeros((self.fine.dofsl.shape[0], out_dim))
        # cell tables: in bounds, no wrap of negative indices (utils.indexing)
        theta = rows_in_bounds(dofs_coarse, self.conn_coarse)
        for child in range(self.matrices.shape[0]):
            values = scimba.xp.einsum("ij,cjv->civ", self.matrices[child], theta)
            index = rows_in_bounds(self.conn_fine, self.children[:, child])
            out = rows_add_in_bounds(
                out,
                index,
                values * rows_in_bounds(self.inv_multiplicity, index)[..., None],
            )
        return out

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Read the fine solution at the coarse nodes (injection).

        Args:
            dofs_fine: DOFs on :attr:`fine`, shaped like ``fine.dofsl``.

        Returns:
            The fine solution read at the coarse nodes, shaped like
            ``coarse.dofsl``.
        """
        return dofs_fine[self.injection]


def degree_interpolation_matrix(coarse: int, fine: int, dim: int = 2) -> np.ndarray:
    """The degree-``coarse`` shape functions at the degree-``fine`` nodes of one cell.

    Args:
        coarse: Coarse degree ``p``.
        fine: Fine degree ``q``.
        dim: Cell dimension.

    Returns:
        ``((q+1)^dim, (p+1)^dim)``, nodes in tensor order, first axis slowest.
    """
    one = lagrange.rows(coarse, lagrange.nodes(fine))
    return functools.reduce(np.kron, [one] * dim)


class NestedDegreeTransfer(AbstractTransfer):
    """Prolongation from degree ``p`` to degree ``q`` on the same cells (p-multigrid).

    Every cell is its own single child: the coarse shape functions evaluated at
    the fine nodes, one matrix for all cells. Nodal Lagrange spaces, continuous
    (``VariablesFE``, scattered with the inverse multiplicity as
    :class:`NestedTransfer`) or broken (``VariablesDG``).

    Args:
        coarse: Coarse space, degree ``p``.
        fine: Fine space on the same cells, degree ``q > p``.
        children_of: ``(n_cells, 1)``, the identity (``MeshHierarchy`` of a
            level repeated at two degrees), or None.

    Raises:
        ValueError: If the cell counts differ or ``q <= p``.
    """

    matrix: Any = None
    cells: tuple = ()
    conn_coarse: tuple = ()
    conn_fine: tuple = ()
    inv_multiplicity: Any = None
    injection: tuple = ()

    def __init__(self, coarse: Any, fine: Any, children_of: Any = None):
        super().__init__(coarse, fine)
        dim = int(coarse.mesh.dim)
        p = round(coarse.trial_basis.nb_basis ** (1.0 / dim)) - 1
        q = round(fine.trial_basis.nb_basis ** (1.0 / dim)) - 1
        if q <= p:
            raise ValueError(f"a p-transfer raises the degree, got {p} -> {q}")
        n_cells = int(coarse.mesh.n_cells_total)
        if int(fine.mesh.n_cells_total) != n_cells:
            raise ValueError("a p-transfer keeps the cells: the cell counts differ")
        if children_of is not None:
            children_of = np.asarray(children_of).reshape(-1)
            if not np.array_equal(children_of, np.arange(n_cells)):
                raise ValueError("a p-transfer needs the identity cell table")
        self.matrix = scimba.xp.asarray(degree_interpolation_matrix(p, q, dim))
        self.cells = scimba.xp.asarray(np.arange(n_cells)[:, None])
        # coarse node (a / p) is the fine node (a q / p) when p divides q
        multi = lagrange.multi_indices(p, dim)
        local = (
            np.ravel_multi_index(tuple((multi * q // p).T), (q + 1,) * dim)
            if q % p == 0
            else None
        )
        if hasattr(coarse, "connectivity"):
            conn_coarse = np.asarray(coarse.connectivity)
            conn_fine = np.asarray(fine.connectivity)
            self.conn_coarse = scimba.xp.asarray(conn_coarse)
            self.conn_fine = scimba.xp.asarray(conn_fine)
            counts = np.bincount(conn_fine.reshape(-1), minlength=fine.dofsl.shape[0])
            self.inv_multiplicity = scimba.xp.asarray(
                np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
            )
            if local is not None:
                injection = np.zeros(coarse.dofsl.shape[0], dtype=np.int64)
                injection[conn_coarse] = conn_fine[:, local]
                self.injection = scimba.xp.asarray(injection)
        elif local is not None:
            self.injection = scimba.xp.asarray(local)

    def local_prolongation(self) -> tuple:
        """The one matrix of every cell, and the cell itself as parent.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        n_cells = int(self.cells.shape[0])
        out_dim = int(self.coarse.dofsl.shape[-1])
        slot = np.zeros(n_cells, dtype=np.int64)
        return _child_weights(out_dim, self.matrix[None], slot), np.arange(n_cells)

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Interpolate onto the fine degree, cell by cell.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            The same field on :attr:`fine`, shaped like ``fine.dofsl``.
        """
        if self.inv_multiplicity is None:  # broken: one cell owns its DOFs
            return scimba.xp.einsum("ij,cjv->civ", self.matrix, dofs_coarse)
        theta = rows_in_bounds(dofs_coarse, self.conn_coarse)
        values = scimba.xp.einsum("ij,cjv->civ", self.matrix, theta)
        out = scimba.xp.zeros((self.fine.dofsl.shape[0], dofs_coarse.shape[-1]))
        index = self.conn_fine
        return rows_add_in_bounds(
            out, index, values * rows_in_bounds(self.inv_multiplicity, index)[..., None]
        )

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Read the fine solution at the coarse nodes (``p`` divides ``q``).

        Args:
            dofs_fine: DOFs on :attr:`fine`, shaped like ``fine.dofsl``.

        Returns:
            The fine solution at the coarse nodes, shaped like ``coarse.dofsl``.

        Raises:
            NotImplementedError: If ``p`` does not divide ``q``.
        """
        # the size is static, also on a traced table (a cycle set up in a solve)
        size = getattr(self.injection, "size", None)
        if (len(self.injection) if size is None else size) == 0:
            raise NotImplementedError("injection needs p to divide q")
        if self.inv_multiplicity is None:
            return dofs_fine[:, self.injection, :]
        return dofs_fine[self.injection]
