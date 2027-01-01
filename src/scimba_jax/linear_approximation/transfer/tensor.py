"""Transfer on a Cartesian grid, one direction at a time (``P = P_1 x ... x P_d``).

``P`` is never formed: the DOFs are reshaped onto the ``LagrangeDofMap`` node
grid and contracted with one 1-D matrix per direction, built in NumPy at setup.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.utils.padded_batch import is_concrete


def lagrange_prolong_1d(order: int, n_coarse: int, refine: int = 2) -> np.ndarray:
    """The 1-D nodal interpolation matrix, coarse Q_p grid to fine Q_p grid.

    Row ``i`` holds the coarse shape functions at fine node ``i``.

    Args:
        order: Polynomial degree ``p`` of the (shared) Lagrange basis.
        n_coarse: Number of coarse cells in this direction.
        refine: Refinement ratio; the fine grid has ``refine * n_coarse`` cells.

    Returns:
        ``(order * refine * n_coarse + 1, order * n_coarse + 1)``.

    Raises:
        ValueError: If ``order < 1`` or ``refine < 1``.
    """
    if order < 1:
        raise ValueError(f"A nodal transfer needs order >= 1, got {order}.")
    if refine < 1:
        raise ValueError(f"refine must be >= 1, got {refine}.")

    n_coarse_nodes = order * n_coarse + 1
    n_fine_nodes = order * refine * n_coarse + 1
    x = np.arange(n_fine_nodes) / (n_fine_nodes - 1)
    # The coarse cell holding each fine node (clamped at x = 1).
    cell = np.minimum(np.floor(x * n_coarse).astype(int), n_coarse - 1)
    cols = cell[:, None] * order + np.arange(order + 1)
    mat = np.zeros((n_fine_nodes, n_coarse_nodes))
    np.put_along_axis(mat, cols, lagrange.rows(order, x * n_coarse - cell), axis=1)
    return mat


def _cell_weights_of(
    out_dim: int, matrices: tuple, coords_fine: tuple, coords_coarse: tuple, xp: Any
) -> Any:
    """Per-cell Kronecker weights ``(n_fine, out_dim, k_fine, k_coarse)`` in ``xp``."""
    per_cell = None
    for mat, fine, coarse in zip(matrices, coords_fine, coords_coarse):
        weight = mat[fine[:, :, None], coarse[:, None, :]]
        per_cell = weight if per_cell is None else per_cell * weight
    return xp.broadcast_to(
        per_cell[:, None], (per_cell.shape[0], out_dim) + per_cell.shape[1:]
    )


_jitted_cell_weights = scimba.jit(
    functools.partial(_cell_weights_of, xp=scimba.xp), static_argnums=0
)


def _cell_weights(
    out_dim: int, matrices: tuple, coords_fine: tuple, coords_coarse: tuple
) -> scimba.xp.ndarray:
    """Per-cell Kronecker weights ``(n_fine, out_dim, k_fine, k_coarse)``."""
    if is_concrete(matrices):
        host = [scimba.to_numpy(m) for m in matrices]
        out = _cell_weights_of(out_dim, host, coords_fine, coords_coarse, np)
        return scimba.xp.asarray(np.ascontiguousarray(out))
    return _jitted_cell_weights(out_dim, matrices, coords_fine, coords_coarse)


class StructuredTransfer(AbstractTransfer):
    """Tensor-product transfer between two nodal spaces on Cartesian grids.

    ``prolong`` interpolates direction by direction; ``restrict_primal`` is
    injection (every coarse node is a fine node).

    Attributes:
        matrices: One ``(N_fine_k, N_coarse_k)`` matrix per direction.
        coarse_shape: Coarse node grid, ``(N_1, ..., N_d)``.
        fine_shape: Fine node grid.
        refine: Refinement ratio between the two grids.

    Args:
        coarse: Coarse ``VariablesFE`` on a Cartesian mesh.
        fine: Fine ``VariablesFE``, same basis family and degree.

    Raises:
        ValueError: If the two spaces do not share a dimension, a degree or
            an integer refinement ratio, or if their DOFs are not the nodal
            grid this transfer assumes.
    """

    # Interpolation matrices (floats) are children; shapes are static.
    matrices: tuple
    coarse_shape: tuple = ()
    fine_shape: tuple = ()
    refine: int = 2

    def __init__(self, coarse: Any, fine: Any):
        super().__init__(coarse, fine)

        dim = coarse.mesh.dim
        if fine.mesh.dim != dim:
            raise ValueError(
                f"Both levels must have the same dimension, got {dim} and "
                f"{fine.mesh.dim}."
            )

        order_c = _lagrange_order(coarse, dim)
        order_f = _lagrange_order(fine, dim)
        if order_c != order_f:
            raise ValueError(
                f"StructuredTransfer is an h-transfer: both levels need the same "
                f"degree, got {order_c} and {order_f}. Changing the degree is a "
                f"p-transfer (transfer/modal.py)."
            )

        n_coarse = _n_cells(coarse.mesh, dim)
        n_fine = _n_cells(fine.mesh, dim)
        ratios, self.refine = refinement_ratios(n_coarse, n_fine)

        self.coarse_shape = tuple(n * order_c + 1 for n in n_coarse)
        self.fine_shape = tuple(n * order_c + 1 for n in n_fine)
        _check_nodal_grid(coarse, self.coarse_shape, "coarse")
        _check_nodal_grid(fine, self.fine_shape, "fine")

        self.matrices = tuple(
            scimba.xp.asarray(lagrange_prolong_1d(order_c, n, r))
            for n, r in zip(n_coarse, ratios)
        )

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Interpolate onto the fine grid, one direction at a time.

        Args:
            dofs_coarse: Coarse DOF array, ``(n_coarse, out_dim)``.

        Returns:
            The interpolated fine DOFs.
        """
        out_dim = dofs_coarse.shape[-1]
        x = dofs_coarse.reshape(*self.coarse_shape, out_dim)
        return apply_axes(x, self.matrices).reshape(-1, out_dim)

    def local_prolongation(self) -> tuple:
        """The Kronecker product restricted to each fine cell and its parent.

        Read off the connectivity, whatever order it lists the nodes in.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        from scimba_jax.linear_approximation.transfer.modal import (
            _parent_and_slot,
            structured_children_nd,
        )

        dim = len(self.coarse_shape)
        conn_fine = np.asarray(self.fine.connectivity)
        conn_coarse = np.asarray(self.coarse.connectivity)
        n_cells_coarse = _n_cells(self.coarse.mesh, dim)
        parent, _ = _parent_and_slot(
            structured_children_nd(n_cells_coarse, self.refine)
        )
        coords_fine = np.unravel_index(conn_fine, self.fine_shape)  # dim x (n_fine, k)
        coords_coarse = np.unravel_index(conn_coarse[parent], self.coarse_shape)
        out_dim = int(self.coarse.dofsl.shape[-1])
        return _cell_weights(
            out_dim, self.matrices, tuple(coords_fine), tuple(coords_coarse)
        ), parent

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Sample the fine solution at the coarse nodes (injection).

        Args:
            dofs_fine: Fine DOF array, ``(n_fine, out_dim)``.

        Returns:
            The coarsely-sampled DOFs.
        """
        out_dim = dofs_fine.shape[-1]
        x = dofs_fine.reshape(*self.fine_shape, out_dim)
        ratios = np.broadcast_to(np.asarray(self.refine), (len(self.fine_shape),))
        for axis in range(len(self.fine_shape)):
            step = int(ratios[axis])
            x = x[(slice(None),) * axis + (slice(None, None, step),)]
        return x.reshape(-1, out_dim)


def refinement_ratios(n_coarse: tuple, n_fine: tuple) -> tuple:
    """``(ratios, refine)``: the integer ratio per axis, and one when uniform.

    Args:
        n_coarse: Coarse cells per axis.
        n_fine: Fine cells per axis.

    Returns:
        The ratios, and the ``refine`` a transfer stores (one ratio when
        uniform, else one per axis, an anisotropic patch).

    Raises:
        ValueError: If a fine count is not an integer multiple of the coarse one.
    """
    if any(f % c for c, f in zip(n_coarse, n_fine)):
        raise ValueError(
            f"The fine grid must refine the coarse one by an integer "
            f"ratio in every direction, got {n_coarse} -> {n_fine}."
        )
    ratios = tuple(f // c for c, f in zip(n_coarse, n_fine))
    return ratios, ratios[0] if len(set(ratios)) == 1 else ratios


def apply_axes(x: scimba.xp.ndarray, matrices: tuple) -> scimba.xp.ndarray:
    """``matrices[d]`` applied along axis ``d`` of ``x``: a Kronecker product."""
    for axis, matrix in enumerate(matrices):
        # tensordot puts the contracted axis first; move it back.
        x = scimba.xp.moveaxis(
            scimba.xp.tensordot(matrix, x, axes=([1], [axis])), 0, axis
        )
    return x


def _lagrange_order(space: Any, dim: int) -> int:
    """Degree of a tensor-product Q_k basis, from its DOF count."""
    return round(space.trial_basis.nb_basis ** (1.0 / dim)) - 1


def _n_cells(mesh: Any, dim: int) -> tuple[int, ...]:
    """Cells per direction, as a tuple of ints whatever the mesh stores."""
    cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
    if len(cells) != dim:
        raise ValueError(f"Expected {dim} cell counts, got {cells}.")
    return cells


def _check_nodal_grid(space: Any, shape: tuple[int, ...], which: str) -> None:
    """Refuse a space whose DOFs are not the nodal grid assumed here."""
    expected = int(np.prod(shape))
    if space.dofsl.shape[0] != expected:
        raise ValueError(
            f"The {which} space carries {space.dofsl.shape[0]} DOFs, but a nodal "
            f"tensor grid of {shape} has {expected}. A broken or modal space is "
            f"transferred by transfer/modal.py, not here."
        )
