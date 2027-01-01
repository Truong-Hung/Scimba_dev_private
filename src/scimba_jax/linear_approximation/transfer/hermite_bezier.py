"""Prolongation between two Hermite-Bezier spaces of the same order: the embedding.

Under uniform refinement the coarse C^n space is contained in the fine one, so
the prolongation is Hermite interpolation of the coarse function: a fine
vertex DOF is the coarse function's derivative there. It is local by cell (a
fine cell's DOFs come from its parent's) and the same small matrix up to the
parent's size, a Kronecker product of 1D matrices along the physical axes.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    hermite_bezier_1d_numpy,
)
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.utils.tensor_product import mode_products


@functools.lru_cache(maxsize=32)
def hermite_bezier_child_values(order: int, refine: int = 2) -> np.ndarray:
    """``(refine, 2(n+1), 2(n+1))``: the parent's 1D derivatives at a child.

    Entry ``[b, k_f (n+1) + q_f, j_c]`` is ``d^{q_f} H_{j_c} / dt^{q_f}`` at the
    child's vertex ``k_f``, i.e. at ``t = (b + k_f) / refine`` in the parent.
    The cell sizes are applied by :func:`hermite_bezier_prolong_1d`.

    Args:
        order: The HB order ``n``.
        refine: Children per parent along one axis.

    Returns:
        The table, numpy.
    """
    n = order
    out = np.zeros((refine, 2 * n + 2, 2 * n + 2))
    for b in range(refine):
        for k_f in (0, 1):
            t = (b + k_f) / refine
            for q_f in range(n + 1):
                out[b, k_f * (n + 1) + q_f] = hermite_bezier_1d_numpy(t, n, q_f)
    return out


def hermite_bezier_prolong_1d(
    order: int, slot: np.ndarray, h_parent: np.ndarray, refine: int = 2
) -> np.ndarray:
    """``(n_cells, 2(n+1), 2(n+1))`` 1D prolongations, parent to child.

    The global DOFs are physical derivatives and a local function carries
    ``h^q``, so the entry is ``h_parent^{q_c - q_f}`` times the table of
    :func:`hermite_bezier_child_values`.

    Args:
        order: The HB order ``n``.
        slot: ``(n_cells,)`` position of each child in its parent, ``0..refine-1``.
        h_parent: ``(n_cells,)`` parent size along that axis.
        refine: Children per parent along one axis.

    Returns:
        One matrix per child cell.
    """
    n = order
    table = hermite_bezier_child_values(n, refine)[np.asarray(slot)]
    q = np.tile(np.arange(n + 1), 2)
    h = np.asarray(h_parent, dtype=float)[:, None, None]
    # numpy at setup (static integer exponents, nothing traced).
    return table * h ** q[None, None, :] / h ** q[None, :, None]


def _kronecker_cells(factors: tuple, theta: Any) -> Any:
    """``(kron_a factors[a][c]) theta[c]`` for every cell, axis by axis."""
    n_cells, _, n_comp = theta.shape
    sizes = tuple(int(f.shape[2]) for f in factors)
    t = mode_products(factors, theta.reshape((n_cells,) + sizes + (n_comp,)))
    return t.reshape(n_cells, -1, n_comp)


class HermiteBezierTransfer(AbstractTransfer):
    """Prolongation between two HB spaces on nested structured meshes.

    Args:
        coarse: The coarse ``VariablesFE`` on an HB basis.
        fine: The fine one, same order, every cell split ``refine`` times per axis.
        children_of: ``(n_coarse_cells, refine**dim)`` fine cells of each coarse
            cell; derived from the cell counts when omitted.

    Raises:
        ValueError: If the orders differ, the refinement is not uniform, or a
            fine cell does not sit inside its parent.
    """

    # Child matrices (per axis) and multiplicities (floats) are children;
    # tables numpy.
    axis_matrices: Any = None
    inv_multiplicity: Any = None
    parent: Any = None
    conn_coarse: Any = None
    conn_fine: Any = None
    injection: Any = None

    def __init__(self, coarse: Any, fine: Any, children_of: Any = None):
        super().__init__(coarse, fine)
        from scimba_jax.linear_approximation.transfer.modal import (
            _parent_and_slot,
            structured_children_nd,
        )

        order = coarse.trial_basis.hermite_order
        if fine.trial_basis.hermite_order != order:
            raise ValueError(
                "HermiteBezierTransfer is an h-transfer: both levels need the same "
                f"order, got {order} and {fine.trial_basis.hermite_order}."
            )
        # Everything comes from the coarse geometry and integer tables: the
        # fine space may be a traced copy (a two-level Schwarz built inside
        # the solve), whose mapping has no concrete value.
        geo_c = coarse._dof_map.geometry
        dim = geo_c.dim
        n_fine = tuple(int(n) for n in np.atleast_1d(fine.mesh.n_cells))
        ratios = {f // c for c, f in zip(geo_c.n_cells, n_fine)}
        if len(ratios) != 1 or any(f % c for c, f in zip(geo_c.n_cells, n_fine)):
            raise ValueError(
                f"The refinement must be uniform: {geo_c.n_cells} -> {n_fine}."
            )
        refine = ratios.pop()
        if children_of is None:
            children_of = structured_children_nd(geo_c.n_cells, refine)
        children_of = np.asarray(children_of)
        parent, slot = _parent_and_slot(children_of)
        # Parametric offset of each child (the itertools order of the table),
        # turned into its position along the PHYSICAL axes of the parent.
        offsets = np.array(list(itertools.product(range(refine), repeat=dim)))[slot]
        perm, sign = geo_c.perm[parent], geo_c.sign[parent]
        slots = np.zeros_like(offsets)
        for axis in range(dim):
            along = np.where(
                sign[:, axis] > 0, offsets[:, axis], refine - 1 - offsets[:, axis]
            )
            np.put_along_axis(slots, perm[:, axis : axis + 1], along[:, None], axis=1)

        # A fine cell's matrix is the Kronecker product of these, kept apart:
        # applied factor by factor (16.7M floats as one matrix per cell for a
        # tricubic 16^3 level, and 4 ms a prolongation, NOTES).
        per_axis = [
            hermite_bezier_prolong_1d(order, slots[:, a], geo_c.h[parent, a], refine)
            for a in range(dim)
        ]

        conn_coarse = np.asarray(coarse._connectivity_static.array)
        conn_fine = np.asarray(fine._connectivity_static.array)
        counts = np.bincount(
            conn_fine.reshape(-1), minlength=int(fine.dofsl.shape[0])
        ).astype(float)

        # Injection: a coarse vertex is a fine vertex, and the DOFs are the
        # same physical derivatives there.
        per_vertex = (order + 1) ** dim
        vmidx = np.array(
            np.unravel_index(
                np.arange(int(np.prod(geo_c.n_vertices))), geo_c.n_vertices
            )
        )
        fine_vertex = np.ravel_multi_index(
            tuple(refine * vmidx), tuple(n + 1 for n in n_fine)
        )
        local = np.arange(per_vertex)
        injection = (fine_vertex[:, None] * per_vertex + local[None, :]).reshape(-1)

        if not any(
            scimba.is_tracing(leaf)
            for leaf in scimba.tree_util.tree_leaves(fine.mesh.mapping)
        ):
            # A concrete fine level: check that it is the nested refinement.
            geo_f = fine._dof_map.geometry
            if not (
                np.allclose(geo_f.lo, geo_c.lo[parent] + slots * geo_f.h, atol=1e-10)
                and np.allclose(geo_c.h[parent], refine * geo_f.h, rtol=1e-8)
                and np.allclose(
                    geo_f.vertex_positions[fine_vertex],
                    geo_c.vertex_positions,
                    atol=1e-10,
                )
            ):
                raise ValueError(
                    "the fine mesh is not the nested refinement of the coarse one "
                    "(a fine cell is not one of the refine^dim equal children of "
                    "its parent, or a coarse vertex is not a fine vertex)."
                )

        self.axis_matrices = tuple(scimba.xp.asarray(m) for m in per_axis)
        self.inv_multiplicity = scimba.xp.asarray(1.0 / np.maximum(counts, 1.0))
        self.parent = parent
        self.conn_coarse = conn_coarse
        self.conn_fine = conn_fine
        self.injection = injection

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The coarse function's derivatives at the fine vertices.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            DOFs on :attr:`fine`, shaped like ``fine.dofsl``.
        """
        out_dim = dofs_coarse.shape[-1]
        theta = dofs_coarse[scimba.xp.asarray(self.conn_coarse[self.parent])]
        values = _kronecker_cells(self.axis_matrices, theta)
        index = scimba.xp.asarray(self.conn_fine)
        out = scimba.xp.zeros((self.fine.dofsl.shape[0], out_dim), dtype=values.dtype)
        # Shared fine DOFs get the same value from every cell: averaged, so the
        # map is a plain linear scatter-add whose transpose is P^T.
        return scimba.at(out)[index].add(
            values * self.inv_multiplicity[index][..., None]
        )

    def local_prolongation(self) -> tuple:
        """Each fine cell's matrix and its parent (exact for ``P``).

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        out_dim = int(self.coarse.dofsl.shape[-1])
        matrices = self.axis_matrices[0]
        for factor in self.axis_matrices[1:]:
            n_f, rows, cols = matrices.shape
            k = factor.shape[1]
            matrices = (
                matrices[:, :, None, :, None] * factor[:, None, :, None, :]
            ).reshape(n_f, rows * k, cols * k)
        local = scimba.xp.broadcast_to(
            matrices[:, None], (matrices.shape[0], out_dim) + tuple(matrices.shape[1:])
        )
        return local, self.parent

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Injection: the fine DOFs at the coarse vertices (exact on the coarse space).

        Args:
            dofs_fine: DOFs on :attr:`fine`, shaped like ``fine.dofsl``.

        Returns:
            DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.
        """
        return dofs_fine[scimba.xp.asarray(self.injection)]


__all__ = [
    "HermiteBezierTransfer",
    "hermite_bezier_child_values",
    "hermite_bezier_prolong_1d",
]
