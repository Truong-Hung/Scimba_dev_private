"""Prolongation between nested HB cell meshes (``basis/hermite_bezier_cells.py``).

A coarse cell's bicubic field restricted to a child is a bicubic field: its
child coefficients are ``R_m theta_c`` (``subdivision_matrices``, the same
for every cell), ``theta_c = scale_c * U_c[connectivity_c]``. The nested
hierarchy (:func:`hermite_cells_hierarchy`, inherited ``C^1`` sides) makes
the coarse space a subspace of the fine one, so every fine occurrence of a
fine DOF reads the same value ``theta_f[l] / scale_f[l]``; the scatter
averages them (weight ``1 / multiplicity``, zero on the zero functions of a
collapsed side), which is exact and keeps ``P^T`` the exact adjoint.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.basis.hermite_bezier_cells import (
    SLOTS,
    subdivision_matrices,
)
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer


class HermiteCellTransfer(AbstractTransfer):
    """``P`` between two nested HB cell spaces (ratio ``k`` per direction).

    Args:
        coarse: The coarse ``VariablesFE`` (HB cell basis).
        fine: The fine one.
        children_of: ``(n_coarse_cells, k^2)`` fine cells of each coarse
            cell, child ``a_0 k + a_1`` (``MeshHierarchy.children_of``).

    Raises:
        ValueError: If the table does not match the cell counts.
    """

    matrices: Any = None
    children: Any = None
    conn_coarse: Any = None
    conn_fine: Any = None
    scale_coarse: Any = None
    weight_fine: Any = None
    injection: Any = None
    injection_factor: Any = None

    def __init__(self, coarse: Any, fine: Any, children_of: np.ndarray):
        super().__init__(coarse, fine)
        children_of = np.asarray(children_of, dtype=np.int64)
        k = int(round(np.sqrt(children_of.shape[1])))
        conn_c = np.asarray(coarse.connectivity)
        conn_f = np.asarray(fine.connectivity)
        if (
            children_of.shape != (conn_c.shape[0], k * k)
            or k * k != children_of.shape[1]
        ):
            raise ValueError(
                f"children_of should be ({conn_c.shape[0]}, k^2), "
                f"got {children_of.shape}."
            )
        frames_c = coarse.mesh.frames
        frames_f = fine.mesh.frames
        s_c = np.asarray(frames_c.scales)
        s_f = np.asarray(frames_f.scales)
        live = s_f != 0.0
        counts = np.bincount(conn_f[live], minlength=frames_f.n_dofs).astype(float)
        weight = np.zeros_like(s_f)
        weight[live] = 1.0 / (s_f[live] * counts[conn_f[live]])
        self.matrices = scimba.xp.asarray(subdivision_matrices(k))
        self.children = scimba.xp.asarray(children_of)
        self.conn_coarse = scimba.xp.asarray(conn_c)
        self.conn_fine = scimba.xp.asarray(conn_f)
        self.scale_coarse = scimba.xp.asarray(s_c)
        self.weight_fine = scimba.xp.asarray(weight)
        # injection: a coarse DOF read at its representative corner, in the
        # child at that corner (same slot; derivatives scaled by k^order)
        cell, slot = frames_c.representative[:, 0], frames_c.representative[:, 1]
        corner_of = np.empty(16, int)
        jet_of = np.empty(16, int)
        corner_of[SLOTS.reshape(-1)] = np.repeat(np.arange(4), 4)
        jet_of[SLOTS.reshape(-1)] = np.tile(np.arange(4), 4)
        corner, jet = corner_of[slot], jet_of[slot]
        a0, a1 = (corner // 2) * (k - 1), (corner % 2) * (k - 1)
        child = children_of[cell, a0 * k + a1]
        order = (jet & 1) + (jet >> 1)
        self.injection = scimba.xp.asarray(conn_f[child, slot])
        self.injection_factor = scimba.xp.asarray(
            s_f[child, slot] * float(k) ** order / s_c[cell, slot]
        )

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Coarse DOFs to fine DOFs (exact on the nested spaces).

        Args:
            dofs_coarse: ``(n_coarse_dofs, out_dim)``.

        Returns:
            ``(n_fine_dofs, out_dim)``.
        """
        theta = dofs_coarse[self.conn_coarse] * self.scale_coarse[..., None]
        out = scimba.xp.zeros((self.fine.dofsl.shape[0], dofs_coarse.shape[-1]))
        for child in range(self.matrices.shape[0]):
            values = scimba.xp.einsum("ij,cjv->civ", self.matrices[child], theta)
            cells = self.children[:, child]
            out = scimba.at(out)[self.conn_fine[cells]].add(
                values * self.weight_fine[cells][..., None]
            )
        return out

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Fine DOFs read as coarse ones (injection at a corner).

        Args:
            dofs_fine: ``(n_fine_dofs, out_dim)``.

        Returns:
            ``(n_coarse_dofs, out_dim)``.
        """
        return dofs_fine[self.injection] * self.injection_factor[:, None]

    def local_prolongation(self) -> tuple:
        """Each fine cell's rows of ``P`` against its parent's DOFs.

        Returns:
            ``(P_local (n_fine, out_dim, 16, 16), parent)``: row ``l`` is
            ``R_m[l] scale_c / scale_f[l]`` (0 on a zero function).
        """
        from scimba_jax.linear_approximation.transfer.modal import _parent_and_slot

        parent, slot = _parent_and_slot(np.asarray(self.children))
        s_c = np.asarray(self.scale_coarse)[parent]  # (n_f, 16)
        s_f = np.asarray(self.fine.mesh.frames.scales)
        inv = np.where(s_f != 0.0, 1.0 / np.where(s_f != 0.0, s_f, 1.0), 0.0)
        local = (
            np.asarray(self.matrices)[slot] * s_c[:, None, :] * inv[:, :, None]
        )  # (n_f, 16, 16)
        out_dim = int(self.coarse.dofsl.shape[-1])
        return (
            scimba.xp.asarray(
                np.broadcast_to(local[:, None], (local.shape[0], out_dim, 16, 16))
            ),
            parent,
        )


def lagrange_corner_jets(order: int) -> np.ndarray:
    """``(16, (order + 1)^2)``: the HB local coefficients of a nodal ``Q_order`` cell.

    Row :func:`local_slot` ``(k, q)``: the jet ``q`` of each equispaced
    Lagrange function (tensor order) at corner ``k`` of the unit cell.

    Args:
        order: The Lagrange degree ``p``.

    Returns:
        The matrix.
    """
    one_d = {q: lagrange.rows(order, [0.0, 1.0], q) for q in (0, 1)}
    out = np.empty((16, (order + 1) ** 2))
    for k in range(4):
        k_s, k_t = divmod(k, 2)
        for q in range(4):
            q_s, q_t = q & 1, q >> 1
            out[SLOTS[k, q]] = np.kron(one_d[q_s][k_s], one_d[q_t][k_t])
    return out


class LagrangeToHermiteCellTransfer(AbstractTransfer):
    """``P`` from a nodal ``Q_p`` space to the HB cell space on the same cells.

    Not nested (a ``C^0`` field is not ``C^1``): each HB DOF is the average,
    over the cells that read it, of the Lagrange field's jet at the corner
    divided by the scale, the averaged HB interpolant. A coarse level for the
    multigrid of an HB space whose cells cannot be coarsened (one knot span
    each). Its Galerkin coarse operator reads :meth:`local_prolongation`
    (each cell's own interpolant, not the averaged ``P``).

    Args:
        coarse: The Lagrange ``VariablesFE`` (degree ``p``, same cells).
        fine: The HB cell ``VariablesFE``.
        children_of: ``(n_cells, 1)`` the identity table.

    Raises:
        ValueError: If the two spaces do not have the same cells.
    """

    matrix: Any = None
    conn_coarse: Any = None
    conn_fine: Any = None
    weight_fine: Any = None
    injection: Any = None

    def __init__(self, coarse: Any, fine: Any, children_of: Any = None):
        super().__init__(coarse, fine)
        conn_c = np.asarray(coarse.connectivity)
        conn_f = np.asarray(fine.connectivity)
        if conn_c.shape[0] != conn_f.shape[0]:
            raise ValueError("the Lagrange and HB spaces must have the same cells.")
        order = int(round(np.sqrt(conn_c.shape[1]))) - 1
        frames = fine.mesh.frames
        s_f = np.asarray(frames.scales)
        live = s_f != 0.0
        counts = np.bincount(conn_f[live], minlength=frames.n_dofs).astype(float)
        weight = np.zeros_like(s_f)
        weight[live] = 1.0 / (s_f[live] * counts[conn_f[live]])
        self.matrix = scimba.xp.asarray(lagrange_corner_jets(order))
        self.conn_coarse = scimba.xp.asarray(conn_c)
        self.conn_fine = scimba.xp.asarray(conn_f)
        self.weight_fine = scimba.xp.asarray(weight)
        # injection (FAS): a Lagrange corner node reads the HB value DOF there
        corners = np.array([0, order, order * (order + 1), (order + 1) ** 2 - 1])
        injection = np.zeros(int(coarse.dofsl.shape[0]), dtype=np.int64)
        injection[conn_c[:, corners]] = conn_f[:, SLOTS[:, 0]]
        self.injection = scimba.xp.asarray(injection)

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Lagrange DOFs to HB DOFs (averaged interpolant).

        Args:
            dofs_coarse: ``(n_lagrange, out_dim)``.

        Returns:
            ``(n_hb, out_dim)``.
        """
        theta = dofs_coarse[self.conn_coarse]  # (n, k, out)
        values = scimba.xp.einsum("ij,cjv->civ", self.matrix, theta)
        out = scimba.xp.zeros((self.fine.dofsl.shape[0], dofs_coarse.shape[-1]))
        return scimba.at(out)[self.conn_fine].add(values * self.weight_fine[..., None])

    def local_prolongation(self) -> tuple:
        """Each cell's own HB interpolant of the Lagrange field, before the average.

        Row ``l`` of cell ``c`` is the jet of slot ``l`` divided by the
        slot's scale: on its cell the HB field then IS the Lagrange field
        (a bicubic cell holds ``Q_1``; ``Q_p`` up to its corner jets), so
        the Galerkin product ``sum_c P_c^T K_c P_c`` is the Lagrange
        field's energy on the HB cells' bicubic geometry (no fold, unlike
        the corner-bilinear Lagrange cells). It is not ``P^T A P`` of the
        averaged ``P`` (no cellwise form exists: a transverse derivative
        DOF reads two cells), a coarse operator like a rediscretised one
        (transfer NOTES, "Lagrange to HB: Galerkin coarse level").

        Returns:
            ``(P_local (n_cells, out_dim, 16, k), cells)``.
        """
        s_f = np.asarray(self.fine.mesh.frames.scales)
        inv = np.where(s_f != 0.0, 1.0 / np.where(s_f != 0.0, s_f, 1.0), 0.0)
        local = np.asarray(self.matrix)[None] * inv[:, :, None]  # (n, 16, k)
        out_dim = int(self.coarse.dofsl.shape[-1])
        n = local.shape[0]
        return (
            scimba.xp.asarray(
                np.broadcast_to(local[:, None], (n, out_dim) + local.shape[1:])
            ),
            np.arange(n),
        )

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """HB DOFs read at the Lagrange nodes (corner nodes: the values).

        Args:
            dofs_fine: ``(n_hb, out_dim)``.

        Returns:
            ``(n_lagrange, out_dim)`` (exact at the corners; degree 1 only).
        """
        return dofs_fine[self.injection]
