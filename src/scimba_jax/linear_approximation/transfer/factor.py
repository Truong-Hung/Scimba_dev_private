"""Transfer between two tensor spaces that share their second factor.

``TensorBasis(section, fourier)`` on a coarse and a fine section, the same
modes: the section transfer applied to each function of the second factor
(each mode's coefficient field), ``P = P_section (x) I``. What a section
multigrid on a section x Fourier space needs (notes/schwarz_dd_plan.md,
the mode blocks).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer


class FactorTransfer(AbstractTransfer):
    """``P_section (x) I`` on DOFs ``k * nb_b + j`` (one cell in the factor).

    Args:
        coarse: The coarse tensor space.
        fine: The fine tensor space.
        section: The transfer between their section spaces.
    """

    section: Any = None

    def __init__(self, coarse: Any, fine: Any, section: Any):
        super().__init__(coarse, fine)
        self.section = section

    def _columns(self, dofs: Any, n_nodes: int, apply: Any) -> Any:
        nb_b = int(self.coarse.trial_basis.basis_b.nb_basis)
        fields = dofs.reshape(n_nodes, nb_b)
        out = scimba.vmap(lambda col: apply(col[:, None])[:, 0], in_axes=1, out_axes=1)(
            fields
        )
        return out.reshape(-1, 1)

    def prolong(self, dofs_coarse: Any) -> Any:
        """Each mode's coarse field to the fine section.

        Args:
            dofs_coarse: Coarse DOFs, ``(n_coarse, 1)``.

        Returns:
            Fine DOFs, ``(n_fine, 1)``.
        """
        n = int(self.section.coarse.dofsl.shape[0])
        return self._columns(dofs_coarse, n, self.section.prolong)

    def restrict_primal(self, dofs_fine: Any) -> Any:
        """Each mode's fine field restricted to the coarse section.

        Args:
            dofs_fine: Fine DOFs, ``(n_fine, 1)``.

        Returns:
            Coarse DOFs, ``(n_coarse, 1)``.
        """
        n = int(self.section.fine.dofsl.shape[0])
        return self._columns(dofs_fine, n, self.section.restrict_primal)


class KroneckerTransfer(AbstractTransfer):
    """``P_a (x) P_b`` on DOFs ``g_a * N_b + g_b`` (both factors glued and refined).

    The transfer of a ``GluedTensorDofMap`` space: a factor transfer along
    each axis of the ``(N_a, N_b)`` DOF grid. Cell-local (the parent of a
    product cell is the product of the factors' parents), so Galerkin coarse
    blocks are available.

    Args:
        coarse: The coarse tensor space.
        fine: The fine tensor space.
        section: The transfer between the first factors' spaces.
        factor: The transfer between the second factors' spaces.
    """

    section: Any = None
    factor: Any = None

    def __init__(self, coarse: Any, fine: Any, section: Any, factor: Any):
        super().__init__(coarse, fine)
        self.section = section
        self.factor = factor

    @staticmethod
    def _apply(dofs: Any, shape: tuple, apply_a: Any, apply_b: Any) -> Any:
        grid = dofs.reshape(shape)
        grid = scimba.vmap(
            lambda col: apply_a(col[:, None])[:, 0], in_axes=1, out_axes=1
        )(grid)
        grid = scimba.vmap(lambda row: apply_b(row[:, None])[:, 0])(grid)
        return grid.reshape(-1, 1)

    def _shape(self, level: str) -> tuple:
        a = getattr(self.section, level).dofsl.shape[0]
        b = getattr(self.factor, level).dofsl.shape[0]
        return (int(a), int(b))

    def prolong(self, dofs_coarse: Any) -> Any:
        """Prolong along both factors.

        Args:
            dofs_coarse: Coarse DOFs, ``(N_a N_b, 1)``.

        Returns:
            Fine DOFs, ``(N_a' N_b', 1)``.
        """
        return self._apply(
            dofs_coarse,
            self._shape("coarse"),
            self.section.prolong,
            self.factor.prolong,
        )

    def restrict_primal(self, dofs_fine: Any) -> Any:
        """Restrict a solution along both factors.

        Args:
            dofs_fine: Fine DOFs, ``(N_a' N_b', 1)``.

        Returns:
            Coarse DOFs, ``(N_a N_b, 1)``.
        """
        return self._apply(
            dofs_fine,
            self._shape("fine"),
            self.section.restrict_primal,
            self.factor.restrict_primal,
        )

    def local_prolongation(self) -> tuple:
        """The Kronecker product of the factors' cell matrices.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        p_a, parent_a = self.section.local_prolongation()
        p_b, parent_b = self.factor.local_prolongation()
        n_fa, out_dim, ka, ka_c = p_a.shape
        n_fb, _, kb, kb_c = p_b.shape
        local = (
            p_a[:, None, :, :, None, :, None] * p_b[None, :, :, None, :, None, :]
        ).reshape(n_fa * n_fb, out_dim, ka * kb, ka_c * kb_c)
        n_cb_coarse = int(np.max(parent_b)) + 1
        parent = (
            np.asarray(parent_a)[:, None] * n_cb_coarse + np.asarray(parent_b)[None, :]
        ).reshape(-1)
        return local, parent
