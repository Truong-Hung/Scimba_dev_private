"""The transfer layer: one contract, many specialised operators.

A transfer moves DOFs between a pair of spaces: ``prolong``, ``restrict_primal``
(a solution, for FAS) and ``restrict_dual`` (the transpose of ``prolong``,
derived by :func:`scimba.linear_transpose`). ``prolong`` must be linear.
"""

from __future__ import annotations

import abc
from typing import Any

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class AbstractTransfer(ScimbaPytree, abc.ABC):
    """Moves DOFs between two spaces of a hierarchy.

    One instance per pair of consecutive levels. Subclasses implement
    :meth:`prolong` and :meth:`restrict_primal`; :meth:`restrict_dual` is derived.

    Attributes:
        coarse: The coarse space (``VariablesFE`` or ``VariablesDG``).
        fine: The fine space, same family as ``coarse``.

    Args:
        coarse: The coarse space.
        fine: The fine space.
    """

    coarse: Any = None
    fine: Any = None

    def __init__(self, coarse: Any, fine: Any):
        self.coarse = coarse
        self.fine = fine

    @abc.abstractmethod
    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Coarse DOFs to fine DOFs, ``P``.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like
                ``coarse.dofsl``.

        Returns:
            DOFs on :attr:`fine`, shaped like ``fine.dofsl``.
        """

    @abc.abstractmethod
    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Fine DOFs to coarse DOFs, as a solution (injection/projection).

        Used by FAS; it is not the transpose of :meth:`prolong`.

        Args:
            dofs_fine: DOFs on :attr:`fine`.

        Returns:
            DOFs on :attr:`coarse`.
        """

    def restrict_dual(self, residual_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Fine residual to coarse residual, ``P^T``, derived from :meth:`prolong`.

        Overridden only by a transfer that stores ``P^T`` from the very entries
        of its ``P`` (the transpose of a gathered product is a scatter):
        ``R = P^T`` exactly keeps the V-cycle symmetric and the Galerkin coarse
        levels consistent.

        Args:
            residual_fine: A residual on :attr:`fine`, shaped like
                ``fine.dofsl``.

        Returns:
            The restricted residual on :attr:`coarse`.
        """
        example = self.coarse_example(residual_fine.dtype)

        # In the residual's precision (the cast is linear, so it transposes).
        def prolong(coarse):
            return self.prolong(coarse).astype(residual_fine.dtype)

        (out,) = scimba.linear_transpose(prolong, example)(residual_fine)
        return out

    def local_prolongation(self) -> tuple:
        """``P`` restricted to each fine cell and its parent, for Galerkin coarsening.

        Returns:
            ``(P_local, parent)``: ``P_local`` of shape
            ``(n_fine_cells, out_dim, k_fine, k_coarse)`` (rows at the fine cell's
            DOFs, columns at its parent's, per component) and ``parent`` the
            ``(n_fine_cells,)`` numpy table of parent cells.

        Raises:
            NotImplementedError: For a transfer that is not local by cell.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose a cell-local prolongation; "
            "Galerkin coarsening of the blocks needs one."
        )

    def coarse_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """A zero array shaped as :meth:`prolong` expects its argument.

        Args:
            dtype: Element type; the coarse space's own by default.

        Returns:
            Zeros of the shape ``prolong`` takes.
        """
        shape = self.coarse.dofsl.shape
        return scimba.xp.zeros(shape, dtype=dtype or self.coarse.dofsl.dtype)

    def fine_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """A zero array shaped as :meth:`prolong` returns.

        Args:
            dtype: Element type; the fine space's own by default.

        Returns:
            Zeros of the shape ``prolong`` returns.
        """
        shape = self.fine.dofsl.shape
        return scimba.xp.zeros(shape, dtype=dtype or self.fine.dofsl.dtype)


class ComposedTransfer(AbstractTransfer):
    """The product of consecutive transfers: ``P = P_{m-1} ... P_1 P_0``.

    From the coarse space of the first transfer to the fine space of the
    last one, several levels apart (a two-level Schwarz coarse space two
    refinements below the solved mesh, ``GeometricCoarse(levels[0],
    transfer=ComposedTransfer(hierarchy.transfers))``). ``restrict_primal``
    chains the restrictions; ``restrict_dual`` stays the transpose of
    ``prolong``.

    Args:
        transfers: The transfers, coarse first; the fine space of each is
            the coarse space of the next.

    Raises:
        ValueError: If no transfer is given.
    """

    transfers: Any = None

    def __init__(self, transfers: Any):
        transfers = tuple(transfers)
        if not transfers:
            raise ValueError("ComposedTransfer needs at least one transfer.")
        super().__init__(transfers[0].coarse, transfers[-1].fine)
        self.transfers = transfers

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Each transfer's ``prolong``, coarse first.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`.

        Returns:
            DOFs on :attr:`fine`.
        """
        for transfer in self.transfers:
            dofs_coarse = transfer.prolong(dofs_coarse)
        return dofs_coarse

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Each transfer's ``restrict_primal``, fine first.

        Args:
            dofs_fine: DOFs on :attr:`fine`.

        Returns:
            DOFs on :attr:`coarse`.
        """
        for transfer in reversed(self.transfers):
            dofs_fine = transfer.restrict_primal(dofs_fine)
        return dofs_fine
