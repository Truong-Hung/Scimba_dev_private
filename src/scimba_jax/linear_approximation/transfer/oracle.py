"""The reference transfer: evaluate on one side, L2-project on the other.

Tests only: it locates every quadrature point and, in FEM, inverts a dense
global mass matrix. It does not assume nested spaces.
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.utils.padded_batch import concrete_jit


def expansion_as_function(space: Any, dofs: scimba.xp.ndarray) -> Any:
    """``x -> sum_i dofs_i phi_i(x)`` for a batch of arbitrary points.

    Args:
        space: A ``VariablesFE`` or ``VariablesDG``.
        dofs: DOFs to read, shaped like ``space.dofsl``.

    Returns:
        A callable taking ``(n, dim)`` points and returning ``(n, out_dim)``.
    """

    def u(points: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.vmap(lambda p: space.local_evaluate_pure(space, dofs, p))(points)

    return u


def _project_expansion(target: Any, source: Any, dofs: scimba.xp.ndarray) -> Any:
    """``target.projector`` of the expansion of ``dofs`` on ``source``."""
    return target.projector(expansion_as_function(source, dofs))


#: One compiled program per pair of space structures (eager, one per primitive).
_project_expansion_compiled = concrete_jit(_project_expansion)


class ProjectionOracle(AbstractTransfer):
    """L2 projection both ways: exact, general, and far too slow to use."""

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Project the coarse expansion onto the fine space.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            The projected DOFs on :attr:`fine`, shaped like ``fine.dofsl``.
        """
        return _project_expansion_compiled(self.fine, self.coarse, dofs_coarse)

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Project the fine expansion onto the coarse space.

        Args:
            dofs_fine: DOFs on :attr:`fine`, shaped like ``fine.dofsl``.

        Returns:
            The projected DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.
        """
        return _project_expansion_compiled(self.coarse, self.fine, dofs_fine)
