"""Prolongation between two scalar spline spaces of the same degree on one patch.

:class:`~.spline_derham.SplineDerhamTransfer` on the H1 member, with the
refusals of a scalar spline h-transfer.
"""

from __future__ import annotations

from typing import Any

from scimba_jax.linear_approximation.transfer.spline_derham import (
    SplineDerhamTransfer,
)
from scimba_jax.splines.insertion import bspline_prolong_1d

__all__ = ["SplineTransfer", "bspline_prolong_1d"]


class SplineTransfer(SplineDerhamTransfer):
    """Prolongation between two tensor-product scalar spline spaces.

    Args:
        coarse: The coarse ``VariablesFE`` on a spline basis.
        fine: The fine one, same degree and regularity.

    Raises:
        ValueError: If the two levels differ in degree or regularity, if either
            is not a spline space, or if the fine breaks do not contain the
            coarse ones.
    """

    def __init__(self, coarse: Any, fine: Any):
        dim = coarse.mesh.dim
        signature_c = _spline_signature(coarse, dim)
        signature_f = _spline_signature(fine, dim)
        if signature_c != signature_f:
            raise ValueError(
                "A spline h-transfer needs the same degree AND regularity on "
                f"both levels, got (p, r) = {signature_c} and {signature_f}. "
                "Changing either is a p-transfer."
            )
        super().__init__(coarse, fine)


def _spline_signature(space: Any, dim: int) -> tuple[int, int]:
    """``(degree, regularity)`` of a spline space, or a refusal."""
    basis = space.trial_basis
    regularity = getattr(basis, "spline_regularity", None)
    if regularity is None:
        raise ValueError(
            "SplineTransfer needs a spline space: its basis must declare "
            "`spline_regularity`. A nodal Lagrange space uses StructuredTransfer."
        )
    order = round(basis.nb_basis ** (1.0 / dim)) - 1
    return int(order), int(regularity)
