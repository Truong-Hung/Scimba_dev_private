"""Which callables of a PDE a grid-based encoder feeds to its network."""

from typing import Callable

import scimba
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def interior_rhs_callables(
    physical_model: AbstractPhysicalModel,
) -> list[Callable]:
    """The right-hand sides of the interior residuals, in a stable order.

    Boundary residuals are left out; override the operator's ``encoder`` for them.

    Args:
        physical_model: the physical model.

    Returns:
        the callables to evaluate on the grid.
    """
    callables = []
    for label in sorted(physical_model.physical_residuals):
        residual = physical_model.physical_residuals[label]
        if not isinstance(residual, InteriorResidual):
            continue
        f_rhs = getattr(residual, "f_rhs", None)
        if f_rhs is not None:
            callables.append(f_rhs)
    return callables


def count_encoded_fields(
    physical_model: AbstractPhysicalModel, point: NDARRAY_TYPE
) -> int:
    """How many channels the default encoder will produce.

    Args:
        physical_model: a representative model of the family,
        point: any point of the grid, to read the callables' widths off.

    Returns:
        the channel count, to be passed as ``in_channels``.
    """
    return sum(
        int(scimba.xp.atleast_1d(f(point)).shape[0])
        for f in interior_rhs_callables(physical_model)
    )
