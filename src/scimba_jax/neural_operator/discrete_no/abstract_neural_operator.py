"""Neural operators between spaces of discrete functions.

An operator maps the values of ``p`` functions to those of ``q`` functions on
the same support, for one sample ``(u, mu)``; ``NOProjector`` adds the batch
axis. Coordinates, when needed, are input channels.
"""

from abc import ABC, abstractmethod

import scimba
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class AbstractNeuralOperator(ScimbaPytree, ABC):
    """An operator between discrete function spaces.

    Subclasses implement :meth:`__call__` for one sample; shapes are the
    architecture's business.
    """

    @abstractmethod
    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Apply the operator to one sample."""

    def ndof(self) -> int:
        """Number of active parameters, counted by :func:`auto_partition`.

        Returns:
            the number of active parameters.
        """
        active_params, _ = auto_partition(self)
        theta, _ = scimba.ravel(active_params)
        return int(scimba.xp.size(theta))
