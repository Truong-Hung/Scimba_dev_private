"""A physics-informed ``GeoFNO`` read as a discrete operator, so data can train it.

Values in, ``encode_values``, ``propagator``, decoder evaluated at a stored
support. The wrapped operator (and its weights) is shared, not copied.
"""

from typing import Any

import scimba
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class DiscreteGeoFNO(AbstractNeuralOperator):
    """A ``GeoFNO`` exposed as an operator between discrete spaces.

    Args:
        operator: anything with ``encode_values``, ``propagator`` and
            ``decoder`` (a ``GeoFNO``),
        output_points: ``(m, dim)``, where the solution is asked for (may
            differ from the input points).
    """

    def __init__(self, operator: Any, output_points: NDARRAY_TYPE):
        self.operator = operator
        self.output_points = scimba.xp.asarray(output_points, dtype=float)

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Apply the operator to one sample."""
        del mu
        beta = self.operator.propagator(self.operator.encode_values(u))
        return scimba.vmap(lambda x: self.operator.decoder(beta, x))(self.output_points)

    def evaluate_at(self, u: NDARRAY_TYPE, points: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The same forward pass, read at points of the caller's choosing.

        Args:
            u: ``(n_points, in_channels)``, the input fields,
            points: ``(k, dim)``, where to read the answer.

        Returns:
            ``(k, out_channels)``.
        """
        beta = self.operator.propagator(self.operator.encode_values(u))
        return scimba.vmap(lambda x: self.operator.decoder(beta, x))(points)


__all__ = ["DiscreteGeoFNO"]
