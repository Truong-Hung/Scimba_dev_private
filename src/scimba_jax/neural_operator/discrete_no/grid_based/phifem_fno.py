r"""phi-FEM-FNO: an operator whose domain is an input, through its level set.

``(f, phi, g) -> w`` and ``u = phi * w + g``, exact on ``{phi = 0}``. After
Duprez, Lleras, Lozinski, Vigon and Vuillemot (arXiv 2502.10033).
"""

from typing import Any

import scimba
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class PhiFEMFNO(AbstractNeuralOperator):
    """A neural operator over VARIABLE geometries, through a level set.

    Args:
        backbone: the network mapping the stacked channels to one field (an
            :class:`~.fno.FNO` or anything with its call signature),
        phi_channel: the input channel of the level set; default 1,
        lifting_channel: the channel of the boundary data ``g``, or ``None``
            for ``u = 0`` on the boundary,
        predict_solution: if True the backbone predicts ``u`` directly (no
            exact boundary condition).
    """

    def __init__(
        self,
        backbone: Any,
        phi_channel: int = 1,
        lifting_channel: int | None = None,
        predict_solution: bool = False,
    ):
        self.backbone = backbone
        self.phi_channel = int(phi_channel)
        self.lifting_channel = lifting_channel
        self.predict_solution = bool(predict_solution)

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """What the loss compares: ``w``, or ``u`` under ``predict_solution``."""
        return self.backbone(u, mu) if mu is not None else self.backbone(u)

    def solution(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """The solution itself: ``phi * w + g``.

        Args:
            u: ``(..., side, side, channels)``, the stacked input fields,
            mu: passed through to the backbone.

        Returns:
            ``(..., side, side, 1)``.
        """
        predicted = self(u, mu)
        if self.predict_solution:
            return predicted
        return self.reconstruct(predicted, u)

    def reconstruct(
        self, predicted: NDARRAY_TYPE, inputs: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Rebuild ``u`` from a ``w`` predicted elsewhere.

        Args:
            predicted: ``(..., side, side, 1)``, the ``w`` field,
            inputs: the input channels ``w`` was predicted from.

        Returns:
            ``(..., side, side, 1)``.
        """
        phi = inputs[..., self.phi_channel : self.phi_channel + 1]
        solution = phi * predicted
        if self.lifting_channel is None:
            return solution
        start = self.lifting_channel
        return solution + inputs[..., start : start + 1]

    def boundary_residual(
        self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None, tolerance: float = 1e-3
    ) -> NDARRAY_TYPE:
        """``|u|`` on the band ``|phi| < tolerance``, bounded by ``tolerance * max|w|``.

        Args:
            u: the input channels,
            mu: passed through to the backbone,
            tolerance: how close to ``{phi = 0}`` a node must be to count.

        Returns:
            the values of the solution on that band.
        """
        phi = u[..., self.phi_channel]
        return scimba.xp.where(
            scimba.xp.abs(phi) < tolerance,
            scimba.xp.abs(self.solution(u, mu)[..., 0]),
            0.0,
        )


__all__ = ["PhiFEMFNO"]
