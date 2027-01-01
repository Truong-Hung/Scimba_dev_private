"""ODE-based splitted layer for invertible networks."""

from __future__ import annotations

from abc import abstractmethod

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa E501
    InvertibleLayer,
)


class ODESplittedLayer(InvertibleLayer):
    """Abstract class for ODE-based invertible layers that operate on split tensors.

    Transforms one part, conditioned on ``mu`` and on the other parts.

    Args:
        size: dimension of the input part to process
        conditional_size: dimension of the conditional input data
        split_index: index of the part this layer processes (0-based)
        other_indices: list of indices of other parts to use as conditioning
    """

    @abstractmethod
    def __call__(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Forward pass of the ODE-based layer."""

    @abstractmethod
    def backward(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Backward pass (inverse) of the ODE-based layer.

        Args:
            y: the input tensor part to transform, shape `(size,)`
            mu: the conditional input tensor, shape `(conditional_size,)`
            other_parts: list of other tensor parts used for conditioning

        Returns:
            The inverse-transformed tensor of shape `(size,)`
        """

    @abstractmethod
    def log_abs_det_jacobian(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Computes the log absolute determinant of the Jacobian.

        Args:
            y: the input tensor part, shape `(size,)`
            mu: the conditional input tensor, shape `(conditional_size,)`
            other_parts: list of other tensor parts used for conditioning

        Returns:
            The log absolute determinant as a scalar.
        """
