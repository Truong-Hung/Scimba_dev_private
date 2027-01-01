"""An invertible neural network made of RealNVP layers."""

from __future__ import annotations

from abc import abstractmethod

import scimba
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class VolumePreserving:
    """Mixin for an invertible map of Jacobian determinant 1 (symplectic maps)."""

    def log_abs_det_jacobian(self, *args: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``0``: the map preserves volume.

        Args:
            *args: The inputs (unused).

        Returns:
            ``0.0``.
        """
        return scimba.xp.array(0.0)

    def abs_det_jacobian(self, *args: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``1``: the map preserves volume.

        Args:
            *args: The inputs (unused).

        Returns:
            ``1.0``.
        """
        return scimba.xp.array(1.0)


class InvertibleLayer(ScimbaPytree):
    """An abstract class for an invertible layer.

    Args:
        size: dimension of the input data
        conditional_size: dimension of the conditional input data
    """

    @abstractmethod
    def __call__(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Abstract method for the forward pass of the invertible layer."""

    @abstractmethod
    def backward(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Abstract method for the backward pass of the invertible layer.

        Args:
            y: the input tensor of shape `(size,)`.
            mu: the conditional input tensor of shape `(conditional_size,)`.

        Returns:
            The output tensor of shape `(size,)`.
        """

    @abstractmethod
    def log_abs_det_jacobian(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Computes the log absolute value of the determinant of the Jacobian.

        Args:
            y: the input tensor of shape `(size,)`.
            mu: the conditional input tensor of shape `(conditional_size,)`.

        Returns:
            The log absolute determinant of the Jacobian as a scalar.
        """

    def abs_det_jacobian(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Computes the absolute value of the determinant of the Jacobian.

        Defaults to ``exp(log_abs_det_jacobian)``.

        Args:
            y: the input tensor of shape `(size,)`.
            mu: the conditional input tensor of shape `(conditional_size,)`.

        Returns:
            The absolute determinant of the Jacobian as a scalar.
        """
        return scimba.xp.exp(self.log_abs_det_jacobian(y, mu))


class InvertibleNet(ScimbaModule):
    """An invertible neural network composed of multiple invertible layers.

    Args:
        size: dimension of the input data
        conditional_size: dimension of the conditional input data
        layers_list: list of invertible layers to compose
    """

    layers: tuple[InvertibleLayer, ...]

    def __init__(
        self,
        size: int,
        conditional_size: int,
        layers_list: list[InvertibleLayer] | None = None,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.nb_layers = len(layers_list) if layers_list is not None else 0
        self.layers = tuple(layers_list) if layers_list is not None else ()

    def __call__(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Applies all layers in sequence."""
        y = inputs[: self.size]
        mu = inputs[self.size :]
        for layer in self.layers:
            y = layer(y, mu)
        return y

    def backward(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Applies all layers in reverse order.

        Args:
            inputs: Input tensor.

        Returns:
            Inverse transformed tensor.
        """
        y = inputs[: self.size]
        mu = inputs[self.size :]
        for layer in reversed(self.layers):
            y = layer.backward(y, mu)
        return y

    def log_abs_det_jacobian(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Computes the log absolute determinant of the Jacobian.

        Args:
            inputs: the inputs

        Returns:
            Log determinant as a scalar.
        """
        y = inputs[: self.size]
        mu = inputs[self.size :]
        log_det_jacobian = scimba.xp.array(0.0)
        for layer in self.layers:
            ldj = layer.log_abs_det_jacobian(y, mu)
            log_det_jacobian = log_det_jacobian + ldj
            y = layer(y, mu)
        return log_det_jacobian

    def abs_det_jacobian(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Computes the absolute determinant of the Jacobian.

        Args:
            inputs: the inputs

        Returns:
            Determinant as a scalar.
        """
        y = inputs[: self.size]
        mu = inputs[self.size :]
        det_jacobian = scimba.xp.array(1.0)
        for layer in self.layers:
            det = layer.abs_det_jacobian(y, mu)
            det_jacobian = det_jacobian * det
            y = layer(y, mu)
        return det_jacobian
