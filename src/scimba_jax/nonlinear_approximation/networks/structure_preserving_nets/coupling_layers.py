"""Coupling layer for invertible networks."""

from __future__ import annotations

import random

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa E501
    InvertibleLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.ode_splitted_layer import (  # noqa E501
    ODESplittedLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.split_layer import (  # noqa E501
    SplittingLayer,
)


class CouplingLayer(InvertibleLayer):
    """A coupling layer that splits input and applies ODE-based transformations.

    Splits the input into K parts and, in a random order, transforms each part
    conditioned on the others.

    Args:
        size: total dimension of the input data
        conditional_size: dimension of the conditional input data
        num_splits: number of splits (K = 2, 3, or 4)
        ode_layer_type: class type of ODE_splitted_layer to use
        seed: random seed for the permutation (optional, for reproducibility)
        **kwargs: other arguments for the invertible layer

    Raises:
        ValueError: If num_splits is not 2, 3, or 4.
    """

    ode_layers: tuple

    def __init__(
        self,
        size: int,
        conditional_size: int,
        num_splits: int,
        ode_layer_type: type[ODESplittedLayer],
        seed: int | None = None,
        **kwargs,
    ):
        if num_splits not in [2, 3, 4]:
            raise ValueError("num_splits must be 2, 3, or 4")

        self.size = size
        self.conditional_size = conditional_size
        self.num_splits = num_splits

        self.split_layer = SplittingLayer(
            size=size, conditional_size=conditional_size, num_splits=num_splits
        )

        # Create random permutation of indices
        indices = list(range(num_splits))
        rng = random.Random(seed)
        rng.shuffle(indices)
        self.permutation = tuple(indices)

        # Create ODE layers for each split part
        ode_layers_list = []
        for i, perm_idx in enumerate(self.permutation):
            # Other indices for conditioning (all except current)
            other_indices = tuple(idx for idx in self.permutation if idx != perm_idx)

            layer = ode_layer_type(
                size=self.split_layer.split_sizes[perm_idx],
                conditional_size=conditional_size,
                split_sizes=self.split_layer.split_sizes,
                split_index=perm_idx,
                other_indices=other_indices,
                **kwargs,
            )
            ode_layers_list.append(layer)
        self.ode_layers = tuple(ode_layers_list)

    def __call__(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Forward pass through the coupling layer."""
        # Apply ODE layers according to permutation
        for i, ode_layer in enumerate(self.ode_layers):
            split_parts = list(self.split_layer.split(y))

            perm_idx = self.permutation[i]
            other_indices = ode_layer.other_indices

            other_parts = [split_parts[idx] for idx in other_indices]

            # Transform: ode_layer returns the full recombined vector
            y = ode_layer(split_parts[perm_idx], mu, other_parts)

        return y

    def backward(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Backward pass (inverse) through the coupling layer.

        Args:
            y: the input tensor of shape `(size,)`
            mu: the conditional input tensor of shape `(conditional_size,)`

        Returns:
            The inverse-transformed tensor of shape `(size,)`
        """
        # Apply ODE layers in reverse order
        for i in reversed(range(len(self.ode_layers))):
            split_parts = list(self.split_layer.split(y))

            ode_layer = self.ode_layers[i]
            perm_idx = self.permutation[i]
            other_indices = ode_layer.other_indices

            other_parts = [split_parts[idx] for idx in other_indices]

            # Inverse transform: ode_layer returns the full recombined vector
            y = ode_layer.backward(split_parts[perm_idx], mu, other_parts)

        return y

    def log_abs_det_jacobian(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Computes the log absolute determinant of the Jacobian.

        Args:
            y: the input tensor of shape `(size,)`
            mu: the conditional input tensor of shape `(conditional_size,)`

        Returns:
            The log absolute determinant as a scalar.
        """
        log_det = scimba.xp.array(0.0)

        for i, ode_layer in enumerate(self.ode_layers):
            split_parts = list(self.split_layer.split(y))

            perm_idx = self.permutation[i]
            other_indices = ode_layer.other_indices

            other_parts = [split_parts[idx] for idx in other_indices]

            log_det = log_det + ode_layer.log_abs_det_jacobian(
                split_parts[perm_idx], mu, other_parts
            )

            # Transform for next iteration: ode_layer returns full recombined vector
            y = ode_layer(split_parts[perm_idx], mu, other_parts)

        return log_det

    def abs_det_jacobian(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Computes the absolute determinant of the Jacobian (product over layers).

        Args:
            y: the input tensor of shape `(size,)`
            mu: the conditional input tensor of shape `(conditional_size,)`

        Returns:
            The absolute determinant as a scalar.
        """
        det = scimba.xp.array(1.0)

        for i, ode_layer in enumerate(self.ode_layers):
            split_parts = list(self.split_layer.split(y))

            perm_idx = self.permutation[i]
            other_indices = ode_layer.other_indices

            other_parts = [split_parts[idx] for idx in other_indices]

            det = det * ode_layer.abs_det_jacobian(
                split_parts[perm_idx], mu, other_parts
            )

            # Transform for next iteration: ode_layer returns full recombined vector
            y = ode_layer(split_parts[perm_idx], mu, other_parts)

        return det
