"""Affine and constant flow layers for invertible networks."""

from __future__ import annotations

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    VolumePreserving,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.ode_splitted_layer import (  # noqa E501
    ODESplittedLayer,
)


class ConstantFlowLayer(VolumePreserving, ODESplittedLayer):
    """Constant flow layer for NICE-style transformations.

    This layer creates len(other_indices) neural networks that progressively
    incorporate information from the other split parts.

    Args:
        size: dimension of the input part to process (split_sizes[split_index])
        conditional_size: dimension of the conditional input data
        split_sizes: list of sizes for all split parts
        split_index: index of the part this layer processes
        other_indices: list of indices of other parts to use as conditioning
        key: random key for initialization
        **kwargs: other arguments for the neural networks
    """

    networks: tuple

    def __init__(
        self,
        size: int,
        conditional_size: int,
        split_sizes: tuple[int, ...],
        split_index: int,
        other_indices: tuple[int, ...],
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.split_index = split_index
        self.other_indices = other_indices
        self.split_sizes = split_sizes

        networks_list = []
        keys = scimba.random.split(key, len(other_indices))

        # Create len(other_indices) networks
        for i, other_idx in enumerate(other_indices):
            # Input size accumulates: split_sizes[split_index] + conditional_size
            # + sum of previous other parts
            input_size = split_sizes[split_index] + conditional_size
            for j in range(i):
                input_size += split_sizes[other_indices[j]]

            output_size = split_sizes[other_idx]

            network = MLP(
                in_size=input_size, out_size=output_size, key=keys[i], **kwargs
            )
            networks_list.append(network)

        self.networks = tuple(networks_list)

    def __call__(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Forward pass: x_a stays unchanged, others are shifted."""
        # x_a = y stays unchanged
        # Copy other_parts to avoid modifying the input
        other_parts = list(other_parts)

        # Transform each other part progressively
        for i, network in enumerate(self.networks):
            # Build input: [x_a, mu, transformed_parts[0:i]]
            network_input = [y, mu]
            for j in range(i):
                network_input.append(other_parts[j])

            network_input = scimba.xp.concatenate(network_input, axis=-1)

            # Apply transformation: y_i = x_i + t_theta(inputs)
            translation = network(network_input)
            other_parts[i] = other_parts[i] + translation

        all_parts = [None] * (len(other_parts) + 1)
        all_parts[self.split_index] = y
        for i, idx in enumerate(self.other_indices):
            all_parts[idx] = other_parts[i]

        return scimba.xp.concatenate(all_parts, axis=-1)

    def backward(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Backward pass: inverse transformation.

        For K=3: x_c = y_c - t(y_a, y_b, mu), x_b = y_b - t(y_a, mu), x_a = y_a

        Args:
            y: the input tensor part (y_a), shape `(size,)`
            mu: the conditional input, shape `(conditional_size,)`
            other_parts: list of transformed parts [y_b, y_c, ...]

        Returns:
            Recombined tensor with y and inverse-transformed other_parts
        """
        # Copy other_parts to avoid modifying the input
        other_parts = list(other_parts)

        # Inverse transformation: apply networks in reverse order
        for i in reversed(range(len(self.networks))):
            network = self.networks[i]

            # Build input: [y_a, mu, other_parts[0:i]]
            network_input = [y, mu]
            for j in range(i):
                network_input.append(other_parts[j])

            network_input = scimba.xp.concatenate(network_input, axis=-1)

            # Apply inverse transformation: x_i = y_i - t_theta(inputs)
            translation = network(network_input)
            other_parts[i] = other_parts[i] - translation

        all_parts = [None] * (len(other_parts) + 1)
        all_parts[self.split_index] = y
        for i, idx in enumerate(self.other_indices):
            all_parts[idx] = other_parts[i]

        return scimba.xp.concatenate(all_parts, axis=-1)


class AffineFlowLayer(ODESplittedLayer):
    """Affine flow layer for RealNVP-style transformations: y = exp(t) ⊙ x + s.

    Args:
        size: dimension of the input part to process (split_sizes[split_index])
        conditional_size: dimension of the conditional input data
        split_sizes: list of sizes for all split parts
        split_index: index of the part this layer processes
        other_indices: list of indices of other parts to use as conditioning
        key: random key for initialization
        **kwargs: other arguments for the neural networks
    """

    t_networks: tuple  # Networks for log-scale (t)
    s_networks: tuple  # Networks for translation (s)

    def __init__(
        self,
        size: int,
        conditional_size: int,
        split_sizes: tuple[int, ...],
        split_index: int,
        other_indices: tuple[int, ...],
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.split_index = split_index
        self.other_indices = other_indices
        self.split_sizes = split_sizes

        t_networks_list = []
        s_networks_list = []
        keys = scimba.random.split(key, 2 * len(other_indices))

        # Create len(other_indices) pairs of networks (one for t, one for s)
        for i, other_idx in enumerate(other_indices):
            # Input size accumulates: split_sizes[split_index] + conditional_size
            # + sum of previous other parts
            input_size = split_sizes[split_index] + conditional_size
            for j in range(i):
                input_size += split_sizes[other_indices[j]]

            output_size = split_sizes[other_idx]

            t_network = MLP(
                in_size=input_size, out_size=output_size, key=keys[2 * i], **kwargs
            )
            t_networks_list.append(t_network)

            s_network = MLP(
                in_size=input_size, out_size=output_size, key=keys[2 * i + 1], **kwargs
            )
            s_networks_list.append(s_network)

        self.t_networks = tuple(t_networks_list)
        self.s_networks = tuple(s_networks_list)

    def __call__(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Forward pass: x_a stays unchanged, others are affinely transformed."""
        # x_a = y stays unchanged
        # Copy other_parts to avoid modifying the input
        other_parts = list(other_parts)

        # Transform each other part progressively
        for i in range(len(self.t_networks)):
            # Build input: [x_a, mu, transformed_parts[0:i]]
            network_input = [y, mu]
            for j in range(i):
                network_input.append(other_parts[j])

            network_input = scimba.xp.concatenate(network_input, axis=-1)

            # Compute log-scale (t) and translation (s) from separate networks
            t = self.t_networks[i](network_input)
            s = self.s_networks[i](network_input)

            # Apply affine transformation: y_i = exp(t) ⊙ x_i + s
            other_parts[i] = scimba.xp.exp(t) * other_parts[i] + s

        all_parts = [None] * (len(other_parts) + 1)
        all_parts[self.split_index] = y
        for i, idx in enumerate(self.other_indices):
            all_parts[idx] = other_parts[i]

        return scimba.xp.concatenate(all_parts, axis=-1)

    def backward(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Backward pass: inverse affine transformation, last part first.

        For K=3: x_c = (y_c - s(y_a, y_b, mu)) * exp(-t(y_a, y_b, mu)), then x_b.

        Args:
            y: the input tensor part (y_a), shape `(size,)`
            mu: the conditional input, shape `(conditional_size,)`
            other_parts: list of transformed parts [y_b, y_c, ...]

        Returns:
            Recombined tensor with y and inverse-transformed other_parts
        """
        # Copy other_parts to avoid modifying the input
        other_parts = list(other_parts)

        # Inverse transformation: apply networks in reverse order
        for i in reversed(range(len(self.t_networks))):
            # Build input: [y_a, mu, other_parts[0:i]]
            network_input = [y, mu]
            for j in range(i):
                network_input.append(other_parts[j])

            network_input = scimba.xp.concatenate(network_input, axis=-1)

            # Compute log-scale (t) and translation (s) from separate networks
            t = self.t_networks[i](network_input)
            s = self.s_networks[i](network_input)
            # Apply inverse affine transformation: x_i = (y_i - s) * exp(-t)
            other_parts[i] = (other_parts[i] - s) * scimba.xp.exp(-t)

        all_parts = [None] * (len(other_parts) + 1)
        all_parts[self.split_index] = y
        for i, idx in enumerate(self.other_indices):
            all_parts[idx] = other_parts[i]

        return scimba.xp.concatenate(all_parts, axis=-1)

    def log_abs_det_jacobian(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Log absolute determinant of Jacobian: the sum of every ``t``.

        The map is block triangular, so ``log|det|`` is the sum of the
        log-scales; each ``t_i`` is evaluated at the input the forward pass
        gives it, the parts ``0..i-1`` already transformed.

        Args:
            y: the input tensor part, shape `(size,)`
            mu: the conditional input, shape `(conditional_size,)`
            other_parts: list of other tensor parts (the layer's input)

        Returns:
            Log determinant as a scalar.
        """
        log_det = scimba.xp.array(0.0)
        other_parts = list(other_parts)

        for i in range(len(self.t_networks)):
            # Same input as the forward pass: [y, mu, transformed parts 0..i-1]
            network_input = scimba.xp.concatenate([y, mu, *other_parts[:i]], axis=-1)
            t = self.t_networks[i](network_input)
            log_det = log_det + scimba.xp.sum(t)
            # Transform part i as the forward does, for the next conditioning.
            s = self.s_networks[i](network_input)
            other_parts[i] = scimba.xp.exp(t) * other_parts[i] + s

        return log_det

    def abs_det_jacobian(
        self,
        y: scimba.xp.ndarray,
        mu: scimba.xp.ndarray,
        other_parts: list[scimba.xp.ndarray],
    ) -> scimba.xp.ndarray:
        """Absolute determinant of Jacobian: ``exp`` of the sum of every ``t``.

        Args:
            y: the input tensor part, shape `(size,)`
            mu: the conditional input, shape `(conditional_size,)`
            other_parts: list of other tensor parts

        Returns:
            Determinant as a scalar.
        """
        return scimba.xp.exp(self.log_abs_det_jacobian(y, mu, other_parts))
