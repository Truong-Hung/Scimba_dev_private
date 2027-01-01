"""Custom MLP based on ScimbaPytree."""

from __future__ import annotations

from typing import Any, Sequence

import scimba
from scimba_jax.nonlinear_approximation.networks.activations import activation_function
from scimba_jax.nonlinear_approximation.networks.embeddings import (
    AbstractEmbedding,
    embedding_factory,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class TestNetwork(ScimbaModule):
    """Test network: ``sin(concat(args) @ W)``, every weight initialised to 2π.

    Args:
        in_features: Number of input features.
        out_features: Number of output features. Defaults to 1.
    """

    weight = trainable(True)

    def __init__(self, in_features: int, out_features: int = 1):
        # all weights initialized at 2π
        self.in_features = in_features
        self.out_features = out_features
        self.weight = scimba.xp.full((in_features, out_features), 2 * scimba.xp.pi)

    def __call__(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Forward pass through the network."""
        x = scimba.xp.concatenate(args, axis=0)
        return scimba.xp.sin(x @ self.weight)

    def ndof(self) -> int:
        """Return the number of degrees of freedom (parameters) in the network.

        Returns:
            Number of degrees of freedom, equal to in_features.
        """
        return self.in_features


class MLP(ScimbaModule):
    """Multilayer perceptron (MLP) with configurable hidden layers and activation funcs.

    Args:
        in_size: Input dimension of the MLP.
        out_size: Output dimension of the MLP.
        hidden_sizes: Sizes of the hidden layers. Defaults to [32].
        activation: Activation function to use. Defaults to "tanh".
        activation_output: Output activation. Defaults to "id".
        embedding: Type of embedding to apply to the input. Defaults to None.
        key: Random generator state, default to scimba.random.key(0),

        final_bias: whether to add a bias term to the final layer. Defaults to True.
        **kwargs: Additional arguments passed to the embedding function.

    Raises:
        ValueError: embedding does not have an out_size attribute.
    """

    def __init__(
        self,
        in_size: int,
        out_size: int,
        hidden_sizes: Sequence[int] = [32],
        activation: str = "tanh",
        activation_output: str | None = "id",
        embedding: str | None = None,
        key: KEY_TYPE = scimba.random.key(0),
        final_bias: bool = True,
        **kwargs,
    ):
        keys = scimba.random.split(key, num=4)

        self.embedding: AbstractEmbedding = embedding_factory(
            keys[0], embedding, in_size, **kwargs
        )

        try:
            embedding_out_size = self.embedding.out_size
        except AttributeError:
            raise ValueError("embedding must have an out_size attribute")

        sizes = [embedding_out_size, *hidden_sizes, out_size]
        n_layers = len(sizes) - 1
        layer_keys = scimba.random.split(keys[1], num=n_layers)

        self.layers = tuple(
            Linear(
                sizes[i],
                sizes[i + 1],
                use_bias=(True if i < n_layers - 1 else final_bias),
                key=layer_keys[i],
            )
            for i in range(n_layers)
        )

        self.activation = activation_function(activation, key=keys[2])
        self.activation_output = activation_function(activation_output, key=keys[3])

    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Forward pass through the MLP."""
        if self.embedding is not None:
            x = self.embedding(x)

        for layer in self.layers[:-1]:
            x = self.activation(layer(x))

        return self.activation_output(self.layers[-1](x))

    def get_layer(self, layer_index: int):
        """Return a specific layer from the MLP.

        Args:
            layer_index: Index of the layer to retrieve.

        Returns:
            The layer at the specified index.
        """
        return self.layers[layer_index]

    def get_layers(self, key: Any):
        """Return a slice of layers from the MLP.

        Args:
            key: Key specifying which layers to retrieve (slice or int).

        Returns:
            The layers specified by the key.
        """
        return self.layers[key]

    @classmethod
    def set_layer(cls, layer: Linear, layer_index: int, other: MLP):
        """Create a new MLP with a specific layer replaced.

        Args:
            layer: The new layer to insert.
            layer_index: Index at which to insert the new layer.
            other: The MLP from which to copy the other layers and attributes.

        Returns:
            New MLP with the specified layer replaced.
        """
        res = cls.__new__(cls)
        res.embedding = other.embedding
        res.layers = list(other.layers)
        res.layers[layer_index] = layer
        res.activation = other.activation
        res.activation_output = other.activation_output
        return res

    @classmethod
    def set_layers(cls, layers: list[Linear], key: Any, other: MLP):
        """Create a new MLP with layers replaced.

        Args:
            layers: The new layers to insert.
            key: Key specifying where to insert the new layers.
            other: The MLP from which to copy the other attributes.

        Returns:
            New MLP with the specified layers replaced.
        """
        res = cls.__new__(cls)
        res.embedding = other.embedding
        res.layers = list(other.layers)
        res.layers[key] = layers
        res.activation = other.activation
        res.activation_output = other.activation_output
        return res
