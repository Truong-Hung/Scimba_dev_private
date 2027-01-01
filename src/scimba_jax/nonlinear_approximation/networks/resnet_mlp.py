"""ResNet neural networks."""

from typing import Any, Type

import scimba
from scimba_jax.nonlinear_approximation.networks.activations import activation_function
from scimba_jax.nonlinear_approximation.networks.embeddings import (
    AbstractEmbedding,
    embedding_factory,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule


class ResNet(ScimbaModule):
    """ResNet with configurable activation functions.

    Args:
        in_size: Input dimension of the MLP.
        out_size: Output dimension of the MLP.
        block_class: Type of in blocks.
        block_kwargs: Argument for blocks instantiation.
        n_blocks: number of blocks.
        activation: Activation function to use. Defaults to "tanh".
        activation_output: Output activation. Defaults to "id".
        embedding: Type of embedding to apply to the input. Defaults to None.
        key: Random generator state, default to scimba.random.key(0),

        **kwargs: Additional arguments passed to the embedding function.

    Raises:
        ValueError: embedding does not have an out_size attribute.
    """

    def __init__(
        self,
        in_size: int,
        out_size: int,
        block_class: Type,
        block_kwargs: dict[str, Any],  # kwargs to build one block
        n_blocks: int = 3,
        activation: str = "tanh",
        activation_output: str | None = "id",
        embedding: str | None = None,
        key: scimba.xp.ndarray = scimba.random.key(0),
        **kwargs,
    ):
        keys = scimba.random.split(key, num=n_blocks + 5)

        self.embedding: AbstractEmbedding = embedding_factory(
            keys[0], embedding, in_size, **kwargs
        )

        try:
            embedding_out_size = self.embedding.out_size
        except AttributeError:
            raise ValueError("embedding must have an out_size attribute")

        # input layer embedding_out_size -> block_kwargs['in_size']
        self.input_layer = Linear(
            embedding_out_size, block_kwargs.get("in_size", 64), key=keys[1]
        )
        # output layer
        self.output_layer = Linear(
            block_kwargs.get("out_size", 64), out_size, key=keys[2]
        )
        self.activation = activation_function(activation, key=keys[3])
        self.activation_output = activation_function(activation_output, key=keys[4])

        # blocks
        self.blocks: list[ScimbaModule] = [
            block_class(**block_kwargs, key=keys[i + 5]) for i in range(n_blocks)
        ]

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Forward pass through the ResNet."""
        x = self.activation(self.input_layer(self.embedding(x)))
        for block in self.blocks:
            assert callable(block)
            y = block(x)
            # add residual if possible
            if y.shape[-1] == x.shape[-1]:
                x = x + y
            else:
                x = y
        x = self.activation_output(self.output_layer(x))
        return x
