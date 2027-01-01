"""PirateNet: physics-informed residual adaptive network.

Wang, Li & Perdikaris, arXiv:2402.00326. Random weight factorization is not
implemented.
"""

from __future__ import annotations

import scimba
import scimba_jax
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


class PirateNetBlock(ScimbaModule):
    r"""One adaptive residual block of a :class:`PirateNet`.

    Gates :math:`z_1 = f u + (1-f) v`, :math:`z_2 = g u + (1-g) v`, then
    :math:`x \mapsto \alpha h + (1-\alpha) x`; the identity when :math:`\alpha = 0`.

    Args:
        dim: Dimension of the state `x` (input and output of the block).
        hidden_size: Dimension of the gating vectors `u`, `v`.
        activation: Activation function to use. Defaults to "tanh".
        alpha_init: Initial value of the trainable mixing scalar `alpha`.
            Defaults to 0.0.
        key: Random generator state, defaults to scimba.random.key(0).

    """

    alpha = trainable(True)

    def __init__(
        self,
        dim: int,
        hidden_size: int,
        activation: str = "tanh",
        alpha_init: float = 0.0,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        keys = scimba.random.split(key, num=4)

        #: Linear layer used to compute the first gate `f`
        self.linear_f = Linear(dim, hidden_size, key=keys[0])
        #: Linear layer used to compute the second gate `g`
        self.linear_g = Linear(hidden_size, hidden_size, key=keys[1])
        #: Linear layer used to compute the block's candidate update `h`
        self.linear_h = Linear(hidden_size, dim, key=keys[2])

        #: Activation function used throughout the block
        self.activation = activation_function(activation, key=keys[3])
        #: Trainable scalar mixing the block's input and its candidate update
        self.alpha = scimba.xp.asarray(alpha_init, dtype=scimba_jax.get_default_dtype())

    def __call__(
        self, x: NDARRAY_TYPE, u: NDARRAY_TYPE, v: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Apply the block to the current state, given the gating vectors."""
        f = self.activation(self.linear_f(x))
        z1 = f * u + (1.0 - f) * v

        g = self.activation(self.linear_g(z1))
        z2 = g * u + (1.0 - g) * v

        h = self.activation(self.linear_h(z2))

        return self.alpha * h + (1.0 - self.alpha) * x


class PirateNet(ScimbaModule):
    r"""PirateNet: gating vectors `U`, `V` modulate stacked :class:`PirateNetBlock`.

    Args:
        in_size: Input dimension of the network.
        out_size: Output dimension of the network.
        hidden_size: Dimension of the gating vectors. Defaults to 32.
        n_blocks: Number of residual blocks. Defaults to 3.
        activation: Activation function to use. Defaults to "tanh".
        activation_output: Output activation. Defaults to "id".
        embedding: Type of embedding to apply to the input. Defaults to None.
        alpha_init: Initial `alpha` of every block. Defaults to 0.0.
        final_bias: Whether the final layer has a bias. Defaults to True.
        key: Random generator state, default to scimba.random.key(0),

        **kwargs: Additional arguments passed to the embedding function.

    Raises:
        ValueError: embedding does not have an out_size attribute.
    """

    def __init__(
        self,
        in_size: int,
        out_size: int,
        hidden_size: int = 32,
        n_blocks: int = 3,
        activation: str = "tanh",
        activation_output: str | None = "id",
        embedding: str | None = None,
        alpha_init: float = 0.0,
        final_bias: bool = True,
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        keys = scimba.random.split(key, num=6)

        self.embedding: AbstractEmbedding = embedding_factory(
            keys[0], embedding, in_size, **kwargs
        )

        try:
            embedding_out_size = self.embedding.out_size
        except AttributeError:
            raise ValueError("embedding must have an out_size attribute")

        #: Linear layer used to compute the first gating vector `U`
        self.linear_u = Linear(embedding_out_size, hidden_size, key=keys[1])
        #: Linear layer used to compute the second gating vector `V`
        self.linear_v = Linear(embedding_out_size, hidden_size, key=keys[2])
        #: Activation function applied to `U` and `V`
        self.activation = activation_function(activation, key=keys[3])
        #: Activation function applied to the output of the final layer
        self.activation_output = activation_function(activation_output, key=keys[4])

        block_and_output_keys = scimba.random.split(keys[5], num=n_blocks + 1)
        #: The stacked adaptive residual blocks
        self.blocks = tuple(
            PirateNetBlock(
                embedding_out_size,
                hidden_size,
                activation=activation,
                alpha_init=alpha_init,
                key=k,
            )
            for k in block_and_output_keys[:-1]
        )
        #: Final linear layer mapping the last block's output to out_size
        self.output_layer = Linear(
            embedding_out_size,
            out_size,
            use_bias=final_bias,
            key=block_and_output_keys[-1],
        )

    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Forward pass through the PirateNet."""
        if self.embedding is not None:
            x = self.embedding(x)

        u = self.activation(self.linear_u(x))
        v = self.activation(self.linear_v(x))

        for block in self.blocks:
            x = block(x, u, v)

        return self.activation_output(self.output_layer(x))
