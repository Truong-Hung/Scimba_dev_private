"""MLP variant that applies homogeneous hidden layers with ``scimba.lax.scan``."""

from __future__ import annotations

from typing import Any, Sequence

import scimba
from scimba_jax.nonlinear_approximation.networks.activations import activation_function
from scimba_jax.nonlinear_approximation.networks.embeddings import embedding_factory
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import KEY_TYPE, MLP
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class ScannedMLP(MLP):
    """MLP whose interior hidden layers are stacked and applied with ``lax.scan``.

    All hidden widths must be equal. Same parameters and outputs as :class:`MLP`
    built with the same arguments; the layer accessors are not supported.

    Args:
        in_size: Input dimension of the MLP.
        out_size: Output dimension of the MLP.
        hidden_sizes: Sizes of the hidden layers; must be non-empty and all
            equal. Defaults to [32].
        activation: Activation function to use. Defaults to "tanh".
        activation_output: Output activation. Defaults to "id".
        embedding: Type of embedding to apply to the input. Defaults to None.
        key: Random generator state, default to scimba.random.key(0),

        final_bias: whether to add a bias term to the final layer. Defaults to True.
        **kwargs: Additional arguments passed to the embedding function.

    Raises:
        ValueError: embedding does not have an out_size attribute, or
            hidden_sizes is empty, or hidden_sizes are not all equal.
    """

    # The stacked interior layers are the network's own parameters, declared
    # like ``Linear.weight`` / ``Linear.bias`` (the first and last layers are
    # ``Linear`` instances and declare themselves).
    scan_weight = trainable(True)
    scan_bias = trainable(True)
    # Optional fine-tuning adapter of the stacked layers: a stacked adapter whose
    # leaves have a leading axis ``L`` (see ``nonlinear_approximation/fine_tuning``).
    # A plain class attribute, as in ``Linear``: without adapter the treedef, the
    # ``n_theta`` and the checkpoints are the ones of the plain network.
    adapter = None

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
        if len(hidden_sizes) == 0:
            raise ValueError(
                "ScannedMLP requires at least one hidden layer; use MLP instead."
            )
        if len(set(hidden_sizes)) > 1:
            raise ValueError(
                "ScannedMLP requires all hidden layers to share the same width, "
                f"got hidden_sizes={list(hidden_sizes)}."
            )

        keys = scimba.random.split(key, num=4)

        self.embedding = embedding_factory(keys[0], embedding, in_size, **kwargs)

        try:
            embedding_out_size = self.embedding.out_size
        except AttributeError:
            raise ValueError("embedding must have an out_size attribute")

        sizes = [embedding_out_size, *hidden_sizes, out_size]
        n_layers = len(sizes) - 1
        layer_keys = scimba.random.split(keys[1], num=n_layers)

        layers = [
            Linear(
                sizes[i],
                sizes[i + 1],
                use_bias=(True if i < n_layers - 1 else final_bias),
                key=layer_keys[i],
            )
            for i in range(n_layers)
        ]

        self.first_layer = layers[0]
        self.last_layer = layers[-1]

        interior = layers[1:-1]
        width = hidden_sizes[0]
        if interior:
            self.scan_weight = scimba.xp.stack(
                [layer.weight for layer in interior], axis=0
            )
            self.scan_bias = scimba.xp.stack([layer.bias for layer in interior], axis=0)
        else:
            self.scan_weight = scimba.xp.zeros((0, width, width))
            self.scan_bias = scimba.xp.zeros((0, width))

        self.activation = activation_function(activation, key=keys[2])
        self.activation_output = activation_function(activation_output, key=keys[3])

    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Forward pass through the MLP."""
        if self.embedding is not None:
            x = self.embedding(x)

        x = self.activation(self.first_layer(x))
        x = _hidden_layers(
            self.activation, self.scan_weight, self.scan_bias, self.adapter, x
        )
        return self.activation_output(self.last_layer(x))

    def get_layer(self, layer_index: int):
        """Not supported: hidden layers are stacked, not individually indexable.

        Args:
            layer_index: Index of the layer to retrieve.

        Raises:
            NotImplementedError: always; use MLP instead.
        """
        raise NotImplementedError(
            "ScannedMLP stores its interior hidden layers as stacked arrays; "
            "use MLP if you need to inspect/replace individual layers."
        )

    def get_layers(self, key: Any):
        """Not supported: hidden layers are stacked, not individually indexable.

        Args:
            key: Key specifying which layers to retrieve (slice or int).

        Raises:
            NotImplementedError: always; use MLP instead.
        """
        raise NotImplementedError(
            "ScannedMLP stores its interior hidden layers as stacked arrays; "
            "use MLP if you need to inspect/replace individual layers."
        )

    @classmethod
    def set_layer(cls, layer: Linear, layer_index: int, other: ScannedMLP):
        """Not supported: hidden layers are stacked, not individually indexable.

        Args:
            layer: The new layer that would be inserted.
            layer_index: Index at which it would be inserted.
            other: The ScannedMLP it would be copied from.

        Raises:
            NotImplementedError: always; use MLP instead.
        """
        raise NotImplementedError(
            "ScannedMLP stores its interior hidden layers as stacked arrays; "
            "use MLP if you need to inspect/replace individual layers."
        )

    @classmethod
    def set_layers(cls, layers: list[Linear], key: Any, other: ScannedMLP):
        """Not supported: hidden layers are stacked, not individually indexable.

        Args:
            layers: The new layers that would be inserted.
            key: Key specifying where they would be inserted.
            other: The ScannedMLP it would be copied from.

        Raises:
            NotImplementedError: always; use MLP instead.
        """
        raise NotImplementedError(
            "ScannedMLP stores its interior hidden layers as stacked arrays; "
            "use MLP if you need to inspect/replace individual layers."
        )


def _hidden_layers_pure(
    activation: Any, weight: Any, bias: Any, adapter: Any, x: NDARRAY_TYPE
) -> NDARRAY_TYPE:
    """The interior layers of :class:`ScannedMLP`, one ``lax.scan`` step each."""

    def body(carry: NDARRAY_TYPE, params: tuple[Any, ...]):
        weight, bias, adapter = params
        out = carry @ weight.T
        if adapter is not None:
            out = out + adapter(carry, weight)
        return activation(out + bias), None

    return scimba.lax.scan(body, x, (weight, bias, adapter))[0]


#: One program per network structure and input shape (inlined inside a
#: trace): an eager ``lax.scan`` (also under an eager ``vmap`` or ``grad``) of
#: a body made at each call compiled the same program at every forward pass
#: (48 duplicates on the adapter tests alone).
_hidden_layers = scimba.jit(_hidden_layers_pure)
