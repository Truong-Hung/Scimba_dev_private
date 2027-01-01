"""Symplectic neural networks composed of invertible layers."""

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.coupling_symplectic_layers import (  # noqa: E501
    GSymplecticLayer,
    LASymplecticLayer,
    PeriodicGSymplecticLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleNet,
    VolumePreserving,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.nilpotent_symplectic_layer import (  # noqa: E501
    PSymplecticLayer,
)
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class GSymplecticNet(VolumePreserving, InvertibleNet):
    """An invertible neural network composed of multiple invertible layers.

    Args:
        size: dimension of the input data
        conditional_size: dimension of the conditional input data
        width: width of the hidden layers in each layer
        nb_layers: number of invertible layers to compose
        key: random key for initialization
        **kwargs: other arguments for the invertible layers
    """

    def __init__(
        self,
        size: int,
        conditional_size: int,
        width: int,
        nb_layers: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.nb_layers = nb_layers
        self.width = width

        keys = scimba.random.split(key, nb_layers)
        self.layers = tuple(
            GSymplecticLayer(size, conditional_size, width, key=keys[i], **kwargs)
            for i in range(nb_layers)
        )


class PeriodicGSymplecticNet(VolumePreserving, InvertibleNet):
    """An invertible neural network composed of multiple invertible layers.

    Args:
        size: dimension of the input data
        conditional_size: dimension of the conditional input data
        width: width of the hidden layers in each layer
        nb_layers: number of invertible layers to compose
        key: random key for initialization
        **kwargs: other arguments for the invertible layers
    """

    #: Frozen: the spatial period is geometry, shared with every layer.
    period = trainable(False)

    def __init__(
        self,
        size: int,
        conditional_size: int,
        width: int,
        nb_layers: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.nb_layers = nb_layers
        self.width = width
        period = kwargs.pop("period", None)
        self.has_period = period is not None
        period = period if period is not None else scimba.xp.ones(1)
        self.period = scimba.xp.asarray(period)

        keys = scimba.random.split(key, nb_layers)
        self.layers = tuple(
            PeriodicGSymplecticLayer(
                size, conditional_size, width, period=self.period, key=keys[i], **kwargs
            )
            for i in range(nb_layers)
        )

    def __call__(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies all layers in sequence."""
        y = inputs[: self.size]
        mu = inputs[self.size :]

        for layer in self.layers:
            y = layer(y, mu)

        if self.has_period:
            split_idx = self.size // 2
            q = y[:split_idx]
            p = y[split_idx:]
            q = q % self.period
            y = scimba.xp.concatenate([q, p])

        return y

    def backward(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies all layers in reverse order.

        Args:
            inputs: Input tensor of shape `(size + conditional_size,)`.

        Returns:
            Inverse transformed tensor of shape `(size,)`.
        """
        y = inputs[: self.size]
        mu = inputs[self.size :]

        for layer in reversed(self.layers):
            y = layer.backward(y, mu)

        if self.has_period:
            split_idx = self.size // 2
            q = y[:split_idx]
            p = y[split_idx:]
            q = q % self.period
            y = scimba.xp.concatenate([q, p])

        return y


class LASymplecticNet(VolumePreserving, InvertibleNet):
    """An invertible neural network composed of multiple invertible layers.

    Args:
        size: dimension of the input data
        conditional_size: dimension of the conditional input data
        width: width of the hidden layers in each layer
        nb_layers: number of invertible layers to compose
        key: random key for initialization
        **kwargs: other arguments for the invertible layers
    """

    def __init__(
        self,
        size: int,
        conditional_size: int,
        width: int,
        nb_layers: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.nb_layers = nb_layers
        self.width = width

        keys = scimba.random.split(key, nb_layers)
        self.layers = tuple(
            LASymplecticLayer(size, conditional_size, width, key=keys[i], **kwargs)
            for i in range(nb_layers)
        )


class PSymplecticNet(VolumePreserving, InvertibleNet):
    """An invertible neural network composed of multiple invertible layers.

    Args:
        size: dimension of the input data
        conditional_size: dimension of the conditional input data
        deg: degree of the polynomial transformation
        nb_layers: number of invertible layers to compose
        key: random key for initialization
        **kwargs: other arguments for the invertible layers
    """

    def __init__(
        self,
        size: int,
        conditional_size: int,
        deg: int,
        nb_layers: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.nb_layers = nb_layers
        self.deg = deg
        self.reverse_mode = kwargs.pop("reverse_mode", False)

        keys = scimba.random.split(key, nb_layers)
        self.layers = tuple(
            PSymplecticLayer(
                size,
                conditional_size,
                deg,
                key=keys[i],
                reverse_mode=self.reverse_mode,
                **kwargs,
            )
            for i in range(nb_layers)
        )

    def __call__(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies all layers in sequence."""
        y = inputs[: self.size]
        mu = inputs[self.size :]
        layers = reversed(self.layers) if self.reverse_mode else self.layers
        for layer in layers:
            y = layer(y, mu) if not self.reverse_mode else layer.backward(y, mu)
        return y

    def backward(self, inputs: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies all layers in reverse order.

        Args:
            inputs: Input tensor of shape `(size + conditional_size,)`.

        Returns:
            Inverse transformed tensor of shape `(size,)`.
        """
        y = inputs[: self.size]
        mu = inputs[self.size :]
        layers = self.layers if self.reverse_mode else reversed(self.layers)
        for layer in layers:
            y = layer(y, mu) if self.reverse_mode else layer.backward(y, mu)
        return y
