"""Pointwise operators: the same map applied at every point of the support."""

from typing import Callable

import scimba
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class PointwiseLinearOperator(AbstractNeuralOperator):
    r"""At each point, the p input values are mapped to q output values by W.

    .. math:: v(x_i) = W^{T} u(x_i) + b, \qquad W \in \mathbb{R}^{p\times q}.

    Args:
        in_channels: the number ``p`` of input functions,
        out_channels: the number ``q`` of output functions,
        key: a PRNG state for the initialisation,
        bias: whether to add a bias, defaults to True,
        init_scale: standard deviation of the initial weights; default
            ``1/sqrt(p)``.
    """

    weight = trainable(True)
    bias = trainable(True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        key: KEY_TYPE,
        bias: bool = True,
        init_scale: float | None = None,
    ):
        scale = (
            (1.0 / scimba.xp.sqrt(in_channels)) if init_scale is None else init_scale
        )
        key_w, key_b = scimba.random.split(key)
        self.weight = scale * scimba.random.normal(key_w, (in_channels, out_channels))
        self.bias = (
            scale * scimba.random.normal(key_b, (out_channels,))
            if bias
            else scimba.xp.zeros((out_channels,))
        )

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Apply the pointwise map to one sample."""
        del mu
        return u @ self.weight + self.bias


class PointwiseMLPOperator(AbstractNeuralOperator):
    """At each point, the p input values go through the same MLP.

    Args:
        in_channels: the number ``p`` of input functions,
        out_channels: the number ``q`` of output functions,
        hidden_sizes: the widths of the hidden layers,
        key: a PRNG state for the initialisation,
        activation: the activation, defaults to :func:`scimba.nn.tanh`.
    """

    layers = trainable(True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_sizes: list[int],
        key: KEY_TYPE,
        activation: Callable = scimba.nn.tanh,
    ):
        self.activation = activation
        sizes = [in_channels] + list(hidden_sizes) + [out_channels]
        keys = scimba.random.split(key, len(sizes) - 1)
        self.layers = [
            (
                scimba.random.normal(k, (sizes[i], sizes[i + 1]))
                / scimba.xp.sqrt(sizes[i]),
                scimba.xp.zeros((sizes[i + 1],)),
            )
            for i, k in enumerate(keys)
        ]

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Apply the pointwise MLP to one sample."""
        del mu
        for weight, bias in self.layers[:-1]:
            u = self.activation(u @ weight + bias)
        weight, bias = self.layers[-1]
        return u @ weight + bias
