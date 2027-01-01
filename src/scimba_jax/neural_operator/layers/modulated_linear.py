r"""Pointwise layer modulated by a parameter: ``v(x) = M(mu)^T u(x)``.

``M(mu) = W . phi(mu)`` with ``phi: R^p -> R^q`` a small MLP and ``W`` of shape
``(in_channels, out_channels, q)``. Valid on any support.
"""

import math
from typing import Sequence

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class ModulatedLinear(ScimbaPytree):
    """Channel mixing whose matrix depends on the parameter ``mu``.

    Args:
        in_channels: number of input channels,
        out_channels: number of output channels,
        param_size: dimension ``p`` of the parameter ``mu``,
        key: a PRNG state for the initialisation,
        latent_size: output size ``q`` of ``phi`` (number of base matrices);
            default 8,
        hidden_sizes: hidden widths of ``phi``; default ``(16, 16)``,
        activation: activation of ``phi``; default ``"tanh"``,
        use_bias: add a bias per output channel; default True.
    """

    weight = trainable(True)
    bias = trainable(True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        param_size: int,
        key: KEY_TYPE,
        latent_size: int = 8,
        hidden_sizes: Sequence[int] = (16, 16),
        activation: str = "tanh",
        use_bias: bool = True,
    ):
        key_phi, key_weight, key_bias = scimba.random.split(key, 3)
        self.phi = MLP(
            in_size=param_size,
            out_size=latent_size,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key_phi,
        )
        # Sum of q terms: scale by 1/sqrt(in_channels * q).
        scale = 1.0 / math.sqrt(in_channels * latent_size)
        self.weight = scale * scimba.random.normal(
            key_weight, (in_channels, out_channels, latent_size)
        )
        self.bias = (
            scale * scimba.random.normal(key_bias, (out_channels,))
            if use_bias
            else None
        )

    def matrix(self, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The effective channel matrix for this parameter.

        Args:
            mu: the parameter, ``(p,)``.

        Returns:
            ``W . phi(mu)``, ``(in_channels, out_channels)``.
        """
        return scimba.xp.tensordot(self.weight, self.phi(mu), axes=([-1], [0]))

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the layer to one sample, for a given parameter."""
        out = u @ self.matrix(mu)
        return out if self.bias is None else out + self.bias
