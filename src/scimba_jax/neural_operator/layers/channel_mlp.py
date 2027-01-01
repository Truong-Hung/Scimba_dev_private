r"""Pointwise channel mixing (``ChannelMLP``): a small MLP shared by all positions.

Acts on one sample with channels last, ``(n_1, ..., n_dim, channels)``.
"""

from typing import Sequence

import scimba
from scimba_jax.neural_operator.layers.modulated_linear import ModulatedLinear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class ChannelMLP(ScimbaPytree):
    """MLP on the channel axis, shared by all positions.

    Args:
        in_channels: number of input channels,
        out_channels: number of output channels; default ``in_channels``,
        key: a PRNG state,
        expansion: hidden width as a multiple of ``in_channels``; default 0.5,
        n_layers: number of layers, hidden ones included; default 2,
        activation: activation between inner layers; default ``"gelu"``,
        hidden_sizes: explicit hidden widths (overrides ``expansion`` and
            ``n_layers``).

    Raises:
        ValueError: ``n_layers`` is below 1.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None,
        key: KEY_TYPE,
        expansion: float = 0.5,
        n_layers: int = 2,
        activation: str = "gelu",
        hidden_sizes: Sequence[int] | None = None,
    ):
        if n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {n_layers}")
        out_channels = in_channels if out_channels is None else out_channels
        if hidden_sizes is None:
            hidden = max(1, int(expansion * in_channels))
            hidden_sizes = [hidden] * (n_layers - 1)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mlp = MLP(
            in_size=in_channels,
            out_size=out_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key,
        )

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the MLP at every position."""
        # Positions flattened: the scimba MLP acts on one vector.
        spatial = u.shape[:-1]
        flat = u.reshape(-1, u.shape[-1])
        return scimba.vmap(self.mlp)(flat).reshape(*spatial, self.out_channels)


class ModulatedChannelMLP(ScimbaPytree):
    """Channel mixing whose layers are all ``ModulatedLinear`` (own ``phi`` each).

    Args:
        in_channels: number of input channels,
        out_channels: number of output channels; default ``in_channels``,
        param_size: dimension ``p`` of the parameter ``mu``,
        key: a PRNG state,
        expansion: hidden width as a multiple of ``in_channels``; default 0.5,
        n_layers: number of layers, hidden ones included; default 2,
        activation: activation between inner layers; default ``"gelu"``,
        hidden_sizes: explicit hidden widths,
        latent_size: output size ``q`` of ``phi`` (number of base matrices);
            default 8,
        phi_hidden_sizes: hidden widths of ``phi``; default ``(16, 16)``,
        phi_activation: activation of ``phi``; default ``"tanh"``.

    Raises:
        ValueError: ``n_layers`` is below 1.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None,
        param_size: int,
        key: KEY_TYPE,
        expansion: float = 0.5,
        n_layers: int = 2,
        activation: str = "gelu",
        hidden_sizes: Sequence[int] | None = None,
        latent_size: int = 8,
        phi_hidden_sizes: Sequence[int] = (16, 16),
        phi_activation: str = "tanh",
    ):
        if n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {n_layers}")
        out_channels = in_channels if out_channels is None else out_channels
        if hidden_sizes is None:
            hidden = max(1, int(expansion * in_channels))
            hidden_sizes = [hidden] * (n_layers - 1)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = getattr(scimba.nn, activation)

        widths = [in_channels, *hidden_sizes, out_channels]
        keys = scimba.random.split(key, len(widths) - 1)
        self.layers = [
            ModulatedLinear(
                widths[i],
                widths[i + 1],
                param_size,
                keys[i],
                latent_size=latent_size,
                hidden_sizes=phi_hidden_sizes,
                activation=phi_activation,
            )
            for i in range(len(widths) - 1)
        ]

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the network at every position, for a given parameter."""
        # ModulatedLinear already acts on the last axis: nothing to flatten.
        for layer in self.layers[:-1]:
            u = self.activation(layer(u, mu))
        return self.layers[-1](u, mu)
