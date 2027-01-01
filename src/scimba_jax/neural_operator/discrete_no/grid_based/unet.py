"""U-Net on a cartesian grid, in dimension 1, 2 or 3.

Halves the resolution and doubles the channels on the way down, the reverse on
the way up, with a skip connection at each level.
"""

from typing import Callable, Sequence

import scimba
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.layers.grid_based.convolution import (
    Convolution,
    MaxPooling,
    MeanPooling,
    ModulatedConvolution,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


def _upsample(x: NDARRAY_TYPE, dim: int) -> NDARRAY_TYPE:
    """Double the resolution by repeating each point (nearest neighbour)."""
    for axis in range(dim):
        x = scimba.xp.repeat(x, 2, axis=axis)
    return x


class _AbstractUNet(AbstractNeuralOperator):
    """Skeleton shared by the two U-Nets; subclasses build and apply convolutions.

    Args:
        grid_data: the grid carrying the data,
        in_channels: number of input channels,
        out_channels: number of output channels,
        key: PRNG state for the initialisation,
        levels: number of resolution halvings; default 2,
        base_channels: channels at the finest level, doubled per level;
            default 16,
        kernel_size: kernel size; default 3,
        activation: activation between convolutions; default ``scimba.nn.gelu``,
        pooling: ``"max"`` or ``"mean"``; default ``"max"``,
        skip: connect encoder and decoder at each level; default True,
        use_coordinates: append the grid coordinates to the input channels;
            default False,
        **conv_kwargs: passed to the convolutions (``param_size``,
            ``latent_size`` for the modulated version).

    Raises:
        ValueError: the grid does not halve ``levels`` times, or ``pooling``
            is unknown.
    """

    def __init__(
        self,
        grid_data: GridData,
        in_channels: int,
        out_channels: int,
        key: KEY_TYPE,
        levels: int = 2,
        base_channels: int = 16,
        kernel_size: int | Sequence[int] = 3,
        activation: Callable = scimba.nn.gelu,
        pooling: str = "max",
        skip: bool = True,
        use_coordinates: bool = False,
        **conv_kwargs,
    ):
        dim = grid_data.dim
        shape = grid_data.grid_refinement
        # Checked here: an odd split breaks the skip concatenation obscurely.
        factor = 2**levels
        if any(n % factor for n in shape):
            raise ValueError(
                f"every grid direction must be divisible by "
                f"{factor} = 2^{levels}, got {shape}"
            )
        if pooling not in ("max", "mean"):
            raise ValueError(f"unknown pooling: {pooling!r}, expected max or mean")

        self.grid_data = grid_data
        self.dim = dim
        self.levels = levels
        self.skip = skip
        self.use_coordinates = use_coordinates
        self.activation = activation
        self.pool = (MaxPooling if pooling == "max" else MeanPooling)(dim, 2)

        widths = [base_channels * 2**i for i in range(levels + 1)]
        first = in_channels + (dim if use_coordinates else 0)

        def block(key: KEY_TYPE, c_in: int, c_out: int) -> list:
            """Two convolutions at constant resolution.

            Args:
                key: PRNG state,
                c_in: input channels,
                c_out: output channels.

            Returns:
                The block's two convolutions.
            """
            key_a, key_b = scimba.random.split(key)
            return [
                self._new_conv(dim, c_in, c_out, kernel_size, key_a, **conv_kwargs),
                self._new_conv(dim, c_out, c_out, kernel_size, key_b, **conv_kwargs),
            ]

        keys = scimba.random.split(key, 2 * levels + 2)
        self.encoder = [
            block(keys[i], first if i == 0 else widths[i - 1], widths[i])
            for i in range(levels)
        ]
        self.bottleneck = block(
            keys[levels], widths[levels - 1] if levels else first, widths[levels]
        )
        self.decoder = [
            block(
                keys[levels + 1 + i],
                widths[i + 1] + (widths[i] if skip else 0),
                widths[i],
            )
            for i in range(levels)
        ]
        self.head = self._new_conv(
            dim, widths[0], out_channels, 1, keys[-1], **conv_kwargs
        )

    def _new_conv(
        self,
        dim: int,
        c_in: int,
        c_out: int,
        kernel_size: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs,
    ) -> Convolution | ModulatedConvolution:
        """Build a convolution (subclass hook)."""
        raise NotImplementedError

    def _apply_conv(
        self,
        conv: Convolution | ModulatedConvolution,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply a convolution (subclass hook)."""
        raise NotImplementedError

    def _block(
        self, convs: list, x: NDARRAY_TYPE, mu: NDARRAY_TYPE | None
    ) -> NDARRAY_TYPE:
        # Two convolutions, each followed by the activation.
        for conv in convs:
            x = self.activation(self._apply_conv(conv, x, mu))
        return x

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Apply the U-Net to one sample."""
        expected = tuple(self.grid_data.grid_refinement)
        if u.shape[: self.dim] != expected:
            raise ValueError(
                f"the input lives on a {u.shape[: self.dim]} grid, "
                f"the declared grid is {expected}"
            )
        if self.use_coordinates:
            u = scimba.xp.concatenate([u, self.grid_data.grid], axis=-1)

        skips = []
        for convs in self.encoder:
            u = self._block(convs, u, mu)
            skips.append(u)
            u = self.pool(u)

        u = self._block(self.bottleneck, u, mu)

        for level in reversed(range(self.levels)):
            u = _upsample(u, self.dim)
            if self.skip:
                u = scimba.xp.concatenate([u, skips[level]], axis=-1)
            u = self._block(self.decoder[level], u, mu)

        return self._apply_conv(self.head, u, mu)


class UNet(_AbstractUNet):
    """U-Net with fixed kernels.

    Args:
        *args: see :class:`_AbstractUNet`,
        **kwargs: see :class:`_AbstractUNet`.
    """

    def _new_conv(
        self,
        dim: int,
        c_in: int,
        c_out: int,
        kernel_size: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs,
    ) -> Convolution | ModulatedConvolution:
        """A plain convolution."""
        return Convolution(dim, c_in, c_out, kernel_size, key, **kwargs)

    def _apply_conv(
        self,
        conv: Convolution | ModulatedConvolution,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply the convolution; ``mu`` is unused."""
        del mu
        return conv(x)


class UNetModulated(_AbstractUNet):
    """U-Net whose kernels are all ``K(mu) = W . phi(mu)`` (``ModulatedConvolution``).

    Args:
        *args: see :class:`_AbstractUNet`,
        **kwargs: see :class:`_AbstractUNet`; must contain ``param_size``.
    """

    def _new_conv(
        self,
        dim: int,
        c_in: int,
        c_out: int,
        kernel_size: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs,
    ) -> Convolution | ModulatedConvolution:
        """A modulated convolution."""
        return ModulatedConvolution(dim, c_in, c_out, kernel_size, key=key, **kwargs)

    def _apply_conv(
        self,
        conv: Convolution | ModulatedConvolution,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply the convolution, modulated by ``mu``."""
        return conv(x, mu)
