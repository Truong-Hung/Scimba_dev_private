"""Convolutions and pooling on a cartesian grid, in dimension 1, 2 or 3.

One sample, channels last ``(n_1, ..., n_dim, channels)``; the batch axis that
``lax`` needs is added and removed inside the call.
"""

import math
from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

#: Spatial axis letters for `lax` dimension numbers (N, C, I, O are reserved).
_SPATIAL_LETTERS = "WHDTUV"


def _as_tuple(value: int | Sequence[int], dim: int) -> tuple[int, ...]:
    """Repeat a scalar over the ``dim`` spatial axes."""
    if isinstance(value, int):
        return (value,) * dim
    values = tuple(value)
    if len(values) != dim:
        raise ValueError(f"expected {dim} values, got {len(values)}")
    return values


def _dimension_numbers(dim: int) -> tuple[str, str, str]:
    """Build channels-last `dimension_numbers` for `lax`."""
    if not 1 <= dim <= len(_SPATIAL_LETTERS):
        raise ValueError(f"dimension {dim} non supportee")
    spatial = _SPATIAL_LETTERS[:dim]
    return (f"N{spatial}C", f"{spatial}IO", f"N{spatial}C")


def _convolve(
    u: NDARRAY_TYPE, kernel: NDARRAY_TYPE, layer: "Convolution | ModulatedConvolution"
) -> NDARRAY_TYPE:
    """Apply a kernel to one sample, without bias."""
    batched = u[scimba.xp.newaxis]  # lax needs a batch axis
    convolved = scimba.lax.conv_general_dilated(
        batched,
        kernel,
        window_strides=layer.stride,
        padding=layer.padding,
        dimension_numbers=layer.dimension_numbers,
    )
    return convolved[0]


def _add_bias(out: NDARRAY_TYPE, bias: NDARRAY_TYPE | None) -> NDARRAY_TYPE:
    """Add the bias, if the layer has one (``use_bias=False`` stores None)."""
    return out if bias is None else out + bias


class Convolution(ScimbaPytree):
    """Convolution with a learnable kernel, in dimension 1, 2 or 3.

    Args:
        dim: spatial dimension (1, 2 or 3),
        in_channels: number of input channels,
        out_channels: number of output channels,
        kernel_size: kernel size, an int or one per axis,
        key: a PRNG state for the initialisation,
        stride: stride, an int or one per axis; default 1,
        padding: ``"SAME"``, ``"VALID"`` or a ``(before, after)`` pair per
            axis; default ``"SAME"``,
        use_bias: add a bias per output channel; default True.
    """

    weight = trainable(True)
    bias = trainable(True)

    def __init__(
        self,
        dim: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        key: KEY_TYPE,
        stride: int | Sequence[int] = 1,
        padding: str | Sequence[tuple[int, int]] = "SAME",
        use_bias: bool = True,
    ):
        self.dim = dim
        self.kernel_size = _as_tuple(kernel_size, dim)
        self.stride = _as_tuple(stride, dim)
        self.padding = padding
        self.dimension_numbers = _dimension_numbers(dim)

        # Glorot-like: scale by 1/sqrt(fan_in).
        fan_in = in_channels * math.prod(self.kernel_size)
        scale = 1.0 / math.sqrt(fan_in)
        key_weight, key_bias = scimba.random.split(key)
        self.weight = scale * scimba.random.normal(
            key_weight, (*self.kernel_size, in_channels, out_channels)
        )
        self.bias = (
            scale * scimba.random.normal(key_bias, (out_channels,))
            if use_bias
            else None
        )

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the convolution to one sample."""
        return _add_bias(_convolve(u, self.weight, self), self.bias)


class ModulatedConvolution(ScimbaPytree):
    r"""Convolution whose kernel is ``K(mu) = W . phi(mu)``.

    ``W`` is ``(*kernel_size, in_channels, out_channels, q)``, ``phi: R^p -> R^q``.

    Args:
        dim: spatial dimension (1, 2 or 3),
        in_channels: number of input channels,
        out_channels: number of output channels,
        kernel_size: kernel size, an int or one per axis,
        param_size: dimension ``p`` of the parameter ``mu``,
        key: a PRNG state for the initialisation,
        latent_size: ``q``, the number of base kernels; default 8,
        hidden_sizes: hidden widths of ``phi``; default ``(16, 16)``,
        activation: activation of ``phi``; default ``"tanh"``,
        stride: stride, an int or one per axis; default 1,
        padding: ``"SAME"``, ``"VALID"`` or a pair per axis; default
            ``"SAME"``,
        use_bias: add a bias per output channel; default True.
    """

    weight = trainable(True)
    bias = trainable(True)

    def __init__(
        self,
        dim: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        param_size: int,
        key: KEY_TYPE,
        latent_size: int = 8,
        hidden_sizes: Sequence[int] = (16, 16),
        activation: str = "tanh",
        stride: int | Sequence[int] = 1,
        padding: str | Sequence[tuple[int, int]] = "SAME",
        use_bias: bool = True,
    ):
        self.dim = dim
        self.kernel_size = _as_tuple(kernel_size, dim)
        self.stride = _as_tuple(stride, dim)
        self.padding = padding
        self.dimension_numbers = _dimension_numbers(dim)

        key_phi, key_weight, key_bias = scimba.random.split(key, 3)
        self.phi = MLP(
            in_size=param_size,
            out_size=latent_size,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key_phi,
        )
        # Sum of q terms: scale by 1/sqrt(fan_in * q).
        fan_in = in_channels * math.prod(self.kernel_size)
        scale = 1.0 / math.sqrt(fan_in * latent_size)
        self.weight = scale * scimba.random.normal(
            key_weight, (*self.kernel_size, in_channels, out_channels, latent_size)
        )
        self.bias = (
            scale * scimba.random.normal(key_bias, (out_channels,))
            if use_bias
            else None
        )

    def kernel(self, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The effective kernel for this parameter.

        Args:
            mu: the parameter, ``(p,)``.

        Returns:
            ``W . phi(mu)``, ``(*kernel_size, in_channels, out_channels)``.
        """
        return scimba.xp.tensordot(self.weight, self.phi(mu), axes=([-1], [0]))

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the convolution to one sample, for a given parameter."""
        return _add_bias(_convolve(u, self.kernel(mu), self), self.bias)


class MaxPooling(ScimbaPytree):
    """Max pooling on the spatial axes, channels unchanged.

    Args:
        dim: spatial dimension (1, 2 or 3),
        window: window size, an int or one per axis,
        stride: stride; default the window size (disjoint windows),
        padding: ``"VALID"`` or ``"SAME"``; default ``"VALID"``.
    """

    def __init__(
        self,
        dim: int,
        window: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: str = "VALID",
    ):
        self.dim = dim
        self.window = _as_tuple(window, dim)
        self.stride = self.window if stride is None else _as_tuple(stride, dim)
        self.padding = padding

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Reduce one sample by the maximum over each window."""
        # Window 1 on the channel axis: reduce in space only.
        return scimba.lax.reduce_window(
            u,
            -scimba.xp.inf,
            scimba.lax.max,
            (*self.window, 1),
            (*self.stride, 1),
            self.padding,
        )


class MeanPooling(ScimbaPytree):
    """Mean pooling on the spatial axes, divided by the points actually covered.

    Args:
        dim: spatial dimension (1, 2 or 3),
        window: window size, an int or one per axis,
        stride: stride; default the window size (disjoint windows),
        padding: ``"VALID"`` or ``"SAME"``; default ``"VALID"``.
    """

    def __init__(
        self,
        dim: int,
        window: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: str = "VALID",
    ):
        self.dim = dim
        self.window = _as_tuple(window, dim)
        self.stride = self.window if stride is None else _as_tuple(stride, dim)
        self.padding = padding

    def _sum_over_windows(self, values: NDARRAY_TYPE) -> NDARRAY_TYPE:
        # Sum over each window (of the values, and of ones).
        return scimba.lax.reduce_window(
            values,
            0.0,
            scimba.lax.add,
            (*self.window, 1),
            (*self.stride, 1),
            self.padding,
        )

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Reduce one sample by the mean over each window."""
        total = self._sum_over_windows(u)
        count = self._sum_over_windows(scimba.xp.ones_like(u))
        return total / count


class TransposedConvolution(ScimbaPytree):
    r"""Transposed (fractionally strided) convolution, the up-sampling of a decoder.

    The scatter form, with no padding and no cropping: ``out[i * s + j] +=
    in[i] W[j]``, so an input of ``n`` points gives ``(n - 1) s + k``. Every
    output point reads a few inputs, which :meth:`source_table` lists (the
    receptive field a sampled evaluation needs, :meth:`apply_at`).

    Args:
        dim: spatial dimension (1, 2 or 3),
        in_channels: number of input channels,
        out_channels: number of output channels,
        kernel_size: kernel size, an int or one per axis,
        key: a PRNG state for the initialisation,
        stride: stride (the up-sampling factor), an int or one per axis;
            default 2,
        use_bias: add a bias per output channel; default True.
    """

    weight = trainable(True)
    bias = trainable(True)

    def __init__(
        self,
        dim: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        key: KEY_TYPE,
        stride: int | Sequence[int] = 2,
        use_bias: bool = True,
    ):
        self.dim = dim
        self.kernel_size = _as_tuple(kernel_size, dim)
        self.stride = _as_tuple(stride, dim)
        self.dimension_numbers = _dimension_numbers(dim)
        # Each output point sums about k/s inputs: scale by 1/sqrt of that fan-in.
        fan_in = in_channels * math.prod(
            max(1, -(-k // s)) for k, s in zip(self.kernel_size, self.stride)
        )
        scale = 1.0 / math.sqrt(fan_in)
        key_weight, key_bias = scimba.random.split(key)
        self.weight = scale * scimba.random.normal(
            key_weight, (*self.kernel_size, in_channels, out_channels)
        )
        self.bias = (
            scale * scimba.random.normal(key_bias, (out_channels,))
            if use_bias
            else None
        )

    def output_shape(self, in_shape: Sequence[int]) -> tuple[int, ...]:
        """The spatial shape of the output.

        Args:
            in_shape: the spatial shape of the input.

        Returns:
            ``(n - 1) s + k`` per axis.
        """
        return tuple(
            (n - 1) * s + k for n, s, k in zip(in_shape, self.stride, self.kernel_size)
        )

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the layer to one sample, ``(*shape, in) -> (*output_shape, out)``."""
        flipped = self.weight[(slice(None, None, -1),) * self.dim]
        out = scimba.lax.conv_general_dilated(
            u[scimba.xp.newaxis],
            flipped,
            window_strides=(1,) * self.dim,
            padding=[(k - 1, k - 1) for k in self.kernel_size],
            lhs_dilation=self.stride,
            dimension_numbers=self.dimension_numbers,
        )
        return _add_bias(out[0], self.bias)

    def source_table(self, in_shape: Sequence[int], out_index: Any) -> Any:
        """Which inputs each output point reads (static, NumPy).

        Args:
            in_shape: the spatial shape of the input.
            out_index: ``(q, dim)`` integer positions in the output grid.

        Returns:
            ``(positions, offsets)``: ``positions`` ``(q, K)`` flat indices in
            the input grid (``-1`` where the kernel offset reads nothing) and
            ``offsets`` ``(K,)`` the flat kernel offsets, ``K = prod(k)``.
        """
        kernel = np.stack(
            np.meshgrid(*[np.arange(k) for k in self.kernel_size], indexing="ij"),
            axis=-1,
        ).reshape(-1, self.dim)
        stride = np.asarray(self.stride)
        gap = np.asarray(out_index)[:, None, :] - kernel[None]
        source = gap // stride
        valid = (
            np.all(gap % stride == 0, axis=-1)
            & np.all(gap >= 0, axis=-1)
            & np.all(source < np.asarray(in_shape), axis=-1)
        )
        flat = np.ravel_multi_index(
            tuple(np.where(valid[..., None], source, 0).transpose(2, 0, 1)),
            tuple(in_shape),
        )
        offsets = np.ravel_multi_index(tuple(kernel.T), self.kernel_size)
        return np.where(valid, flat, -1), offsets

    def apply_at(self, values: NDARRAY_TYPE, table: Any, offsets: Any) -> NDARRAY_TYPE:
        """The layer at the output points of a :meth:`source_table`.

        Args:
            values: ``(m, in)`` the input at the points the table indexes
                (``table`` holds positions into ``values``).
            table: ``(q, K)`` positions in ``values``, ``-1`` for none.
            offsets: ``(K,)`` flat kernel offsets.

        Returns:
            ``(q, out)``.
        """
        weights = self.weight.reshape(-1, *self.weight.shape[-2:])[offsets]  # (K, i, o)
        gathered = values[np.where(table >= 0, table, 0)]  # (q, K, i)
        gathered = gathered * (table >= 0)[..., None]
        return _add_bias(scimba.xp.einsum("qki,kio->qo", gathered, weights), self.bias)
