"""A convolutional autoencoder as a feature manifold (phase M3).

``decode(z) = free * phi(z)`` with ``phi`` a :class:`ConvDecoder`: a dense stem
onto a coarse grid, then transposed convolutions up to the node grid of the
space, cropped to it. The encoder is the strided mirror, ``u -> z``. The DOFs
of the space and the grid are related by
:class:`~scimba_jax.ode_approx.grid_state_field.GridStateField`
(the reshape of the neural operators), after :func:`grid_layout` checked that
the DOFs are a tensor node grid.

A decoded DOF depends on a small *receptive field* of the coarse grid, so
:meth:`ConvDecoder.at` evaluates the sampled DOFs of the hyper-reduction from
the stem rows and the transposed-convolution taps that reach them: the cost
depends on the number of samples and the depth, not on ``N``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.transfer.tensor import (
    _check_nodal_grid,
    _lagrange_order,
    _n_cells,
)
from scimba_jax.neural_operator.layers.grid_based.convolution import (
    Convolution,
    TransposedConvolution,
)
from scimba_jax.neural_operator.layers.grid_based.padding import Cropping
from scimba_jax.nonlinear_approximation.networks.activations import (
    activation_function,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.ode_approx.grid_state_field import GridStateField
from scimba_jax.rom.manifold.base import FeatureManifold
from scimba_jax.rom.manifold.networks import NetworkFeatures
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "CoefficientConvDecoder",
    "CoefficientConvEncoder",
    "ConvDecoder",
    "ConvEncoder",
    "conv_autoencoder",
    "grid_layout",
]


def grid_layout(space: Any) -> tuple[tuple[int, ...], int]:
    """The node grid a tensor Lagrange space's DOFs make, and its channels.

    Args:
        space: A ``VariablesFE`` on a Cartesian mesh.

    Returns:
        ``(grid_shape, channels)``: the DOFs ``(N,)`` reshape to
        ``(*grid_shape, channels)`` (the variables are the channels).
    """
    dim = int(space.mesh.dim)
    order = _lagrange_order(space, dim)
    shape = tuple(n * order + 1 for n in _n_cells(space.mesh, dim))
    _check_nodal_grid(space, shape, "this")
    return shape, int(space.dofsl.shape[-1])


def _coarse_shape(
    grid_shape: Sequence[int], kernel: int, stride: int, levels: int
) -> tuple[int, ...]:
    """The smallest coarse grid whose ``levels`` up-samplings cover ``grid_shape``."""
    out = []
    for n in grid_shape:
        c = 1
        while True:
            m = c
            for _ in range(levels):
                m = (m - 1) * stride + kernel
            if m >= n:
                break
            c += 1
        out.append(c)
    return tuple(out)


class ConvDecoder(ScimbaPytree):
    """``z -> `` a field on a node grid: dense stem, transposed convolutions, crop.

    Args:
        grid_shape: The node grid, e.g. ``(201,)`` or ``(33, 33)``.
        channels: Channels of the field (the variables of the space).
        r: Size of the latent ``z``.
        key: A PRNG state.
        levels: Number of transposed convolutions (up-samplings).
        base_channels: Channels at the finest hidden level, doubled per level
            towards the coarse grid.
        kernel_size: Kernel of the transposed convolutions.
        stride: Their stride.
        activation: Name of the activation between layers (none on the output).

    Raises:
        ValueError: On ``levels < 1`` or a kernel smaller than the stride.
    """

    def __init__(
        self,
        grid_shape: Sequence[int],
        channels: int,
        r: int,
        key: Any,
        levels: int = 2,
        base_channels: int = 8,
        kernel_size: int = 4,
        stride: int = 2,
        activation: str = "gelu",
    ):
        if levels < 1:
            raise ValueError("levels must be at least 1")
        if kernel_size < stride:
            raise ValueError("kernel_size < stride leaves holes in the output")
        dim = len(grid_shape)
        self.grid = GridStateField(None, grid_shape, channels)
        self.coarse_shape = _coarse_shape(grid_shape, kernel_size, stride, levels)
        widths = [base_channels * 2 ** (levels - j) for j in range(levels)]
        self.widths = tuple(widths)
        keys = scimba.random.split(key, levels + 1)
        self.stem = Linear(r, math.prod(self.coarse_shape) * widths[0], key=keys[0])
        outs = [*widths[1:], channels]
        self.layers = tuple(
            TransposedConvolution(
                dim, widths[j], outs[j], kernel_size, keys[1 + j], stride=stride
            )
            for j in range(levels)
        )
        full = self.coarse_shape
        for layer in self.layers:
            full = layer.output_shape(full)
        excess = [f - n for f, n in zip(full, grid_shape)]
        self.crop_before = tuple(e // 2 for e in excess)
        self.crop = Cropping(dim, [(e // 2, e - e // 2) for e in excess])
        self.activation = activation_function(activation)

    @property
    def n_out(self) -> int:
        """The size of the decoded field, ``N``.

        Returns:
            ``prod(grid_shape) * channels``.
        """
        return self.grid.dim

    def __call__(self, z: Any) -> Any:
        """The decoded field.

        Args:
            z: ``(r,)``.

        Returns:
            ``(N,)``.
        """
        h = self.activation(self.stem(z)).reshape(*self.coarse_shape, self.widths[0])
        for layer in self.layers[:-1]:
            h = self.activation(layer(h))
        return self.grid.to_flat(self.crop(self.layers[-1](h)))

    def at(self, z: Any, index: Any) -> Any:
        """The entries ``index`` of the decoded field, from their receptive field.

        Walks back from the sampled output points through the taps of each
        transposed convolution (static tables), then forward on those points
        only: the stem rows of the coarse points reached, and ``K`` taps per
        point at each level.

        Args:
            z: ``(r,)``.
            index: ``(q,)`` NumPy integer flat DOFs (static).

        Returns:
            ``(q,)``, equal to ``self(z)[index]``.
        """
        index = np.asarray(index).reshape(-1)
        channels = self.grid.channels
        node, channel = index // channels, index % channels
        pos = np.stack(np.unravel_index(node, self.grid.grid_shape), axis=-1)
        pos = pos + np.asarray(self.crop_before)
        # Backward: the output points of every layer, the taps of each.
        shapes = [self.coarse_shape]
        for layer in self.layers:
            shapes.append(layer.output_shape(shapes[-1]))
        wanted, flat = np.unique(
            np.ravel_multi_index(tuple(pos.T), shapes[-1]), return_inverse=True
        )
        final = flat.reshape(-1)
        points = np.stack(np.unravel_index(wanted, shapes[-1]), axis=-1)
        tables = []
        for layer, shape in zip(reversed(self.layers), reversed(shapes[:-1])):
            table, offsets = layer.source_table(shape, points)
            sources, inverse = np.unique(table[table >= 0], return_inverse=True)
            local = np.full(table.shape, -1)
            local[table >= 0] = inverse
            tables.append((local, offsets))
            points = np.stack(np.unravel_index(sources, shape), axis=-1)
        # Forward on those points: the stem rows, then the taps.
        rows = (sources[:, None] * self.widths[0] + np.arange(self.widths[0])).ravel()
        h = self.stem.weight[rows] @ z
        if self.stem.bias is not None:
            h = h + self.stem.bias[rows]
        h = self.activation(h).reshape(len(sources), self.widths[0])
        for j, (local, offsets) in enumerate(reversed(tables)):
            h = self.layers[j].apply_at(h, local, offsets)
            if j < len(self.layers) - 1:
                h = self.activation(h)
        return h[final, channel]


class ConvEncoder(ScimbaPytree):
    """``u -> z``: strided convolutions on the node grid, then a dense readout.

    Args:
        grid_shape: The node grid.
        channels: Channels of the field.
        r: Size of the latent ``z``.
        key: A PRNG state.
        levels: Number of strided convolutions (halvings).
        base_channels: Channels after the first one, doubled per level.
        kernel_size: Kernel of the convolutions.
        stride: Their stride.
        activation: Name of the activation between layers.
    """

    def __init__(
        self,
        grid_shape: Sequence[int],
        channels: int,
        r: int,
        key: Any,
        levels: int = 2,
        base_channels: int = 8,
        kernel_size: int = 4,
        stride: int = 2,
        activation: str = "gelu",
    ):
        dim = len(grid_shape)
        self.grid = GridStateField(None, grid_shape, channels)
        widths = [channels] + [base_channels * 2**j for j in range(levels)]
        keys = scimba.random.split(key, levels + 1)
        self.layers = tuple(
            Convolution(
                dim, widths[j], widths[j + 1], kernel_size, keys[j], stride=stride
            )
            for j in range(levels)
        )
        shape = tuple(grid_shape)
        for _ in range(levels):
            shape = tuple(-(-n // stride) for n in shape)  # SAME padding
        self.readout = Linear(math.prod(shape) * widths[-1], r, key=keys[-1])
        self.activation = activation_function(activation)

    def __call__(self, u: Any) -> Any:
        """The latent code.

        Args:
            u: ``(N,)``.

        Returns:
            ``(r,)``.
        """
        h = self.grid.to_grid(u)
        for layer in self.layers:
            h = self.activation(layer(h))
        return self.readout(h.reshape(-1))


class CoefficientConvDecoder(ConvDecoder):
    """A 1D convolutional decoder of the ``p`` POD coefficients (Romor et al.).

    ``phi~ : R^r -> R^p`` treats the coefficients as a signal on a grid of
    ``p`` points (one channel): ``FeatureManifold(phi=NetworkFeatures(
    CoefficientConvDecoder(p, r, key), n_in=r), modes=POD, r=r)`` is the decoder
    ``(W U) phi~(z)`` of Romor, Stabile and Rozza (JCP 524, 2025), the scaling
    ``W`` inside the POD's inner product
    (:meth:`~scimba_jax.rom.inner_product.InnerProduct.field_scaled`). With
    modes, ``decode_at`` reads the rows of ``B``: :meth:`at` is not needed.

    Args:
        p: Number of POD coefficients (the grid size).
        r: Size of the latent ``z``.
        key: A PRNG state.
        **conv_options: ``levels``, ``base_channels``, ``kernel_size``,
            ``stride``, ``activation`` of :class:`ConvDecoder`.
    """

    def __init__(self, p: int, r: int, key: Any, **conv_options: Any):
        super().__init__((int(p),), 1, r, key, **conv_options)


class CoefficientConvEncoder(ConvEncoder):
    """The strided 1D encoder of the ``p`` POD coefficients ``Phi^T X u``.

    The ``encoder=`` of a ``FeatureManifold`` with modes reads the coefficients
    ``Phi^T X u`` (``p`` entries), here a one-channel signal on ``p`` points.

    Args:
        p: Number of POD coefficients.
        r: Size of the latent ``z``.
        key: A PRNG state.
        **conv_options: ``levels``, ``base_channels``, ``kernel_size``,
            ``stride``, ``activation`` of :class:`ConvEncoder`.
    """

    def __init__(self, p: int, r: int, key: Any, **conv_options: Any):
        super().__init__((int(p),), 1, r, key, **conv_options)


def conv_autoencoder(
    space: Any,
    r: int,
    key: Any,
    *,
    levels: int = 2,
    base_channels: int = 8,
    kernel_size: int = 4,
    stride: int = 2,
    activation: str = "gelu",
    free: Any = None,
    inner_product: Any = None,
) -> FeatureManifold:
    """``FeatureManifold(ConvDecoder, modes=None)`` with a strided encoder.

    Args:
        space: A ``VariablesFE`` on a Cartesian mesh (see :func:`grid_layout`).
        r: Number of reduced unknowns.
        key: A PRNG state.
        levels: Number of up-samplings (and of strided convolutions).
        base_channels: Width of the finest hidden level.
        kernel_size: Kernel of the (transposed) convolutions.
        stride: Their stride.
        activation: Name of the activation between layers.
        free: ``(N,)``, 1 on the free DOFs (the Dirichlet DOFs decode to 0).
        inner_product: ``X`` on the DOFs; the L2 mass if None.

    Returns:
        The manifold (weights untrained: set or project them).
    """
    shape, channels = grid_layout(space)
    k_dec, k_enc = scimba.random.split(key)
    kwargs = dict(
        levels=levels,
        base_channels=base_channels,
        kernel_size=kernel_size,
        stride=stride,
        activation=activation,
    )
    return FeatureManifold(
        NetworkFeatures(ConvDecoder(shape, channels, r, k_dec, **kwargs), n_in=r),
        None,
        space=space,
        inner_product=inner_product,
        r=r,
        encoder=ConvEncoder(shape, channels, r, k_enc, **kwargs),
        free=free,
    )
