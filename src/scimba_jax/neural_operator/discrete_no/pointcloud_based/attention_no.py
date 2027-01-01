r"""Attention-based neural operators on a point cloud or on macro-cell patches.

- ``TransformerNeuralOperator``: the transformer neural operator of Calvello,
  Kovachki, Levine and Stuart (arXiv 2406.06486, sec. 4.2): pointwise lifting
  of ``(u(x), x)``, encoder layers ``v <- v + A(v)``, norm,
  ``v <- v + F_NN(v)``, norm (eq. 10 with ``W_1 = W_2 = I``), pointwise
  projection. With ``query_points``, a cross-attention decoder reads the
  encoded field at other points.
- ``PatchTransformerNeuralOperator``: the same encoder with the continuum
  patched attention (sec. 4.3, the ViT neural operator with pointwise
  lifting); the patches are the macro-cells of a scimba macro-mesh.
- ``Transolver``: Wu, Luo, Wang, Wang and Long (arXiv 2402.02366, eq. 6):
  ``x <- x + PhysicsAttn(LN(x))``, ``x <- x + FFN(LN(x))``.

Each takes ``mode``: ``"no"`` integrates every attention and every
normalisation with the quadrature weights of the support, ``"nn"`` sums with
one weight per point. ``norm`` picks the normalisation: ``"layer"`` (over the
channels, eq. 16), ``"instance"`` (over the domain, weighted by ``mode``) or
``None``.
"""

from __future__ import annotations

from typing import Callable

import scimba
from scimba_jax.neural_operator.data_for_no.macro_patch_data import MacroPatchData
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.layers.channel_mlp import ChannelMLP
from scimba_jax.neural_operator.layers.normalization import build_norm
from scimba_jax.neural_operator.layers.pointcloud_based.attention_layer import (
    CloudAttention,
    PatchAttention,
    PhysicsAttention,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class _EncoderLayer(ScimbaPytree):
    """An attention, a feed-forward network and two normalisations.

    Post-norm (``v <- N1(v + A(v))``, ``v <- N2(v + F(v))``) as the transformer
    neural operator, or pre-norm (``v <- v + A(N1(v))``,
    ``v <- v + F(N2(v))``) as Transolver.

    Args:
        attention: the attention layer,
        channels: the width,
        key: a random state,
        norm: ``None``, ``"layer"`` or ``"instance"``,
        mode: ``"nn"`` or ``"no"``, for the instance normalisation,
        ffn_hidden: hidden width of the feed-forward network,
        activation: its nonlinearity,
        pre_norm: normalise before each residual branch.
    """

    def __init__(
        self,
        attention: ScimbaPytree,
        channels: int,
        key: KEY_TYPE,
        norm: str | None,
        mode: str,
        ffn_hidden: int,
        activation: str,
        pre_norm: bool,
    ):
        self.attention = attention
        self.ffn = ChannelMLP(
            channels, channels, key, hidden_sizes=[ffn_hidden], activation=activation
        )
        self.norm_attention = build_norm(norm, channels, mode)
        self.norm_ffn = build_norm(norm, channels, mode)
        self.pre_norm = bool(pre_norm)

    @staticmethod
    def _apply(norm, v, weights):
        return v if norm is None else norm(v, weights)

    def __call__(
        self,
        v: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
        attend: Callable[[NDARRAY_TYPE], NDARRAY_TYPE],
    ) -> NDARRAY_TYPE:
        """Apply the layer; ``attend`` calls the attention on its support."""
        if self.pre_norm:
            v = v + attend(self._apply(self.norm_attention, v, weights))
            return v + self.ffn(self._apply(self.norm_ffn, v, weights))
        v = self._apply(self.norm_attention, v + attend(v), weights)
        return self._apply(self.norm_ffn, v + self.ffn(v), weights)


def _concat(u: NDARRAY_TYPE, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
    return scimba.xp.concatenate([u, x], axis=-1)


class PositionEncoding(ScimbaPytree):
    r"""``x -> [x_hat, sin(2 pi B x_hat), cos(2 pi B x_hat)]``, ``x_hat`` centred.

    ``x_hat = (x - c) / s`` with ``c, s`` the mean and standard deviation of
    the training points per direction: one affine map, applied unchanged to
    any other discretisation. ``B`` is a fixed Gaussian matrix of
    ``n_fourier`` rows (none by default). Nothing here is trained.

    Args:
        points: the training points, ``(..., dim)``.
        n_fourier: the number of Fourier frequencies.
        fourier_scale: the standard deviation of ``B``.
        key: a random state for ``B``.
    """

    def __init__(
        self,
        points: NDARRAY_TYPE,
        n_fourier: int = 0,
        fourier_scale: float = 1.0,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        flat = scimba.xp.asarray(points).reshape(-1, points.shape[-1])
        self.dim = int(flat.shape[1])
        self.center = scimba.xp.mean(flat, axis=0)
        self.scale = scimba.xp.std(flat, axis=0)
        self.n_fourier = int(n_fourier)
        self.frequencies = fourier_scale * scimba.random.normal(
            key, (self.n_fourier, self.dim)
        )

    @property
    def size(self) -> int:
        """The number of encoded features."""
        return self.dim + 2 * self.n_fourier

    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Encode points ``(..., dim)`` into ``(..., size)``."""
        x_hat = (x - self.center) / self.scale
        if not self.n_fourier:
            return x_hat
        phase = 2.0 * scimba.xp.pi * x_hat @ self.frequencies.T
        return scimba.xp.concatenate(
            [x_hat, scimba.xp.sin(phase), scimba.xp.cos(phase)], axis=-1
        )


class TransformerNeuralOperator(AbstractNeuralOperator):
    """Transformer neural operator with continuum self attention on a cloud.

    Args:
        points: the cloud, ``(n_points, dim)``.
        weights: its quadrature weights, ``(n_points,)``, zero on padding.
        in_channels: channels of the input field.
        out_channels: channels of the output field.
        d_model: the width of the encoder.
        n_layers: the number of encoder layers.
        n_heads: the number of attention heads.
        mode: ``"no"`` or ``"nn"``.
        norm: ``"layer"``, ``"instance"`` or ``None``.
        ffn_hidden: hidden width of the feed-forward networks; default
            ``2 * d_model``.
        activation: their nonlinearity.
        n_fourier: Fourier features of the position (see
            :class:`PositionEncoding`); 0 keeps the centred coordinates alone.
        fourier_scale: the standard deviation of their frequencies.
        decoder: add a cross-attention decoder, so that the output can be
            read at other points (``query_points``).
        chunk_size: attention by blocks of this size (memory ``N chunk_size``
            instead of ``N^2``); ``None`` uses the backend's fused attention.
        key: a random state.
    """

    def __init__(
        self,
        points: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
        in_channels: int,
        out_channels: int,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        mode: str = "no",
        norm: str | None = "layer",
        ffn_hidden: int | None = None,
        activation: str = "gelu",
        n_fourier: int = 0,
        fourier_scale: float = 1.0,
        decoder: bool = False,
        chunk_size: int | None = None,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        self.points = scimba.xp.asarray(points)
        self.weights = scimba.xp.asarray(weights)
        ffn_hidden = 2 * d_model if ffn_hidden is None else int(ffn_hidden)
        keys = scimba.random.split(key, 2 * n_layers + 6)
        self.mode = mode
        self.position = PositionEncoding(
            self.points, n_fourier, fourier_scale, keys[-5]
        )
        self.lift = ChannelMLP(
            in_channels + self.position.size, d_model, keys[0], n_layers=1
        )
        self.layers = tuple(
            _EncoderLayer(
                CloudAttention(
                    d_model, n_heads, keys[1 + 2 * i], mode, chunk_size=chunk_size
                ),
                d_model,
                keys[2 + 2 * i],
                norm,
                mode,
                ffn_hidden,
                activation,
                pre_norm=False,
            )
            for i in range(n_layers)
        )
        if decoder:
            self.query_lift = ChannelMLP(
                self.position.size, d_model, keys[-4], n_layers=1
            )
            self.decoder = _EncoderLayer(
                CloudAttention(d_model, n_heads, keys[-3], mode, chunk_size=chunk_size),
                d_model,
                keys[-2],
                norm if norm != "instance" else "layer",
                mode,
                ffn_hidden,
                activation,
                pre_norm=False,
            )
        else:
            self.query_lift = None
            self.decoder = None
        self.project = ChannelMLP(d_model, out_channels, keys[-1], n_layers=1)

    def __call__(
        self,
        u: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None = None,
        points: NDARRAY_TYPE | None = None,
        weights: NDARRAY_TYPE | None = None,
        query_points: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Apply the operator to one sample.

        Args:
            u: the input field, ``(n_points, in_channels)``.
            mu: unused.
            points: another cloud than the stored one, ``(n_points, dim)``.
            weights: its quadrature weights.
            query_points: where to read the output (needs ``decoder``);
                default the input cloud.

        Returns:
            ``(n_points, out_channels)``, or ``(n_query, out_channels)``.

        Raises:
            ValueError: ``query_points`` without a decoder.
        """
        points = self.points if points is None else points
        weights = self.weights if weights is None else weights
        v = self.lift(_concat(u, self.position(points)))
        for layer in self.layers:
            v = layer(v, weights, lambda h, layer=layer: layer.attention(h, weights))
        if query_points is not None:
            if self.decoder is None:
                raise ValueError("query_points needs a model built with decoder=True.")
            q = self.query_lift(self.position(query_points))
            # The query cloud carries no weights: the decoder's norm is "layer".
            v = self.decoder(
                q,
                None,
                lambda h: self.decoder.attention(
                    h, None, context=v, context_weights=weights
                ),
            )
        return self.project(v)


class PatchTransformerNeuralOperator(AbstractNeuralOperator):
    """Transformer neural operator with continuum patched attention.

    The input is ``(P, n, in_channels)``: the field at the ``n`` nodes of each
    of the ``P`` macro-cells (:class:`MacroPatchData`).

    Args:
        patches: the patches.
        in_channels: channels of the input field.
        out_channels: channels of the output field.
        d_model: the width of the encoder.
        n_layers: the number of encoder layers.
        n_heads: the number of attention heads.
        mode: ``"no"`` or ``"nn"``.
        norm: ``"layer"``, ``"instance"`` or ``None``.
        ffn_hidden: hidden width of the feed-forward networks; default
            ``2 * d_model``.
        activation: their nonlinearity.
        n_fourier: Fourier features of the position (see
            :class:`PositionEncoding`); 0 keeps the centred coordinates alone.
        fourier_scale: the standard deviation of their frequencies.
        key: a random state.
    """

    def __init__(
        self,
        patches: MacroPatchData,
        in_channels: int,
        out_channels: int,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        mode: str = "no",
        norm: str | None = "layer",
        ffn_hidden: int | None = None,
        activation: str = "gelu",
        n_fourier: int = 0,
        fourier_scale: float = 1.0,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        self.patches = patches
        ffn_hidden = 2 * d_model if ffn_hidden is None else int(ffn_hidden)
        keys = scimba.random.split(key, 2 * n_layers + 3)
        self.mode = mode
        self.position = PositionEncoding(
            patches.points, n_fourier, fourier_scale, keys[-2]
        )
        self.lift = ChannelMLP(
            in_channels + self.position.size, d_model, keys[0], n_layers=1
        )
        self.layers = tuple(
            _EncoderLayer(
                PatchAttention(d_model, n_heads, keys[1 + 2 * i], mode),
                d_model,
                keys[2 + 2 * i],
                norm,
                mode,
                ffn_hidden,
                activation,
                pre_norm=False,
            )
            for i in range(n_layers)
        )
        self.project = ChannelMLP(d_model, out_channels, keys[-1], n_layers=1)

    def __call__(
        self,
        u: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None = None,
        patches: MacroPatchData | None = None,
    ) -> NDARRAY_TYPE:
        """Apply the operator to one sample.

        Args:
            u: the input field, ``(P, n, in_channels)``.
            mu: unused.
            patches: other patches than the stored ones (another number of
                nodes per patch, another macro-mesh).

        Returns:
            ``(P, n, out_channels)``.
        """
        patches = self.patches if patches is None else patches
        v = self.lift(_concat(u, self.position(patches.points)))
        for layer in self.layers:
            v = layer(
                v,
                patches.weights,
                lambda h, layer=layer: layer.attention(
                    h, patches.reference_weights, patches.patch_mask
                ),
            )
        return self.project(v)


class Transolver(AbstractNeuralOperator):
    """Transolver with physics attention on a cloud.

    Args:
        points: the cloud, ``(n_points, dim)``.
        weights: its quadrature weights, ``(n_points,)``, zero on padding.
        in_channels: channels of the input field.
        out_channels: channels of the output field.
        d_model: the width.
        n_layers: the number of layers.
        n_heads: the number of heads.
        n_slices: slices per head.
        mode: ``"no"`` or ``"nn"``.
        norm: ``"layer"``, ``"instance"`` or ``None``.
        ffn_hidden: hidden width of the feed-forward networks; default
            ``2 * d_model``.
        activation: their nonlinearity.
        n_fourier: Fourier features of the position (see
            :class:`PositionEncoding`); 0 keeps the centred coordinates alone.
        fourier_scale: the standard deviation of their frequencies.
        key: a random state.
    """

    def __init__(
        self,
        points: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
        in_channels: int,
        out_channels: int,
        d_model: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        n_slices: int = 32,
        mode: str = "no",
        norm: str | None = "layer",
        ffn_hidden: int | None = None,
        activation: str = "gelu",
        n_fourier: int = 0,
        fourier_scale: float = 1.0,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        self.points = scimba.xp.asarray(points)
        self.weights = scimba.xp.asarray(weights)
        ffn_hidden = 2 * d_model if ffn_hidden is None else int(ffn_hidden)
        keys = scimba.random.split(key, 2 * n_layers + 3)
        self.mode = mode
        self.position = PositionEncoding(
            self.points, n_fourier, fourier_scale, keys[-2]
        )
        self.lift = ChannelMLP(
            in_channels + self.position.size,
            d_model,
            keys[0],
            hidden_sizes=[2 * d_model],
        )
        self.layers = tuple(
            _EncoderLayer(
                PhysicsAttention(d_model, n_heads, n_slices, keys[1 + 2 * i], mode),
                d_model,
                keys[2 + 2 * i],
                norm,
                mode,
                ffn_hidden,
                activation,
                pre_norm=True,
            )
            for i in range(n_layers)
        )
        self.final_norm = build_norm(norm, d_model, mode)
        self.project = ChannelMLP(d_model, out_channels, keys[-1], n_layers=1)

    def __call__(
        self,
        u: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None = None,
        points: NDARRAY_TYPE | None = None,
        weights: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Apply the operator to one sample.

        Args:
            u: the input field, ``(n_points, in_channels)``.
            mu: unused.
            points: another cloud than the stored one, ``(n_points, dim)``.
            weights: its quadrature weights.

        Returns:
            ``(n_points, out_channels)``.
        """
        points = self.points if points is None else points
        weights = self.weights if weights is None else weights
        v = self.lift(_concat(u, self.position(points)))
        for layer in self.layers:
            v = layer(v, weights, lambda h, layer=layer: layer.attention(h, weights))
        if self.final_norm is not None:
            v = self.final_norm(v, weights)
        return self.project(v)


__all__ = [
    "PatchTransformerNeuralOperator",
    "PositionEncoding",
    "TransformerNeuralOperator",
    "Transolver",
]
