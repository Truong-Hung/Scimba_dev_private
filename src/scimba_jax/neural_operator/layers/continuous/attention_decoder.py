r"""Attention evaluated at any point: decoders analytic in ``x``.

Each layer reads a latent field on a support (a cloud, macro-cell patches)
and returns its value at one point ``x``, through a query that is a network
of ``x``. The result is a smooth function of ``x`` (MLPs, softmax, sums), so
autodiff gives its derivatives to any order: what a physics-informed neural
operator needs to carry a PDE residual. ``mode`` is the same switch as in the
discrete layers: ``"no"`` integrates over the support with its quadrature
weights, ``"nn"`` sums with one weight per point.

- ``ContinuousCrossAttention``: ``h(x) = phi(x) + A(phi(x); v)``, the
  continuum cross attention (arXiv 2406.06486, definition 11) with the query
  ``phi(x) = MLP(x)`` and the latent field ``v`` as context.
- ``ContinuousPatchAttention``: the query is a function on the reference
  patch, ``q_x(xi) = MLP(x, xi)``; patch ``k`` scores
  ``<q_x, K v(k)>_{L^2(D')}`` and contributes ``<r_x, V v(k)>_{L^2(D')}``.
- ``ContinuousSliceAttention``: Transolver's slices and tokens on the cloud,
  deslice at ``x`` with the slice weights of ``phi(x)``.
"""

from __future__ import annotations

import math
from typing import Sequence

import scimba
from scimba_jax.neural_operator.layers.normalization import MODES
from scimba_jax.neural_operator.layers.pointcloud_based.attention_layer import (
    _MASKED,
    CloudAttention,
    PhysicsAttention,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


def _query_net(
    in_size: int,
    out_size: int,
    hidden_sizes: Sequence[int],
    activation: str,
    key: KEY_TYPE,
) -> MLP:
    """The smooth network of the point that makes the query."""
    return MLP(
        in_size=in_size,
        out_size=out_size,
        hidden_sizes=list(hidden_sizes),
        activation=activation,
        key=key,
    )


class ContinuousCrossAttention(ScimbaPytree):
    r"""``h(x) = phi(x) + A(phi(x); v)``: cross attention from a point to a cloud.

    Args:
        dim: the dimension of ``x``,
        channels: the width of ``phi(x)`` and of the output,
        context_channels: the width of the latent field,
        n_heads: the number of heads,
        key: a random state,
        mode: ``"no"`` or ``"nn"``,
        hidden_sizes: hidden widths of ``phi``,
        activation: its nonlinearity (smooth: the output is differentiated),
        chunk_size: attention by blocks (see ``CloudAttention``).
    """

    def __init__(
        self,
        dim: int,
        channels: int,
        context_channels: int,
        n_heads: int = 4,
        key: KEY_TYPE = scimba.random.key(0),
        mode: str = "no",
        hidden_sizes: Sequence[int] = (64, 64),
        activation: str = "tanh",
        chunk_size: int | None = None,
    ):
        keys = scimba.random.split(key, 2)
        self.dim = int(dim)
        self.channels = int(channels)
        self.mode = mode
        self.query_net = _query_net(dim, channels, hidden_sizes, activation, keys[0])
        self.attention = CloudAttention(
            channels,
            n_heads,
            keys[1],
            mode,
            context_channels=context_channels,
            chunk_size=chunk_size,
            # torch's fused kernel is differentiable once; a residual needs two.
            fused=False,
        )

    def __call__(
        self, latent: NDARRAY_TYPE, weights: NDARRAY_TYPE, x: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """The layer at one point.

        Args:
            latent: the latent field, ``(n_points, context_channels)``.
            weights: the quadrature weights of its cloud, ``(n_points,)``.
            x: the point, ``(dim,)``.

        Returns:
            ``(channels,)``.
        """
        query = self.query_net(x)
        out = self.attention(
            query[None, :], None, context=latent, context_weights=weights
        )
        return query + out[0]


class ContinuousPatchAttention(ScimbaPytree):
    r"""Cross attention from a point to macro-cell patches, through ``L^2(D')``.

    The patches are functions on the reference patch ``D'`` sampled at its
    nodes ``xi_n`` (:class:`MacroPatchData`). For a point ``x`` the layer
    builds two functions on ``D'``, ``q_x(xi) = Q(x, xi)`` and
    ``r_x(xi) = R(x, xi)`` (one network, two outputs), and returns

    ``h(x) = phi(x) + W sum_k p_k(x) <r_x, V v(k)>``,
    ``p_k(x) = softmax_k(<q_x, K v(k)> / sqrt(d_K))``,

    per head, the brackets being integrals on ``D'`` with the reference
    weights (``"no"``). ``"nn"`` sums over the nodes, scores over
    ``sqrt(n d_K)`` (the ViT convention, as ``PatchAttention``) and values
    averaged.

    Args:
        dim: the dimension of ``x``,
        channels: the width of the output,
        context_channels: the width of the latent field,
        n_heads: the number of heads,
        key: a random state,
        mode: ``"no"`` or ``"nn"``,
        head_channels: ``d_K`` per head; default ``channels // n_heads``,
        hidden_sizes: hidden widths of the networks of ``x``,
        activation: their nonlinearity (smooth).

    Raises:
        ValueError: an unknown mode, or ``channels`` not a multiple of
            ``n_heads`` without an explicit ``head_channels``.
    """

    def __init__(
        self,
        dim: int,
        channels: int,
        context_channels: int,
        n_heads: int = 4,
        key: KEY_TYPE = scimba.random.key(0),
        mode: str = "no",
        head_channels: int | None = None,
        hidden_sizes: Sequence[int] = (64, 64),
        activation: str = "tanh",
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if head_channels is None:
            if channels % n_heads:
                raise ValueError(
                    f"channels={channels} is not a multiple of n_heads={n_heads}."
                )
            head_channels = channels // n_heads
        keys = scimba.random.split(key, 5)
        width = n_heads * head_channels
        self.dim = int(dim)
        self.channels = int(channels)
        self.n_heads = int(n_heads)
        self.head_channels = int(head_channels)
        self.mode = mode
        self.point_net = _query_net(dim, channels, hidden_sizes, activation, keys[0])
        # The query and the value functions of x on D', from one network.
        self.reference_net = _query_net(
            dim + 2, 2 * width, hidden_sizes, activation, keys[1]
        )
        self.key_map = Linear(context_channels, width, use_bias=False, key=keys[2])
        self.value = Linear(context_channels, width, use_bias=False, key=keys[3])
        self.output = Linear(width, channels, key=keys[4])

    def __call__(
        self,
        latent: NDARRAY_TYPE,
        reference_nodes: NDARRAY_TYPE,
        reference_weights: NDARRAY_TYPE,
        x: NDARRAY_TYPE,
        patch_mask: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """The layer at one point.

        Args:
            latent: the latent field on the patches, ``(P, n, context_channels)``.
            reference_nodes: the nodes of ``D'``, ``(n, 2)``.
            reference_weights: their quadrature weights, ``(n,)``.
            x: the point, ``(dim,)``.
            patch_mask: real patches, ``(P,)``; default all.

        Returns:
            ``(channels,)``.
        """
        n_patches, n_nodes = latent.shape[:2]
        heads, d = self.n_heads, self.head_channels
        inputs = scimba.xp.concatenate(
            [scimba.xp.broadcast_to(x, (n_nodes, self.dim)), reference_nodes], axis=-1
        )
        functions = scimba.vmap(self.reference_net)(inputs).reshape(
            n_nodes, 2, heads, d
        )
        q, r = functions[:, 0], functions[:, 1]
        # The patch side does not depend on x: one (P, n d) matrix per head.
        k = self.key_map(latent).reshape(n_patches, n_nodes, heads, d)
        v = self.value(latent).reshape(n_patches, n_nodes, heads, d)
        k = scimba.xp.transpose(k, (2, 0, 1, 3)).reshape(heads, n_patches, -1)
        v = scimba.xp.transpose(v, (2, 0, 1, 3)).reshape(heads, n_patches, -1)
        if self.mode == "no":
            mu = reference_weights / scimba.xp.sum(reference_weights)
            score_mu, scale = mu, 1.0 / math.sqrt(d)
            value_mu = mu
        else:
            score_mu = scimba.xp.ones_like(reference_weights)
            scale = 1.0 / math.sqrt(n_nodes * d)
            value_mu = score_mu / n_nodes
        # One matrix-vector product per head, the vector depending on x (see
        # NOTES.md: a contraction sharing the head index materialises the patch
        # side once per point under torch's vmap).
        q = scimba.xp.transpose(score_mu[:, None, None] * q, (1, 0, 2)).reshape(
            heads, -1
        )
        logits = scale * scimba.xp.stack([k[i] @ q[i] for i in range(heads)])
        if patch_mask is not None:
            logits = scimba.xp.where(patch_mask[None, :], logits, _MASKED)
        p = scimba.nn.softmax(logits, axis=-1)
        # sum_k p_hk <r_h, V v(k)_h> = <r_h, sum_k p_hk V v(k)_h>
        mixed = scimba.xp.stack([p[i] @ v[i] for i in range(heads)])
        mixed = mixed.reshape(heads, n_nodes, d)
        out = scimba.xp.einsum("n,nhd,hnd->hd", value_mu, r, mixed).reshape(heads * d)
        return self.point_net(x) + self.output(out)


class ContinuousSliceAttention(ScimbaPytree):
    r"""Transolver's physics attention, deslice at a point.

    The slices, their tokens and the attention among the tokens are those of
    :class:`PhysicsAttention` on the cloud; the point ``x`` gets the slice
    weights of ``phi(x) = MLP(x)``, ``w(x) = softmax(W_s phi(x) / tau)``, and
    ``h(x) = phi(x) + sum_m w_m(x) z'_m``.

    Args:
        dim: the dimension of ``x``,
        channels: the width of the latent field and of the output,
        n_heads: the number of heads,
        n_slices: slices per head,
        key: a random state,
        mode: ``"no"`` or ``"nn"``,
        hidden_sizes: hidden widths of ``phi``,
        activation: its nonlinearity (smooth).
    """

    def __init__(
        self,
        dim: int,
        channels: int,
        n_heads: int = 4,
        n_slices: int = 32,
        key: KEY_TYPE = scimba.random.key(0),
        mode: str = "no",
        hidden_sizes: Sequence[int] = (64, 64),
        activation: str = "tanh",
    ):
        keys = scimba.random.split(key, 2)
        self.dim = int(dim)
        self.channels = int(channels)
        self.mode = mode
        self.query_net = _query_net(dim, channels, hidden_sizes, activation, keys[0])
        self.attention = PhysicsAttention(channels, n_heads, n_slices, keys[1], mode)

    def __call__(
        self, latent: NDARRAY_TYPE, weights: NDARRAY_TYPE, x: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """The layer at one point.

        Args:
            latent: the latent field, ``(n_points, channels)``.
            weights: the quadrature weights of its cloud, ``(n_points,)``.
            x: the point, ``(dim,)``.

        Returns:
            ``(channels,)``.
        """
        query = self.query_net(x)
        return query + self.attention(latent, weights, query=query[None, :])[0]


__all__ = [
    "ContinuousCrossAttention",
    "ContinuousPatchAttention",
    "ContinuousSliceAttention",
]
