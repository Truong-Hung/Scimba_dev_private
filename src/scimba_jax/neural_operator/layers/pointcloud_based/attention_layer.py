r"""Attention layers on a point cloud, written as integral operators.

Three layers, each with a ``mode``: ``"no"`` integrates with the support's
quadrature weights, ``"nn"`` sums with one weight per real point (the
discrete layer of the original papers).

- ``CloudAttention``: continuum self and cross attention (Calvello, Kovachki,
  Levine and Stuart, arXiv 2406.06486, definitions 5 and 11),
  ``A(u)(x) = int exp(<Q u(x), K v(y)>) V v(y) dy / int exp(<Q u(x), K v(s)>) ds``.
- ``PatchAttention``: continuum patched attention (same paper, definitions 14
  and 18). The patches are images of one reference patch ``D'`` (the
  macro-cells of a scimba macro-mesh), sampled at the same reference nodes;
  the score between two patches is the ``L^2(D')`` inner product.
- ``PhysicsAttention``: the physics attention of Transolver (Wu, Luo, Wang,
  Wang and Long, arXiv 2402.02366, eqs. 1 to 4): slice weights, slice tokens
  by weighted average, attention among tokens, deslice.

Fields are channels last: ``(n_points, channels)`` for a cloud,
``(n_patches, n_nodes, channels)`` for patches. Padded points have weight
zero and are never attended to.
"""

from __future__ import annotations

import math

import scimba
from scimba_jax.neural_operator.layers.normalization import MODES, measure
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

# Logit of a zero weight: exp of it is exactly zero in float32 and float64.
_MASKED = -1e30


def _log_measure(mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``log mu``, with a large negative value where ``mu`` is zero."""
    positive = mu > 0
    return scimba.xp.where(
        positive, scimba.xp.log(scimba.xp.where(positive, mu, 1.0)), _MASKED
    )


def weighted_softmax_attention(
    q: NDARRAY_TYPE, k: NDARRAY_TYPE, v: NDARRAY_TYPE, mu: NDARRAY_TYPE
) -> NDARRAY_TYPE:
    r"""``sum_j mu_j e^{s_ij} v_j / sum_j mu_j e^{s_ij}``, ``s_ij = q_i.k_j / sqrt(d)``.

    The quadrature of the continuum softmax: the weights enter as
    ``log mu_j`` added to the logits, which is the ``bias`` of
    ``scimba.nn.dot_product_attention`` (fused kernels on torch).

    Args:
        q: queries, ``(n_q, heads, d)``.
        k: keys, ``(n_k, heads, d)``.
        v: values, ``(n_k, heads, d_v)``.
        mu: weights of the keys, ``(n_k,)``.

    Returns:
        ``(n_q, heads, d_v)``.
    """
    return scimba.nn.dot_product_attention(
        q,
        k,
        v,
        bias=_log_measure(mu)[None, None, :],
        scale=1.0 / math.sqrt(q.shape[-1]),
    )


def einsum_softmax_attention(
    q: NDARRAY_TYPE, k: NDARRAY_TYPE, v: NDARRAY_TYPE, mu: NDARRAY_TYPE
) -> NDARRAY_TYPE:
    """:func:`weighted_softmax_attention` with ``einsum``, differentiable at any order.

    Args:
        q: queries, ``(n_q, heads, d)``.
        k: keys, ``(n_k, heads, d)``.
        v: values, ``(n_k, heads, d_v)``.
        mu: weights of the keys, ``(n_k,)``.

    Returns:
        ``(n_q, heads, d_v)``.
    """
    logits = scimba.xp.einsum("qhd,khd->hqk", q, k) / math.sqrt(q.shape[-1])
    logits = logits + _log_measure(mu)[None, None, :]
    probabilities = scimba.nn.softmax(logits, axis=-1)
    return scimba.xp.einsum("hqk,khd->qhd", probabilities, v)


def _pad_rows(x: NDARRAY_TYPE, n: int, value: float = 0.0) -> NDARRAY_TYPE:
    """``x`` with ``n`` rows of ``value`` appended on its leading axis."""
    if not n:
        return x
    filler = scimba.xp.full((n,) + tuple(x.shape[1:]), value, dtype=x.dtype)
    return scimba.xp.concatenate([x, filler], axis=0)


def chunked_softmax_attention(
    q: NDARRAY_TYPE,
    k: NDARRAY_TYPE,
    v: NDARRAY_TYPE,
    mu: NDARRAY_TYPE,
    chunk_size: int,
) -> NDARRAY_TYPE:
    r""":func:`weighted_softmax_attention` by blocks, never forming the logits.

    The keys are swept in blocks of ``chunk_size`` with an online softmax
    (running maximum and running sum, Rabe and Staats, arXiv 2112.05682), the
    queries are taken in blocks of the same size: the largest array is
    ``heads x chunk_size x chunk_size``. Each block is checkpointed, so the
    backward pass recomputes it instead of storing it (on JAX; the torch
    backend's ``checkpoint`` stores everything).

    Args:
        q: queries, ``(n_q, heads, d)``.
        k: keys, ``(n_k, heads, d)``.
        v: values, ``(n_k, heads, d_v)``.
        mu: weights of the keys, ``(n_k,)``.
        chunk_size: the block size, for queries and keys.

    Returns:
        ``(n_q, heads, d_v)``.
    """
    n_q, heads, d = q.shape
    n_k, d_v = k.shape[0], v.shape[-1]
    scale = 1.0 / math.sqrt(d)
    n_key_blocks = -(-n_k // chunk_size)
    n_query_blocks = -(-n_q // chunk_size)
    # Padded keys have weight zero (logit -1e30), padded queries are dropped.
    pad_k = n_key_blocks * chunk_size - n_k
    keys = _pad_rows(k, pad_k).reshape(n_key_blocks, chunk_size, heads, d)
    values = _pad_rows(v, pad_k).reshape(n_key_blocks, chunk_size, heads, d_v)
    logs = _pad_rows(_log_measure(mu), pad_k, _MASKED).reshape(n_key_blocks, -1)
    queries = _pad_rows(q, n_query_blocks * chunk_size - n_q).reshape(
        n_query_blocks, chunk_size, heads, d
    )

    def query_block(qb):
        def key_block(carry, block):
            running_max, running_sum, acc = carry
            kb, vb, lb = block
            logits = scimba.xp.einsum("qhd,khd->hqk", qb, kb) * scale
            logits = logits + lb[None, None, :]
            new_max = scimba.xp.maximum(running_max, scimba.xp.max(logits, axis=-1))
            correction = scimba.xp.exp(running_max - new_max)
            p = scimba.xp.exp(logits - new_max[..., None])
            running_sum = running_sum * correction + scimba.xp.sum(p, axis=-1)
            acc = acc * scimba.xp.transpose(correction)[..., None]
            acc = acc + scimba.xp.einsum("hqk,khd->qhd", p, vb)
            return (new_max, running_sum, acc), None

        init = (
            scimba.xp.full((heads, chunk_size), _MASKED, dtype=q.dtype),
            scimba.xp.zeros((heads, chunk_size), dtype=q.dtype),
            scimba.xp.zeros((chunk_size, heads, d_v), dtype=q.dtype),
        )
        (_, total, acc), _ = scimba.lax.scan(
            scimba.checkpoint(key_block), init, (keys, values, logs)
        )
        return acc / scimba.xp.transpose(total)[..., None]

    out = scimba.lax.map(query_block, queries)
    return out.reshape(n_query_blocks * chunk_size, heads, d_v)[:n_q]


class _MultiHead(ScimbaPytree):
    """Query, key and value projections, and ``W_MultiHead``.

    Args:
        channels: channels of the queried field (and of the output),
        context_channels: channels of the field attended to,
        n_heads: the number of heads,
        head_channels: ``d_K`` per head; default ``channels // n_heads``,
        key: a random state,
        mode: ``"nn"`` or ``"no"``.

    Raises:
        ValueError: an unknown mode, or ``channels`` not a multiple of
            ``n_heads`` without an explicit ``head_channels``.
    """

    def __init__(
        self,
        channels: int,
        context_channels: int,
        n_heads: int,
        head_channels: int | None,
        key: KEY_TYPE,
        mode: str,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if head_channels is None:
            if channels % n_heads:
                raise ValueError(
                    f"channels={channels} is not a multiple of n_heads={n_heads}."
                )
            head_channels = channels // n_heads
        keys = scimba.random.split(key, 4)
        width = n_heads * head_channels
        self.channels = int(channels)
        self.n_heads = int(n_heads)
        self.head_channels = int(head_channels)
        self.mode = mode
        self.query = Linear(channels, width, use_bias=False, key=keys[0])
        self.key_map = Linear(context_channels, width, use_bias=False, key=keys[1])
        self.value = Linear(context_channels, width, use_bias=False, key=keys[2])
        self.output = Linear(width, channels, key=keys[3])

    def _heads(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Split the last axis into ``(heads, head_channels)``."""
        return x.reshape(*x.shape[:-1], self.n_heads, self.head_channels)

    def _merge(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Concatenate the heads and apply ``W_MultiHead``."""
        return self.output(x.reshape(*x.shape[:-2], self.n_heads * self.head_channels))

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count.
        """
        return sum(
            layer.weight.size + (0 if layer.bias is None else layer.bias.size)
            for layer in (self.query, self.key_map, self.value, self.output)
        )


class CloudAttention(_MultiHead):
    """Multi-head continuum attention on a cloud: self, or cross with a context.

    Self attention integrates over the cloud of ``u``; cross attention over
    the cloud of ``context`` (definition 11), which may differ in size.

    Args:
        channels: channels of ``u`` and of the output,
        n_heads: the number of heads,
        key: a random state,
        mode: ``"no"`` (quadrature weights) or ``"nn"`` (one per point),
        context_channels: channels of the context; default ``channels``,
        head_channels: ``d_K`` per head; default ``channels // n_heads``,
        chunk_size: compute by blocks of this many queries and keys
            (:func:`chunked_softmax_attention`), so that memory grows as
            ``N chunk_size`` and not ``N^2``; ``None`` calls the backend's
            fused attention,
        fused: call the backend's fused attention (``chunk_size=None``);
            ``False`` writes it with ``einsum``, differentiable at any order
            (torch's fused kernel is differentiable once).
    """

    def __init__(
        self,
        channels: int,
        n_heads: int = 4,
        key: KEY_TYPE = scimba.random.key(0),
        mode: str = "no",
        context_channels: int | None = None,
        head_channels: int | None = None,
        chunk_size: int | None = None,
        fused: bool = True,
    ):
        super().__init__(
            channels,
            channels if context_channels is None else context_channels,
            n_heads,
            head_channels,
            key,
            mode,
        )
        self.chunk_size = None if chunk_size is None else int(chunk_size)
        self.fused = bool(fused)

    def __call__(
        self,
        u: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
        context: NDARRAY_TYPE | None = None,
        context_weights: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Attend from ``u`` to itself, or to ``context``.

        Args:
            u: the queried field, ``(n_points, channels)``.
            weights: integration weights of ``u``'s cloud, ``(n_points,)``;
                used for self attention.
            context: the field attended to, ``(n_context, context_channels)``.
            context_weights: its cloud's weights, ``(n_context,)``.

        Returns:
            ``(n_points, channels)``.
        """
        if context is None:
            context, context_weights = u, weights
        mu = measure(context_weights, self.mode)
        q = self._heads(self.query(u))
        k = self._heads(self.key_map(context))
        v = self._heads(self.value(context))
        if self.chunk_size is None:
            attend = (
                weighted_softmax_attention if self.fused else einsum_softmax_attention
            )
            out = attend(q, k, v, mu)
        else:
            out = chunked_softmax_attention(q, k, v, mu, self.chunk_size)
        return self._merge(out)


class PatchAttention(_MultiHead):
    r"""Multi-head continuum patched attention between macro-cells.

    A field on ``P`` patches is ``(P, n, channels)``: patch ``p`` sampled at
    the images of the ``n`` reference nodes. The score of patches ``j, k`` is
    ``<Q u(j), K v(k)>_{L^2(D')} / sqrt(d_K)``, the integral over the
    reference patch with its quadrature weights (``"no"``); ``"nn"`` is the
    dot product of the flattened patches over ``sqrt(n d_K)``, as in a ViT.
    The output on patch ``j`` is ``sum_k p_jk V v(k)``, a function on ``D'``
    read at the same reference nodes.

    Args:
        channels: channels of ``u`` and of the output,
        n_heads: the number of heads,
        key: a random state,
        mode: ``"no"`` or ``"nn"``,
        context_channels: channels of the context; default ``channels``,
        head_channels: ``d_K`` per head; default ``channels // n_heads``.
    """

    def __init__(
        self,
        channels: int,
        n_heads: int = 4,
        key: KEY_TYPE = scimba.random.key(0),
        mode: str = "no",
        context_channels: int | None = None,
        head_channels: int | None = None,
    ):
        super().__init__(
            channels,
            channels if context_channels is None else context_channels,
            n_heads,
            head_channels,
            key,
            mode,
        )

    def __call__(
        self,
        u: NDARRAY_TYPE,
        reference_weights: NDARRAY_TYPE,
        patch_mask: NDARRAY_TYPE | None = None,
        context: NDARRAY_TYPE | None = None,
        context_mask: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Attend from the patches of ``u`` to themselves, or to ``context``'s.

        Args:
            u: the queried field, ``(P, n, channels)``.
            reference_weights: quadrature weights of the reference patch at
                its ``n`` nodes, ``(n,)``; the context uses the same nodes.
            patch_mask: real patches of ``u``, ``(P,)``; default all; used
                for self attention.
            context: the field attended to, ``(O, n, context_channels)``.
            context_mask: real patches of the context, ``(O,)``.

        Returns:
            ``(P, n, channels)``.
        """
        if context is None:
            context, context_mask = u, patch_mask
        n_context, n_nodes = context.shape[:2]
        if context_mask is None:
            context_mask = scimba.xp.ones((n_context,), dtype=bool)
        q = self._heads(self.query(u))
        k = self._heads(self.key_map(context))
        v = self._heads(self.value(context))
        if self.mode == "no":
            mu = reference_weights / scimba.xp.sum(reference_weights)
            scale = 1.0 / math.sqrt(self.head_channels)
        else:
            mu = scimba.xp.ones_like(reference_weights)
            scale = 1.0 / math.sqrt(n_nodes * self.head_channels)
        logits = scale * scimba.xp.einsum("n,jnhd,knhd->hjk", mu, q, k)
        logits = scimba.xp.where(context_mask[None, None, :], logits, _MASKED)
        probabilities = scimba.nn.softmax(logits, axis=-1)
        out = scimba.xp.einsum("hjk,knhd->jnhd", probabilities, v)
        return self._merge(out)


class PhysicsAttention(ScimbaPytree):
    r"""Transolver's physics attention, with the slices integrated over the domain.

    Each point gets slice weights ``w_i = softmax(W_s x_i / tau)`` over ``M``
    slices (per head); a slice token is the weighted average
    ``z_m = sum_i mu_i w_im f_i / (sum_i mu_i w_im + eps)``; the ``M`` tokens
    attend to each other; ``x'_i = sum_m w_im z'_m``. ``"no"`` takes ``mu``
    from the quadrature weights, normalised to sum to one, with
    ``eps = 1e-12``; ``"nn"`` one per point with ``eps = 1e-5`` (the paper's
    eq. 2 and code).

    Args:
        channels: channels of the field and of the output,
        n_heads: the number of heads,
        n_slices: ``M``, the number of slices per head,
        key: a random state,
        mode: ``"no"`` or ``"nn"``,
        head_channels: channels per head; default ``channels // n_heads``,
        temperature: initial ``tau``, learnt per head.

    Raises:
        ValueError: an unknown mode, or ``channels`` not a multiple of
            ``n_heads`` without an explicit ``head_channels``.
    """

    temperature = trainable(True)

    def __init__(
        self,
        channels: int,
        n_heads: int = 4,
        n_slices: int = 32,
        key: KEY_TYPE = scimba.random.key(0),
        mode: str = "no",
        head_channels: int | None = None,
        temperature: float = 0.5,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if head_channels is None:
            if channels % n_heads:
                raise ValueError(
                    f"channels={channels} is not a multiple of n_heads={n_heads}."
                )
            head_channels = channels // n_heads
        keys = scimba.random.split(key, 7)
        width = n_heads * head_channels
        self.channels = int(channels)
        self.n_heads = int(n_heads)
        self.n_slices = int(n_slices)
        self.head_channels = int(head_channels)
        self.mode = mode
        self.features = Linear(channels, width, key=keys[0])
        self.slicing_features = Linear(channels, width, key=keys[1])
        self.slice = Linear(head_channels, n_slices, key=keys[2])
        self.query = Linear(head_channels, head_channels, use_bias=False, key=keys[3])
        self.key_map = Linear(head_channels, head_channels, use_bias=False, key=keys[4])
        self.value = Linear(head_channels, head_channels, use_bias=False, key=keys[5])
        self.output = Linear(width, channels, key=keys[6])
        self.temperature = scimba.xp.full((n_heads,), float(temperature))

    def _heads(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return x.reshape(*x.shape[:-1], self.n_heads, self.head_channels)

    def slice_weights(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The slice weights ``w``, ``(n_points, heads, M)``, rows summing to one."""
        logits = self.slice(self._heads(self.slicing_features(x)))
        return scimba.nn.softmax(logits / self.temperature[:, None], axis=-1)

    def __call__(
        self,
        x: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
        query: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Slice ``x``, attend among the tokens, deslice.

        Args:
            x: the field, ``(n_points, channels)``.
            weights: integration weights of its cloud, ``(n_points,)``.
            query: features of other points where to deslice,
                ``(n_query, channels)``; default the cloud itself.

        Returns:
            ``(n_points, channels)``, or ``(n_query, channels)``.
        """
        mu = measure(weights, self.mode)
        if self.mode == "no":
            # A probability measure; the guard only prevents an underflow.
            mu, guard = mu / scimba.xp.sum(mu), 1e-12
        else:
            guard = 1e-5
        w = self.slice_weights(x)
        f = self._heads(self.features(x))
        mass = scimba.xp.einsum("n,nhm->hm", mu, w)
        tokens = scimba.xp.einsum("n,nhm,nhd->hmd", mu, w, f) / (
            mass[..., None] + guard
        )

        q, k, v = self.query(tokens), self.key_map(tokens), self.value(tokens)
        logits = scimba.xp.einsum("hmd,hld->hml", q, k) / math.sqrt(self.head_channels)
        tokens = scimba.xp.einsum("hml,hld->hmd", scimba.nn.softmax(logits, axis=-1), v)

        w_out = w if query is None else self.slice_weights(query)
        out = scimba.xp.einsum("nhm,hmd->nhd", w_out, tokens)
        return self.output(out.reshape(*out.shape[:-2], -1))

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count.
        """
        layers = (
            self.features,
            self.slicing_features,
            self.slice,
            self.query,
            self.key_map,
            self.value,
            self.output,
        )
        return self.n_heads + sum(
            layer.weight.size + (0 if layer.bias is None else layer.bias.size)
            for layer in layers
        )


__all__ = [
    "CloudAttention",
    "chunked_softmax_attention",
    "einsum_softmax_attention",
    "PatchAttention",
    "PhysicsAttention",
    "weighted_softmax_attention",
]
