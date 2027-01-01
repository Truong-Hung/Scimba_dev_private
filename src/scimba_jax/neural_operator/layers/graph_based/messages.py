r"""Message functions ``phi_theta(h_i, h_j, e_ij)`` for the graph layers.

A message reads ``h_i``, ``h_j`` (``(n_pairs, in_channels)`` or ``None``),
``delta = x_j - x_i``, the pair's distance ``rho`` and an optional edge
attribute ``extra``; the layer decides which pairs and how they combine.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


def _concat(*parts: NDARRAY_TYPE | None) -> NDARRAY_TYPE:
    """Concatenate ``(n, k)`` or ``(n,)`` pieces along the last axis."""
    kept = [p if p.ndim == 2 else p[:, None] for p in parts if p is not None]
    return scimba.xp.concatenate(kept, axis=-1)


class AbstractMessage(ScimbaPytree):
    """What every message function declares: its widths, and what it reads.

    Args:
        in_channels: Features carried by each node; ``0`` means the geometry
            alone is the input.
        out_channels: Width of the message.
        dim: Ambient dimension of the graph's positions.
        extra_channels: Width ``k`` of the optional edge attribute.
    """

    #: Whether ``phi`` reads ``h_i`` (then a point query needs the feature there).
    reads_source: bool = False

    def __init__(
        self, in_channels: int, out_channels: int, dim: int, extra_channels: int = 0
    ):
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.dim = int(dim)
        self.extra_channels = int(extra_channels)

    def transform_nodes(self, f: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The part of ``phi`` that depends on the neighbour alone, done per node.

        The layer gathers the result into ``h_j``; identity by default.

        Args:
            f: Node features, ``(n_nodes, in_channels)``.

        Returns:
            What :meth:`__call__` expects as ``h_j``, gathered.
        """
        return f

    def __call__(
        self,
        h_i: NDARRAY_TYPE | None,
        h_j: NDARRAY_TYPE | None,
        delta: NDARRAY_TYPE,
        rho: NDARRAY_TYPE,
        extra: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """The message on every pair."""
        raise NotImplementedError

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count.
        """
        flat, _ = scimba.tree_util.tree_flatten(self)
        return sum(scimba.xp.size(p) for p in flat if isinstance(p, scimba.xp.ndarray))


class MLPMessage(AbstractMessage):
    """``phi = MLP([h_i, h_j, delta, rho, extra])`` (message passing, MeshGraphNets).

    Args:
        in_channels: Features carried by each node.
        out_channels: Width of the message.
        dim: Ambient dimension.
        extra_channels: Width of the optional edge attribute.
        hidden_sizes: The MLP's hidden widths.
        activation: Its nonlinearity.
        key: A random state.
        **kwargs: Passed on to the MLP.
    """

    reads_source = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: int,
        extra_channels: int = 0,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        super().__init__(in_channels, out_channels, dim, extra_channels)
        self.net = MLP(
            in_size=2 * self.in_channels + dim + 1 + self.extra_channels,
            out_size=out_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key,
            **kwargs,
        )

    def __call__(
        self,
        h_i: NDARRAY_TYPE | None,
        h_j: NDARRAY_TYPE | None,
        delta: NDARRAY_TYPE,
        rho: NDARRAY_TYPE,
        extra: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """See :meth:`AbstractMessage.__call__`."""
        return scimba.vmap(self.net)(_concat(h_i, h_j, delta, rho, extra))


class SAGEMessage(AbstractMessage):
    """``phi = W h_j``, GraphSAGE's message.

    Args:
        in_channels: Features carried by each node; must be positive.
        out_channels: Width of the message.
        dim: Ambient dimension (unused by the message, kept for the interface).
        key: A random state.

    Raises:
        ValueError: ``in_channels`` is 0.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: int,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        if in_channels <= 0:
            raise ValueError("SAGEMessage reads h_j, so in_channels must be positive.")
        super().__init__(in_channels, out_channels, dim)
        self.linear = Linear(in_channels, out_channels, use_bias=False, key=key)

    def transform_nodes(self, f: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``W h`` at every node (the whole message, before any gather).

        Args:
            f: Node features, ``(n_nodes, in_channels)``.

        Returns:
            ``(n_nodes, out_channels)``.
        """
        return scimba.vmap(self.linear)(f)

    def __call__(
        self,
        h_i: NDARRAY_TYPE | None,
        h_j: NDARRAY_TYPE | None,
        delta: NDARRAY_TYPE,
        rho: NDARRAY_TYPE,
        extra: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """See :meth:`AbstractMessage.__call__`."""
        return h_j


class LocalCoordinatesMessage(AbstractMessage):
    r"""``phi = sum_q g_q(u_ij) W_q h_j`` on pseudo-coordinates (MoNet family).

    ``u_ij = (rho_ij, delta_ij / |delta_ij|)``, Gaussian bumps ``g_q``. Trained:
    ``W_q`` (``"geodesic"``), plus widths (``"anisotropic"``), plus centres
    (``"monet"``, Monti et al. 2017).

    Args:
        in_channels: Features carried by each node; must be positive.
        out_channels: Width of the message.
        dim: Ambient dimension.
        radius: The neighbourhood's reach, used to place the rings.
        kind: ``"geodesic"``, ``"anisotropic"`` or ``"monet"``.
        n_rings: Rings of the polar grid of centres.
        n_directions: Directions of that grid (equally spaced in 2D, random
            unit vectors otherwise).
        sigma: The initial width (fixed for ``"geodesic"``), relative to the
            grid spacing.
        key: A random state.

    Raises:
        ValueError: ``in_channels`` is 0, or ``kind`` is not one of the three.
    """

    mu = trainable(True)
    log_sigma = trainable(True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: int,
        radius: float,
        kind: str = "monet",
        n_rings: int = 3,
        n_directions: int = 8,
        sigma: float = 0.5,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        if in_channels <= 0:
            raise ValueError(
                "LocalCoordinatesMessage reads h_j, so in_channels must be positive."
            )
        if kind not in ("geodesic", "anisotropic", "monet"):
            raise ValueError(
                f"kind must be 'geodesic', 'anisotropic' or 'monet', got {kind!r}."
            )
        super().__init__(in_channels, out_channels, dim)
        self.kind = kind
        self.radius = float(radius)
        self.n_kernels = int(n_rings) * int(n_directions)

        # The polar grid of centres, in pseudo-coordinates (rho, direction).
        rings = np.linspace(0.0, radius, n_rings + 1)[1:]
        if dim == 2:
            angles = np.linspace(0.0, 2 * np.pi, n_directions, endpoint=False)
            directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        else:
            raw = np.asarray(
                scimba.random.normal(scimba.random.fold_in(key, 1), (n_directions, dim))
            )
            directions = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        centres = np.array(
            [np.concatenate([[r], d]) for r in rings for d in directions]
        )
        spacing = np.array([rings[0]] + [2 * np.pi / n_directions] * dim)
        widths = sigma * spacing
        self.mu = scimba.xp.asarray(centres)
        self.log_sigma = scimba.xp.broadcast_to(
            scimba.xp.log(scimba.xp.asarray(widths)), centres.shape
        )
        # Close the door on what this kind keeps fixed.
        trainable(self, kind == "monet", field="mu")
        trainable(self, kind != "geodesic", field="log_sigma")

        keys = scimba.random.split(scimba.random.fold_in(key, 2), self.n_kernels)
        self.maps = tuple(
            Linear(in_channels, out_channels, use_bias=False, key=k) for k in keys
        )

    def bumps(self, delta: NDARRAY_TYPE, rho: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``g_q(u_ij)`` for every pair and every bump.

        Args:
            delta: ``x_j - x_i``, ``(n_pairs, dim)``.
            rho: The pair's distance, ``(n_pairs,)``.

        Returns:
            ``(n_pairs, n_kernels)``.
        """
        norm = scimba.xp.linalg.norm(delta, axis=-1, keepdims=True)
        direction = scimba.xp.where(
            norm > 0.0, delta / scimba.xp.maximum(norm, 1e-30), 0.0
        )
        u = scimba.xp.concatenate([rho[:, None], direction], axis=-1)
        scaled = (u[:, None, :] - self.mu[None, :, :]) / scimba.xp.exp(self.log_sigma)[
            None
        ]
        return scimba.xp.exp(-scimba.xp.sum(scaled * scaled, axis=-1))

    def transform_nodes(self, f: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``W_q h`` for every bump, at every node, flattened to one row.

        Args:
            f: Node features, ``(n_nodes, in_channels)``.

        Returns:
            ``(n_nodes, n_kernels * out_channels)``.
        """
        stacked = scimba.xp.stack([m.weight for m in self.maps])  # (q, out, in)
        return scimba.xp.einsum("qoi,ni->nqo", stacked, f).reshape(f.shape[0], -1)

    def __call__(
        self,
        h_i: NDARRAY_TYPE | None,
        h_j: NDARRAY_TYPE | None,
        delta: NDARRAY_TYPE,
        rho: NDARRAY_TYPE,
        extra: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """See :meth:`AbstractMessage.__call__`."""
        weights = self.bumps(delta, rho)  # (p, q)
        mapped = h_j.reshape(h_j.shape[0], self.n_kernels, self.out_channels)
        return scimba.xp.einsum("pq,pqo->po", weights, mapped)


class KernelMessage(AbstractMessage):
    """``phi = kappa_theta(delta) h_j``, the graph kernel network's message.

    ``kappa`` is ``(out, in)`` per pair, a vector when ``in_channels = 0``.

    Args:
        in_channels: Features carried by each node; ``0`` allowed.
        out_channels: Width of the message.
        dim: Ambient dimension.
        hidden_sizes: The kernel MLP's hidden widths.
        activation: Its nonlinearity.
        embedding: An input embedding for the kernel MLP (e.g. ``"fourier"``).
        use_distance: Also give the kernel ``rho``.
        key: A random state.
        **kwargs: Passed on to the kernel MLP.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: int,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        embedding: str | None = None,
        use_distance: bool = False,
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        super().__init__(in_channels, out_channels, dim)
        self.use_distance = bool(use_distance)
        self.net = MLP(
            in_size=dim + (1 if use_distance else 0),
            out_size=out_channels * max(self.in_channels, 1),
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key,
            embedding=embedding,
            **kwargs,
        )

    def __call__(
        self,
        h_i: NDARRAY_TYPE | None,
        h_j: NDARRAY_TYPE | None,
        delta: NDARRAY_TYPE,
        rho: NDARRAY_TYPE,
        extra: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """See :meth:`AbstractMessage.__call__`."""
        inputs = _concat(delta, rho) if self.use_distance else delta
        kernel = scimba.vmap(self.net)(inputs).reshape(
            -1, self.out_channels, max(self.in_channels, 1)
        )
        if h_j is None:
            return kernel[..., 0]
        return scimba.xp.einsum("poi,pi->po", kernel, h_j)


__all__ = [
    "AbstractMessage",
    "MLPMessage",
    "SAGEMessage",
    "LocalCoordinatesMessage",
    "KernelMessage",
]
