r"""The graph layer: a message, an aggregation over a neighbourhood, an update.

``m_i = combine_{j in N(i)} phi(h_i, h_j, e_ij)``, ``h'_i = gamma(h_i, m_i)``.
``N(i)`` is the mesh's edges (GNN) or a physical ball read from ``MeshData``,
summed with quadrature weights ``mu_j`` (GNO).
"""

from __future__ import annotations

from typing import Sequence

import scimba
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.neural_operator.layers.graph_based.messages import (
    AbstractMessage,
    KernelMessage,
    LocalCoordinatesMessage,
    MLPMessage,
    SAGEMessage,
)
from scimba_jax.neural_operator.layers.graph_based.updates import (
    AbstractUpdate,
    ActivationUpdate,
    IdentityUpdate,
    MLPUpdate,
    SAGEUpdate,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

#: The mesh's edges: a graph neural network, resolution-dependent.
GRAPH = "graph"
#: A physical ball with quadrature weights: a graph neural operator.
BALL = "ball"
#: Average the messages (``w_ij / d_i``), the slides' default for a graph.
MEAN = "mean"
#: Sum the messages.
SUM = "sum"


class _Pairs(ScimbaPytree):
    """One neighbourhood, gathered: who talks to whom, from where, how much.

    Args:
        senders: Where each message lands, ``(n_pairs,)``.
        receivers: The neighbour it is read from, ``(n_pairs,)``.
        delta: ``x_j - x_i``, ``(n_pairs, dim)``.
        rho: The pair's distance in the neighbourhood's metric, ``(n_pairs,)``.
        weight: Each message's factor (``mu_j``, ``1 / d_i`` or ``1``),
            ``(n_pairs,)``.
        n_nodes: Number of graph nodes.
    """

    def __init__(
        self,
        senders: NDARRAY_TYPE,
        receivers: NDARRAY_TYPE,
        delta: NDARRAY_TYPE,
        rho: NDARRAY_TYPE,
        weight: NDARRAY_TYPE,
        n_nodes: int,
    ):
        self.senders = senders
        self.receivers = receivers
        self.delta = delta
        self.rho = rho
        self.weight = weight
        self.n_nodes = int(n_nodes)


def gather_pairs(
    mesh_data: MeshData,
    neighborhood: str,
    radius: float | None = None,
    combine: str = MEAN,
    n_layers: int = 1,
) -> _Pairs:
    """Gather a neighbourhood of a graph: who talks to whom, from where, how much.

    Args:
        mesh_data: The graph.
        neighborhood: :data:`GRAPH` or :data:`BALL`.
        radius: The ball's radius, one of the graph's ``ball_radii``.
        combine: :data:`MEAN` or :data:`SUM`, for :data:`GRAPH`.
        n_layers: Hop count, for :data:`GRAPH`.

    Returns:
        The pairs, with their geometry and weights: ``mu_j`` for a ball (self
        pair included), ``1 / d_i`` or ``1`` for a graph.
    """
    points = mesh_data.point_cloud
    n = mesh_data.n_nodes
    # MeshData neighbourhoods are sorted by sender; the self pair is merged in.
    if neighborhood == BALL:
        ball_senders, ball_receivers, ball_rho = mesh_data.ball(radius)
        n_ball = ball_senders.shape[0]
        loop = scimba.xp.arange(n, dtype=ball_senders.dtype)
        # Sender s owns its ball pairs followed by (s, s).
        degree = scimba.ops.segment_sum(
            scimba.xp.ones_like(ball_senders), ball_senders, n, indices_are_sorted=True
        )
        position = scimba.xp.concatenate(
            [
                scimba.xp.arange(n_ball, dtype=loop.dtype) + ball_senders,
                scimba.xp.cumsum(degree) + loop,
            ]
        )

        def merge(ball_values, loop_values):
            values = scimba.xp.concatenate([ball_values, loop_values])
            return scimba.at(scimba.xp.zeros_like(values))[position].set(values)

        senders = merge(ball_senders, loop)
        receivers = merge(ball_receivers, loop)
        rho = merge(ball_rho, scimba.xp.zeros((n,), dtype=ball_rho.dtype))
        mu = mesh_data.integration_weights() * mesh_data.density
        weight = mu[receivers]
    else:
        if n_layers == 1:
            senders, receivers = mesh_data.senders, mesh_data.receivers
        else:
            senders, receivers = mesh_data.build_neighbors(n_layers)
        rho = scimba.xp.linalg.norm(points[receivers] - points[senders], axis=-1)
        if combine == MEAN:
            degree = scimba.ops.segment_sum(
                scimba.xp.ones((senders.shape[0],), dtype=points.dtype),
                senders,
                n,
                indices_are_sorted=True,
            )
            weight = 1.0 / scimba.xp.maximum(degree, 1.0)[senders]
        else:
            weight = scimba.xp.ones((senders.shape[0],), dtype=points.dtype)
    delta = points[receivers] - points[senders]
    return _Pairs(senders, receivers, delta, rho, weight, n)


class _AbstractGraphLayer(ScimbaPytree):
    """Message, aggregation and update, without saying where the graph is.

    Args:
        message: The message function ``phi_theta``.
        update: The update function ``gamma_theta``; ``None`` means the
            aggregation is the layer (:class:`~.updates.IdentityUpdate`).
        neighborhood: :data:`GRAPH` or :data:`BALL`.
        radius: The ball's radius, one of the ``MeshData``'s ``ball_radii``
            (required for :data:`BALL`).
        combine: :data:`MEAN` or :data:`SUM`, for :data:`GRAPH` only.
        n_layers: Hop count of the graph neighbourhood, for :data:`GRAPH`.

    Raises:
        ValueError: an unknown neighbourhood or combination, a missing radius,
            or an update whose message width does not match the message's.
    """

    def __init__(
        self,
        message: AbstractMessage,
        update: AbstractUpdate | None = None,
        neighborhood: str = GRAPH,
        radius: float | None = None,
        combine: str = MEAN,
        n_layers: int = 1,
    ):
        if neighborhood not in (GRAPH, BALL):
            raise ValueError(
                f"neighborhood must be {GRAPH!r} or {BALL!r}, got {neighborhood!r}."
            )
        if combine not in (MEAN, SUM):
            raise ValueError(f"combine must be {MEAN!r} or {SUM!r}, got {combine!r}.")
        if neighborhood == BALL and radius is None:
            raise ValueError("a ball neighbourhood needs a radius.")
        if update is None:
            update = IdentityUpdate(message.in_channels, message.out_channels)
        if update.message_channels != message.out_channels:
            raise ValueError(
                f"the update expects messages of width {update.message_channels}, "
                f"the message produces {message.out_channels}."
            )
        self.message = message
        self.update = update
        self.neighborhood = neighborhood
        self.radius = None if radius is None else float(radius)
        self.combine = combine
        self.n_layers = int(n_layers)
        self.in_channels = message.in_channels
        self.out_channels = update.out_channels

    # ── Gathering the neighbourhood ──────────────────────────────────────────

    def _pairs(self, mesh_data: MeshData) -> _Pairs:
        """Gather the neighbourhood this layer aggregates over."""
        return gather_pairs(
            mesh_data, self.neighborhood, self.radius, self.combine, self.n_layers
        )

    # ── The layer on its pairs ───────────────────────────────────────────────

    def _aggregate(
        self, f: NDARRAY_TYPE | None, e: NDARRAY_TYPE | None, pairs: _Pairs
    ) -> NDARRAY_TYPE:
        """``m_i``: every pair's message, weighted, scattered onto its sender."""
        if f is None:
            h_i = h_j = None
        else:
            h_j = self.message.transform_nodes(f)[pairs.receivers]
            h_i = f[pairs.senders] if self.message.reads_source else None
        messages = self.message(h_i, h_j, pairs.delta, pairs.rho, e)
        return scimba.ops.segment_sum(
            messages * pairs.weight[:, None],
            pairs.senders,
            num_segments=pairs.n_nodes,
            indices_are_sorted=True,
        )

    def _forward(
        self, f: NDARRAY_TYPE | None, e: NDARRAY_TYPE | None, pairs: _Pairs
    ) -> NDARRAY_TYPE:
        """Aggregate, then update."""
        if (f is None) != (self.in_channels == 0):
            raise ValueError(
                f"in_channels is {self.in_channels}, so f must "
                f"{'not ' if self.in_channels == 0 else ''}be given."
            )
        return self.update(f, self._aggregate(f, e, pairs))

    def _at(
        self,
        x: NDARRAY_TYPE,
        f: NDARRAY_TYPE | None,
        mesh_data: MeshData,
        f_x: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """The ball layer read at one arbitrary point ``x`` (same Riemann sum)."""
        if self.neighborhood != BALL:
            raise ValueError(
                "only a ball layer is defined off the graph's nodes: a graph "
                "neighbourhood has no meaning at a point that is not a node."
            )
        distance = mesh_data.distances_from_point(x, mesh_data.ball_distance)
        mu = mesh_data.integration_weights() * mesh_data.density
        weight = scimba.xp.where(distance <= self.radius, mu, 0.0)
        delta = mesh_data.point_cloud - x[None, :]
        if f is None:
            h_x, h_i, h_j = None, None, None
        else:
            h_x = f[scimba.xp.argmin(distance)] if f_x is None else f_x
            h_i = (
                scimba.xp.broadcast_to(h_x[None, :], f.shape)
                if self.message.reads_source
                else None
            )
            h_j = self.message.transform_nodes(f)
        messages = self.message(h_i, h_j, delta, distance, None)
        m = scimba.xp.sum(messages * weight[:, None], axis=0)
        h = None if h_x is None else h_x[None, :]
        return self.update(h, m[None, :])[0]

    def ndof(self) -> int:
        """The number of trainable degrees of freedom (message plus update).

        Returns:
            The parameter count.
        """
        return self.message.ndof() + self.update.ndof()


class GraphLayer(_AbstractGraphLayer):
    """Graph layer that owns its graph; its pairs are gathered once.

    Args:
        mesh_data: The graph (with the radius in ``ball_radii`` for a ball).
        message: The message function.
        update: The update function; ``None`` for the identity.
        **kwargs: ``neighborhood``, ``radius``, ``combine``, ``n_layers``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        message: AbstractMessage,
        update: AbstractUpdate | None = None,
        **kwargs,
    ):
        super().__init__(message, update, **kwargs)
        self.mesh_data = mesh_data
        self.pairs = self._pairs(mesh_data)

    @property
    def senders(self) -> NDARRAY_TYPE:
        """Where each pair's message lands (the order of an edge attribute).

        Returns:
            ``(n_pairs,)``.
        """
        return self.pairs.senders

    @property
    def receivers(self) -> NDARRAY_TYPE:
        """The neighbour each pair reads from.

        Returns:
            ``(n_pairs,)``.
        """
        return self.pairs.receivers

    def __call__(
        self, f: NDARRAY_TYPE | None = None, e: NDARRAY_TYPE | None = None
    ) -> NDARRAY_TYPE:
        """The layer on the stored graph."""
        return self._forward(f, e, self.pairs)

    def at(
        self,
        x: NDARRAY_TYPE,
        f: NDARRAY_TYPE | None = None,
        f_x: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """The ball layer read at an arbitrary point of the stored graph.

        Args:
            x: The query point, ``(dim,)``.
            f: Node features, ``(n, in_channels)``, or ``None``.
            f_x: The feature at ``x`` when known; nearest node otherwise.

        Returns:
            ``(out_channels,)``.
        """
        return self._at(x, f, self.mesh_data, f_x)


class VaryingGraphLayer(_AbstractGraphLayer):
    """Graph layer whose graph comes with the call.

    Jittable when the ``MeshData`` carries the ball; ``n_layers > 1`` on a
    graph neighbourhood is built eagerly at every call.

    Args:
        message: The message function.
        update: The update function; ``None`` for the identity.
        **kwargs: ``neighborhood``, ``radius``, ``combine``, ``n_layers``.
    """

    def __call__(
        self,
        f: NDARRAY_TYPE | None,
        mesh_data: MeshData,
        e: NDARRAY_TYPE | None = None,
        pairs: _Pairs | None = None,
    ) -> NDARRAY_TYPE:
        """The layer on a graph given here rather than stored."""
        return self._forward(f, e, self._pairs(mesh_data) if pairs is None else pairs)

    def pairs(self, mesh_data: MeshData) -> _Pairs:
        """Gather this layer's neighbourhood from a graph, to pass to calls.

        Args:
            mesh_data: The graph.

        Returns:
            The pairs.
        """
        return self._pairs(mesh_data)

    def at(
        self,
        x: NDARRAY_TYPE,
        f: NDARRAY_TYPE | None,
        mesh_data: MeshData,
        f_x: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """The ball layer read at an arbitrary point of a given graph.

        Args:
            x: The query point, ``(dim,)``.
            f: Node features, ``(n, in_channels)``, or ``None``.
            mesh_data: The graph for this call.
            f_x: The feature at ``x`` when known; nearest node otherwise.

        Returns:
            ``(out_channels,)``.
        """
        return self._at(x, f, mesh_data, f_x)


# ── The slides' named layers ─────────────────────────────────────────────────


class MessagePassingLayer(GraphLayer):
    """Message passing: ``phi = MLP([h_i, h_j, e_ij])``, ``gamma = MLP([h, m])``.

    Args:
        mesh_data: The graph.
        in_channels: Node feature width.
        out_channels: Output width.
        message_channels: Message width; defaults to ``out_channels``.
        extra_channels: Width of an optional edge attribute.
        hidden_sizes: Hidden widths of both MLPs.
        activation: Their nonlinearity.
        key: A random state.
        **kwargs: ``neighborhood``, ``radius``, ``combine``, ``n_layers``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        in_channels: int,
        out_channels: int,
        message_channels: int | None = None,
        extra_channels: int = 0,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        keys = scimba.random.split(key)
        message_channels = message_channels or out_channels
        super().__init__(
            mesh_data,
            MLPMessage(
                in_channels,
                message_channels,
                mesh_data.dim,
                extra_channels,
                hidden_sizes,
                activation,
                keys[0],
            ),
            MLPUpdate(
                in_channels,
                message_channels,
                out_channels,
                hidden_sizes,
                activation,
                keys[1],
            ),
            **kwargs,
        )


class GraphSAGELayer(GraphLayer):
    """GraphSAGE: ``phi = W h_j``, ``gamma = sigma(W_self h + m)``.

    Args:
        mesh_data: The graph.
        in_channels: Node feature width.
        out_channels: Output width.
        activation: The nonlinearity.
        key: A random state.
        **kwargs: ``neighborhood``, ``radius``, ``combine``, ``n_layers``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        in_channels: int,
        out_channels: int,
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        keys = scimba.random.split(key)
        super().__init__(
            mesh_data,
            SAGEMessage(in_channels, out_channels, mesh_data.dim, keys[0]),
            SAGEUpdate(in_channels, out_channels, activation, keys[1]),
            **kwargs,
        )


class MoNetLayer(GraphLayer):
    """The local-coordinates (MoNet) family: ``sum_q g_q(u) W_q h_j``, then ``sigma``.

    Args:
        mesh_data: The graph.
        in_channels: Node feature width.
        out_channels: Output width.
        radius: Reach of the pseudo-coordinate grid; for a ball neighbourhood
            it is also the ball's radius.
        kind: ``"monet"``, ``"geodesic"`` or ``"anisotropic"`` (see
            :class:`~.messages.LocalCoordinatesMessage`).
        activation: The nonlinearity.
        key: A random state.
        **kwargs: ``neighborhood``, ``combine``, ``n_layers``, and the
            message's ``n_rings``, ``n_directions``, ``sigma``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        in_channels: int,
        out_channels: int,
        radius: float,
        kind: str = "monet",
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        message_kwargs = {
            k: kwargs.pop(k)
            for k in ("n_rings", "n_directions", "sigma")
            if k in kwargs
        }
        keys = scimba.random.split(key)
        if kwargs.get("neighborhood") == BALL:
            kwargs.setdefault("radius", radius)
        super().__init__(
            mesh_data,
            LocalCoordinatesMessage(
                in_channels,
                out_channels,
                mesh_data.dim,
                radius,
                kind,
                key=keys[0],
                **message_kwargs,
            ),
            ActivationUpdate(in_channels, out_channels, activation, keys[1]),
            **kwargs,
        )


class GraphKernelLayer(GraphLayer):
    """The graph kernel network: ``kappa_theta(x_j - x_i) h_j`` summed over a ball.

    Args:
        mesh_data: The graph, built with ``radius`` in its ``ball_radii``.
        radius: The ball's radius.
        in_channels: Node feature width; ``0`` for the geometry-only encoder.
        out_channels: Output width.
        key: A random state.
        **kwargs: The kernel's ``hidden_sizes``, ``activation``,
            ``embedding``, ``use_distance``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        radius: float,
        in_channels: int,
        out_channels: int,
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        super().__init__(
            mesh_data,
            KernelMessage(in_channels, out_channels, mesh_data.dim, key=key, **kwargs),
            None,
            neighborhood=BALL,
            radius=radius,
        )


# ── MeshGraphNets: the edges are features too ───────────────────────────────


class MeshGraphNetLayer(ScimbaPytree):
    r"""One MeshGraphNets processor block (Pfaff et al., ICLR 2021).

    ``e'_ij = e_ij + MLP_e([e_ij, h_i, h_j])``, ``h'_i = h_i + MLP_v([h_i,
    sum_j e'_ij])``; without ``e``, ``e_ij = MLP_enc([x_j - x_i, rho_ij])``.

    Args:
        mesh_data: The graph, fixed for the life of the block.
        in_channels: Node feature width (kept by the residual).
        edge_channels: Edge feature width (kept by the residual).
        hidden_sizes: Hidden widths of the three MLPs.
        activation: Their nonlinearity.
        key: A random state.
        neighborhood: :data:`GRAPH` (the paper's) or :data:`BALL`.
        radius: The ball's radius, for :data:`BALL`.

    Raises:
        ValueError: a ball neighbourhood without a radius.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        in_channels: int,
        edge_channels: int,
        hidden_sizes: Sequence[int] = (64,),
        activation: str = "relu",
        key: KEY_TYPE = scimba.random.key(0),
        neighborhood: str = GRAPH,
        radius: float | None = None,
    ):
        keys = scimba.random.split(key, 3)
        self.in_channels = int(in_channels)
        self.edge_channels = int(edge_channels)
        self.out_channels = int(in_channels)
        self.mesh_data = mesh_data
        if neighborhood == BALL and radius is None:
            raise ValueError("a ball neighbourhood needs a radius.")
        self.pairs = gather_pairs(mesh_data, neighborhood, radius, SUM)
        self.edge_encoder = MLP(
            in_size=mesh_data.dim + 1,
            out_size=edge_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=keys[0],
        )
        self.edge_net = MLP(
            in_size=edge_channels + 2 * in_channels,
            out_size=edge_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=keys[1],
        )
        self.node_net = MLP(
            in_size=in_channels + edge_channels,
            out_size=in_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=keys[2],
        )

    @property
    def senders(self) -> NDARRAY_TYPE:
        """Where each pair's message lands (the order of the edge feature).

        Returns:
            ``(n_pairs,)``.
        """
        return self.pairs.senders

    @property
    def receivers(self) -> NDARRAY_TYPE:
        """The neighbour each pair reads from.

        Returns:
            ``(n_pairs,)``.
        """
        return self.pairs.receivers

    def encode_edges(self) -> NDARRAY_TYPE:
        """The initial edge feature, from the pair's geometry alone.

        Returns:
            ``(n_pairs, edge_channels)``.
        """
        geometry = scimba.xp.concatenate(
            [self.pairs.delta, self.pairs.rho[:, None]], axis=-1
        )
        return scimba.vmap(self.edge_encoder)(geometry)

    def __call__(
        self, f: NDARRAY_TYPE, e: NDARRAY_TYPE | None = None
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """One processor block."""
        pairs = self.pairs
        if e is None:
            e = self.encode_edges()
        h_i, h_j = f[pairs.senders], f[pairs.receivers]
        e_new = e + scimba.vmap(self.edge_net)(
            scimba.xp.concatenate([e, h_i, h_j], axis=-1)
        )
        m = scimba.at(
            scimba.xp.zeros((pairs.n_nodes, self.edge_channels), dtype=e_new.dtype)
        )[pairs.senders].add(e_new * pairs.weight[:, None])
        f_new = f + scimba.vmap(self.node_net)(scimba.xp.concatenate([f, m], axis=-1))
        return f_new, e_new

    def ndof(self) -> int:
        """The number of trainable degrees of freedom (the three MLPs).

        Returns:
            The parameter count.
        """
        return self.edge_encoder.ndof() + self.edge_net.ndof() + self.node_net.ndof()


__all__ = [
    "GRAPH",
    "BALL",
    "MEAN",
    "SUM",
    "gather_pairs",
    "GraphLayer",
    "VaryingGraphLayer",
    "MessagePassingLayer",
    "GraphSAGELayer",
    "MoNetLayer",
    "GraphKernelLayer",
    "MeshGraphNetLayer",
]
