r"""Networks assembled from the graph layers: a residual chain and a U-Net.

A block is ``h + gamma(h, combine_{N(i)} phi)``; ``mode`` picks ``N(i)``: the
mesh's edges (``"gnn"``) or a ball with quadrature weights (``"gno"``).
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.neural_operator.data_for_no.hierarchic_mesh_data import (
    HierarchicMeshData,
)
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.layers.channel_mlp import ChannelMLP
from scimba_jax.neural_operator.layers.graph_based.graph_layer import (
    BALL,
    GRAPH,
    SUM,
    VaryingGraphLayer,
)
from scimba_jax.neural_operator.layers.graph_based.messages import (
    KernelMessage,
    LocalCoordinatesMessage,
    MLPMessage,
    SAGEMessage,
)
from scimba_jax.neural_operator.layers.graph_based.pooling import (
    BY_BALL,
    GraphPooling,
    GraphUnpooling,
)
from scimba_jax.neural_operator.layers.graph_based.updates import (
    ActivationUpdate,
    GINUpdate,
    GRUUpdate,
    MLPUpdate,
    SAGEUpdate,
)
from scimba_jax.neural_operator.layers.normalization import NORMS, build_norm
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

MODES = ("gnn", "gno")
MESSAGE_KINDS = ("kernel", "monet", "mp", "sage")
UPDATE_KINDS = ("activation", "sage", "gin", "gru", "mlp")


def build_layer(
    mode: str,
    message_kind: str,
    update_kind: str,
    channels: int,
    dim: int,
    key: KEY_TYPE,
    radius: float | None = None,
    activation: str = "gelu",
    message_kwargs: dict | None = None,
    update_kwargs: dict | None = None,
) -> VaryingGraphLayer:
    """One slide layer by name: a message, an update, a neighbourhood.

    Args:
        mode: ``"gnn"`` (the mesh's edges, averaged; summed for ``"gin"``) or
            ``"gno"`` (a ball, integrated with the quadrature weights).
        message_kind: ``"kernel"``, ``"monet"``, ``"mp"`` or ``"sage"``.
        update_kind: ``"activation"``, ``"sage"``, ``"gin"``, ``"gru"`` or
            ``"mlp"``.
        channels: Feature width, kept by the layer.
        dim: Ambient dimension.
        key: A random state.
        radius: The ball's radius (``"gno"``), or the reach of MoNet's
            pseudo-coordinate grid (``"monet"`` in either mode).
        activation: The update's nonlinearity.
        message_kwargs: Passed to the message (``hidden_sizes``,
            ``embedding``, ``n_rings``, ...).
        update_kwargs: Passed to the update (``hidden_sizes``).

    Returns:
        The layer.

    Raises:
        ValueError: an unknown mode or kind, or a missing radius.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
    if message_kind not in MESSAGE_KINDS:
        raise ValueError(
            f"message_kind must be one of {MESSAGE_KINDS}, got {message_kind!r}."
        )
    if update_kind not in UPDATE_KINDS:
        raise ValueError(
            f"update_kind must be one of {UPDATE_KINDS}, got {update_kind!r}."
        )
    if radius is None and (mode == "gno" or message_kind == "monet"):
        raise ValueError(f"a {mode} {message_kind!r} layer needs a radius.")
    keys = scimba.random.split(key)
    message_kwargs = dict(message_kwargs or {})
    update_kwargs = dict(update_kwargs or {})
    if message_kind == "kernel":
        message = KernelMessage(channels, channels, dim, key=keys[0], **message_kwargs)
    elif message_kind == "monet":
        message = LocalCoordinatesMessage(
            channels, channels, dim, radius, key=keys[0], **message_kwargs
        )
    elif message_kind == "sage":
        message = SAGEMessage(channels, channels, dim, keys[0])
    else:
        message = MLPMessage(channels, channels, dim, key=keys[0], **message_kwargs)
    if update_kind == "activation":
        update = ActivationUpdate(channels, channels, activation, keys[1])
    elif update_kind == "sage":
        update = SAGEUpdate(channels, channels, activation, keys[1])
    elif update_kind == "gin":
        update = GINUpdate(
            channels, channels, activation=activation, key=keys[1], **update_kwargs
        )
    elif update_kind == "gru":
        update = GRUUpdate(channels, channels, keys[1])
    else:
        update = MLPUpdate(
            channels,
            channels,
            channels,
            activation=activation,
            key=keys[1],
            **update_kwargs,
        )
    return VaryingGraphLayer(
        message,
        update,
        neighborhood=BALL if mode == "gno" else GRAPH,
        radius=radius if mode == "gno" else None,
        combine=SUM if update_kind == "gin" else "mean",
    )


class _Block(ScimbaPytree):
    """One residual slide layer: ``h + layer(N(h))``, ``N`` a normalisation or none.

    Args:
        layer: The layer (its update carries the nonlinearity).
        norm: The normalisation (``LayerNorm`` or ``InstanceNorm``) or ``None``.
    """

    def __init__(self, layer: VaryingGraphLayer, norm: ScimbaPytree | None = None):
        self.layer = layer
        self.norm = norm

    def __call__(
        self, h: NDARRAY_TYPE, mesh_data: MeshData, pairs: Any = None
    ) -> NDARRAY_TYPE:
        """Apply the block."""
        x = h if self.norm is None else self.norm(h, mesh_data.integration_weights())
        return h + self.layer(x, mesh_data, pairs=pairs)

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count.
        """
        return self.layer.ndof() + (0 if self.norm is None else self.norm.ndof())


def _block_norm(norm: str | None, channels: int, mode: str):
    """The normalisation of a block; ``"instance"`` integrates in ``"gno"``.

    Args:
        norm: ``None``, ``"layer"`` or ``"instance"``.
        channels: The block's width.
        mode: ``"gnn"`` or ``"gno"``.

    Returns:
        The normalisation, or ``None``.

    Raises:
        ValueError: an unknown kind.
    """
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}.")
    return build_norm(norm, channels, "no" if mode == "gno" else "nn")


class GraphNetwork(ScimbaPytree):
    """Lift, ``n_blocks`` residual slide layers, project, on one graph.

    Args:
        dim: Ambient dimension.
        in_channels: Input feature width.
        out_channels: Output feature width.
        hidden_channels: Width of the blocks.
        n_blocks: How many residual blocks.
        mode: ``"gnn"`` or ``"gno"``.
        radius: The ball's radius (``"gno"``), one of the graph's
            ``ball_radii``; also MoNet's reach.
        message_kind: ``"kernel"``, ``"monet"``, ``"mp"`` or ``"sage"``.
        update_kind: ``"activation"``, ``"sage"``, ``"gin"``, ``"gru"`` or
            ``"mlp"``.
        message_kwargs: Passed to every message.
        update_kwargs: Passed to every update.
        activation: The updates' nonlinearity.
        key: A random state.
        mesh_data: A graph to store; ``None`` means it comes with the call.
        norm: Normalisation before each block: ``None``, ``"layer"`` (over
            the channels) or ``"instance"`` (over the graph, weighted by the
            cell measures in ``"gno"``, by node count in ``"gnn"``).
    """

    def __init__(
        self,
        dim: int,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_blocks: int,
        mode: str = "gno",
        radius: float | None = None,
        message_kind: str = "kernel",
        update_kind: str = "mlp",
        message_kwargs: dict | None = None,
        update_kwargs: dict | None = None,
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        mesh_data: MeshData | None = None,
        norm: str | None = None,
    ):
        keys = scimba.random.split(key, 2 + n_blocks)
        self.dim = int(dim)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.mode = mode
        self.radius = None if radius is None else float(radius)
        self.mesh_data = mesh_data
        self.lift = ChannelMLP(in_channels, hidden_channels, keys[0], n_layers=1)
        self.project = ChannelMLP(hidden_channels, out_channels, keys[1])
        self.blocks = tuple(
            _Block(
                build_layer(
                    mode,
                    message_kind,
                    update_kind,
                    hidden_channels,
                    dim,
                    keys[2 + b],
                    radius,
                    activation,
                    message_kwargs,
                    update_kwargs,
                ),
                _block_norm(norm, hidden_channels, mode),
            )
            for b in range(n_blocks)
        )

    def __call__(
        self, f: NDARRAY_TYPE, mesh_data: MeshData | None = None
    ) -> NDARRAY_TYPE:
        """The network on a graph, stored or given here."""
        mesh_data = self.mesh_data if mesh_data is None else mesh_data
        if mesh_data is None:
            raise ValueError("no graph: store one or pass it to the call.")
        h = self.lift(f)
        # Every block reads the same neighbourhood: gathered once here.
        pairs = self.blocks[0].layer.pairs(mesh_data) if self.blocks else None
        for block in self.blocks:
            h = block(h, mesh_data, pairs)
        return self.project(h)

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count.
        """
        return (
            self.lift.mlp.ndof()
            + self.project.mlp.ndof()
            + sum(b.ndof() for b in self.blocks)
        )


class GraphUNet(ScimbaPytree):
    """A U-Net on a nested hierarchy of graphs: blocks, pooling, unpooling, skips.

    Input on the finest level. Pooling is by parenthood in ``"gnn"``, by ball
    in ``"gno"`` (the finer level's radius must be in ``cross_radii``).

    Args:
        dim: Ambient dimension.
        in_channels: Input feature width.
        out_channels: Output feature width.
        hidden_channels: Width of the blocks.
        n_levels: Depth of the hierarchies this network is built for.
        mode: ``"gnn"`` or ``"gno"``.
        radius: The ball's radius on the finest level (``"gno"``); also MoNet's
            reach and the pooling ball's radius.
        radius_growth: Level ``l`` uses ``radius * growth ** (finest - l)``
            (each level must carry it in ``ball_radii``).
        blocks_per_level: Residual layers at every level, down and up.
        message_kind: ``"kernel"``, ``"monet"``, ``"mp"`` or ``"sage"``.
        update_kind: ``"activation"``, ``"sage"``, ``"gin"``, ``"gru"`` or
            ``"mlp"``.
        pool: A pooling kind of the mode; ``None`` picks ``"measure"`` /
            ``"ball"``.
        unpool: An unpooling kind of the mode; ``None`` picks ``"copy"`` /
            ``"ball"``.
        message_kwargs: Passed to every message.
        update_kwargs: Passed to every update.
        activation: The updates' nonlinearity.
        key: A random state.
        hierarchy: A hierarchy to store; ``None`` means it comes with the call.
        norm: Normalisation before each block (see :class:`GraphNetwork`).

    Raises:
        ValueError: fewer than two levels, a missing radius, or a pooling
            kind that does not belong to the mode.
    """

    def __init__(
        self,
        dim: int,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_levels: int,
        mode: str = "gno",
        radius: float | None = None,
        radius_growth: float = 2.0,
        blocks_per_level: int = 1,
        message_kind: str = "kernel",
        update_kind: str = "mlp",
        pool: str | None = None,
        unpool: str | None = None,
        message_kwargs: dict | None = None,
        update_kwargs: dict | None = None,
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        hierarchy: HierarchicMeshData | None = None,
        norm: str | None = None,
    ):
        if n_levels < 2:
            raise ValueError("a U-Net needs at least two levels.")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if radius is None and (mode == "gno" or message_kind == "monet"):
            raise ValueError(f"a {mode} {message_kind!r} U-Net needs a radius.")
        pool = ("ball" if mode == "gno" else "measure") if pool is None else pool
        unpool = ("ball" if mode == "gno" else "copy") if unpool is None else unpool
        if (pool in BY_BALL) != (mode == "gno") or (unpool in BY_BALL) != (
            mode == "gno"
        ):
            raise ValueError(
                f"mode {mode!r} pools by "
                f"{'distance' if mode == 'gno' else 'parenthood'}: "
                f"got pool={pool!r}, unpool={unpool!r}."
            )
        self.dim = int(dim)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.n_levels = int(n_levels)
        self.mode = mode
        self.radius = None if radius is None else float(radius)
        self.radii = tuple(
            None
            if radius is None
            else float(radius * radius_growth ** (n_levels - 1 - level))
            for level in range(n_levels)
        )
        self.hierarchy = hierarchy
        keys = iter(scimba.random.split(key, 4 * n_levels * (blocks_per_level + 2)))

        def blocks(level):
            return tuple(
                _Block(
                    build_layer(
                        mode,
                        message_kind,
                        update_kind,
                        hidden_channels,
                        dim,
                        next(keys),
                        self.radii[level],
                        activation,
                        message_kwargs,
                        update_kwargs,
                    ),
                    _block_norm(norm, hidden_channels, mode),
                )
                for _ in range(blocks_per_level)
            )

        # Levels coarsest (0) to finest; transition k pools with level k + 1's radius.
        self.lift = ChannelMLP(in_channels, hidden_channels, next(keys), n_layers=1)
        self.project = ChannelMLP(hidden_channels, out_channels, next(keys))
        self.down_blocks = tuple(blocks(level + 1) for level in range(n_levels - 1))
        self.pools = tuple(
            GraphPooling(
                k,
                pool,
                hidden_channels,
                dim=dim,
                radius=self.radii[k + 1],
                key=next(keys),
            )
            for k in range(n_levels - 1)
        )
        self.bottom = blocks(0)
        self.unpools = tuple(
            GraphUnpooling(
                k,
                unpool,
                hidden_channels,
                dim=dim,
                radius=self.radii[k + 1],
                key=next(keys),
            )
            for k in range(n_levels - 1)
        )
        self.fuse = tuple(
            ChannelMLP(2 * hidden_channels, hidden_channels, next(keys), n_layers=1)
            for _ in range(n_levels - 1)
        )
        self.up_blocks = tuple(blocks(level + 1) for level in range(n_levels - 1))

    def __call__(
        self, f: NDARRAY_TYPE, hierarchy: HierarchicMeshData | None = None
    ) -> NDARRAY_TYPE:
        """The U-Net on a hierarchy, stored or given here."""
        hierarchy = self.hierarchy if hierarchy is None else hierarchy
        if hierarchy is None:
            raise ValueError("no hierarchy: store one or pass it to the call.")
        if hierarchy.n_levels != self.n_levels:
            raise ValueError(
                f"built for {self.n_levels} levels, given {hierarchy.n_levels}."
            )
        levels = hierarchy.levels
        finest = self.n_levels - 1
        # One neighbourhood per level, shared by its blocks down and up.
        pairs = [self.bottom[0].layer.pairs(levels[0])] + [
            self.down_blocks[level - 1][0].layer.pairs(levels[level])
            for level in range(1, finest + 1)
        ]
        h = self.lift(f)
        skips = []
        for level in range(finest, 0, -1):
            for block in self.down_blocks[level - 1]:
                h = block(h, levels[level], pairs[level])
            skips.append(h)
            h = self.pools[level - 1](h, hierarchy)
        for block in self.bottom:
            h = block(h, levels[0], pairs[0])
        for level in range(1, finest + 1):
            h = self.unpools[level - 1](h, hierarchy)
            h = self.fuse[level - 1](scimba.xp.concatenate([h, skips.pop()], axis=-1))
            for block in self.up_blocks[level - 1]:
                h = block(h, levels[level], pairs[level])
        return self.project(h)

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count.
        """
        blocks = list(self.bottom)
        for group in self.down_blocks + self.up_blocks:
            blocks.extend(group)
        parts = (
            [self.lift.mlp, self.project.mlp]
            + blocks
            + list(self.pools)
            + list(self.unpools)
            + [fuse.mlp for fuse in self.fuse]
        )
        return sum(p.ndof() for p in parts)


class GraphOperator(AbstractNeuralOperator):
    """A graph network pinned to one graph: the discrete family's ``(u, mu)`` call.

    Jit it as an argument (``scimba.jit(lambda op, u: scimba.vmap(op)(u))(op, u)``),
    never closed over (``scimba.jit(scimba.vmap(op))``).

    Args:
        network: A :class:`GraphNetwork` or :class:`GraphUNet` (weights only).
        graph: The ``MeshData`` (network) or ``HierarchicMeshData`` (U-Net)
            it answers on.
    """

    def __init__(self, network: GraphNetwork | GraphUNet, graph: Any):
        self.network = network
        self.graph = graph

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Apply the network on the pinned graph."""
        return self.network(u, self.graph)


__all__ = [
    "MODES",
    "MESSAGE_KINDS",
    "UPDATE_KINDS",
    "build_layer",
    "GraphNetwork",
    "GraphUNet",
    "GraphOperator",
]
