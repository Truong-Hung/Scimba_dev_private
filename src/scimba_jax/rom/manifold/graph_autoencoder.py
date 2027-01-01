"""A graph autoencoder as a feature manifold (phase M3).

``decode(z) = free * phi(z)`` with ``phi`` a :class:`GraphDecoder`: a dense
stem onto the nodes of the coarsest level, then per level an unpooling and
message-passing blocks, up to the finest nodes. The levels are the nodal
graphs (:class:`~scimba_jax.neural_operator.data_for_no.mesh_data.MeshData`,
``entity="nodes"``) of a nested family of FE spaces, and the unpooling is the
prolongation ``P`` of the multigrid transfer between them
(:func:`~scimba_jax.linear_approximation.transfer.hierarchy.transfer_between_spaces`),
the pooling of the encoder its injection. The cell hierarchy of the graph
U-Net (``GraphPooling``, parent maps of cells) is not used: its transfer is a
copy of a cell value, and nodal values need the finite element interpolation
the multigrid transfers are.

The message-passing layers have no restricted evaluation (a layer reads the
whole graph), so the decoder has no ``at``: a sampled solve decodes all
``N`` nodes and the report says ``O(N)``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between_spaces
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.neural_operator.layers.channel_mlp import ChannelMLP
from scimba_jax.neural_operator.layers.graph_based.networks import build_layer
from scimba_jax.nonlinear_approximation.networks.activations import (
    activation_function,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.rom.manifold.base import FeatureManifold
from scimba_jax.rom.manifold.networks import NetworkFeatures
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "GraphDecoder",
    "GraphEncoder",
    "NodalHierarchy",
    "graph_autoencoder",
    "nodal_hierarchy",
]


class NodalHierarchy(ScimbaPytree):
    """Nested nodal graphs and the transfers between them, coarse to fine.

    Args:
        graphs: One nodal ``MeshData`` per level, coarsest first.
        transfers: ``transfers[k]`` moves level ``k`` to level ``k + 1``.
    """

    def __init__(self, graphs: Sequence[Any], transfers: Sequence[Any]):
        self.graphs = tuple(graphs)
        self.transfers = tuple(transfers)

    @property
    def n_levels(self) -> int:
        """Number of levels.

        Returns:
            The number of graphs.
        """
        return len(self.graphs)


def nodal_hierarchy(
    spaces: Sequence[Any], children_of: Sequence[Any] | None = None, check: bool = True
) -> NodalHierarchy:
    """The nodal graphs and multigrid transfers of nested Q1 spaces.

    Args:
        spaces: ``VariablesFE`` of degree 1, coarsest first, nested.
        children_of: One children table per transition for nested unstructured
            meshes (see ``transfer_between_spaces``), or None (Cartesian).
        check: Verify that the graph nodes are the DOFs (the prolongation of
            the coarse node coordinates must be the fine ones).

    Returns:
        The hierarchy.

    Raises:
        ValueError: With fewer than two levels, or when a graph's nodes are
            not the DOFs of its space.
    """
    if len(spaces) < 2:
        raise ValueError("a hierarchy needs at least two levels")
    tables = [None] * (len(spaces) - 1) if children_of is None else list(children_of)
    graphs = [MeshData(int(s.mesh.dim), s.mesh, entity="nodes") for s in spaces]
    transfers = [
        transfer_between_spaces(c, f, t)
        for c, f, t in zip(spaces[:-1], spaces[1:], tables)
    ]
    if check:
        for space, graph in zip(spaces, graphs):
            if graph.n_nodes != int(space.dofsl.shape[0]):
                raise ValueError(
                    f"{graph.n_nodes} graph nodes for {space.dofsl.shape[0]} DOFs: "
                    "the nodal graph needs a degree-1 space"
                )
        for k, transfer in enumerate(transfers):
            fine = np.asarray(transfer.prolong(graphs[k].point_cloud))
            if not np.allclose(fine, np.asarray(graphs[k + 1].point_cloud), atol=1e-10):
                raise ValueError(
                    f"level {k}: the graph nodes are not in the DOF order of the "
                    "transfer"
                )
    return NodalHierarchy(graphs, transfers)


def _blocks(
    hierarchy: NodalHierarchy, hidden: int, n_blocks: int, key: Any, **kwargs: Any
) -> tuple:
    """``n_blocks`` message-passing layers per level, coarsest level first."""
    keys = iter(scimba.random.split(key, hierarchy.n_levels * n_blocks))
    dim = int(hierarchy.graphs[0].dim)
    return tuple(
        tuple(
            build_layer(channels=hidden, dim=dim, key=next(keys), **kwargs)
            for _ in range(n_blocks)
        )
        for _ in range(hierarchy.n_levels)
    )


def _apply(blocks: tuple, h: Any, graph: Any) -> Any:
    """Residual message-passing blocks of one level (``h + layer(h)``)."""
    pairs = blocks[0].pairs(graph) if blocks else None
    for layer in blocks:
        h = h + layer(h, graph, pairs=pairs)
    return h


class GraphDecoder(ScimbaPytree):
    """``z ->`` a nodal field: stem, then per level unpooling and blocks, readout.

    Args:
        hierarchy: The :class:`NodalHierarchy`; its finest level is the space.
        channels: Channels of the field (the variables of the space).
        r: Size of the latent ``z``.
        key: A PRNG state.
        hidden_channels: Width of the node features.
        blocks_per_level: Message-passing layers at every level.
        activation: Name of the stem's and the layers' nonlinearity.
        mode: ``"gnn"`` (the mesh edges) or ``"gno"`` (a ball, needs
            ``radius`` in the graphs' ``ball_radii``).
        message_kind: ``"mp"``, ``"kernel"``, ``"sage"`` or ``"monet"``.
        update_kind: ``"mlp"``, ``"activation"``, ``"sage"``, ``"gin"``, ``"gru"``.
        radius: For ``mode="gno"``.
    """

    def __init__(
        self,
        hierarchy: NodalHierarchy,
        channels: int,
        r: int,
        key: Any,
        hidden_channels: int = 8,
        blocks_per_level: int = 1,
        activation: str = "gelu",
        mode: str = "gnn",
        message_kind: str = "mp",
        update_kind: str = "mlp",
        radius: float | None = None,
    ):
        k_stem, k_blocks, k_out = scimba.random.split(key, 3)
        self.hierarchy = hierarchy
        self.channels = int(channels)
        self.hidden = int(hidden_channels)
        coarsest = hierarchy.graphs[0].n_nodes
        self.stem = Linear(r, coarsest * self.hidden, key=k_stem)
        self.blocks = _blocks(
            hierarchy,
            self.hidden,
            blocks_per_level,
            k_blocks,
            mode=mode,
            message_kind=message_kind,
            update_kind=update_kind,
            radius=radius,
            activation=activation,
        )
        self.readout = ChannelMLP(self.hidden, channels, k_out, n_layers=1)
        self.activation = activation_function(activation)

    @property
    def n_out(self) -> int:
        """The size of the decoded field, ``N``.

        Returns:
            ``n_nodes * channels`` of the finest level.
        """
        return int(self.hierarchy.graphs[-1].n_nodes) * self.channels

    def __call__(self, z: Any) -> Any:
        """The decoded field.

        Args:
            z: ``(r,)``.

        Returns:
            ``(N,)``.
        """
        h = self.activation(self.stem(z)).reshape(-1, self.hidden)
        graphs, transfers = self.hierarchy.graphs, self.hierarchy.transfers
        h = _apply(self.blocks[0], h, graphs[0])
        for level in range(1, len(graphs)):
            h = _apply(
                self.blocks[level], transfers[level - 1].prolong(h), graphs[level]
            )
        return self.readout(h).reshape(-1)


class GraphEncoder(ScimbaPytree):
    """``u -> z``: blocks on the finest graph, pooling by injection, dense readout.

    Args:
        hierarchy: The :class:`NodalHierarchy`.
        channels: Channels of the field.
        r: Size of the latent ``z``.
        key: A PRNG state.
        hidden_channels: Width of the node features.
        blocks_per_level: Message-passing layers at every level.
        activation: Name of the nonlinearity.
        mode: See :class:`GraphDecoder`.
        message_kind: See :class:`GraphDecoder`.
        update_kind: See :class:`GraphDecoder`.
        radius: See :class:`GraphDecoder`.
    """

    def __init__(
        self,
        hierarchy: NodalHierarchy,
        channels: int,
        r: int,
        key: Any,
        hidden_channels: int = 8,
        blocks_per_level: int = 1,
        activation: str = "gelu",
        mode: str = "gnn",
        message_kind: str = "mp",
        update_kind: str = "mlp",
        radius: float | None = None,
    ):
        k_lift, k_blocks, k_out = scimba.random.split(key, 3)
        self.hierarchy = hierarchy
        self.channels = int(channels)
        self.hidden = int(hidden_channels)
        self.lift = ChannelMLP(self.channels, self.hidden, k_lift, n_layers=1)
        self.blocks = _blocks(
            hierarchy,
            self.hidden,
            blocks_per_level,
            k_blocks,
            mode=mode,
            message_kind=message_kind,
            update_kind=update_kind,
            radius=radius,
            activation=activation,
        )
        coarsest = hierarchy.graphs[0].n_nodes
        self.readout = Linear(coarsest * self.hidden, r, key=k_out)

    def __call__(self, u: Any) -> Any:
        """The latent code.

        Args:
            u: ``(N,)``.

        Returns:
            ``(r,)``.
        """
        graphs, transfers = self.hierarchy.graphs, self.hierarchy.transfers
        h = self.lift(u.reshape(-1, self.channels))
        for level in range(len(graphs) - 1, 0, -1):
            h = transfers[level - 1].restrict_primal(
                _apply(self.blocks[level], h, graphs[level])
            )
        h = _apply(self.blocks[0], h, graphs[0])
        return self.readout(h.reshape(-1))


def graph_autoencoder(
    spaces: Sequence[Any],
    r: int,
    key: Any,
    *,
    children_of: Sequence[Any] | None = None,
    hidden_channels: int = 8,
    blocks_per_level: int = 1,
    activation: str = "gelu",
    mode: str = "gnn",
    message_kind: str = "mp",
    update_kind: str = "mlp",
    radius: float | None = None,
    free: Any = None,
    inner_product: Any = None,
) -> FeatureManifold:
    """``FeatureManifold(GraphDecoder, modes=None)`` with a graph encoder.

    Args:
        spaces: Nested degree-1 ``VariablesFE``, coarsest first; the last is
            the space of the problem.
        r: Number of reduced unknowns.
        key: A PRNG state.
        children_of: Children tables of a nested unstructured hierarchy.
        hidden_channels: Width of the node features.
        blocks_per_level: Message-passing layers at every level.
        activation: Name of the nonlinearity.
        mode: ``"gnn"`` or ``"gno"``.
        message_kind: Message of the layers (see :func:`build_layer`).
        update_kind: Update of the layers.
        radius: Ball radius for ``"gno"``.
        free: ``(N,)``, 1 on the free DOFs.
        inner_product: ``X`` on the DOFs; the L2 mass if None.

    Returns:
        The manifold (weights untrained). ``decode_at`` decodes all ``N``
        nodes: the model report says ``O(N)``.
    """
    hierarchy = nodal_hierarchy(spaces, children_of)
    channels = int(spaces[-1].dofsl.shape[-1])
    k_dec, k_enc = scimba.random.split(key)
    kwargs = dict(
        hidden_channels=hidden_channels,
        blocks_per_level=blocks_per_level,
        activation=activation,
        mode=mode,
        message_kind=message_kind,
        update_kind=update_kind,
        radius=radius,
    )
    return FeatureManifold(
        NetworkFeatures(GraphDecoder(hierarchy, channels, r, k_dec, **kwargs), n_in=r),
        None,
        space=spaces[-1],
        inner_product=inner_product,
        r=r,
        encoder=GraphEncoder(hierarchy, channels, r, k_enc, **kwargs),
        free=free,
    )
