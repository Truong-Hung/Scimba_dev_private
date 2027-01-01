r"""Geometric pooling and unpooling between two levels of a nested mesh hierarchy.

``pool: h_P = combine_c phi(h_c, x_c - x_P)``, ``unpool: h_c = psi(h_P, x_c - x_P)``,
over the children of a cell (graph mode) or a precomputed cross ball (operator
mode).
"""

from __future__ import annotations

from typing import Sequence

import scimba
from scimba_jax.neural_operator.data_for_no.hierarchic_mesh_data import (
    HierarchicMeshData,
)
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

POOL_KINDS = ("mean", "measure", "learned", "ball", "ball_learned")
UNPOOL_KINDS = ("copy", "learned", "ball", "ball_learned")
LEARNED = ("learned", "ball_learned")
BY_BALL = ("ball", "ball_learned")


def _measures(level: MeshData) -> NDARRAY_TYPE:
    """Cell measures times density: the quadrature weight of every cell."""
    return level.integration_weights() * level.density


class GraphPooling(ScimbaPytree):
    """Fine -> coarse, across one transition of a nested hierarchy.

    Args:
        transition: ``k`` for ``levels[k + 1] -> levels[k]``.
        kind: ``"mean"``, ``"measure"``, ``"learned"`` (by parenthood) or
            ``"ball"``, ``"ball_learned"`` (by distance).
        in_channels: Feature width on the fine level.
        out_channels: Feature width on the coarse level; must equal
            ``in_channels`` unless the kind is learned.
        dim: Ambient dimension (read by the learned kinds).
        radius: The ball's radius, one of the hierarchy's ``cross_radii``,
            for the kinds by distance.
        hidden_sizes: The learned MLP's hidden widths.
        activation: Its nonlinearity.
        key: A random state.
        hierarchy: The hierarchy to store; ``None`` means it comes with the call.

    Raises:
        ValueError: an unknown kind, a width change without a learned map, or
            a ball without a radius.
    """

    def __init__(
        self,
        transition: int,
        kind: str = "measure",
        in_channels: int = 1,
        out_channels: int | None = None,
        dim: int = 2,
        radius: float | None = None,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        hierarchy: HierarchicMeshData | None = None,
    ):
        if kind not in POOL_KINDS:
            raise ValueError(f"kind must be one of {POOL_KINDS}, got {kind!r}.")
        out_channels = in_channels if out_channels is None else out_channels
        if kind not in LEARNED and out_channels != in_channels:
            raise ValueError(
                f"a {kind!r} pooling keeps the width: {in_channels} -> {out_channels} "
                "needs a learned kind."
            )
        if kind in BY_BALL and radius is None:
            raise ValueError(f"a {kind!r} pooling needs a radius.")
        self.transition = int(transition)
        self.kind = kind
        self.radius = None if radius is None else float(radius)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.dim = int(dim)
        self.hierarchy = hierarchy
        self.net = (
            MLP(
                in_size=in_channels + dim,
                out_size=out_channels,
                hidden_sizes=list(hidden_sizes),
                activation=activation,
                key=key,
            )
            if kind in LEARNED
            else None
        )

    def __call__(
        self, f: NDARRAY_TYPE, hierarchy: HierarchicMeshData | None = None
    ) -> NDARRAY_TYPE:
        """Pool fine-cell features onto the coarse cells."""
        hierarchy = self.hierarchy if hierarchy is None else hierarchy
        if hierarchy is None:
            raise ValueError("no hierarchy: store one or pass it to the call.")
        k = self.transition
        if self.kind == "mean":
            return hierarchy.restrict_mean(k, f)
        coarse, fine = hierarchy.levels[k], hierarchy.levels[k + 1]
        if self.kind in BY_BALL:
            coarse_index, fine_index, _ = hierarchy.cross_ball(k, self.radius)
        else:
            fine_index = scimba.xp.arange(fine.n_nodes)
            coarse_index = hierarchy.parents[k]
        mu = _measures(fine)[fine_index]
        values = f[fine_index]
        if self.net is not None:
            delta = fine.point_cloud[fine_index] - coarse.point_cloud[coarse_index]
            values = scimba.vmap(self.net)(
                scimba.xp.concatenate([values, delta], axis=-1)
            )
        total = scimba.at(scimba.xp.zeros((coarse.n_nodes,), dtype=mu.dtype))[
            coarse_index
        ].add(mu)
        pooled = scimba.at(
            scimba.xp.zeros((coarse.n_nodes, values.shape[1]), dtype=values.dtype)
        )[coarse_index].add(values * mu[:, None])
        return pooled / scimba.xp.maximum(total, 1e-30)[:, None]

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count (zero for the parameter-free kinds).
        """
        return 0 if self.net is None else self.net.ndof()


class GraphUnpooling(ScimbaPytree):
    """Coarse -> fine, across one transition of a nested hierarchy.

    Args:
        transition: ``k`` for ``levels[k] -> levels[k + 1]``.
        kind: ``"copy"``, ``"learned"`` (by parenthood) or ``"ball"``,
            ``"ball_learned"`` (by distance).
        in_channels: Feature width on the coarse level.
        out_channels: Feature width on the fine level; must equal
            ``in_channels`` unless the kind is learned.
        dim: Ambient dimension (read by the learned kinds).
        radius: The ball's radius, one of the hierarchy's ``cross_radii``,
            for the kinds by distance.
        hidden_sizes: The learned MLP's hidden widths.
        activation: Its nonlinearity.
        key: A random state.
        hierarchy: The hierarchy to store; ``None`` means it comes with the call.

    Raises:
        ValueError: an unknown kind, a width change without a learned map, or
            a ball without a radius.
    """

    def __init__(
        self,
        transition: int,
        kind: str = "copy",
        in_channels: int = 1,
        out_channels: int | None = None,
        dim: int = 2,
        radius: float | None = None,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        hierarchy: HierarchicMeshData | None = None,
    ):
        if kind not in UNPOOL_KINDS:
            raise ValueError(f"kind must be one of {UNPOOL_KINDS}, got {kind!r}.")
        out_channels = in_channels if out_channels is None else out_channels
        if kind not in LEARNED and out_channels != in_channels:
            raise ValueError(
                f"a {kind!r} unpooling keeps the width: {in_channels} -> "
                f"{out_channels} needs a learned kind."
            )
        if kind in BY_BALL and radius is None:
            raise ValueError(f"a {kind!r} unpooling needs a radius.")
        self.transition = int(transition)
        self.kind = kind
        self.radius = None if radius is None else float(radius)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.dim = int(dim)
        self.hierarchy = hierarchy
        self.net = (
            MLP(
                in_size=in_channels + dim,
                out_size=out_channels,
                hidden_sizes=list(hidden_sizes),
                activation=activation,
                key=key,
            )
            if kind in LEARNED
            else None
        )

    def __call__(
        self, f: NDARRAY_TYPE, hierarchy: HierarchicMeshData | None = None
    ) -> NDARRAY_TYPE:
        """Unpool coarse-cell features onto the fine cells."""
        hierarchy = self.hierarchy if hierarchy is None else hierarchy
        if hierarchy is None:
            raise ValueError("no hierarchy: store one or pass it to the call.")
        k = self.transition
        if self.kind == "copy":
            return hierarchy.prolong(k, f)
        coarse, fine = hierarchy.levels[k], hierarchy.levels[k + 1]
        if self.kind == "learned":
            return self.at(fine.point_cloud, f, hierarchy, hierarchy.parents[k])
        # By distance: the pooling's cross-ball table, read the other way.
        coarse_index, fine_index, _ = hierarchy.cross_ball(k, self.radius)
        mu = _measures(coarse)[coarse_index]
        values = f[coarse_index]
        if self.net is not None:
            delta = fine.point_cloud[fine_index] - coarse.point_cloud[coarse_index]
            values = scimba.vmap(self.net)(
                scimba.xp.concatenate([values, delta], axis=-1)
            )
        total = scimba.at(scimba.xp.zeros((fine.n_nodes,), dtype=mu.dtype))[
            fine_index
        ].add(mu)
        unpooled = scimba.at(
            scimba.xp.zeros((fine.n_nodes, values.shape[1]), dtype=values.dtype)
        )[fine_index].add(values * mu[:, None])
        return unpooled / scimba.xp.maximum(total, 1e-30)[:, None]

    def at(
        self,
        x: NDARRAY_TYPE,
        f: NDARRAY_TYPE,
        hierarchy: HierarchicMeshData | None = None,
        parent: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """The learned unpooling read at arbitrary points of the fine domain.

        Each point reads the kernel of ``parent`` (default: nearest coarse centre).

        Args:
            x: Query points, ``(n, dim)``.
            f: Features on the coarse level, ``(n_coarse, in_channels)``.
            hierarchy: The hierarchy; ``None`` uses the stored one.
            parent: The coarse cell of every query point, ``(n,)``, or ``None``.

        Returns:
            ``(n, out_channels)``.

        Raises:
            ValueError: the kind is not learned, or no hierarchy is available.
        """
        if self.kind != "learned":
            raise ValueError("only a learned unpooling is defined off the children.")
        hierarchy = self.hierarchy if hierarchy is None else hierarchy
        if hierarchy is None:
            raise ValueError("no hierarchy: store one or pass it to the call.")
        coarse = hierarchy.levels[self.transition]
        if parent is None:
            gaps = x[:, None, :] - coarse.point_cloud[None, :, :]
            parent = scimba.xp.argmin(scimba.xp.sum(gaps * gaps, axis=-1), axis=1)
        delta = x - coarse.point_cloud[parent]
        return scimba.vmap(self.net)(scimba.xp.concatenate([f[parent], delta], axis=-1))

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count (zero for ``"copy"``).
        """
        return 0 if self.net is None else self.net.ndof()


__all__ = ["POOL_KINDS", "UNPOOL_KINDS", "BY_BALL", "GraphPooling", "GraphUnpooling"]
