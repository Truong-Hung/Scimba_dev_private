"""Nested cell-graph data for multilevel neural operators, coarse to fine.

Parent maps between levels make pooling and unpooling gathers and scatters.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
)
from scimba_jax.mapping.mesh_hierarchy import MeshHierarchy
from scimba_jax.neural_operator.data_for_no.mesh_data import MeshData
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class GraphTransferInfo(NamedTuple):
    """Sparse indices that connect two consecutive graph levels.

    Attributes:
        parent_of: For every fine cell, its coarse parent.
        children: Fine-cell indices, stably grouped by coarse parent.
        child_offsets: CSR offsets into ``children``; the children of coarse
            cell ``c`` are ``children[offsets[c]:offsets[c + 1]]``.
    """

    parent_of: scimba.xp.ndarray
    children: scimba.xp.ndarray
    child_offsets: scimba.xp.ndarray


def _block_parent_map(
    coarse: BlockStructuredMesh, fine: BlockStructuredMesh
) -> np.ndarray:
    """Map fine cells to coarse cells for two equally patched block meshes."""
    if len(coarse.meshes) != len(fine.meshes):
        raise ValueError(
            "Block hierarchy levels need the same number of macro patches: "
            f"got {len(coarse.meshes)} and {len(fine.meshes)}."
        )

    parents, coarse_offset, fine_offset = [], 0, 0
    for patch, (coarse_mesh, fine_mesh) in enumerate(
        zip(coarse.meshes, fine.meshes, strict=True)
    ):
        coarse_shape = np.asarray(coarse_mesh.n_cells, dtype=np.int32)
        fine_shape = np.asarray(fine_mesh.n_cells, dtype=np.int32)
        if coarse_shape.shape != fine_shape.shape or np.any(fine_shape % coarse_shape):
            raise ValueError(
                f"Patch {patch} is not nested: fine cells {tuple(fine_shape)} "
                f"must be an integer refinement of coarse cells {tuple(coarse_shape)}."
            )
        ratio = fine_shape // coarse_shape
        fine_multi = np.stack(
            np.unravel_index(np.arange(fine_mesh.n_cells_total), tuple(fine_shape)),
            axis=1,
        )
        parent_multi = fine_multi // ratio
        parent_local = np.ravel_multi_index(parent_multi.T, tuple(coarse_shape))
        parents.append(parent_local + coarse_offset)
        coarse_offset += coarse_mesh.n_cells_total
        fine_offset += fine_mesh.n_cells_total

    parent = np.concatenate(parents, dtype=np.int32)
    if len(parent) != fine_offset:
        raise RuntimeError("Internal block-hierarchy parent map size mismatch.")
    return parent


def _real(level: MeshData) -> int:
    """Number of real (not padded) nodes of a level."""
    return int(np.asarray(level.valid_node).sum())


def _radii_per_level(ball_radii, n_levels: int) -> list[tuple[float, ...]]:
    """One tuple of radii per level, from a flat sequence or a per-level one."""
    radii = list(ball_radii)
    if all(np.ndim(r) == 0 for r in radii):
        return [tuple(float(r) for r in radii)] * n_levels
    if len(radii) != n_levels:
        raise ValueError(
            f"per-level ball_radii need {n_levels} entries, got {len(radii)}."
        )
    return [tuple(float(r) for r in level) for level in radii]


class LevelHierarchy:
    """Level access and parent/child transfers shared by the graph hierarchies.

    Field-less mixin: a subclass holds ``levels``, ``parents``, ``children``
    and ``child_offsets`` and names its items (``_ITEM``, ``_ITEMS``,
    ``_size``).
    """

    _ITEM = "cell"
    _ITEMS = "nodes"

    @staticmethod
    def _size(level: Any) -> int:
        return level.n_nodes

    @property
    def n_levels(self) -> int:
        """Number of levels."""
        return len(self.levels)

    @property
    def coarsest(self) -> Any:
        """The coarsest level."""
        return self.levels[0]

    @property
    def finest(self) -> Any:
        """The finest level."""
        return self.levels[-1]

    def transfer_info(self, transition: int) -> GraphTransferInfo:
        """Return both directions (CSR children, parents) of one transition."""
        self._parents_for(transition)
        return GraphTransferInfo(
            parent_of=self.parents[transition],
            children=self.children[transition],
            child_offsets=self.child_offsets[transition],
        )

    def _check_item(self, level: int, item: int, low: int, high: int) -> None:
        if not low <= level < high:
            raise IndexError(f"level must be in [{low}, {high - 1}], got {level}.")
        size = self._size(self.levels[level])
        if not 0 <= item < size:
            raise IndexError(f"{self._ITEM} must be in [0, {size - 1}], got {item}.")

    def parent_of(self, level: int, item: int) -> int:
        """Return the parent of one item at a finer hierarchy level.

        Args:
            level: Current fine level, in ``1 .. n_levels - 1``.
            item: Item (cell, graph node or point) index at that level.

        Returns:
            The corresponding index at ``level - 1``.
        """
        self._check_item(level, item, 1, self.n_levels)
        return int(self.parents[level - 1][item])

    def children_of(self, level: int, item: int) -> scimba.xp.ndarray:
        """Return the children of one item at a coarser hierarchy level.

        Args:
            level: Current coarse level, in ``0 .. n_levels - 2``.
            item: Item index at that level.

        Returns:
            Fine indices at ``level + 1``.
        """
        self._check_item(level, item, 0, self.n_levels - 1)
        offsets = self.child_offsets[level]
        start, end = int(offsets[item]), int(offsets[item + 1])
        return self.children[level][start:end]

    def _checked_values(self, level: int, values: Any, which: str) -> int:
        size = self._size(self.levels[level])
        if values.shape[0] != size:
            raise ValueError(
                f"values has {values.shape[0]} {which} {self._ITEMS}, expected {size}."
            )
        return size

    def prolong(self, transition: int, values: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Copy coarse features onto their children by indexed gather.

        Args:
            transition: Connection ``levels[k] -> levels[k + 1]``.
            values: Features on the coarse level, shape ``(n_coarse, ...)``.

        Returns:
            Features on the fine level.
        """
        parent = self._parents_for(transition)
        self._checked_values(transition, values, "coarse")
        return values[parent]

    def restrict_mean(
        self, transition: int, values: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Average fine features into their parents (primal pooling).

        Args:
            transition: Connection ``levels[k] -> levels[k + 1]``.
            values: Features on the fine level, shape ``(n_fine, ...)``.

        Returns:
            Features on the coarse level.
        """
        parent = self._parents_for(transition)
        coarse = self._size(self.levels[transition])
        self._checked_values(transition + 1, values, "fine")
        result = scimba.xp.zeros((coarse,) + values.shape[1:], dtype=values.dtype)
        result = scimba.at(result)[parent].add(values)
        counts = scimba.xp.bincount(parent, length=coarse).astype(values.dtype)
        return result / counts.reshape((coarse,) + (1,) * (values.ndim - 1))

    def _parents_for(self, transition: int) -> scimba.xp.ndarray:
        if not 0 <= transition < self.n_levels - 1:
            raise IndexError(
                f"transition must be in [0, {self.n_levels - 2}], got {transition}."
            )
        return self.parents[transition]


class HierarchicMeshData(LevelHierarchy, ScimbaPytree):
    """A nested hierarchy of sparse cell graphs, ordered coarsest to finest.

    ``parents[k]`` maps each node of ``levels[k + 1]`` to its parent in
    ``levels[k]``. Padded levels pad the parent maps and cross balls too.

    Args:
        levels: Cell graph data, coarsest first.
        parents: Per consecutive pair, a fine-to-coarse index vector (all
            fine nodes, or the real ones of a padded level).
        cross_radii: Radii of the balls searched between consecutive levels.
        cross_capacity: Their sizes, an int or ``{radius: int}``; ``None`` keeps
            the exact sizes.

    Raises:
        ValueError: If the levels or their parent maps are inconsistent.
    """

    dim: int = 2
    entity: str = "cells"

    levels: tuple[MeshData, ...] = ()
    parents: tuple[scimba.xp.ndarray, ...] = ()
    children: tuple[scimba.xp.ndarray, ...] = ()
    child_offsets: tuple[scimba.xp.ndarray, ...] = ()
    cross_radii: tuple[float, ...] = ()
    cross_balls: tuple = ()

    def __init__(
        self,
        levels: Sequence[MeshData],
        parents: Sequence[scimba.xp.ndarray | np.ndarray],
        cross_radii=(),
        cross_capacity=None,
    ):
        if not levels:
            raise ValueError("A graph hierarchy needs at least one level.")
        if len(parents) != len(levels) - 1:
            raise ValueError(
                f"{len(levels)} levels need {len(levels) - 1} parent maps, "
                f"got {len(parents)}."
            )
        dim = levels[0].dim
        if any(level.dim != dim or level.entity != "cells" for level in levels):
            raise ValueError(
                "All hierarchy levels must be cell graphs with the same dimension."
            )

        checked, child_lists, offsets = [], [], []
        for transition, (parent, coarse, fine) in enumerate(
            zip(parents, levels[:-1], levels[1:], strict=True)
        ):
            indices = np.asarray(parent, dtype=np.int32)
            n_coarse, n_fine = _real(coarse), _real(fine)
            if indices.ndim != 1 or len(indices) not in (n_fine, fine.n_nodes):
                raise ValueError(
                    f"parents[{transition}] must have shape ({fine.n_nodes},) or "
                    f"({n_fine},), got {indices.shape}."
                )
            real = indices[:n_fine]
            if np.any(real < 0) or np.any(real >= n_coarse):
                raise ValueError(
                    f"parents[{transition}] contains an index outside [0, {n_coarse})."
                )
            if len(np.unique(real)) != n_coarse:
                raise ValueError(
                    f"parents[{transition}] leaves at least one coarse cell unmapped."
                )
            if fine.n_nodes > n_fine:
                if coarse.n_nodes == n_coarse:
                    raise ValueError(
                        f"level {transition + 1} is padded and level {transition} "
                        "is not: the padded fine nodes need a padded coarse parent."
                    )
                indices = np.concatenate(
                    [real, np.full(fine.n_nodes - n_fine, coarse.n_nodes - 1)]
                ).astype(np.int32)
            checked.append(scimba.xp.asarray(indices, dtype=scimba.xp.int32))
            child_lists.append(
                scimba.xp.asarray(
                    np.argsort(indices, kind="stable"), dtype=scimba.xp.int32
                )
            )
            offsets.append(
                scimba.xp.asarray(
                    np.concatenate(
                        ([0], np.cumsum(np.bincount(indices, minlength=coarse.n_nodes)))
                    ),
                    dtype=scimba.xp.int32,
                )
            )

        self.dim = dim
        self.entity = "cells"
        self.levels = tuple(levels)
        self.parents = tuple(checked)
        self.children = tuple(child_lists)
        self.child_offsets = tuple(offsets)

        # Fine cells within `r` of each coarse centre, searched once here.
        radii = tuple(
            float(r) for r in np.asarray(cross_radii, dtype=float).reshape(-1)
        )
        if any(r <= 0 for r in radii):
            raise ValueError(f"cross_radii must be positive, got {radii}.")
        self.cross_radii = radii
        self.cross_balls = tuple(
            tuple(
                self._pad_cross_ball(
                    transition,
                    r,
                    self._search_cross_ball(transition, r),
                    cross_capacity,
                )
                for r in radii
            )
            for transition in range(len(levels) - 1)
        )

    def _pad_cross_ball(self, transition, radius, ball, capacity):
        """Pad one cross-level ball to its declared size with loop pairs."""
        cap = capacity.get(radius) if isinstance(capacity, dict) else capacity
        size = int(ball[0].shape[0])
        if cap is None or int(cap) == size:
            return ball
        cap = int(cap)
        coarse, fine = self.levels[transition], self.levels[transition + 1]
        if cap < size:
            raise ValueError(
                f"cross_capacity[{radius}]={cap} is too small: "
                f"the ball has {size} pairs."
            )
        if coarse.n_nodes == _real(coarse) or fine.n_nodes == _real(fine):
            raise ValueError(
                "padding a cross ball needs padded nodes on both levels to loop on."
            )
        fills = (coarse.n_nodes - 1, fine.n_nodes - 1, 0.0)
        return tuple(
            scimba.xp.concatenate(
                [col, scimba.xp.full((cap - size,), fill, dtype=col.dtype)]
            )
            for col, fill in zip(ball, fills)
        )

    def _search_cross_ball(
        self, transition: int, radius: float
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """Fine cells within ``radius`` of each coarse centre, eagerly."""
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial import cKDTree

        coarse, fine = self.levels[transition], self.levels[transition + 1]
        # Real nodes only: a padded node is nobody's neighbour.
        coarse_points = np.asarray(coarse.point_cloud)[: _real(coarse)]
        fine_points = np.asarray(fine.point_cloud)[: _real(fine)]
        if fine.ball_distance == "geodesic":
            graph = fine._edge_lengths_graph()
            anchors = cKDTree(fine_points).query(coarse_points)[1]
            hops = np.linalg.norm(fine_points[anchors] - coarse_points, axis=1)
            rows, cols, dist = [], [], []
            # Bounded search per chunk of anchors; the anchor is in the ball too.
            for start in range(0, len(anchors), 256):
                block = np.arange(start, min(start + 256, len(anchors)))
                from_anchor = np.atleast_2d(
                    dijkstra(
                        graph, directed=False, indices=anchors[block], limit=radius
                    )
                )
                total = from_anchor + hops[block][:, None]
                local, inside = np.nonzero(total <= radius)
                rows.append(block[local].astype(np.int32))
                cols.append(inside.astype(np.int32))
                dist.append(total[local, inside])
        else:
            tree = cKDTree(fine_points)
            rows, cols, dist = [], [], []
            for c, lists in enumerate(tree.query_ball_point(coarse_points, radius)):
                inside = np.asarray(lists, dtype=np.int32)
                rows.append(np.full(len(inside), c, dtype=np.int32))
                cols.append(inside)
                dist.append(
                    np.linalg.norm(fine_points[inside] - coarse_points[c], axis=1)
                )
        rows, cols, dist = (np.concatenate(x) for x in (rows, cols, dist))
        return (
            scimba.xp.asarray(rows, dtype=scimba.xp.int32),
            scimba.xp.asarray(cols, dtype=scimba.xp.int32),
            scimba.xp.asarray(dist, dtype=fine.point_cloud.dtype),
        )

    def cross_ball(
        self, transition: int, radius: float
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """Read a cross-level ball precomputed at construction.

        Args:
            transition: ``k`` for the pair ``levels[k]``, ``levels[k + 1]``.
            radius: one of the ``cross_radii`` declared at construction.

        Returns:
            ``(coarse, fine, distances)``, as in :meth:`_search_cross_ball`.

        Raises:
            ValueError: the radius was not declared.
        """
        for index, declared in enumerate(self.cross_radii):
            if declared == float(radius):
                return self.cross_balls[transition][index]
        raise ValueError(
            f"no cross-level ball of radius {radius} was precomputed; declared "
            f"cross_radii are {self.cross_radii}."
        )

    @classmethod
    def from_mesh_hierarchy(
        cls,
        hierarchy: MeshHierarchy,
        ref_quad,
        ball_radii=(),
        ball_distance: str = "euclidean",
        cross_radii=(),
        capacities=None,
        cross_capacity=None,
    ) -> "HierarchicMeshData":
        """Make graph levels from a nested :class:`~mapping.MeshHierarchy`.

        Args:
            hierarchy: Nested macro meshes, coarsest first.
            ref_quad: Quadrature used to instantiate each ``UnstructuredMesh``.
            ball_radii: Ball radii, one flat sequence or one per level (coarsest
                first).
            ball_distance: ``"euclidean"`` or ``"geodesic"``.
            cross_radii: Radii of the balls between consecutive levels.
            capacities: One ``MeshData`` capacity dict per level, or ``None``.
            cross_capacity: Declared sizes of the cross balls.

        Returns:
            The corresponding hierarchy of cell graphs.
        """
        per_level = _radii_per_level(ball_radii, hierarchy.n_levels)
        capacities = capacities or [None] * hierarchy.n_levels
        graphs = [
            MeshData(
                dim=macro.dim,
                mesh=UnstructuredMesh(
                    nodes=np.asarray(macro.nodes),
                    cells=np.asarray(macro.cells),
                    ref_quad=ref_quad,
                    order=macro.order,
                ),
                entity="cells",
                ball_radii=radii,
                ball_distance=ball_distance,
                capacity=capacity,
            )
            for macro, radii, capacity in zip(
                hierarchy.levels, per_level, capacities, strict=True
            )
        ]
        parents = [hierarchy.parent_of(level) for level in range(1, hierarchy.n_levels)]
        return cls(graphs, parents, cross_radii, cross_capacity)

    @classmethod
    def from_block_meshes(
        cls, meshes: Sequence[BlockStructuredMesh]
    ) -> "HierarchicMeshData":
        """Build a hierarchy from nested block-structured meshes.

        Same macro patches on every level; integral refinement factors per patch.

        Args:
            meshes: ``BlockStructuredMesh`` levels, coarsest first.

        Returns:
            A cell-graph hierarchy with exact local pooling/unpooling maps.
        """
        if not meshes:
            raise ValueError("A block graph hierarchy needs at least one mesh.")
        if not all(isinstance(mesh, BlockStructuredMesh) for mesh in meshes):
            raise TypeError(
                "from_block_meshes expects only BlockStructuredMesh levels."
            )
        graphs = [
            MeshData(dim=mesh.meshes[0].dim, mesh=mesh, entity="cells")
            for mesh in meshes
        ]
        parents = [
            _block_parent_map(coarse, fine)
            for coarse, fine in zip(meshes[:-1], meshes[1:], strict=True)
        ]
        return cls(graphs, parents)

    @classmethod
    def from_gmsh_points(
        cls,
        boundary: Any,
        ref_quad,
        n_levels: int = 3,
        order: int = 2,
        mesh_size: float | None = None,
        smooth: bool = True,
        holes: list[Any] | None = None,
        holes_smooth: bool = True,
        ball_radii=(),
        ball_distance: str = "euclidean",
    ) -> "HierarchicMeshData":
        """Generate a nested graph hierarchy from a Gmsh point boundary.

        Gmsh meshes the coarsest level only; finer levels are nested refinements.
        """
        from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy_from_points

        hierarchy = mesh_hierarchy_from_points(
            boundary=boundary,
            n_levels=n_levels,
            order=order,
            mesh_size=mesh_size,
            smooth=smooth,
            holes=holes,
            holes_smooth=holes_smooth,
        )
        return cls.from_mesh_hierarchy(hierarchy, ref_quad, ball_radii, ball_distance)

    @classmethod
    def from_gmsh_curve(
        cls,
        curve,
        ref_quad,
        n_levels: int = 3,
        order: int = 2,
        mesh_size: float | None = None,
        n_boundary: int = 200,
        t_range: tuple[float, float] = (0.0, 1.0),
    ) -> "HierarchicMeshData":
        """Generate a nested graph hierarchy from a Gmsh curve boundary."""
        from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy_from_curve

        hierarchy = mesh_hierarchy_from_curve(
            curve=curve,
            n_levels=n_levels,
            order=order,
            mesh_size=mesh_size,
            n_boundary=n_boundary,
            t_range=t_range,
        )
        return cls.from_mesh_hierarchy(hierarchy, ref_quad)
