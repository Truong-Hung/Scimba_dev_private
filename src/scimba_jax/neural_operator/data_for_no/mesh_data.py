"""Sparse graphs built eagerly on the host from Scimba meshes.

Graph nodes are mesh cells (joined through interior faces, block interfaces
included) or geometric nodes (Q1 vertices, or all nodes of an unstructured mesh).
"""

from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

GraphEntity = Literal["auto", "cells", "nodes"]
BallDistance = Literal["euclidean", "geodesic"]


def _directed_unique_edges(
    pairs: np.ndarray,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """Turn undirected pairs into sorted, duplicate-free directed edges."""
    pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if not len(pairs):
        empty = scimba.xp.empty((0,), dtype=scimba.xp.int32)
        return empty, empty
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    directed = np.concatenate((pairs, pairs[:, ::-1]), axis=0)
    order = np.lexsort((directed[:, 1], directed[:, 0]))
    return scimba.xp.asarray(directed[order, 0]), scimba.xp.asarray(directed[order, 1])


def _cell_edges(mesh) -> np.ndarray:
    """Undirected adjacency between cells sharing one face."""
    faces = np.asarray(mesh.internal_faces_idx, dtype=np.int32)
    if not len(faces):
        return np.empty((0, 2), dtype=np.int32)
    left, right = mesh.face_neighbors_numpy(faces)
    pairs = np.column_stack((np.asarray(left), np.asarray(right)))
    return pairs[(pairs >= 0).all(axis=1)]


def _unstructured_nodal_edges(mesh: UnstructuredMesh) -> np.ndarray:
    """Reference-grid edges of every tensor-product unstructured cell."""
    side = mesh.order + 1
    cells = np.asarray(mesh.cells).reshape((-1,) + (side,) * mesh.dim)
    pairs = []
    for axis in range(mesh.dim):
        lower = [slice(None)] * (mesh.dim + 1)
        upper = [slice(None)] * (mesh.dim + 1)
        lower[axis + 1] = slice(None, -1)
        upper[axis + 1] = slice(1, None)
        pairs.append(
            np.column_stack((cells[tuple(lower)].ravel(), cells[tuple(upper)].ravel()))
        )
    return np.concatenate(pairs, axis=0) if pairs else np.empty((0, 2), dtype=int)


def _structured_nodal_geometry(
    mesh,
) -> tuple[scimba.xp.ndarray, np.ndarray, np.ndarray]:
    """Q1 grid vertices, edges and cell-to-vertex connectivity of one patch."""
    cell_shape = tuple(np.asarray(mesh.n_cells, dtype=int))
    node_shape = tuple(size + 1 for size in cell_shape)
    grid = np.arange(np.prod(node_shape), dtype=np.int32).reshape(node_shape)
    pairs = []
    for axis in range(mesh.dim):
        lower = [slice(None)] * mesh.dim
        upper = [slice(None)] * mesh.dim
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        pairs.append(
            np.column_stack((grid[tuple(lower)].ravel(), grid[tuple(upper)].ravel()))
        )
    cell_multi = np.stack(
        np.unravel_index(np.arange(mesh.n_cells_total), cell_shape), axis=1
    )
    corners = np.asarray(list(itertools.product((0, 1), repeat=mesh.dim)))
    cell_nodes = np.empty((mesh.n_cells_total, len(corners)), dtype=np.int32)
    for local, corner in enumerate(corners):
        cell_nodes[:, local] = np.ravel_multi_index(
            tuple(cell_multi[:, axis] + corner[axis] for axis in range(mesh.dim)),
            node_shape,
        )
    axes = [np.linspace(0.0, 1.0, size) for size in node_shape]
    logical_points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(
        -1, mesh.dim
    )
    physical_points = mesh.mapping.local_mapping(scimba.xp.asarray(logical_points))
    raw_pairs = np.concatenate(pairs, axis=0) if pairs else np.empty((0, 2), dtype=int)
    return physical_points, raw_pairs, cell_nodes


def _block_nodal_geometry(
    mesh: BlockStructuredMesh,
) -> tuple[scimba.xp.ndarray, np.ndarray, tuple[scimba.xp.ndarray, ...]]:
    """Global Q1 nodal graph of patches, merging coincident interface vertices."""
    point_parts, pair_parts, cell_parts, offsets = [], [], [], []
    offset = 0
    for patch in mesh.meshes:
        points, pairs, cells = _structured_nodal_geometry(patch)
        point_parts.append(np.asarray(points))
        pair_parts.append(pairs + offset)
        cell_parts.append(cells + offset)
        offsets.append(offset)
        offset += len(points)
    all_points = np.concatenate(point_parts, axis=0)
    scale = max(float(np.ptp(all_points, axis=0).max()), 1.0)
    tolerance = 1e-10 * scale
    buckets: dict[tuple[int, ...], int] = {}
    local_to_global = np.empty(len(all_points), dtype=np.int32)
    global_points = []
    for local, point in enumerate(all_points):
        key = tuple(np.rint(point / tolerance).astype(np.int64))
        global_index = buckets.get(key)
        if global_index is None:
            global_index = len(global_points)
            buckets[key] = global_index
            global_points.append(point)
        local_to_global[local] = global_index
    pairs = np.concatenate(pair_parts, axis=0)
    cells = tuple(
        scimba.xp.asarray(local_to_global[connectivity], dtype=scimba.xp.int32)
        for connectivity in cell_parts
    )
    return scimba.xp.asarray(global_points), local_to_global[pairs], cells


def _nodal_geometry(mesh):
    """Return point coordinates, raw edges and cell-node tables for a mesh."""
    if isinstance(mesh, UnstructuredMesh):
        return (
            scimba.xp.asarray(mesh.nodes),
            _unstructured_nodal_edges(mesh),
            scimba.xp.asarray(mesh.cells),
        )
    if isinstance(mesh, BlockStructuredMesh):
        return _block_nodal_geometry(mesh)
    return _structured_nodal_geometry(mesh)


def _bounded_dijkstra_pairs(
    graph: sparse.csr_matrix,
    sources: np.ndarray,
    radius: float,
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every ``(source, target, distance)`` with ``distance <= radius``, sorted."""
    sources = np.asarray(sources, dtype=np.int32)
    rows, cols, dist = [], [], []
    for start in range(0, len(sources), chunk):
        block = sources[start : start + chunk]
        distance = dijkstra(graph, directed=False, indices=block, limit=radius)
        distance = np.atleast_2d(distance)
        distance[np.arange(len(block)), block] = np.inf
        local, target = np.nonzero(np.isfinite(distance))
        rows.append(block[local])
        cols.append(target.astype(np.int32))
        dist.append(distance[local, target])
    if not rows:
        return (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, float))
    rows, cols, dist = map(np.concatenate, (rows, cols, dist))
    # nonzero is row-major, and the chunks follow the sources' order.
    return rows, cols, dist


@scimba.jit
def _cell_centroids(mesh) -> scimba.xp.ndarray:
    """Centroids of every cell, one compiled program per mesh treedef."""
    return scimba.vmap(mesh.cell_centroid)(scimba.xp.arange(mesh.n_cells_total))


class MeshData(ScimbaPytree):
    """A sparse graph view of a Scimba mesh.

    Args:
        dim: Ambient coordinate dimension of ``point_cloud``.
        mesh: A structured ``Mesh``, an ``UnstructuredMesh`` or a
            ``BlockStructuredMesh``.
        point_cloud: Coordinates in the entity's order; default cell centres.
        entity: ``"cells"``, ``"nodes"`` or ``"auto"`` (raises when ambiguous).
        density: Positive density at the nodes (array or callable); ``None``
            means uniform.
        ball_radii: Radii of the balls to precompute, read by :meth:`ball`.
        ball_distance: ``"euclidean"`` or ``"geodesic"`` (summed edge length).
        capacity: Padded sizes ``{"nodes", "edges", "balls"}`` (``"balls"`` an
            int or ``{radius: int}``); ``None`` keeps exact sizes.

    The mesh stays out of the pytree (:attr:`mesh`). Padded nodes come last,
    with zero measure; padded edges and ball pairs are loops on them.
    """

    dim: int = 1
    entity: str = "auto"

    point_cloud: scimba.xp.ndarray = scimba.xp.empty((0, 0))
    density: scimba.xp.ndarray = scimba.xp.empty((0,))
    senders: scimba.xp.ndarray = scimba.xp.empty((0,), dtype=scimba.xp.int32)
    receivers: scimba.xp.ndarray = scimba.xp.empty((0,), dtype=scimba.xp.int32)
    degrees: scimba.xp.ndarray = scimba.xp.empty((0,), dtype=scimba.xp.int32)
    eigenvalues: scimba.xp.ndarray = scimba.xp.empty((0,))
    eigenvectors: scimba.xp.ndarray = scimba.xp.empty((0, 0))
    measures: scimba.xp.ndarray = scimba.xp.empty((0,))
    valid_node: scimba.xp.ndarray = scimba.xp.empty((0,), dtype=bool)
    nodal_cell_connectivity = ()
    ball_radii: tuple[float, ...] = ()
    ball_distance: str = "euclidean"
    ball_senders: tuple = ()
    ball_receivers: tuple = ()
    ball_distances: tuple = ()

    def __init__(
        self,
        dim: int,
        mesh,
        point_cloud: scimba.xp.ndarray | None = None,
        entity: GraphEntity = "auto",
        density=None,
        ball_radii=(),
        ball_distance: BallDistance = "euclidean",
        capacity: dict | None = None,
    ):
        if entity not in ("auto", "cells", "nodes"):
            raise ValueError("entity must be 'auto', 'cells' or 'nodes'.")
        if ball_distance not in ("euclidean", "geodesic"):
            raise ValueError(
                "ball_distance must be 'euclidean' or 'geodesic', "
                f"got {ball_distance!r}."
            )
        self.dim = int(dim)
        self._scimba_mesh = mesh
        nodal_geometry = _nodal_geometry(mesh) if entity == "nodes" else None
        self._scimba_nodal_count = (
            int(nodal_geometry[0].shape[0]) if nodal_geometry is not None else None
        )

        if point_cloud is None:
            if entity == "nodes":
                point_cloud = nodal_geometry[0]
            else:
                entity = "cells"
                point_cloud = self._cell_centres(mesh)

        self.point_cloud = scimba.xp.asarray(point_cloud)
        if self.point_cloud.ndim != 2 or self.point_cloud.shape[1] != self.dim:
            raise ValueError(
                "point_cloud must have shape (n_points, dim): got "
                f"{self.point_cloud.shape} for dim={self.dim}."
            )
        self.entity = self._resolve_entity(entity)
        if self.entity == "nodes":
            if nodal_geometry is None:
                nodal_geometry = _nodal_geometry(mesh)
                self._scimba_nodal_count = int(nodal_geometry[0].shape[0])
            _, nodal_pairs, connectivity = nodal_geometry
            self.nodal_cell_connectivity = (
                connectivity
                if isinstance(connectivity, tuple)
                else scimba.xp.asarray(connectivity, dtype=scimba.xp.int32)
            )
        else:
            nodal_pairs = None
            self.nodal_cell_connectivity = ()
        self.density = self._evaluate_density(density)
        if nodal_pairs is None:
            self.senders, self.receivers = self._cell_graph(mesh)
        else:
            self.senders, self.receivers = _directed_unique_edges(nodal_pairs)
        self.degrees = self._build_degrees()
        self.eigenvalues = scimba.xp.empty((0,), dtype=self.point_cloud.dtype)
        self.eigenvectors = scimba.xp.empty(
            (self.n_nodes, 0), dtype=self.point_cloud.dtype
        )

        # The balls, searched ONCE here and read by every layer afterwards.
        radii = tuple(float(r) for r in np.asarray(ball_radii, dtype=float).reshape(-1))
        if any(r <= 0 for r in radii):
            raise ValueError(f"ball_radii must be positive, got {radii}.")
        self.ball_radii = radii
        self.ball_distance = ball_distance
        balls = [self.ball_neighbors(r, ball_distance) for r in radii]
        self.ball_senders = tuple(b[0] for b in balls)
        self.ball_receivers = tuple(b[1] for b in balls)
        self.ball_distances = tuple(b[2] for b in balls)

        # What the layers read from the mesh, computed here once.
        self.measures = self._compute_measures()
        self.valid_node = scimba.xp.ones((self.n_nodes,), dtype=bool)
        if capacity:
            self._pad(capacity)

    @property
    def mesh(self):
        """The mesh this graph was built from (host-side, not a pytree field).

        Raises:
            AttributeError: on a copy made by a JAX transformation, which
                carries the graph's arrays only.
        """
        mesh = self.__dict__.get("_scimba_mesh")
        if mesh is None:
            raise AttributeError(
                "this MeshData carries no mesh: it is a copy made by a JAX "
                "transformation, which keeps the graph's arrays only. Read the "
                "mesh on the object built eagerly."
            )
        return mesh

    def _pad(self, capacity: dict) -> None:
        """Pad nodes, edges and balls to the declared capacity."""
        unknown = set(capacity) - {"nodes", "edges", "balls"}
        if unknown:
            raise ValueError(f"unknown capacity keys {sorted(unknown)}.")
        n = self.n_nodes
        n_cap = int(capacity.get("nodes", n))

        def check(name, size, cap):
            if cap < size:
                raise ValueError(
                    f"capacity[{name!r}]={cap} is too small: the graph has {size}."
                )
            if cap > size and n_cap == n:
                raise ValueError(
                    f"padding the {name} needs a padded node to loop on: declare "
                    f"capacity['nodes'] > {n}."
                )

        check("nodes", n, n_cap)
        if n_cap > n:
            filler = scimba.xp.broadcast_to(
                self.point_cloud[-1:], (n_cap - n, self.dim)
            )
            self.point_cloud = scimba.xp.concatenate([self.point_cloud, filler], axis=0)
            self.density = scimba.xp.concatenate(
                [self.density, scimba.xp.ones((n_cap - n,), self.density.dtype)]
            )
            self.measures = scimba.xp.concatenate(
                [self.measures, scimba.xp.zeros((n_cap - n,), self.measures.dtype)]
            )
            self.valid_node = scimba.xp.arange(n_cap) < n
            self.eigenvectors = scimba.xp.concatenate(
                [
                    self.eigenvectors,
                    scimba.xp.zeros((n_cap - n,) + self.eigenvectors.shape[1:]),
                ],
                axis=0,
            ).astype(self.point_cloud.dtype)
        loop = n_cap - 1

        def pad_pairs(name, cap, *columns):
            size = int(columns[0].shape[0])
            check(name, size, cap)
            extra = cap - size
            return tuple(
                scimba.xp.concatenate(
                    [col, scimba.xp.full((extra,), fill, dtype=col.dtype)]
                )
                for col, fill in zip(columns, (loop, loop, 0.0))
            )

        self.senders, self.receivers = pad_pairs(
            "edges",
            int(capacity.get("edges", self.n_edges)),
            self.senders,
            self.receivers,
        )
        self.degrees = self._build_degrees()
        balls_cap = capacity.get("balls", {})
        padded = []
        for radius, senders, receivers, distances in zip(
            self.ball_radii, self.ball_senders, self.ball_receivers, self.ball_distances
        ):
            cap = balls_cap.get(radius) if isinstance(balls_cap, dict) else balls_cap
            cap = int(senders.shape[0]) if cap is None else int(cap)
            padded.append(
                pad_pairs(f"balls[{radius}]", cap, senders, receivers, distances)
            )
        self.ball_senders = tuple(b[0] for b in padded)
        self.ball_receivers = tuple(b[1] for b in padded)
        self.ball_distances = tuple(b[2] for b in padded)

    def _compute_measures(self) -> scimba.xp.ndarray:
        """Cell measures or lumped nodal masses, from the mesh's quadrature."""
        if self.entity == "cells":
            return self.mesh.cell_measures()
        return self._nodal_lumped_masses()

    def _evaluate_density(self, density) -> scimba.xp.ndarray:
        """Evaluate a positive physical density at graph coordinates."""
        if density is None:
            values = scimba.xp.ones((self.n_nodes,), dtype=self.point_cloud.dtype)
        elif callable(density):
            values = scimba.xp.asarray(density(self.point_cloud))
        else:
            values = scimba.xp.asarray(density)
        if values.shape == (self.n_nodes, 1):
            values = values[:, 0]
        if values.shape != (self.n_nodes,):
            raise ValueError(
                f"density must have shape ({self.n_nodes},), got {values.shape}."
            )
        if np.any(np.asarray(values) < 0):
            raise ValueError("density must be non-negative at every graph node.")
        return values.astype(self.point_cloud.dtype)

    @staticmethod
    def _cell_centres(mesh) -> scimba.xp.ndarray:
        if isinstance(mesh, BlockStructuredMesh):
            return scimba.xp.concatenate(
                [_cell_centroids(patch) for patch in mesh.meshes], axis=0
            )
        return _cell_centroids(mesh)

    def _resolve_entity(self, entity: GraphEntity) -> Literal["cells", "nodes"]:
        n_points = int(self.point_cloud.shape[0])
        n_cells = self._n_cells(self.mesh)
        possible = []
        if n_points == n_cells:
            possible.append("cells")
        nodal_count = self.__dict__.get("_scimba_nodal_count")
        if nodal_count is None and isinstance(self.mesh, UnstructuredMesh):
            nodal_count = len(self.mesh.nodes)
        if nodal_count is not None and n_points == nodal_count:
            possible.append("nodes")

        if entity == "auto":
            if len(possible) != 1:
                raise ValueError(
                    f"Cannot infer graph entity from {n_points} points for "
                    f"{type(self.mesh).__name__}; candidates are {possible}. "
                    "Pass entity='cells' or entity='nodes'."
                )
            return possible[0]
        if entity not in possible:
            expected = n_cells if entity == "cells" else nodal_count
            raise ValueError(
                f"entity={entity!r} expects {expected} points, got {n_points}."
            )
        return entity

    @staticmethod
    def _n_cells(mesh) -> int:
        if isinstance(mesh, BlockStructuredMesh):
            return sum(patch.n_cells_total for patch in mesh.meshes)
        return int(mesh.n_cells_total)

    @staticmethod
    def _cell_graph(mesh):
        """Directed cell-to-cell connectivity, without dense adjacency matrices.

        The nodal graph comes from ``_nodal_geometry`` in ``__init__``.
        """
        if isinstance(mesh, BlockStructuredMesh):
            pairs, offsets, offset = [], [], 0
            for patch in mesh.meshes:
                offsets.append(offset)
                local = _cell_edges(patch)
                if len(local):
                    pairs.append(local + offset)
                offset += patch.n_cells_total
            for row in np.asarray(mesh.interface_pairs):
                patch_l, face_l, patch_r, face_r, _, cell_r = map(int, row)
                cell_l = int(
                    np.asarray(mesh.meshes[patch_l].interior_cell_of_face(face_l))
                )
                if cell_r < 0:
                    cell_r = int(
                        np.asarray(mesh.meshes[patch_r].interior_cell_of_face(face_r))
                    )
                pairs.append(
                    np.array([[offsets[patch_l] + cell_l, offsets[patch_r] + cell_r]])
                )
            raw = (
                np.concatenate(pairs, axis=0) if pairs else np.empty((0, 2), dtype=int)
            )
            return _directed_unique_edges(raw)

        return _directed_unique_edges(_cell_edges(mesh))

    def _build_neighbors_physical(self, radius: float):
        """Euclidean radius graph, eagerly through ``cKDTree``."""
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}.")
        points = np.asarray(scimba.device_get(self.point_cloud))
        pairs = cKDTree(points).query_pairs(float(radius), output_type="ndarray")
        senders, receivers = _directed_unique_edges(pairs)
        lengths = scimba.xp.linalg.norm(
            self.point_cloud[senders] - self.point_cloud[receivers], axis=-1
        )
        return senders, receivers, lengths

    def _edge_lengths_graph(self) -> sparse.csr_matrix:
        """The mesh graph weighted by edge length, for geodesic searches."""
        points = np.asarray(scimba.device_get(self.point_cloud))
        rows = np.asarray(self.senders)
        cols = np.asarray(self.receivers)
        lengths = np.linalg.norm(points[rows] - points[cols], axis=1)
        return sparse.csr_matrix((lengths, (rows, cols)), shape=(self.n_nodes,) * 2)

    def _build_neighbors_geodesic(self, radius: float):
        """Geodesic (summed edge-length) radius graph, one bounded Dijkstra per node."""
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}.")
        if not self.n_edges:
            empty = scimba.xp.empty((0,), dtype=scimba.xp.int32)
            return empty, empty, scimba.xp.empty((0,), dtype=self.point_cloud.dtype)
        senders, receivers, lengths = _bounded_dijkstra_pairs(
            self._edge_lengths_graph(), np.arange(self.n_nodes), radius
        )
        if not len(senders):
            empty = scimba.xp.empty((0,), dtype=scimba.xp.int32)
            return empty, empty, scimba.xp.empty((0,), dtype=self.point_cloud.dtype)
        # Already directed and sorted as `_directed_unique_edges` sorts.
        return (
            scimba.xp.asarray(senders),
            scimba.xp.asarray(receivers),
            scimba.xp.asarray(lengths, dtype=self.point_cloud.dtype),
        )

    def ball_neighbors(self, radius: float, distance: BallDistance = "euclidean"):
        """Radius-ball neighbours, searched eagerly on the host.

        Layers read balls declared in ``ball_radii`` through :meth:`ball`.

        Args:
            radius: The ball's radius, in the chosen metric.
            distance: ``"euclidean"`` or ``"geodesic"`` (summed edge length).

        Returns:
            ``(senders, receivers, distances)``, directed and duplicate-free.

        Raises:
            ValueError: ``distance`` is neither ``"euclidean"`` nor
                ``"geodesic"``.
        """
        if distance == "euclidean":
            return self._build_neighbors_physical(radius)
        if distance == "geodesic":
            return self._build_neighbors_geodesic(radius)
        raise ValueError(
            f"distance must be 'euclidean' or 'geodesic', got {distance!r}."
        )

    def ball(
        self, radius: float
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """Read a ball precomputed at construction, by its declared radius.

        Args:
            radius: One of the radii declared at construction.

        Returns:
            ``(senders, receivers, distances)`` of that ball.

        Raises:
            ValueError: the radius was not declared at construction.
        """
        for index, declared in enumerate(self.ball_radii):
            if declared == float(radius):
                return (
                    self.ball_senders[index],
                    self.ball_receivers[index],
                    self.ball_distances[index],
                )
        raise ValueError(
            f"no ball of radius {radius} was precomputed; declared ball_radii are "
            f"{self.ball_radii}. Pass it to MeshData(..., ball_radii=(...))."
        )

    @property
    def edge_lengths(self) -> scimba.xp.ndarray:
        """The Euclidean length of every graph edge, ``(n_edges,)``.

        Returns:
            The edge lengths, in the order of ``senders``/``receivers``.
        """
        return scimba.xp.linalg.norm(
            self.point_cloud[self.senders] - self.point_cloud[self.receivers], axis=-1
        )

    def distances_from_point(
        self, x: scimba.xp.ndarray, distance: BallDistance = "euclidean"
    ) -> scimba.xp.ndarray:
        """Distance from an arbitrary point ``x`` to every graph node.

        Geodesic: ``|x - anchor(x)| + d_geo(anchor(x), node_j)`` with the nearest
        node as anchor, computed eagerly (not jittable).

        Args:
            x: The query point, shape ``(dim,)``.
            distance: ``"euclidean"`` or ``"geodesic"``.

        Returns:
            ``(n_nodes,)``.

        Raises:
            ValueError: ``distance`` is neither ``"euclidean"`` nor
                ``"geodesic"``.
        """
        if distance == "euclidean":
            return scimba.xp.linalg.norm(self.point_cloud - x[None, :], axis=-1)
        if distance != "geodesic":
            raise ValueError(
                f"distance must be 'euclidean' or 'geodesic', got {distance!r}."
            )
        points = np.asarray(scimba.device_get(self.point_cloud))
        anchor = int(np.argmin(np.linalg.norm(points - np.asarray(x), axis=-1)))
        hop = float(np.linalg.norm(points[anchor] - np.asarray(x)))
        graph = self._edge_lengths_graph()
        from_anchor = dijkstra(graph, directed=False, indices=anchor)
        return scimba.xp.asarray(from_anchor + hop, dtype=self.point_cloud.dtype)

    def build_neighbors(self, n_layers: int = 1):
        """Return graph neighbours at topological distance at most ``n_layers``."""
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        n = self.n_nodes
        if not self.n_edges:
            empty = scimba.xp.empty((0,), dtype=scimba.xp.int32)
            return empty, empty
        rows = np.asarray(self.senders)
        cols = np.asarray(self.receivers)
        adjacency = sparse.csr_matrix(
            (np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n)
        )
        adjacency.setdiag(False)
        adjacency.eliminate_zeros()
        reachable = adjacency.copy()
        frontier = adjacency.copy()
        for _ in range(1, n_layers):
            frontier = (frontier @ adjacency).astype(bool)
            frontier.setdiag(False)
            frontier = frontier - frontier.multiply(reachable)
            frontier.eliminate_zeros()
            reachable = reachable.maximum(frontier)
        coo = reachable.tocoo()
        return scimba.xp.asarray(coo.row, dtype=scimba.xp.int32), scimba.xp.asarray(
            coo.col, dtype=scimba.xp.int32
        )

    def _build_degrees(self):
        return scimba.xp.bincount(self.senders, length=self.n_nodes).astype(
            scimba.xp.int32
        )

    def adjacency_matvec(self, x):
        """Apply the unweighted adjacency to node features ``x``."""
        if x.shape[0] != self.n_nodes:
            raise ValueError(f"x has {x.shape[0]} nodes, expected {self.n_nodes}.")
        return scimba.at(scimba.xp.zeros_like(x))[self.senders].add(x[self.receivers])

    def laplacian_matvec(self, x):
        """Apply ``(D - A)`` to a vector or a feature matrix."""
        degree_shape = (self.n_nodes,) + (1,) * (x.ndim - 1)
        return self.degrees.astype(x.dtype).reshape(
            degree_shape
        ) * x - self.adjacency_matvec(x)

    def normalized_laplacian_matvec(self, x):
        """Apply ``I - D^{-1/2} A D^{-1/2}`` to node features."""
        degree_shape = (self.n_nodes,) + (1,) * (x.ndim - 1)
        inv_sqrt = scimba.xp.where(
            self.degrees > 0, self.degrees.astype(x.dtype) ** -0.5, 0.0
        )
        inv_sqrt = inv_sqrt.reshape(degree_shape)
        return x - inv_sqrt * self.adjacency_matvec(inv_sqrt * x)

    def integrate(self, values: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Integrate graph values against the measures and the density."""
        if values.shape[0] != self.n_nodes:
            raise ValueError(
                f"values has {values.shape[0]} nodes, expected {self.n_nodes}."
            )
        measures = self.integration_weights()
        weights = (measures * self.density).reshape(
            (self.n_nodes,) + (1,) * (values.ndim - 1)
        )
        return scimba.xp.sum(weights * values, axis=0)

    def integration_weights(self) -> scimba.xp.ndarray:
        """Cell measures or lumped nodal masses (from quadrature), zero if padded.

        Returns:
            ``(n_nodes,)``.
        """
        return self.measures

    def sampling_density(self) -> scimba.xp.ndarray:
        """Return ``rho_i = 1 / (n_nodes m_i)``: importance weights equal ``m_i``."""
        measures = self.integration_weights()
        n_valid = scimba.xp.sum(self.valid_node)
        return scimba.xp.where(self.valid_node, 1.0 / (n_valid * measures), 1.0)

    def _nodal_lumped_masses(self) -> scimba.xp.ndarray:
        """Lump local shape-function masses to the global nodal graph."""
        if isinstance(self.mesh, UnstructuredMesh):
            reference_points = scimba.xp.asarray(self.mesh.ref_quad.volumic_points)
            shape_values = scimba.vmap(self.mesh._shape_functions)(reference_points)
            indices = scimba.xp.arange(self.mesh.n_cells_total)
            weights, _ = scimba.vmap(self.mesh._local_weights_points)(indices)
            local_mass = scimba.xp.einsum("cq,qa->ca", weights, shape_values)
            connectivity = self.nodal_cell_connectivity
            return scimba.at(scimba.xp.zeros((self.n_nodes,), dtype=weights.dtype))[
                connectivity
            ].add(local_mass)

        def q1_mass(patch, connectivity):
            reference_points = scimba.xp.asarray(patch.ref_quad.volumic_points)
            corners = scimba.xp.asarray(
                list(itertools.product((0, 1), repeat=patch.dim)), dtype=int
            )
            shape_values = scimba.xp.prod(
                scimba.xp.where(
                    corners[None, :, :] == 1,
                    reference_points[:, None, :],
                    1.0 - reference_points[:, None, :],
                ),
                axis=-1,
            )
            indices = scimba.xp.arange(patch.n_cells_total)
            weights, _ = scimba.vmap(patch._local_weights_points)(indices)
            local_mass = scimba.xp.einsum("cq,qa->ca", weights, shape_values)
            return local_mass, connectivity

        patches = (
            self.mesh.meshes
            if isinstance(self.mesh, BlockStructuredMesh)
            else [self.mesh]
        )
        connectivities = (
            self.nodal_cell_connectivity
            if isinstance(self.mesh, BlockStructuredMesh)
            else (self.nodal_cell_connectivity,)
        )
        masses = scimba.xp.zeros((self.n_nodes,), dtype=self.point_cloud.dtype)
        for patch, connectivity in zip(patches, connectivities, strict=True):
            local_mass, connectivity = q1_mass(patch, connectivity)
            masses = scimba.at(masses)[connectivity].add(local_mass)
        return masses

    def compute_eigenmodes(self, k: int):
        """Compute the ``k`` smallest Laplacian modes using sparse Lanczos."""
        valid = np.asarray(self.valid_node)
        n = int(valid.sum())
        if not 1 <= k <= n:
            raise ValueError(f"k must lie in [1, {n}], got {k}.")
        rows, cols = np.asarray(self.senders), np.asarray(self.receivers)
        real = valid[rows]  # padded edges are loops on padded nodes
        rows, cols = rows[real], cols[real]
        adjacency = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        laplacian = sparse.diags(np.asarray(self.degrees)[:n]) - adjacency
        if k == n or n <= 8:
            values, vectors = np.linalg.eigh(laplacian.toarray())
            values, vectors = values[:k], vectors[:, :k]
        else:
            values, vectors = eigsh(laplacian, k=k, which="SM")
            order = np.argsort(values)
            values, vectors = values[order], vectors[:, order]
        vectors = np.concatenate([vectors, np.zeros((self.n_nodes - n, k))], axis=0)
        self.eigenvalues = scimba.xp.asarray(values, dtype=self.point_cloud.dtype)
        self.eigenvectors = scimba.xp.asarray(vectors, dtype=self.point_cloud.dtype)
        return self.eigenvalues, self.eigenvectors

    @property
    def n_nodes(self):
        """Number of graph vertices."""
        return int(self.point_cloud.shape[0])

    @property
    def n_edges(self):
        """Number of directed graph edges."""
        return int(self.senders.shape[0])
