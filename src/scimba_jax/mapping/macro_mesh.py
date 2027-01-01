"""Macro-mesh: GMSH order-``p`` Lagrange quads to block-structured macro-cells.

Each macro-cell gets a JAX reference-to-physical mapping (bilinear if straight,
degree-``p`` Lagrange otherwise); node order is tensor, ``i*(p+1)+j`` for
``(i/p, j/p)``. GMSH is an optional dependency (extra ``mesh``).
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import tempfile
import warnings
from collections.abc import Iterator
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.mapping.quad_mappings import (
    BilinearQuadMapping,
    FunctionQuadMapping,
    LagrangeQuadMapping,
    _QuadMapping,
)
from scimba_jax.utils.host_graph import pair_sides
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


# Tensor-order helpers (corners, orientation, connectivity).
def _corner_cols(order: int) -> np.ndarray:
    """Column indices of the 4 CCW corners in a tensor-ordered cell."""
    p = order
    return np.array([0, p * (p + 1), p * (p + 1) + p, p])


def _flip_perm(order: int) -> np.ndarray:
    """Node permutation reflecting a tensor cell across its diagonal (u<->v)."""
    p = order
    perm = np.empty((p + 1) ** 2, dtype=int)
    for i in range(p + 1):
        for j in range(p + 1):
            perm[i * (p + 1) + j] = j * (p + 1) + i
    return perm


# Local edge -> its two CCW-corner slots (0=bottom, 1=right, 2=top, 3=left).
_EDGE_CORNER_SLOTS = ((0, 1), (1, 2), (2, 3), (3, 0))


def _orient_cells_ccw(points: np.ndarray, cells: np.ndarray, order: int) -> np.ndarray:
    """Reorder each cell's nodes so its corners are counter-clockwise."""
    cells = cells.copy()
    corners = points[cells[:, _corner_cols(order)]]  # (n_cells, 4, 2)
    x, y = corners[..., 0], corners[..., 1]
    area = 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)
    flip = area < 0.0
    cells[flip] = cells[flip][:, _flip_perm(order)]
    return cells


def _build_face_connectivity(
    cells: np.ndarray, order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive per-edge macro adjacency (cells sharing an edge's two corner nodes)."""
    n = cells.shape[0]
    ccols = _corner_cols(order)
    neighbor_patch = -np.ones((n, 4), dtype=int)
    neighbor_edge = -np.ones((n, 4), dtype=int)
    neighbor_reversed = np.zeros((n, 4), dtype=bool)
    if n == 0:
        return (
            neighbor_patch,
            neighbor_edge,
            neighbor_reversed,
            np.zeros((0, 4), dtype=int),
            np.zeros((0, 2), dtype=int),
        )

    # Grouped by sort; faces are emitted in order of first appearance.
    slots = np.asarray(_EDGE_CORNER_SLOTS, dtype=int)  # (4, 2) local edge -> corners
    a = cells[:, ccols[slots[:, 0]]]  # (n, 4) first corner of each local edge
    b = cells[:, ccols[slots[:, 1]]]  # (n, 4) second corner
    keys = np.stack([np.minimum(a, b).ravel(), np.maximum(a, b).ravel()], axis=1)
    bnd, k1, k2 = pair_sides(
        keys,
        "macro-edge shared by {} cells (>2): non-conforming macro-mesh "
        "is not supported here.",
    )
    boundary_faces = np.stack([bnd // 4, bnd % 4], axis=1)
    p1, e1, p2, e2 = k1 // 4, k1 % 4, k2 // 4, k2 % 4
    a_flat, b_flat = a.ravel(), b.ravel()
    reversed_ = ~((a_flat[k1] == a_flat[k2]) & (b_flat[k1] == b_flat[k2]))
    neighbor_patch[p1, e1], neighbor_edge[p1, e1] = p2, e2
    neighbor_patch[p2, e2], neighbor_edge[p2, e2] = p1, e1
    neighbor_reversed[p1, e1] = reversed_
    neighbor_reversed[p2, e2] = reversed_
    interface_faces = np.stack([p1, e1, p2, e2], axis=1)

    return (
        neighbor_patch,
        neighbor_edge,
        neighbor_reversed,
        interface_faces.astype(int).reshape(-1, 4),
        boundary_faces.astype(int).reshape(-1, 2),
    )


def _build_cell_edges(interface_faces: np.ndarray) -> np.ndarray:
    """Undirected macro-cell adjacency edges from the interface-face list."""
    if scimba.xp.size(interface_faces) == 0:
        return np.zeros((0, 2), dtype=int)
    return np.unique(np.sort(interface_faces[:, [0, 2]], axis=1), axis=0)


def _build_node_edges(cells: np.ndarray) -> np.ndarray:
    """Node-graph edges = union of per-element node cliques (FEM sparsity)."""
    cells = np.asarray(cells, dtype=np.int64)
    if scimba.xp.size(cells) == 0:
        return np.zeros((0, 2), dtype=int)
    # Vectorised, deduplicated on the encoded integer `lo * n + hi`.
    rows, cols = np.triu_indices(cells.shape[1], k=1)
    left = cells[:, rows].ravel()
    right = cells[:, cols].ravel()
    low = np.minimum(left, right)
    high = np.maximum(left, right)
    n_nodes = int(cells.max()) + 1
    unique = np.unique(low * n_nodes + high)
    return np.stack([unique // n_nodes, unique % n_nodes], axis=1).astype(int)


@functools.lru_cache(maxsize=16)
def _bilinear_weights(order: int) -> np.ndarray:
    """The 4 corner weights of the bilinear map at a cell's tensor nodes (cached)."""
    # Q1 columns in tensor order (00, 01, 10, 11), here counter-clockwise.
    return lagrange.tensor_rows(1, lagrange.lattice(order, 2))[:, [0, 2, 3, 1]]


def _straight_cells(coords: np.ndarray, order: int, tol: float) -> np.ndarray:
    """Which cells lie within ``tol`` of their own bilinear interpolant."""
    w = _bilinear_weights(order)
    c = coords[:, _corner_cols(order)]  # (n_cells, 4, 2)
    bilinear = (
        c[:, 0, None, :] * w[None, :, 0, None]
        + c[:, 1, None, :] * w[None, :, 1, None]
        + c[:, 2, None, :] * w[None, :, 2, None]
        + c[:, 3, None, :] * w[None, :, 3, None]
    )
    return np.max(np.linalg.norm(coords - bilinear, axis=2), axis=1) <= tol


def _device_rows(block: np.ndarray) -> list:
    """Move a stack of per-cell coordinate blocks to the device in one transfer."""
    if scimba.xp.size(block) == 0:
        return []
    return list(scimba.device_put(np.ascontiguousarray(block, dtype=float)))


class Segment(NamedTuple):
    """An interface between two edge SEGMENTS of two patches (or one patch).

    A side of a patch is cut at its macro breaks (``macro_breaks`` of
    :meth:`MacroMesh.from_segments`, by default only its two ends), and a
    segment covers the macro units ``range_a = (i0, i1)`` of side ``side_a``
    of ``patch_a`` and ``range_b`` of side ``side_b`` of ``patch_b``. Sides
    are the macro edges (0 south, 1 east, 2 north, 3 west); along a side the
    tangential coordinate is the patch's own ``u`` (south, north) or ``v``
    (east, west), increasing. ``reversed`` is true when the two tangential
    coordinates run in opposite directions along the common curve.

    Attributes:
        patch_a: First patch.
        side_a: Its macro edge.
        range_a: Its macro units ``(i0, i1)``, ``i0 < i1``.
        patch_b: Second patch (may be ``patch_a``: a seam or a slit).
        side_b: Its macro edge.
        range_b: Its macro units.
        reversed: Opposite tangential directions.
    """

    patch_a: int
    side_a: int
    range_a: tuple
    patch_b: int
    side_b: int
    range_b: tuple
    reversed: bool = False


#: Tangential axis of each macro edge (south/north run along u, east/west along v).
EDGE_TANGENT_AXIS = (0, 1, 0, 1)
#: The fixed logical coordinate of each macro edge: ``(normal axis, value)``.
EDGE_NORMAL = ((1, 0.0), (0, 1.0), (1, 1.0), (0, 0.0))


def _segment_table(segments: Any) -> np.ndarray:
    """``(m, 9)`` integer rows ``[pa, sa, ia0, ia1, pb, sb, ib0, ib1, rev]``."""
    if isinstance(segments, np.ndarray) and segments.ndim == 2:
        return np.asarray(segments, dtype=np.int64).reshape(-1, 9)
    rows = []
    for seg in segments:
        seg = Segment(*seg) if not isinstance(seg, Segment) else seg
        rows.append(
            [
                int(seg.patch_a),
                int(seg.side_a),
                int(seg.range_a[0]),
                int(seg.range_a[1]),
                int(seg.patch_b),
                int(seg.side_b),
                int(seg.range_b[0]),
                int(seg.range_b[1]),
                int(bool(seg.reversed)),
            ]
        )
    return np.asarray(rows, dtype=np.int64).reshape(-1, 9)


def _union_find(n: int, pairs: np.ndarray) -> np.ndarray:
    """Class label (smallest member) of each of ``n`` items joined by ``pairs``."""
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in np.asarray(pairs, dtype=np.int64).reshape(-1, 2):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)], dtype=np.int64)


class MacroMesh(ScimbaPytree):
    """Block-structured macro-mesh: nodes, connectivity, per-cell JAX mappings.

    Nodes and connectivity tables are ``numpy`` (``aux_data``); the per-cell
    mappings carry ``scimba.xp`` and are pytree children.

    Args:
        nodes: Node coordinates ``(n_nodes, 2)``.
        cells: Connectivity ``(n_cells, (p+1)^2)`` in tensor order.
        order: Polynomial degree ``p`` of the element geometry.
        mappings: One ``_QuadMapping`` per macro-cell.
        cell_types: One kind string (``"bilinear"``/``"q{p}"``) per macro-cell.
        segments: ``(n_segments, 2)``, ``None`` for a corner-node mesh.
        macro_breaks: ``(n_macro_breaks, 2)``, ``None`` for a corner-node mesh.
    """

    # No marker: numpy fields go to aux_data, `mappings` (scimba.xp) is a child.
    dim: int = 2
    order: int = 2
    nodes: Any = None
    cells: Any = None
    mappings: Any = None
    cell_types: Any = None
    # Macro connectivity (derived from `cells`); see _build_face_connectivity.
    neighbor_patch: Any = None
    neighbor_edge: Any = None
    neighbor_reversed: Any = None
    interface_faces: Any = None
    boundary_faces: Any = None
    # Graph edge lists (COO / GNN edge_index); matrices via *_adjacency_matrix().
    # `node_edges` is a property, computed when read.
    cell_edges: Any = None
    # Segment interfaces (``from_segments``), ``None`` for a corner-node mesh:
    # ``(m, 9)`` integer rows (see :func:`_segment_table`) and, per patch, the
    # macro breaks of its two axes (where a segment may end).
    segments: Any = None
    macro_breaks: Any = None

    def __init__(
        self,
        nodes: Any,
        cells: Any,
        order: int,
        mappings: list[_QuadMapping],
        cell_types: list[str],
        segments: Any = None,
        macro_breaks: Any = None,
    ):
        self.dim = 2
        self.order = int(order)
        self.nodes = np.asarray(nodes, dtype=float)
        self.cells = np.asarray(cells, dtype=int)
        self.mappings = list(mappings)
        self.cell_types = list(cell_types)
        if segments is None:
            (
                self.neighbor_patch,
                self.neighbor_edge,
                self.neighbor_reversed,
                self.interface_faces,
                self.boundary_faces,
            ) = _build_face_connectivity(self.cells, self.order)
        else:
            self.segments = _segment_table(segments)
            self.macro_breaks = tuple(
                tuple(np.asarray(b, dtype=float) for b in per_patch)
                for per_patch in macro_breaks
            )
            (
                self.neighbor_patch,
                self.neighbor_edge,
                self.neighbor_reversed,
                self.interface_faces,
                self.boundary_faces,
            ) = self._segment_connectivity()
        self.cell_edges = _build_cell_edges(self.interface_faces)

    @property
    def node_edges(self) -> np.ndarray:
        """Node-graph edges (FEM sparsity / GNN ``edge_index``), computed on read.

        Returns:
            ``(n_edges, 2)`` sorted unique node pairs.
        """
        return _build_node_edges(self.cells)

    # Sizes.
    def _identity(self):
        """Value key over the bytes of the nodes and cells, computed once."""
        # Under a `_scimba_` name, which the generic flatten skips.
        key = self.__dict__.get("_scimba_identity_key")
        if key is None:
            key = (
                self.order,
                self.nodes.shape,
                self.nodes.tobytes(),
                self.cells.shape,
                self.cells.tobytes(),
                tuple(self.cell_types),
            )
            if self.segments is not None:
                key += (
                    self.segments.tobytes(),
                    tuple(b.tobytes() for per in self.macro_breaks for b in per),
                )
            self.__dict__["_scimba_identity_key"] = key
        return key

    def __eq__(self, other: object) -> bool:
        """Two macro-meshes with the same nodes, cells, order and cell types."""
        if not isinstance(other, MacroMesh):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        """Hash of the same cached key."""
        return hash(self._identity())

    @property
    def n_cells(self) -> int:
        """Number of macro-cells.

        Returns:
            The macro-cell count.
        """
        return len(self.mappings)

    @property
    def n_nodes(self) -> int:
        """Number of geometric nodes.

        Returns:
            The node count.
        """
        return self.nodes.shape[0]

    @property
    def n_interfaces(self) -> int:
        """Number of internal macro-faces (patch-patch interfaces).

        Returns:
            The interface count.
        """
        return self.interface_faces.shape[0]

    @property
    def n_boundary_faces(self) -> int:
        """Number of physical-boundary macro-faces.

        Returns:
            The boundary-face count.
        """
        return self.boundary_faces.shape[0]

    # Construction.
    @classmethod
    def from_lagrange(
        cls, points: Any, cells: Any, order: int, tol: float = 1e-10
    ) -> "MacroMesh":
        """Build a :class:`MacroMesh` from tensor-ordered Lagrange-quad arrays.

        Args:
            points: Node coordinates ``(n_nodes, >=2)`` (first 2 columns used).
            cells: Connectivity ``(n_cells, (p+1)^2)`` in tensor order.
            order: Polynomial degree ``p``.
            tol: Tolerance under which a cell is treated as straight (bilinear).

        Returns:
            The assembled ``MacroMesh``.
        """
        points = np.asarray(points, dtype=float)[:, :2]
        cells = _orient_cells_ccw(points, np.asarray(cells, dtype=int), order)
        # One numpy pass classifies every cell; the loop only builds objects.
        coords = points[cells]  # (n_cells, (p+1)^2, 2)
        straight = _straight_cells(coords, order, tol)
        ccols = _corner_cols(order)
        curved_kind = f"q{order}"
        flat = iter(_device_rows(coords[straight][:, ccols]))
        curved = iter(_device_rows(coords[~straight]))
        mappings: list[_QuadMapping] = [
            BilinearQuadMapping(next(flat))
            if s
            else LagrangeQuadMapping(next(curved), order)
            for s in straight.tolist()
        ]
        cell_types: list[str] = [
            "bilinear" if s else curved_kind for s in straight.tolist()
        ]
        return cls(points, cells, order, mappings, cell_types)

    @classmethod
    def from_segments(
        cls,
        mappings: Sequence[_QuadMapping],
        segments: Sequence[Any],
        macro_breaks: Any = None,
        tol: float = 1e-9,
    ) -> "MacroMesh":
        """A macro-mesh from patch maps and an explicit list of interface segments.

        Adjacency is given, not derived from shared corner nodes: a side may be
        shared by several neighbours and the physical boundary (a T-junction),
        and a patch may meet itself (a seam). The vertices (clusters of patch
        corners and segment ends) are found by union-find over the segment
        ends; each cluster must be one physical point (checked on the maps).
        When every interface is a whole edge, the corner-node fields
        (``neighbor_patch``, ``interface_faces``, ...) are those of the same
        mesh built from its nodes, so whole-edge readers keep working; a
        reader that needs one neighbour per side refuses a mesh with partial
        segments (:meth:`require_whole_edges`).

        Args:
            mappings: One ``_QuadMapping`` per patch (the map of ``[0, 1]^2``).
            segments: :class:`Segment` entries (or tuples in its field order).
            macro_breaks: Per patch ``(breaks_u, breaks_v)``, increasing from 0
                to 1: where its segments may end, the units of the segment
                ranges. ``None``: ``[0, 1]`` on every axis (whole edges).
            tol: Relative tolerance of the vertex check.

        Returns:
            The macro-mesh, with :attr:`segments` set.

        Raises:
            ValueError: If a segment range is out of its side, two segments
                overlap, the two sides of a segment do not have the same
                macro-unit length ratio sign conventions, or a vertex cluster is
                not one point.
        """
        from scimba_jax.mapping.mapping import mapped_points

        mappings = list(mappings)
        n = len(mappings)
        if macro_breaks is None:
            macro_breaks = [(np.array([0.0, 1.0]), np.array([0.0, 1.0]))] * n
        macro_breaks = [
            tuple(np.asarray(b, dtype=float) for b in per) for per in macro_breaks
        ]
        for p, per in enumerate(macro_breaks):
            for b in per:
                if b[0] != 0.0 or b[-1] != 1.0 or np.any(np.diff(b) <= 0):
                    raise ValueError(
                        f"patch {p}: macro breaks must increase from 0 to 1, got {b}."
                    )
        table = _segment_table(segments)
        n_units = np.array([[len(b) - 1 for b in per] for per in macro_breaks])

        # Points of the macro grid on the patch boundaries: (patch, k_u, k_v).
        stride = (n_units[:, 0] + 1) * (n_units[:, 1] + 1)
        start = np.concatenate([[0], np.cumsum(stride)])

        def point(p, side, k):
            axis = EDGE_TANGENT_AXIS[side]
            normal, value = EDGE_NORMAL[side]
            idx = [0, 0]
            idx[axis] = k
            idx[normal] = n_units[p, normal] if value == 1.0 else 0
            return start[p] + idx[0] * (n_units[p, 1] + 1) + idx[1]

        covered = {}
        pairs = []
        for pa, sa, a0, a1, pb, sb, b0, b1, rev in table:
            for p, side, lo, hi in ((pa, sa, a0, a1), (pb, sb, b0, b1)):
                units = n_units[p, EDGE_TANGENT_AXIS[side]]
                if not 0 <= lo < hi <= units:
                    raise ValueError(
                        f"segment range ({lo}, {hi}) is out of side {side} of "
                        f"patch {p} ({units} macro units)."
                    )
                mask = covered.setdefault((int(p), int(side)), np.zeros(units, bool))
                if mask[lo:hi].any():
                    raise ValueError(
                        f"two segments overlap on side {side} of patch {p}."
                    )
                mask[lo:hi] = True
            ends_b = (b1, b0) if rev else (b0, b1)
            pairs.append([point(pa, sa, a0), point(pb, sb, ends_b[0])])
            pairs.append([point(pa, sa, a1), point(pb, sb, ends_b[1])])
        label = _union_find(int(start[-1]), np.asarray(pairs).reshape(-1, 2))

        # Every corner and segment end, mapped (one call per patch).
        logical = []
        for p in range(n):
            ku, kv = np.meshgrid(
                np.arange(n_units[p, 0] + 1),
                np.arange(n_units[p, 1] + 1),
                indexing="ij",
            )
            logical.append(
                np.stack(
                    [macro_breaks[p][0][ku.ravel()], macro_breaks[p][1][kv.ravel()]], 1
                )
            )
        physical = np.concatenate(
            [
                np.asarray(
                    mapped_points(mappings[p].as_mapping(), scimba.xp.asarray(y))
                )[:, :2]
                for p, y in enumerate(logical)
            ]
        )
        scale = float(np.ptp(physical, axis=0).max()) or 1.0
        used = np.unique(np.asarray(pairs).reshape(-1))
        for i in used:
            gap = np.abs(physical[i] - physical[label[i]]).max()
            if gap > tol * scale:
                raise ValueError(
                    f"two ends of segments that meet are {gap:.3g} apart: the "
                    "segments do not describe one vertex (check the ranges and "
                    "the `reversed` flags)."
                )

        # Corner nodes: the clusters of the 4 corners of every patch.
        corners = np.stack(
            [
                start[:-1],
                start[:-1] + n_units[:, 1],
                start[:-1] + n_units[:, 0] * (n_units[:, 1] + 1),
                start[:-1] + n_units[:, 0] * (n_units[:, 1] + 1) + n_units[:, 1],
            ],
            axis=1,
        )
        corner_label = label[corners]
        ids, cells = np.unique(corner_label, return_inverse=True)
        nodes = physical[ids]
        return cls(
            nodes,
            cells.reshape(n, 4),
            1,
            mappings,
            ["segments"] * n,
            segments=table,
            macro_breaks=macro_breaks,
        )

    def as_segments(self) -> "MacroMesh":
        """The same 2D macro-mesh as a segment mesh (every interface a whole edge).

        The orientation of each interface is read off the shared corner nodes
        (``side_orientation``), so a corner-node mesh (gmsh, ``from_lagrange``,
        the analytic builders) enters the segment readers unchanged.

        Returns:
            A :meth:`from_segments` macro-mesh on the same maps.
        """
        from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
            side_orientation,
        )

        if self.segments is not None:
            return self
        segments = [
            Segment(
                int(p),
                int(e),
                (0, 1),
                int(q),
                int(f),
                (0, 1),
                bool(side_orientation(self, int(p), int(e), int(q), int(f))),
            )
            for p, e, q, f in np.asarray(self.interface_faces)
        ]
        return MacroMesh.from_segments(self.mappings, segments)

    def _segment_connectivity(self) -> tuple:
        """The corner-node fields of a segment mesh: whole-edge segments only."""
        n = len(self.mappings)
        neighbor_patch = -np.ones((n, 4), dtype=int)
        neighbor_edge = -np.ones((n, 4), dtype=int)
        neighbor_reversed = np.zeros((n, 4), dtype=bool)
        faces = []
        units = np.array([[len(b) - 1 for b in per] for per in self.macro_breaks])
        touched = np.zeros((n, 4), dtype=bool)
        for pa, sa, a0, a1, pb, sb, b0, b1, rev in self.segments:
            touched[pa, sa] = touched[pb, sb] = True
            whole = (
                a0 == 0
                and a1 == units[pa, EDGE_TANGENT_AXIS[sa]]
                and b0 == 0
                and b1 == units[pb, EDGE_TANGENT_AXIS[sb]]
            )
            if not whole:
                continue
            # the CCW corner order runs against the parameter on edges 2 and 3
            ccw = bool(rev) ^ (sa >= 2) ^ (sb >= 2)
            neighbor_patch[pa, sa], neighbor_edge[pa, sa] = pb, sb
            neighbor_patch[pb, sb], neighbor_edge[pb, sb] = pa, sa
            neighbor_reversed[pa, sa] = neighbor_reversed[pb, sb] = ccw
            faces.append([pa, sa, pb, sb])
        boundary = np.argwhere(~touched)
        return (
            neighbor_patch,
            neighbor_edge,
            neighbor_reversed,
            np.asarray(faces, dtype=int).reshape(-1, 4),
            boundary.astype(int).reshape(-1, 2),
        )

    @property
    def has_partial_segments(self) -> bool:
        """Whether some interface covers only part of a side (a T-junction).

        Returns:
            True on a segment mesh with a partial segment.
        """
        if self.segments is None:
            return False
        return len(self.segments) != len(self.interface_faces)

    def require_whole_edges(self, reader: str) -> None:
        """Refuse a reader that needs one neighbour per side on a T-junction mesh.

        Args:
            reader: The name of the reader, for the message.

        Raises:
            NotImplementedError: If the mesh has a partial segment.
        """
        if self.has_partial_segments:
            raise NotImplementedError(
                f"{reader} reads one neighbour per whole side (`interface_faces`), "
                "but this macro-mesh has interfaces on parts of sides. Read the "
                "segment table instead (`MacroMesh.segments`, "
                "`BlockStructuredMesh.segment_faces`, "
                "`basis.spline_multipatch`)."
            )

    def boundary_segments(self, patch: int) -> list[tuple[int, tuple[int, int]]]:
        """The pieces of a patch's sides on the physical boundary, in macro units.

        Args:
            patch: Patch index.

        Returns:
            ``(side, (i0, i1))`` per maximal uncovered range, sides in order.
        """
        out = []
        units = [len(b) - 1 for b in self.macro_breaks[patch]]
        for side in range(4):
            mask = np.zeros(units[EDGE_TANGENT_AXIS[side]], dtype=bool)
            for pa, sa, a0, a1, pb, sb, b0, b1, _ in self.segments:
                if pa == patch and sa == side:
                    mask[a0:a1] = True
                if pb == patch and sb == side:
                    mask[b0:b1] = True
            free = np.flatnonzero(~mask)
            if free.size:
                cuts = np.flatnonzero(np.diff(free) > 1)
                for lo, hi in zip(
                    np.r_[free[0], free[cuts + 1]], np.r_[free[cuts], free[-1]]
                ):
                    out.append((side, (int(lo), int(hi) + 1)))
        return out

    # Connectivity accessors.
    def neighbor(self, patch: int, edge: int) -> tuple[int, int, bool]:
        """Neighbour across a local edge: ``(patch, edge, reversed)``.

        Args:
            patch: Macro-cell index.
            edge: Local edge index (0=bottom, 1=right, 2=top, 3=left).

        Returns:
            ``(neighbor_patch, neighbor_edge, reversed)``; ``-1`` patch if the
            edge is on the physical boundary.
        """
        return (
            int(self.neighbor_patch[patch, edge]),
            int(self.neighbor_edge[patch, edge]),
            bool(self.neighbor_reversed[patch, edge]),
        )

    @staticmethod
    def _adjacency(edges: np.ndarray, n: int, sparse: bool) -> Any:
        """Build a symmetric adjacency from an undirected edge list."""
        rows = (
            np.concatenate([edges[:, 0], edges[:, 1]])
            if scimba.xp.size(edges)
            else edges
        )
        cols = (
            np.concatenate([edges[:, 1], edges[:, 0]])
            if scimba.xp.size(edges)
            else edges
        )
        if sparse:
            from scipy.sparse import coo_matrix

            data = np.ones(rows.shape[0], dtype=int)
            return coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
        adj = np.zeros((n, n), dtype=int)
        if scimba.xp.size(edges):
            adj[rows, cols] = 1
        return adj

    def cell_adjacency_matrix(self, sparse: bool = False) -> Any:
        """Macro-cell adjacency matrix (DG-between-blocks / GNN over patches).

        Args:
            sparse: If True return a SciPy CSR matrix, else dense.

        Returns:
            ``(n_cells, n_cells)`` symmetric adjacency (from :attr:`cell_edges`).
        """
        return self._adjacency(self.cell_edges, self.n_cells, sparse)

    def node_adjacency_matrix(self, sparse: bool = False) -> Any:
        """Node adjacency matrix = FEM sparsity graph (GNN over nodes).

        Args:
            sparse: If True return a SciPy CSR matrix, else dense.

        Returns:
            ``(n_nodes, n_nodes)`` symmetric adjacency (from :attr:`node_edges`).
        """
        return self._adjacency(self.node_edges, self.n_nodes, sparse)

    # Mapping accessors.
    def cell_mapping(self, cell_idx: int) -> _QuadMapping:
        """Return the mapping of macro-cell ``cell_idx``.

        Args:
            cell_idx: Macro-cell index (a static Python int).

        Returns:
            The cell's ``_QuadMapping``.
        """
        return self.mappings[cell_idx]

    def forward(self, cell_idx: int, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Reference to physical point in macro-cell ``cell_idx``.

        Args:
            cell_idx: Macro-cell index (static Python int).
            p: Reference point ``(u, v)`` in ``[0,1]^2``, shape ``(2,)``.

        Returns:
            Physical point ``(x, y)``, shape ``(2,)``.
        """
        return self.mappings[cell_idx].forward(p)

    def inverse(self, cell_idx: int, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Physical to reference point in macro-cell ``cell_idx``.

        Args:
            cell_idx: Macro-cell index (static Python int).
            q: Physical point ``(x, y)``, shape ``(2,)``.

        Returns:
            Reference point ``(u, v)``, shape ``(2,)``.
        """
        return self.mappings[cell_idx].inverse(q)

    def __repr__(self) -> str:
        """Summary string."""
        kinds = ", ".join(
            f"{sum(t == k for t in self.cell_types)} {k}"
            for k in sorted(set(self.cell_types))
        )
        return (
            f"MacroMesh(dim={self.dim}, order={self.order}, n_nodes={self.n_nodes}, "
            f"n_cells={self.n_cells}: {kinds}; {self.n_interfaces} interfaces, "
            f"{self.n_boundary_faces} boundary faces)"
        )


# GMSH generators (optional 'mesh' extra), returning tensor-ordered (points, cells).
def _extract_tensor_quads(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract order-``p`` quads from the current GMSH model in tensor order."""
    import gmsh

    etype = gmsh.model.mesh.getElementType("Quadrangle", order)
    _, _, _, n_nodes, local_coords, _ = gmsh.model.mesh.getElementProperties(etype)
    local = np.asarray(local_coords).reshape(n_nodes, 2)  # GMSH ref frame [-1,1]^2
    ij = np.rint((local + 1.0) / 2.0 * order).astype(int)  # tensor index per node
    tensor_index = ij[:, 0] * (order + 1) + ij[:, 1]
    perm = np.argsort(tensor_index)  # GMSH column -> tensor position

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    points = np.asarray(node_coords, dtype=float).reshape(-1, 3)[:, :2]
    id_of = _tag_index(node_tags)

    elem_types, _, elem_nodes = gmsh.model.mesh.getElements(dim=2)
    if etype not in list(elem_types):
        raise ValueError(f"No order-{order} quads (type {etype}) in the mesh.")
    raw = np.asarray(elem_nodes[list(elem_types).index(etype)]).reshape(-1, n_nodes)
    cells = id_of[raw.astype(np.int64)][:, perm]
    return points, cells


def _tag_index(tags: Any) -> np.ndarray:
    """Lookup table ``table[tag] = position`` for GMSH tags (-1 if absent)."""
    tags = np.asarray(tags, dtype=np.int64)
    table = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    table[tags] = np.arange(scimba.xp.size(tags))
    return table


def _import_gmsh(caller: str) -> Any:
    """The ``gmsh`` module, or an ImportError naming the extra to install."""
    try:
        import gmsh
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            f"{caller} needs the optional 'mesh' extra "
            "(pip install scimba[mesh]): gmsh."
        ) from exc
    return gmsh


@contextlib.contextmanager
def _gmsh_session(model_name: str, caller: str = "this mesh builder") -> Iterator[Any]:
    """A silent GMSH session holding one model, finalised on exit."""
    gmsh = _import_gmsh(caller)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add(model_name)
        yield gmsh
    finally:
        gmsh.finalize()


@contextlib.contextmanager
def _gmsh_chatter_as_warnings(context: str) -> Iterator[None]:
    """Re-emit as a warning what GMSH writes directly on file descriptor 1."""
    sys.stdout.flush()
    descriptor = sys.stdout.fileno()
    saved = os.dup(descriptor)
    sink = tempfile.TemporaryFile(mode="w+b")
    os.dup2(sink.fileno(), descriptor)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, descriptor)
        os.close(saved)
        sink.flush()
        sink.seek(0)
        chatter = sink.read().decode(errors="replace").strip()
        sink.close()
        if chatter:
            # One line, even if GMSH wrote several.
            joined = " | ".join(
                line.strip() for line in chatter.splitlines() if line.strip()
            )
            # `context` identifies the call, so `warnings` does not deduplicate it.
            warnings.warn(f"GMSH ({context}): {joined}", stacklevel=3)


def _apply_quad_mesh_options(mesh_size: float | Callable) -> None:
    """Set the common GMSH options for a recombined 2-D quad mesh."""
    import gmsh

    if callable(mesh_size):
        # GMSH asks for a size at (x, y, z) with a proposed `lc`; the callable
        # answers alone, `lc` and the entity are ignored.
        gmsh.model.mesh.setSizeCallback(
            lambda _dim, _tag, x, y, _z, _lc: float(mesh_size(x, y))
        )
    else:
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)  # complete Lagrange


def generate_ogrid_disk_quad(
    radius: float = 1.0, inner: float = 0.5, n: int = 1, order: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the 5-block O-grid disk as order-``p`` quads.

    A central square (``±inner``) and 4 curved blocks, each split into ``n x n``.

    Args:
        radius: Disk radius.
        inner: Half-side of the central square (``0 < inner < radius``).
        n: Cells per block edge (``n=1``: 5 macro-cells).
        order: Polynomial degree ``p`` of the element geometry.

    Returns:
        ``(points, cells)`` in tensor order.
    """
    import math

    with _gmsh_session("ogrid_disk", "generate_ogrid_disk_quad") as gmsh:
        geo = gmsh.model.geo
        square = [(-inner, -inner), (inner, -inner), (inner, inner), (-inner, inner)]
        outer = [
            (radius * x / math.hypot(x, y), radius * y / math.hypot(x, y))
            for x, y in square
        ]
        ps = [geo.addPoint(x, y, 0.0) for x, y in square]
        pc = [geo.addPoint(x, y, 0.0) for x, y in outer]
        center = geo.addPoint(0.0, 0.0, 0.0)

        sl = [geo.addLine(ps[i], ps[(i + 1) % 4]) for i in range(4)]
        rl = [geo.addLine(ps[i], pc[i]) for i in range(4)]
        arc = [geo.addCircleArc(pc[i], center, pc[(i + 1) % 4]) for i in range(4)]

        loops = [geo.addCurveLoop(sl)]
        corners = [ps[:]]
        for i in range(4):
            loops.append(geo.addCurveLoop([sl[i], rl[(i + 1) % 4], -arc[i], -rl[i]]))
            corners.append([ps[i], ps[(i + 1) % 4], pc[(i + 1) % 4], pc[i]])
        surfaces = [geo.addPlaneSurface([lp]) for lp in loops]

        for line in sl + rl + arc:
            geo.mesh.setTransfiniteCurve(line, n + 1)
        for surface, corner in zip(surfaces, corners):
            geo.mesh.setTransfiniteSurface(surface, "Left", corner)
            geo.mesh.setRecombine(2, surface)

        geo.synchronize()
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        with _gmsh_chatter_as_warnings(f"2-D mesh generation, n={n}"):
            gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(order)
        return _extract_tensor_quads(order)


def concentrated_rows(
    start: float, end: float, n_rows: int, centre: float, width: float, ratio: float
) -> np.ndarray:
    """``n_rows + 1`` radii from ``start`` to ``end``, denser at ``centre``.

    The quantiles of the density ``1 + (ratio - 1) exp(-((r - centre) / width)^2)``:
    the row spacing near ``centre`` is about ``ratio`` times smaller than away from it.

    Args:
        start: The first radius.
        end: The last radius.
        n_rows: Rows (cells) between them.
        centre: Where the rows concentrate.
        width: Over which width.
        ratio: How much denser (1: uniform).

    Returns:
        ``(n_rows + 1,)`` increasing radii, ``start`` and ``end`` included.
    """
    r = np.linspace(start, end, 4096 * max(int(n_rows), 1) + 1)
    density = 1.0 + (float(ratio) - 1.0) * np.exp(-(((r - centre) / width) ** 2))
    mass = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))])
    rows = np.interp(np.linspace(0.0, mass[-1], int(n_rows) + 1), mass, r)
    rows[0], rows[-1] = start, end
    return rows


def generate_ogrid_disk_rows(
    radius: float, inner: float, n: int, order: int, rows: Any
) -> tuple[np.ndarray, np.ndarray]:
    """The O-grid disk with its outer rows on given circles, as order-``p`` quads.

    A central square (``+-inner``, ``n x n`` cells, straight) and 4 blocks around
    it, ``n`` cells per quarter in angle (vertices uniform in angle, on the rays
    through the square's edge vertices) and one row per interval of
    ``[|square edge|, rows]``: every row ``rows[j]`` is the circle of that radius,
    the first layer joins the square's edge to ``rows[0]`` along the rays. Inside
    a cell the nodes are on the circles in angle and linear along the rays.

    Args:
        radius: Disk radius (the last row).
        inner: Half-side of the central square.
        n: Cells per edge of the square (and per quarter in angle).
        order: Polynomial degree ``p`` of the element geometry.
        rows: Increasing radii of the outer rows, the last ``radius``, the first
            beyond the square's corners (``> inner sqrt(2)``).

    Returns:
        ``(points, cells)`` in tensor order (``cells[c, i (p + 1) + j]``).

    Raises:
        ValueError: If the rows are not increasing from beyond the corners to
            ``radius``.
    """
    rows = np.asarray(rows, dtype=float)
    if (
        rows.ndim != 1
        or np.any(np.diff(rows) <= 0.0)
        or rows[0] <= inner * np.sqrt(2.0)
        or abs(rows[-1] - radius) > 1e-12 * radius
    ):
        raise ValueError(
            "rows must increase from beyond the square's corners "
            f"({inner * np.sqrt(2.0):.4g}) to the radius {radius}: {rows}"
        )
    p = int(order)
    t = np.linspace(0.0, 1.0, p + 1)
    edge = np.tan(np.linspace(-0.25 * np.pi, 0.25 * np.pi, n + 1))  # on the rays
    nodes = []
    # the square: straight cells with equispaced nodes
    for a in range(n):
        for b in range(n):
            x = inner * (edge[a] + t * (edge[a + 1] - edge[a]))
            y = inner * (edge[b] + t * (edge[b + 1] - edge[b]))
            nodes.append(np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2))
    # the blocks: quarter q around the angle q pi / 2
    radii = np.concatenate([[np.nan], rows])
    for q in range(4):
        c, s = np.cos(0.5 * np.pi * q), np.sin(0.5 * np.pi * q)
        turn = np.array([[c, -s], [s, c]])
        for k in range(n):
            # the square's edge (x = inner) between two rays, and the angles
            e = inner * (edge[k] + t * (edge[k + 1] - edge[k]))
            on_edge = np.stack([np.full_like(e, inner), e], -1)  # (p + 1, 2)
            theta0 = np.arctan(edge[k]) + t * (
                np.arctan(edge[k + 1]) - np.arctan(edge[k])
            )
            ray = np.stack([np.cos(theta0), np.sin(theta0)], -1)
            for j in range(len(rows)):
                outer = radii[j + 1] * ray
                inner_row = on_edge if j == 0 else radii[j] * ray
                cell = (1.0 - t)[None, :, None] * inner_row[:, None, :] + t[
                    None, :, None
                ] * outer[:, None, :]  # (i along the angle, j along the ray)
                nodes.append(cell.reshape(-1, 2) @ turn.T)
    coords = np.stack(nodes)  # (n_cells, (p + 1)^2, 2)
    flat = coords.reshape(-1, 2)
    keys = np.round(flat / (1e-9 * radius)).astype(np.int64)
    _, first, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return flat[first], index.reshape(coords.shape[:2])


# High-level API: geometry -> MacroMesh (one call).
def macro_mesh_ogrid_disk(
    radius: float = 1.0,
    inner: float = 0.5,
    n: int = 1,
    order: int = 2,
    tol: float = 1e-10,
    rows: Any = None,
) -> MacroMesh:
    """Build the O-grid disk :class:`MacroMesh` in one call (5 cells at ``n=1``).

    Args:
        radius: Disk radius.
        inner: Half-side of the central square.
        n: Cells per block edge (``n=1``: 5 macro-cells).
        order: Polynomial degree ``p`` (higher = rounder circle).
        tol: Straight-cell tolerance; a negative value gives every cell the
            Lagrange mapping, hence one traced signature for all patches.
        rows: Radii of the outer rows (circles), the last ``radius``
            (:func:`generate_ogrid_disk_rows`, :func:`concentrated_rows`); None:
            ``n`` rows of GMSH's transfinite blocks.

    Returns:
        The assembled ``MacroMesh``.
    """
    if rows is not None:
        points, cells = generate_ogrid_disk_rows(radius, inner, n, order, rows)
        return MacroMesh.from_lagrange(points, cells, order, tol=tol)
    points, cells = generate_ogrid_disk_quad(radius, inner, n, order)
    return MacroMesh.from_lagrange(points, cells, order, tol=tol)


def macro_mesh_disk(
    radius: float = 1.0,
    order: int = 2,
    mesh_size: float | None = None,
    n_boundary: int = 200,
) -> MacroMesh:
    """Build an unstructured recombined-quad disk :class:`MacroMesh` in one call.

    Args:
        radius: Disk radius.
        order: Polynomial degree ``p`` of the element geometry.
        mesh_size: Target characteristic length; defaults to ``radius / 6``
            (see :func:`macro_mesh_from_points`).
        n_boundary: Number of boundary samples fed to the spline fit.

    Returns:
        The assembled ``MacroMesh``.
    """
    import math

    def circle(t: float) -> tuple[float, float]:
        theta = 2.0 * math.pi * t
        return radius * math.cos(theta), radius * math.sin(theta)

    return macro_mesh_from_curve(
        circle, order=order, mesh_size=mesh_size, n_boundary=n_boundary
    )


def _add_loop(occ: Any, pts: Any, smooth: bool) -> int:
    """Add a closed curve loop to the OCC kernel from ordered points."""
    if not isinstance(pts, (list, tuple)):
        pts = np.asarray(pts, dtype=float)[:, :2]
        tags = [occ.addPoint(float(x), float(y), 0.0) for x, y in pts]
        if smooth:
            curve = occ.addSpline(tags + [tags[0]])  # closed spline
            return occ.addCurveLoop([curve])
        lines = [
            occ.addLine(tags[i], tags[(i + 1) % len(tags)]) for i in range(len(tags))
        ]
        return occ.addCurveLoop(lines)

    pieces = [np.asarray(piece, dtype=float)[:, :2] for piece in pts]
    # One tag per distinct point: OCC refuses a spline with a repeated point.
    scale = max(float(np.ptp(np.vstack(pieces), axis=0).max()), 1e-300)

    def same(a, b):
        return float(np.linalg.norm(a - b)) < 1e-10 * scale

    start = pieces[0][0]
    first_tag = None
    previous_end = None
    curves = []
    for index, piece in enumerate(pieces):
        if index > 0 and same(piece[0], pieces[index - 1][-1]):
            piece = piece[1:]
        if index == len(pieces) - 1 and same(piece[-1], start):
            piece = piece[:-1]
        tags = [occ.addPoint(float(x), float(y), 0.0) for x, y in piece]
        if index == 0:
            first_tag = tags[0]
        else:
            tags = [previous_end, *tags]
        if index == len(pieces) - 1:
            tags = [*tags, first_tag]
        previous_end = tags[-1]
        if smooth:
            curves.append(occ.addSpline(tags))
        else:
            curves.extend(
                occ.addLine(tags[i], tags[i + 1]) for i in range(len(tags) - 1)
            )
    return occ.addCurveLoop(curves)


def _mesh_plane_surface_from_loops(
    build_loops: Callable[[Any], tuple[int, list[int]]],
    mesh_size: float | Callable,
    order: int,
    model_name: str,
) -> MacroMesh:
    """Shared GMSH orchestration behind every ``macro_mesh_from_*`` builder."""
    with _gmsh_session(model_name) as gmsh:
        occ = gmsh.model.occ
        outer_loop, hole_loops = build_loops(occ)
        occ.addPlaneSurface([outer_loop, *hole_loops])
        occ.synchronize()
        _generate_quads(mesh_size, order)
        points, cells = _extract_tensor_quads(order)
    return MacroMesh.from_lagrange(points, cells, order)


def _generate_quads(mesh_size: float | Callable, order: int) -> None:
    """Mesh the synchronized GMSH model into order-``p`` recombined quads."""
    import gmsh

    _apply_quad_mesh_options(mesh_size)
    label = "graded" if callable(mesh_size) else f"h={mesh_size:g}"
    with _gmsh_chatter_as_warnings(f"2-D mesh generation, {label}"):
        gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(order)
    # Curved unstructured meshes can produce a few distorted (even tangled)
    # boundary quads; optimize the high-order node placement to keep det J>0.
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)
    gmsh.model.mesh.optimize("HighOrder")


def macro_mesh_from_regions(
    outer: Any,
    regions: list[Any],
    order: int = 2,
    mesh_size: float | Callable = 0.3,
    smooth: bool = False,
) -> tuple[MacroMesh, np.ndarray]:
    """Mesh a domain made of subdomains, conforming to every interface.

    Regions (coils, a wall, inclusions) are fragmented with the outer surface;
    they may touch but not overlap (an overlap goes to the first region).

    Args:
        outer: The outer boundary loop: an :class:`ExactCircle`, an
            :class:`ExactHalfDisk` (the poloidal half plane of a tokamak), an
            ordered point cloud, or a callable ``occ -> curve_loop_tag`` for
            any other boundary made of exact pieces.
        regions: Closed loops inside ``outer``, each an ordered point cloud
            ``(n_pts, 2)`` (first point not repeated) or an
            :class:`ExactCircle`.
        order: Polynomial degree ``p`` of the element geometry.
        mesh_size: Target characteristic length, or ``(x, y) -> h`` (graded).
        smooth: Fit a spline (True) or join by straight segments (False)
            through a point-cloud loop. Defaults to False: coils and walls are
            polygons.

    Returns:
        ``(macro_mesh, region)``: the mesh, and for each of its cells the index
        of the region it lies in -- ``k + 1`` for ``regions[k]``, ``0`` for the
        rest of the domain.
    """
    with _gmsh_session("from_regions", "macro_mesh_from_regions") as gmsh:
        occ = gmsh.model.occ
        outer_loop = (
            outer(occ) if callable(outer) else _add_loop_or_circle(occ, outer, smooth)
        )
        background = occ.addPlaneSurface([outer_loop])
        region_surfaces = [
            occ.addPlaneSurface([_add_loop_or_circle(occ, loop, smooth)])
            for loop in regions
        ]
        _, pieces = occ.fragment(
            [(2, background)], [(2, tag) for tag in region_surfaces]
        )
        occ.synchronize()
        # pieces[0] lists every fragment of the background, those inside a
        # region included; pieces[k + 1] the fragments of regions[k].
        region_of_surface = {tag: 0 for _, tag in pieces[0]}
        for k, fragments in enumerate(pieces[1:]):
            for _, tag in fragments:
                if region_of_surface.get(tag, 0) == 0:  # first region wins
                    region_of_surface[tag] = k + 1
        _at_least_two_segments(mesh_size)
        _generate_quads(mesh_size, order)
        points, cells = _extract_tensor_quads(order)
        region = _cell_regions(order, region_of_surface)
    return MacroMesh.from_lagrange(points, cells, order), region


def _at_least_two_segments(mesh_size: float | Callable) -> None:
    """Give every curve shorter than two cells two segments."""
    import gmsh

    model = gmsh.model
    for _, curve in model.getEntities(1):
        ends = model.getBoundary([(1, curve)])
        if len(ends) != 2:  # a closed curve (full circle) has no endpoints
            continue
        mid = 0.5 * sum(np.asarray(model.getValue(0, abs(tag), [])) for _, tag in ends)
        h = float(mesh_size(mid[0], mid[1])) if callable(mesh_size) else mesh_size
        if model.occ.getMass(1, curve) < 2.0 * h:
            model.mesh.setTransfiniteCurve(curve, 3)


def _cell_regions(order: int, region_of_surface: dict[int, int]) -> np.ndarray:
    """Region index of each quad, in the order :func:`_extract_tensor_quads` uses."""
    import gmsh

    etype = gmsh.model.mesh.getElementType("Quadrangle", order)
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=2)
    all_tags = np.asarray(elem_tags[list(elem_types).index(etype)])
    region_of_element = {}
    for surface, index in region_of_surface.items():
        types, tags, _ = gmsh.model.mesh.getElements(dim=2, tag=surface)
        for t, surface_tags in zip(types, tags):
            if t == etype:
                region_of_element.update(dict.fromkeys(surface_tags, index))
    return np.array([region_of_element[int(t)] for t in all_tags], dtype=np.intp)


def macro_mesh_from_points(
    boundary: Any,
    order: int = 2,
    mesh_size: float | Callable | None = None,
    smooth: bool = True,
    holes: list[Any] | None = None,
    holes_smooth: bool = True,
) -> MacroMesh:
    """Build a :class:`MacroMesh` of the domain enclosed by a boundary point cloud.

    For a circular boundary or hole, prefer :func:`macro_mesh_from_loops`.

    Args:
        boundary: Ordered boundary points ``(n_pts, 2)`` (not repeating the first
            point; the loop is closed automatically).
        order: Polynomial degree ``p`` of the element geometry.
        mesh_size: Target characteristic length; defaults to ~1/12 of the
            boundary bounding-box diagonal. A callable ``(x, y) -> h`` grades
            the mesh (fine on a hole, coarse far away).
        smooth: If True fit a closed **spline** through the outer-boundary
            points (curved boundary); if False join them by straight segments.
        holes: Optional list of hole boundaries, each an ordered closed point
            cloud ``(n_pts, 2)`` (same convention as ``boundary``), interior to
            ``boundary`` and non-overlapping.
        holes_smooth: Same as ``smooth``, applied to every hole loop.

    Returns:
        The assembled ``MacroMesh``.
    """
    _import_gmsh("macro_mesh_from_points")

    pts = np.asarray(boundary, dtype=float)[:, :2]
    if mesh_size is None:
        diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        mesh_size = diag / 12.0

    def build_loops(occ: Any) -> tuple[int, list[int]]:
        loop = _add_loop(occ, pts, smooth)
        hole_loops = [_add_loop(occ, h, holes_smooth) for h in (holes or [])]
        return loop, hole_loops

    return _mesh_plane_surface_from_loops(build_loops, mesh_size, order, "from_points")


class ExactCircle(NamedTuple):
    """An exact circular loop (GMSH ``addCircle``) for :func:`macro_mesh_from_loops`.

    Args:
        cx: Center x-coordinate.
        cy: Center y-coordinate.
        r: Radius.
    """

    cx: float
    cy: float
    r: float


class ExactHalfDisk(NamedTuple):
    """The half disk ``x^2 + y^2 <= r^2, x >= 0``, two quarter arcs and the axis.

    Args:
        r: Radius.
    """

    r: float


class ExactHalfAnnulus(NamedTuple):
    """The half annulus ``r_in^2 <= x^2 + y^2 <= r_out^2, x >= 0``, exact arcs.

    Args:
        r_in: Inner radius.
        r_out: Outer radius.
    """

    r_in: float
    r_out: float


def _add_loop_or_circle(occ: Any, loop: Any, smooth: bool) -> int:
    """Add one closed boundary loop (circle, arcs or point-cloud fit)."""
    if isinstance(loop, ExactCircle):
        return occ.addCurveLoop([occ.addCircle(loop.cx, loop.cy, 0.0, loop.r)])
    if isinstance(loop, ExactHalfDisk):
        top = occ.addPoint(0.0, loop.r, 0.0)
        right = occ.addPoint(loop.r, 0.0, 0.0)
        bottom = occ.addPoint(0.0, -loop.r, 0.0)
        centre = occ.addPoint(0.0, 0.0, 0.0)
        return occ.addCurveLoop(
            [
                occ.addCircleArc(top, centre, right),
                occ.addCircleArc(right, centre, bottom),
                occ.addLine(bottom, top),
            ]
        )
    if isinstance(loop, ExactHalfAnnulus):
        centre = occ.addPoint(0.0, 0.0, 0.0)
        outer = [occ.addPoint(*p, 0.0) for p in _half_circle_points(loop.r_out)]
        inner = [occ.addPoint(*p, 0.0) for p in _half_circle_points(loop.r_in)]
        # Outer arcs top -> bottom, down the axis, inner arcs bottom -> top,
        # up the axis: one closed loop.
        return occ.addCurveLoop(
            [
                occ.addCircleArc(outer[0], centre, outer[1]),
                occ.addCircleArc(outer[1], centre, outer[2]),
                occ.addLine(outer[2], inner[2]),
                occ.addCircleArc(inner[2], centre, inner[1]),
                occ.addCircleArc(inner[1], centre, inner[0]),
                occ.addLine(inner[0], outer[0]),
            ]
        )
    return _add_loop(occ, loop, smooth)


def _half_circle_points(radius: float) -> list[tuple[float, float]]:
    """Top, right and bottom points of the right half circle of ``radius``."""
    return [(0.0, radius), (radius, 0.0), (0.0, -radius)]


def macro_mesh_from_loops(
    outer: Any,
    holes: list[Any] | None = None,
    order: int = 2,
    mesh_size: float | Callable = 0.3,
    smooth: bool = True,
) -> MacroMesh:
    """Build a :class:`MacroMesh` from closed loops that may be exact circles.

    An :class:`ExactCircle` loop becomes GMSH's ``addCircle`` instead of a spline fit.

    Args:
        outer: The outer boundary loop: an :class:`ExactCircle`, an
            :class:`ExactHalfDisk`, an :class:`ExactHalfAnnulus`, or an
            ordered point cloud ``(n_pts, 2)`` (not repeating the first
            point; the loop is closed automatically), as in
            :func:`macro_mesh_from_points`.
        holes: Optional list of hole loops, each an :class:`ExactCircle` or a
            point cloud (independently, per hole), interior to ``outer`` and
            non-overlapping.
        order: Polynomial degree ``p`` of the element geometry.
        mesh_size: Target characteristic length, or ``(x, y) -> h`` (graded).
        smooth: Fit a closed spline (True) or join with straight segments
            (False) through a point-cloud loop; ignored for any loop that is
            an :class:`ExactCircle`.

    Returns:
        The assembled ``MacroMesh``.
    """
    _import_gmsh("macro_mesh_from_loops")

    def build_loops(occ: Any) -> tuple[int, list[int]]:
        outer_loop = _add_loop_or_circle(occ, outer, smooth)
        hole_loops = [_add_loop_or_circle(occ, h, smooth) for h in (holes or [])]
        return outer_loop, hole_loops

    return _mesh_plane_surface_from_loops(build_loops, mesh_size, order, "from_loops")


def macro_mesh_from_curve(
    curve: Callable[[float], Any],
    order: int = 2,
    mesh_size: float | None = None,
    n_boundary: int = 200,
    t_range: tuple[float, float] = (0.0, 1.0),
) -> MacroMesh:
    """Build a :class:`MacroMesh` of the domain bounded by a sampled parametrized curve.

    Args:
        curve: Parametrized boundary ``curve(t) -> (x, y)`` over ``t_range``
            (assumed closed; the endpoint is not duplicated).
        order: Polynomial degree ``p`` of the element geometry.
        mesh_size: Target characteristic length (see
            :func:`macro_mesh_from_points`).
        n_boundary: Number of boundary samples.
        t_range: Parameter interval ``(t0, t1)``.

    Returns:
        The assembled ``MacroMesh``.
    """
    t0, t1 = t_range
    ts = np.linspace(t0, t1, n_boundary, endpoint=False)
    pts = np.array([np.asarray(curve(float(t)), dtype=float)[:2] for t in ts])
    return macro_mesh_from_points(pts, order=order, mesh_size=mesh_size, smooth=True)


def _point_in_polygon(polygon: np.ndarray, x: float, y: float) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(polygon)  # noqa F841
    inside = False
    xj, yj = polygon[-1]
    for xi, yi in polygon:
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        xj, yj = xi, yi
    return inside


def macro_mesh_rectilinear(corners: Any) -> MacroMesh:
    """Decompose an axis-aligned polygon into bilinear blocks, without GMSH.

    The blocks are the cells of the grid of corner coordinates whose centre
    lies inside the polygon (order 1, conforming).

    Args:
        corners: Ordered rectilinear-polygon corners ``(n_pts, 2)`` (not
            repeating the first point), CCW or CW, axis-aligned edges only.

    Returns:
        The assembled ``MacroMesh``.
    """
    corners = np.asarray(corners, dtype=float)[:, :2]
    xs, ys = np.unique(corners[:, 0]), np.unique(corners[:, 1])
    ny = len(ys)

    def nid(ix: int, iy: int) -> int:
        return ix * ny + iy

    nodes = np.array([[x, y] for x in xs for y in ys])
    cells = []
    for ix in range(len(xs) - 1):
        for iy in range(len(ys) - 1):
            cx, cy = (xs[ix] + xs[ix + 1]) / 2, (ys[iy] + ys[iy + 1]) / 2
            if _point_in_polygon(corners, cx, cy):
                cells.append(
                    [nid(ix, iy), nid(ix, iy + 1), nid(ix + 1, iy), nid(ix + 1, iy + 1)]
                )
    return MacroMesh.from_lagrange(nodes, np.array(cells), order=1)


def macro_mesh_rectangle(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    n_cells: tuple[int, int],
    order: int = 1,
) -> MacroMesh:
    """A structured ``n_x x n_y`` grid of a rectangle, as order-``p`` quads.

    The nodes of degree ``p`` are equispaced in each cell (the cells stay
    straight): an isoparametric ``Q_p`` space can be built on it, which an
    order-1 grid (:func:`macro_mesh_rectilinear`) does not allow.

    Args:
        x_range: ``(x_min, x_max)``.
        y_range: ``(y_min, y_max)``.
        n_cells: Number of cells in each direction.
        order: Polynomial degree ``p`` of the cells.

    Returns:
        The assembled ``MacroMesh``.
    """
    n_x, n_y = int(n_cells[0]), int(n_cells[1])
    p = int(order)
    xs = np.linspace(float(x_range[0]), float(x_range[1]), p * n_x + 1)
    ys = np.linspace(float(y_range[0]), float(y_range[1]), p * n_y + 1)
    n_row = len(ys)
    points = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    # Tensor order: local node (i, j) at position i (p + 1) + j, i along x.
    i, j = np.meshgrid(np.arange(p + 1), np.arange(p + 1), indexing="ij")
    local = (i * n_row + j).reshape(-1)
    cx, cy = np.meshgrid(np.arange(n_x), np.arange(n_y), indexing="ij")
    first = (p * cx * n_row + p * cy).reshape(-1)
    return MacroMesh.from_lagrange(points, first[:, None] + local[None, :], order=p)


def _polar_sector(p: NDARRAY_TYPE, params: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``(r, theta)`` affine in ``p``: ``params = (r_in, r_out, theta_0, theta_1)``."""
    r = params[0] + (params[1] - params[0]) * p[0]
    t = params[2] + (params[3] - params[2]) * p[1]
    return scimba.xp.stack([r * scimba.xp.cos(t), r * scimba.xp.sin(t)])


def _polar_sector_inverse(q: NDARRAY_TYPE, params: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Exact inverse of :func:`_polar_sector`: radius and angle of ``q``.

    The angle is measured from the middle of the sector (``q`` rotated by
    minus that angle, then ``atan2``), so the branch cut of ``atan2`` is
    opposite to the sector: a point slightly off either side of it gets
    ``v`` slightly outside ``[0, 1]``, which the caller clips to the right
    end, never to the other one. At the pole ``q = 0`` the angle is undefined
    (every ``v`` is a preimage): ``v = 1/2``, with a zero derivative.
    """
    xp = scimba.xp
    r_in, r_out, t0, t1 = params[0], params[1], params[2], params[3]
    r2 = q[0] * q[0] + q[1] * q[1]
    off_pole = r2 > 0.0
    r = xp.where(off_pole, xp.sqrt(xp.where(off_pole, r2, 1.0)), 0.0)
    tm = 0.5 * (t0 + t1)
    c, s = xp.cos(tm), xp.sin(tm)
    x = xp.where(off_pole, q[0] * c + q[1] * s, 1.0)
    y = xp.where(off_pole, q[1] * c - q[0] * s, 0.0)
    v = 0.5 + xp.where(off_pole, xp.arctan2(y, x), 0.0) / (t1 - t0)
    return xp.stack([(r - r_in) / (r_out - r_in), v])


def macro_mesh_annulus_sectors(
    r_in: float = 1.0, r_out: float = 2.0, angles: Any = None
) -> MacroMesh:
    """An annulus, or a sector of one, cut into sectors: exact polar maps.

    Patch ``k`` maps ``(y_0, y_1)`` to the radius ``r_in + (r_out - r_in) y_0``
    and the angle ``angles[k] + (angles[k + 1] - angles[k]) y_1``
    (:class:`~scimba_jax.mapping.quad_mappings.FunctionQuadMapping`, one
    group). Sectors of different widths meet with different angular speeds:
    the change of parameter across an interface is affine, not the identity.

    Args:
        r_in: Inner radius.
        r_out: Outer radius.
        angles: Increasing cut angles; when the last is the first plus
            ``2 pi`` the ring is closed (the last sector meets the first),
            otherwise the sectors cover ``[angles[0], angles[-1]]``. Four
            equal sectors of the whole annulus by default.

    Returns:
        The macro-mesh (order 1: the corners carry the topology).

    Raises:
        ValueError: If the angles are not increasing, span more than a turn,
            or close a ring of fewer than three sectors.
    """
    if angles is None:
        angles = np.linspace(0.0, 2.0 * np.pi, 5)
    angles = np.asarray(angles, dtype=float)
    n = len(angles) - 1
    span = angles[-1] - angles[0]
    closed = abs(span - 2.0 * np.pi) <= 1e-12
    if n < 1 or np.any(np.diff(angles) <= 0.0) or span > 2.0 * np.pi + 1e-12:
        raise ValueError("increasing angles spanning at most one turn.")
    if closed and n < 3:
        raise ValueError("a closed ring needs at least three sectors.")
    cut = angles[:-1] if closed else angles
    m = len(cut)
    nodes = np.concatenate(
        [
            np.stack([r_in * np.cos(cut), r_in * np.sin(cut)], 1),
            np.stack([r_out * np.cos(cut), r_out * np.sin(cut)], 1),
        ]
    )
    # Tensor corner order (y0, y1) = (0, 0), (0, 1), (1, 0), (1, 1).
    cells = np.array([[k, (k + 1) % m, m + k, m + (k + 1) % m] for k in range(n)])
    mappings = [
        FunctionQuadMapping(
            _polar_sector,
            np.array([r_in, r_out, angles[k], angles[k + 1]]),
            inverse_function=_polar_sector_inverse,
        )
        for k in range(n)
    ]
    return MacroMesh(nodes, cells, 1, mappings, ["polar"] * n)


def _square_patch(p: NDARRAY_TYPE, params: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """The square ``[-a, a]^2``, affine: ``params = (a,)``."""
    return params[0] * (2.0 * p - 1.0)


def _square_patch_inverse(q: NDARRAY_TYPE, params: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Exact inverse of :func:`_square_patch`."""
    return 0.5 * (q / params[0] + 1.0)


def _square_to_arc(p: NDARRAY_TYPE, params: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """From a side of the square to an arc, straight in ``p[0]``.

    ``params = (a, r, theta_0, theta_1)``: at ``p[0] = 0`` the side of the
    square ``[-a, a]^2`` between its corners at ``theta_0`` and ``theta_1``
    (affine in ``p[1]``), at ``p[0] = 1`` the arc of radius ``r`` (the angle
    affine in ``p[1]``, as :func:`_polar_sector`), straight in between.
    """
    xp = scimba.xp
    corner = params[0] * np.sqrt(2.0)
    t0, t1 = params[2], params[3]
    start = corner * xp.stack([xp.cos(t0), xp.sin(t0)])
    end = corner * xp.stack([xp.cos(t1), xp.sin(t1)])
    side = (1.0 - p[1]) * start + p[1] * end
    t = t0 + (t1 - t0) * p[1]
    arc = params[1] * xp.stack([xp.cos(t), xp.sin(t)])
    return (1.0 - p[0]) * side + p[0] * arc


def macro_mesh_ogrid_polar_ring(
    radius: float = 1.0, inner: float = 0.15, ring: float = 0.4
) -> MacroMesh:
    """A disk: a square, four patches to the circle ``ring``, four polar sectors.

    Nine patches, analytic maps (:class:`FunctionQuadMapping`): the square
    ``[-inner, inner]^2``; four patches from its sides to the circle of radius
    ``ring``, straight radially; four exact polar sectors
    (:func:`_polar_sector`) from ``ring`` to ``radius``, cut on the diagonals.
    Beyond ``ring`` the mesh lines are circles and rays, the angle uniform:
    a field invariant under rotation is discretised the same way at every
    angle but the four cuts, where the sectors meet with the same polar map
    (the gluing data of a ``C^1`` interface are trivial there).

    Args:
        radius: The disk's radius (the wall).
        inner: Half-side of the central square (``inner sqrt(2) < ring``).
        ring: Radius where the polar sectors start.

    Returns:
        The macro-mesh (order 1); patches 0 (square), 1-4 (to the ring),
        5-8 (polar), the sectors ``k`` between the angles ``(2k - 1) pi / 4``
        and ``(2k + 1) pi / 4``.

    Raises:
        ValueError: If ``0 < inner sqrt(2) < ring < radius`` fails.
    """
    if not 0.0 < inner * np.sqrt(2.0) < ring < radius:
        raise ValueError("0 < inner sqrt(2) < ring < radius.")
    angles = -0.25 * np.pi + 0.5 * np.pi * np.arange(5)
    cut = angles[:-1]
    unit = np.stack([np.cos(cut), np.sin(cut)], 1)
    # corners: the square's (k = 0..3), on the ring, on the wall
    nodes = np.concatenate([inner * np.sqrt(2.0) * unit, ring * unit, radius * unit])
    # tensor corner order (y0, y1) = (0, 0), (0, 1), (1, 0), (1, 1)
    cells = [[3, 2, 0, 1]]
    mappings = [
        FunctionQuadMapping(
            _square_patch, np.array([inner]), inverse_function=_square_patch_inverse
        )
    ]
    for first, function, r_in, r_out in (
        (0, _square_to_arc, inner, ring),
        (4, _polar_sector, ring, radius),
    ):
        for k in range(4):
            cells.append(
                [first + k, first + (k + 1) % 4, first + 4 + k, first + 4 + (k + 1) % 4]
            )
            params = np.array([r_in, r_out, angles[k], angles[k + 1]])
            mappings.append(
                FunctionQuadMapping(
                    function,
                    params,
                    inverse_function=(
                        _polar_sector_inverse if function is _polar_sector else None
                    ),
                )
            )
    types = ["square"] + ["to_ring"] * 4 + ["polar"] * 4
    return MacroMesh(nodes, np.asarray(cells), 1, mappings, types)


def macro_mesh_polar_disk(
    radius: float = 1.0,
    angles: Any = None,
    geometry_cells: tuple = (1, 2),
    order: int = 1,
) -> MacroMesh:
    """A disk cut into polar sectors whose inner side collapses to the centre (a pole).

    Each sector is the Hermite-Bezier interpolant
    (:meth:`~scimba_jax.mapping.field_mapping.FieldPatchMapping.hermite_interpolant`)
    of the polar map ``(y_0, y_1) -> r (cos t, sin t)``, ``r = radius y_0``,
    ``t`` affine in ``y_1`` over the sector: an isoparametric polar map,
    whose side ``y_0 = 0`` is the centre. The radial factor is exact (linear
    in ``r``), the boundary approximates the circle (HB of order ``order`` on
    ``geometry_cells[1]`` cells per sector). A solution space of the same
    kind on cells nested in ``geometry_cells`` contains the map: ``C^1`` at
    the pole is then exact (:class:`~...basis.singular_points.PoleSpec`).
    The pole is one node per sector (all at the centre), so the collapsed
    sides are boundary sides of the macro-mesh;
    :func:`~...basis.singular_points.block_singular_points` finds them.

    Args:
        radius: The disk's radius.
        angles: Increasing cut angles closing one turn (three equal sectors
            by default).
        geometry_cells: HB cells of each sector's map, ``(radial, angular)``.
        order: HB order ``n`` of the maps (degree ``2n + 1``).

    Returns:
        The macro-mesh (order 1).

    Raises:
        ValueError: If the angles do not close one turn in three sectors or
            more.
    """
    from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace

    if angles is None:
        angles = np.linspace(0.0, 2.0 * np.pi, 4)
    angles = np.asarray(angles, dtype=float)
    n = len(angles) - 1
    if (
        n < 3
        or np.any(np.diff(angles) <= 0.0)
        or abs(angles[-1] - angles[0] - 2.0 * np.pi) > 1e-12
    ):
        raise ValueError("increasing angles closing one turn in three sectors or more.")
    cut = angles[:-1]
    nodes = np.concatenate(
        [np.zeros((n, 2)), radius * np.stack([np.cos(cut), np.sin(cut)], 1)]
    )
    cells = np.array([[k, (k + 1) % n, n + k, n + (k + 1) % n] for k in range(n)])
    space = FieldSpace.uniform("hermite_bezier", (order, order), geometry_cells)
    mappings = [
        FieldPatchMapping.hermite_interpolant(
            space,
            FunctionQuadMapping(
                _polar_sector,
                np.array([0.0, radius, angles[k], angles[k + 1]]),
                inverse_function=_polar_sector_inverse,
            ),
        )
        for k in range(n)
    ]
    return MacroMesh(nodes, cells, 1, mappings, ["polar"] * n)


def macro_mesh_star_polygon(
    valence: int,
    radius: float = 1.0,
    center: Any = (0.0, 0.0),
    rotation: float = 0.0,
) -> MacroMesh:
    """A regular polygon cut into ``valence`` quadrilaterals around one point.

    Quadrilateral ``k`` has the corners ``center``, the midpoints of the
    polygon edges ``k`` and ``k + 1`` and the polygon vertex between them;
    bilinear maps (analysis-suitable G^1 gluing data, Collin, Sangalli and
    Takacs). ``center`` is an interior vertex of valence ``valence``: an
    extraordinary vertex unless ``valence = 4``.

    Args:
        valence: Number of quadrilaterals around the centre (at least 3).
        radius: Circumradius of the polygon (``valence`` vertices).
        center: The interior vertex (anywhere the quadrilaterals stay convex).
        rotation: Angle of the first polygon vertex.

    Returns:
        The macro-mesh (order 1).

    Raises:
        ValueError: For a valence below 3.
    """
    if valence < 3:
        raise ValueError("an interior vertex has at least three quadrilaterals.")
    t = rotation + 2.0 * np.pi * np.arange(valence) / valence
    vertices = radius * np.stack([np.cos(t), np.sin(t)], 1)
    midpoints = 0.5 * (vertices + np.roll(vertices, -1, axis=0))
    nodes = np.concatenate(
        [np.asarray(center, dtype=float)[None, :], midpoints, vertices]
    )
    # Tensor corner order (0, 0), (0, 1), (1, 0), (1, 1).
    cells = np.array(
        [
            [0, 1 + (k + 1) % valence, 1 + k, 1 + valence + (k + 1) % valence]
            for k in range(valence)
        ]
    )
    return MacroMesh.from_lagrange(nodes, cells, order=1)
