"""Gmsh meshes (``.msh`` 4.1 and 2.2, ASCII) as scimba quadrilaterals or hexahedra.

:func:`read_gmsh` parses a file with numpy alone (no gmsh needed) into a
:class:`GmshMesh`: nodes, cells in scimba's tensor node order (first axis
slowest), and the physical groups (boundary sides and regions). It then
becomes an :class:`UnstructuredMesh` (:meth:`GmshMesh.unstructured_mesh`,
sides named as ``label_boundary`` would, regions as ``label_cells``) or, when
every element is one block, a macro-mesh for a ``BlockStructuredMesh``
(:meth:`GmshMesh.macro_mesh`). :func:`from_gmsh_model` reads the live model of
an initialised ``gmsh`` session through the same parser.
"""

from __future__ import annotations

import itertools
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
    cell_corners,
    dedupe_rows,
    face_corner_lattice,
)

# Element type -> (dimension, number of nodes), Gmsh numbering (both formats).
_ELEMENTS = {
    15: (0, 1),
    1: (1, 2),
    8: (1, 3),
    26: (1, 4),
    27: (1, 5),
    28: (1, 6),
    2: (2, 3),
    9: (2, 6),
    20: (2, 9),
    21: (2, 10),
    22: (2, 12),
    23: (2, 15),
    24: (2, 15),
    25: (2, 21),
    3: (2, 4),
    10: (2, 9),
    16: (2, 8),
    36: (2, 16),
    37: (2, 25),
    38: (2, 36),
    39: (2, 12),
    4: (3, 4),
    11: (3, 10),
    29: (3, 20),
    30: (3, 35),
    31: (3, 56),
    5: (3, 8),
    12: (3, 27),
    17: (3, 20),
    92: (3, 64),
    93: (3, 125),
    6: (3, 6),
    13: (3, 18),
    18: (3, 15),
    7: (3, 5),
    14: (3, 14),
    19: (3, 13),
}

# Complete tensor elements: type -> (dimension, order, tensor index of Gmsh node k).
# Read off `gmsh.model.mesh.getElementProperties` (reference coordinates in
# [-1, 1]^d); `test_gmsh_io` checks them against it when gmsh is installed.
_TENSOR = {
    3: (2, 1, (0, 2, 3, 1)),
    10: (2, 2, (0, 6, 8, 2, 3, 7, 5, 1, 4)),
    36: (2, 3, (0, 12, 15, 3, 4, 8, 13, 14, 11, 7, 2, 1, 5, 9, 10, 6)),
    37: (
        2,
        4,
        (0, 20, 24, 4, 5, 10, 15, 21, 22, 23, 19, 14, 9, 3, 2, 1, 6, 16, 18, 8)
        + (11, 17, 13, 7, 12),
    ),
    5: (3, 1, (0, 4, 6, 2, 1, 5, 7, 3)),
    12: (
        3,
        2,
        (0, 18, 24, 6, 2, 20, 26, 8, 9, 3, 1, 21, 19, 15, 25, 7, 11, 5, 23, 17)
        + (12, 10, 4, 22, 16, 14, 13),
    ),
    92: (
        3,
        3,
        (0, 48, 60, 12, 3, 51, 63, 15, 16, 32, 4, 8, 1, 2, 52, 56, 49, 50, 44, 28)
        + (61, 62, 13, 14, 19, 35, 7, 11, 55, 59, 47, 31, 20, 24, 40, 36, 17, 33)
        + (34, 18, 5, 6, 10, 9, 53, 57, 58, 54, 45, 29, 30, 46, 23, 39, 43, 27)
        + (21, 37, 41, 25, 22, 38, 42, 26),
    ),
}

_INCOMPLETE = {16: "8-node quadrilateral", 17: "20-node hexahedron", 39: "12-node"}


class GmshMesh:
    """A Gmsh quadrilateral or hexahedral mesh, in scimba's conventions.

    Args:
        nodes: ``(n_nodes, ambient)`` coordinates (``z`` dropped from a planar
            2D mesh).
        cells: ``(n_cells, (order+1)**dim)`` node indices in tensor order.
        order: Geometric degree.
        dim: Cell dimension (2 or 3).
        cell_groups: Physical groups of dimension ``dim``: name -> cell indices.
        face_groups: Physical groups of dimension ``dim - 1``: name ->
            ``(n, 2**(dim-1))`` corner node indices of each of their faces.
        cell_entities: Gmsh entity (surface or volume) tag of every cell.
        n_reflected: How many cells were mirrored to a positive Jacobian.

    Attributes:
        simplices: For a mesh made by splitting tetrahedra (triangles) into
            hexahedra (quadrilaterals), the ``(n_simplices, dim + 1, dim)``
            vertex coordinates of the simplices before the split, each cell
            lying in one of them; ``None`` otherwise.
    """

    simplices: np.ndarray | None = None

    def __init__(
        self,
        nodes: np.ndarray,
        cells: np.ndarray,
        order: int,
        dim: int,
        cell_groups: dict[str, np.ndarray],
        face_groups: dict[str, np.ndarray],
        cell_entities: np.ndarray,
        n_reflected: int = 0,
    ):
        self.nodes = nodes
        self.cells = cells
        self.order = int(order)
        self.dim = int(dim)
        self.cell_groups = cell_groups
        self.face_groups = face_groups
        self.cell_entities = cell_entities
        self.n_reflected = int(n_reflected)

    @property
    def n_cells(self) -> int:
        """Number of cells.

        Returns:
            The rows of ``cells``.
        """
        return int(self.cells.shape[0])

    def __repr__(self) -> str:
        """Summary string."""
        return (
            f"GmshMesh(dim={self.dim}, order={self.order}, cells={self.n_cells}, "
            f"nodes={self.nodes.shape[0]}, sides={sorted(self.face_groups)}, "
            f"regions={sorted(self.cell_groups)})"
        )

    def unstructured_mesh(
        self,
        ref_quad: Any,
        storage: bool | str | None = None,
        exact_hessian: bool = False,
        regions: bool = True,
    ) -> UnstructuredMesh:
        """The :class:`UnstructuredMesh`, sides and regions named.

        A face group becomes a boundary group (``label_boundary``), a cell
        group a region (``label_cells``). A face group lying inside the domain
        (an interface between two regions) is not a boundary: it is skipped
        with a warning. A surface mesh embedded in 3D gives a ``ManifoldMesh``.

        Args:
            ref_quad: Reference-cell quadrature.
            storage: Passed to the constructor.
            exact_hessian: Passed to the constructor.
            regions: Name the cell groups as regions. They must not overlap; a
                group covering every cell (the usual "domain") is skipped.

        Returns:
            The mesh.
        """
        ambient = self.nodes.shape[1]
        if ambient > self.dim:
            from scimba_jax.linear_approximation.meshes.manifold_mesh import (
                ManifoldMesh,
            )

            mesh = ManifoldMesh(
                self.nodes,
                self.cells,
                ref_quad,
                intrinsic_dim=self.dim,
                order=self.order,
            )
        else:
            mesh = UnstructuredMesh(
                nodes=self.nodes,
                cells=self.cells,
                ref_quad=ref_quad,
                order=self.order,
                exact_hessian=exact_hessian,
                storage=storage,
            )
        label_mesh(mesh, self, regions=regions)
        return mesh

    def macro_mesh(self, tol: float = 1e-10) -> tuple[Any, dict[str, list]]:
        """Every element as one macro-cell (patch), with the sides of each group.

        For a mesh with one element per block (a transfinite block model
        meshed with a single element per block, see
        :func:`~scimba_jax.linear_approximation.meshes.gmsh_shapes.mesh_geo_file`).
        2D: a :class:`MacroMesh`, 3D: a :class:`HexMacroMesh`, both of degree
        ``order`` (curved patches).

        Args:
            tol: Straight-cell tolerance of ``from_lagrange``.

        Returns:
            ``(macro, sides)``: the macro-mesh, and for every face group the
            ``(patch, side name)`` pairs it covers (``side name`` as the patch
            ``Mesh`` names it: ``"west"``, ..., ``"top"``).
        """
        from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
            macro_face_name,
            side_corner_nodes,
        )

        if self.dim == 2:
            from scimba_jax.mapping.macro_mesh import MacroMesh

            macro = MacroMesh.from_lagrange(self.nodes, self.cells, self.order, tol)
        else:
            from scimba_jax.mapping.hex_macro_mesh import HexMacroMesh

            macro = HexMacroMesh.from_lagrange(self.nodes, self.cells, self.order, tol)
        boundary = np.asarray(macro.boundary_faces).reshape(-1, 2)
        keys = np.stack(
            [
                np.sort(side_corner_nodes(macro, int(p), int(f)).ravel())
                for p, f in boundary
            ]
        )
        rows = _match_rows(keys, self.face_groups)
        sides = {}
        for name, found in rows.items():
            if (found < 0).any():
                warnings.warn(
                    f"face group {name!r}: {int((found < 0).sum())} faces are not on "
                    "the domain boundary (an interface); skipped",
                    stacklevel=2,
                )
                found = found[found >= 0]
            sides[name] = [
                (int(boundary[r, 0]), macro_face_name(self.dim, int(boundary[r, 1])))
                for r in found
            ]
        return macro, sides


def label_mesh(mesh: Any, gmsh_mesh: GmshMesh, regions: bool = True) -> None:
    """Name ``mesh``'s boundary sides and regions after ``gmsh_mesh``'s groups.

    ``mesh`` must have ``gmsh_mesh``'s cells (same connectivity).

    Args:
        mesh: An ``UnstructuredMesh`` built on ``gmsh_mesh.cells``.
        gmsh_mesh: The groups' source.
        regions: Name the cell groups too (see :meth:`GmshMesh.unstructured_mesh`).

    Raises:
        ValueError: If a face group has faces that are not faces of the mesh, or
            a group is called ``"boundary"`` without being the whole boundary.
    """
    if gmsh_mesh.face_groups and getattr(mesh, "faces_are_built", False):
        n_faces = int(mesh.n_faces)
        faces = np.arange(n_faces)
        lattice = face_corner_lattice(mesh.dim, mesh.order)
        left = np.asarray(mesh.faces_left)
        edge = np.asarray(mesh.faces_left_edge)
        keys = np.sort(np.asarray(mesh.cells)[left[:, None], lattice[edge]], axis=1)
        external = np.zeros(n_faces, dtype=bool)
        external[np.asarray(mesh.external_faces_idx)] = True
        for name, found in _match_rows(keys, gmsh_mesh.face_groups).items():
            if (found < 0).any():
                raise ValueError(
                    f"face group {name!r}: {int((found < 0).sum())} of its elements "
                    "are not faces of the mesh (not conforming to its cells)"
                )
            on_boundary = found[external[found]]
            if on_boundary.shape[0] < found.shape[0]:
                warnings.warn(
                    f"face group {name!r}: {found.shape[0] - on_boundary.shape[0]} "
                    "faces lie inside the domain (an interface); only boundary "
                    "faces are named",
                    stacklevel=2,
                )
            if on_boundary.shape[0] == 0:
                continue
            if name in ("boundary", "all"):
                if on_boundary.shape[0] != int(external.sum()):
                    raise ValueError(
                        f"a physical group named {name!r} that is not the whole "
                        "boundary would be shadowed by the reserved name; rename it"
                    )
                continue
            mesh.label_boundary(name, faces[on_boundary])
    if regions:
        for name, cells in gmsh_mesh.cell_groups.items():
            if cells.shape[0] < mesh.n_cells_total:
                mesh.label_cells(name, cells)


def _match_rows(
    keys: np.ndarray, groups: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """For each group, the row of ``keys`` equal to each of its rows (-1 if none)."""
    if not groups:
        return {}
    names = list(groups)
    stacked = np.concatenate([keys] + [np.sort(groups[n], axis=1) for n in names])
    ids = dedupe_rows(stacked)
    row_of = np.full(int(ids.max()) + 1, -1, dtype=np.intp)
    row_of[ids[: keys.shape[0]]] = np.arange(keys.shape[0])
    out, start = {}, keys.shape[0]
    for name in names:
        stop = start + groups[name].shape[0]
        out[name] = row_of[ids[start:stop]]
        start = stop
    return out


# ── Simplices split into quadrilaterals / hexahedra ─────────────────────────


def split_simplices(
    points: np.ndarray,
    simplices: np.ndarray,
    face_groups: dict[str, np.ndarray] | None = None,
    cell_groups: dict[str, np.ndarray] | None = None,
) -> GmshMesh:
    """Triangles into three quadrilaterals, tetrahedra into four hexahedra.

    The cell of vertex ``v`` of a simplex has for corners ``v``, the midpoints
    of the edges from ``v``, the centroids of the faces through ``v`` and the
    simplex's centroid, all affine combinations of the vertices: the cells are
    convex and the split of a conforming simplex mesh is conforming. The new
    nodes stay on the simplices' straight edges and flat faces.

    Args:
        points: ``(n_points, dim)`` vertex coordinates.
        simplices: ``(n_simplices, dim + 1)`` vertex indices.
        face_groups: Named boundary simplices, ``(n, dim)`` vertex indices
            each (faces of ``simplices``); each becomes ``dim`` faces of the
            split.
        cell_groups: Named simplex indices; each becomes the cells of its
            simplices.

    Returns:
        The split mesh (order 1, cells in tensor order and with a positive
        Jacobian, ``simplices`` set to the vertex coordinates).

    Raises:
        ValueError: If ``dim`` is not 2 or 3, or a face of a group is not a
            face of ``simplices``.
    """
    points = np.asarray(points, dtype=float)
    simplices = np.asarray(simplices, dtype=np.int64)
    n_points, dim = points.shape
    if dim not in (2, 3) or simplices.shape[1] != dim + 1:
        raise ValueError(
            "split_simplices needs triangles in 2D or tetrahedra in 3D, got "
            f"{simplices.shape[1]} vertices in dimension {dim}."
        )
    n_simplices = simplices.shape[0]
    pairs = list(itertools.combinations(range(dim + 1), 2))
    triples = list(itertools.combinations(range(dim + 1), 3)) if dim == 3 else []
    # Node numbering: vertices, then edges, then faces (3D), then centroids.
    edge_rows = np.sort(simplices[:, pairs], axis=2).reshape(-1, 2)
    edge_id = dedupe_rows(edge_rows).reshape(n_simplices, len(pairs))
    n_edges = int(edge_id.max()) + 1
    first_edge = np.zeros(n_edges, dtype=np.int64)
    first_edge[edge_id.ravel()] = np.arange(edge_rows.shape[0])
    blocks = [points, points[edge_rows[first_edge]].mean(axis=1)]
    offset = n_points + n_edges
    face_id = None
    if dim == 3:
        face_rows = np.sort(simplices[:, triples], axis=2).reshape(-1, 3)
        face_id = dedupe_rows(face_rows).reshape(n_simplices, len(triples))
        n_faces = int(face_id.max()) + 1
        first_face = np.zeros(n_faces, dtype=np.int64)
        first_face[face_id.ravel()] = np.arange(face_rows.shape[0])
        blocks.append(points[face_rows[first_face]].mean(axis=1))
        face_id = face_id + offset
        offset += n_faces
    blocks.append(points[simplices].mean(axis=1))
    nodes = np.concatenate(blocks)
    edge_id = edge_id + n_points
    centre = offset + np.arange(n_simplices)

    def edge(a: int, b: int) -> np.ndarray:
        return edge_id[:, pairs.index((min(a, b), max(a, b)))]

    def face(a: int, b: int, c: int) -> np.ndarray:
        return face_id[:, triples.index(tuple(sorted((a, b, c))))]

    cells = []
    for v in range(dim + 1):
        b, c, *rest = [w for w in range(dim + 1) if w != v]
        if dim == 2:  # corner (i, j) at 2 i + j
            corners = [simplices[:, v], edge(v, c), edge(v, b), centre]
        else:  # corner (i, j, k) at 4 i + 2 j + k
            d = rest[0]
            corners = [
                simplices[:, v],
                edge(v, d),
                edge(v, c),
                face(v, c, d),
                edge(v, b),
                face(v, b, d),
                face(v, b, c),
                centre,
            ]
        cells.append(np.stack(corners, axis=1))
    # cell of vertex v of simplex s at row (dim + 1) s + v
    cells = np.stack(cells, axis=1).reshape(-1, 2**dim)
    cells, n_reflected = _orient_positive(nodes, cells, 1, dim)

    out_faces = {}
    for name, group in (face_groups or {}).items():
        group = np.asarray(group, dtype=np.int64)
        # the face's own edges and centroid, read off the simplex numbering
        keys = np.sort(group, axis=1)
        if dim == 2:
            lookup = dedupe_rows(np.concatenate([edge_rows, keys]))
            row_of = np.full(int(lookup.max()) + 1, -1, dtype=np.int64)
            row_of[lookup[: edge_rows.shape[0]]] = np.arange(edge_rows.shape[0])
            found = row_of[lookup[edge_rows.shape[0] :]]
            if (found < 0).any():
                raise ValueError(f"face group {name!r}: not faces of the simplices")
            mid = edge_id.ravel()[found]
            out_faces[name] = np.concatenate(
                [np.stack([keys[:, 0], mid], 1), np.stack([mid, keys[:, 1]], 1)]
            )
            continue
        lookup = dedupe_rows(np.concatenate([face_rows, keys]))
        row_of = np.full(int(lookup.max()) + 1, -1, dtype=np.int64)
        row_of[lookup[: face_rows.shape[0]]] = np.arange(face_rows.shape[0])
        found = row_of[lookup[face_rows.shape[0] :]]
        if (found < 0).any():
            raise ValueError(f"face group {name!r}: not faces of the simplices")
        middle = face_id.ravel()[found]
        edge_of = {}
        for a, b in ((0, 1), (0, 2), (1, 2)):
            rows = dedupe_rows(np.concatenate([edge_rows, keys[:, [a, b]]]))
            where = np.full(int(rows.max()) + 1, -1, dtype=np.int64)
            where[rows[: edge_rows.shape[0]]] = np.arange(edge_rows.shape[0])
            edge_of[(a, b)] = edge_id.ravel()[where[rows[edge_rows.shape[0] :]]]
        quads = []
        for v in range(3):
            b, c = [w for w in range(3) if w != v]
            quads.append(
                np.stack(
                    [
                        keys[:, v],
                        edge_of[(min(v, b), max(v, b))],
                        middle,
                        edge_of[(min(v, c), max(v, c))],
                    ],
                    1,
                )
            )
        out_faces[name] = np.concatenate(quads)
    out_cells = {
        name: (
            (dim + 1) * np.asarray(group, dtype=np.int64)[:, None] + np.arange(dim + 1)
        ).ravel()
        for name, group in (cell_groups or {}).items()
    }
    mesh = GmshMesh(
        nodes,
        cells,
        1,
        dim,
        out_cells,
        out_faces,
        np.zeros(cells.shape[0], dtype=np.int64),
        n_reflected,
    )
    mesh.simplices = points[simplices]
    return mesh


def closest_points_on_surface(
    points: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    candidates: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """The closest point of a triangulated surface to each point.

    Each point is tested against the ``candidates`` triangles of nearest
    centroid (exact when the closest triangle is among them, the case of
    points near the surface), with the region test of Ericson (Real-Time
    Collision Detection, 5.1.5), vectorised.

    Args:
        points: ``(n, 3)`` points.
        vertices: ``(n_vertices, 3)`` surface vertices.
        triangles: ``(n_triangles, 3)`` vertex indices.
        candidates: Triangles tested per point.

    Returns:
        ``(closest, distance)``: ``(n, 3)`` and ``(n,)``.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=float)
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)
    k = min(int(candidates), triangles.shape[0])
    corners = vertices[triangles]  # (n_triangles, 3, 3)
    _, near = cKDTree(corners.mean(axis=1)).query(points, k=k)
    near = near.reshape(points.shape[0], k)
    a, b, c = (corners[near][:, :, i] for i in range(3))
    p = points[:, None, :]
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c

    def dot(u, v):
        return np.einsum("nkd,nkd->nk", u, v)

    d1, d2, d3, d4, d5, d6 = (
        dot(ab, ap),
        dot(ac, ap),
        dot(ab, bp),
        dot(ac, bp),
        dot(ab, cp),
        dot(ac, cp),
    )
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        on_ab = d1 / (d1 - d3)
        on_ac = d2 / (d2 - d6)
        on_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        inside = 1.0 / (va + vb + vc)
    candidates_xyz = np.select(
        [
            ((d1 <= 0) & (d2 <= 0))[..., None],
            ((d3 >= 0) & (d4 <= d3))[..., None],
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None],
            ((d6 >= 0) & (d5 <= d6))[..., None],
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None],
            ((va <= 0) & (d4 >= d3) & (d5 >= d6))[..., None],
        ],
        [
            a,
            b,
            a + on_ab[..., None] * ab,
            c,
            a + on_ac[..., None] * ac,
            b + on_bc[..., None] * (c - b),
        ],
        a + (vb * inside)[..., None] * ab + (vc * inside)[..., None] * ac,
    )
    gaps = np.linalg.norm(candidates_xyz - p, axis=-1)
    best = np.argmin(gaps, axis=1)
    rows = np.arange(points.shape[0])
    return candidates_xyz[rows, best], gaps[rows, best]


def elevate_order(mesh: GmshMesh, order: int) -> GmshMesh:
    """An order-1 mesh as cells of degree ``order``, the same straight cells.

    The new nodes are the images of the reference lattice by each cell's
    multilinear map, shared between the cells that touch
    (:func:`~.unstructured_mesh.number_lattice_nodes`). The vertices keep
    their numbers, so the face groups (corner ids) carry over.

    Args:
        mesh: An order-1 mesh.
        order: The new degree.

    Returns:
        The same cells at degree ``order`` (``simplices`` kept).

    Raises:
        ValueError: If ``mesh`` is not of order 1.
    """
    if mesh.order != 1:
        raise ValueError("elevate_order reads straight (order-1) cells.")
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        number_lattice_nodes,
    )

    dim, cells = mesh.dim, np.asarray(mesh.cells)
    table, n_total, owner = number_lattice_nodes(cells, dim, order)
    axis = np.linspace(0.0, 1.0, order + 1)
    lattice = np.array(list(itertools.product(axis, repeat=dim)))
    bits = np.array(list(itertools.product((0, 1), repeat=dim)))
    weights = np.prod(
        np.where(bits[None], lattice[:, None], 1.0 - lattice[:, None]), axis=-1
    )  # (lattice nodes, 2^dim)
    nodes = np.einsum(
        "nc,ncd->nd", weights[owner[:, 1]], mesh.nodes[cells[owner[:, 0]]]
    )
    used = np.unique(cells)
    if not np.array_equal(table[:, _corner_slots(order, dim)], cells) or (
        used.shape[0] != mesh.nodes.shape[0]
    ):
        raise ValueError("elevate_order: the vertices were renumbered")
    out = GmshMesh(
        nodes,
        table,
        order,
        dim,
        mesh.cell_groups,
        mesh.face_groups,
        mesh.cell_entities,
        mesh.n_reflected,
    )
    out.simplices = mesh.simplices
    return out


def _corner_slots(order: int, dim: int) -> np.ndarray:
    grid = np.arange((order + 1) ** dim).reshape((order + 1,) * dim)
    return grid[(slice(None, None, order),) * dim].reshape(-1)


# Gmsh's 10-node tetrahedron and 6-node triangle: the vertex pair of each
# edge node, in Gmsh's order (``getElementProperties``; the test checks it).
_TET10_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))
_TRI6_EDGES = ((0, 1), (1, 2), (0, 2))


def curve_split(mesh: GmshMesh, quadratic: np.ndarray, order: int = 2) -> GmshMesh:
    """A split of straight simplices moved through their quadratic maps.

    ``mesh`` is :func:`split_simplices`'s output (cell ``(d+1) s + v`` in
    simplex ``s``); each cell is raised to degree ``order``
    (:func:`elevate_order`) and every lattice node moved by the quadratic map
    of its simplex (P2 shape functions of its barycentric coordinates in the
    straight simplex). The quadratic maps agree on shared faces, so the cells
    stay conforming; the boundary follows the curved simplices (Gmsh's
    high-order mesh of a curved surface).

    Args:
        mesh: The split, order 1, ``simplices`` set.
        quadratic: ``(n_simplices, 10, 3)``: the vertices then the edge nodes
            of each quadratic tetrahedron (:data:`_TET10_EDGES` order).
        order: Degree of the curved cells.

    Returns:
        The curved mesh (``simplices`` kept straight).
    """
    dim = mesh.dim
    straight = elevate_order(mesh, order)
    cells = np.asarray(straight.cells)
    parent = np.arange(cells.shape[0]) // (dim + 1)
    origin = mesh.simplices[parent][:, :1]  # (n, 1, 3)
    edges = np.swapaxes(mesh.simplices[parent][:, 1:] - origin, 1, 2)
    tail = np.linalg.solve(edges[:, None], (straight.nodes[cells] - origin)[..., None])[
        ..., 0
    ]
    bary = np.concatenate([1.0 - tail.sum(-1, keepdims=True), tail], axis=-1)
    shape = np.concatenate(
        [bary * (2.0 * bary - 1.0)]
        + [4.0 * bary[..., [i]] * bary[..., [j]] for i, j in _TET10_EDGES],
        axis=-1,
    )  # (n_cells, lattice, 10)
    nodes = straight.nodes.copy()
    nodes[cells.reshape(-1)] = np.einsum(
        "clq,cqd->cld", shape, quadratic[parent]
    ).reshape(-1, dim)
    out = GmshMesh(
        nodes,
        cells,
        order,
        dim,
        mesh.cell_groups,
        mesh.face_groups,
        mesh.cell_entities,
        mesh.n_reflected,
    )
    out.simplices = mesh.simplices
    return out


def read_gmsh_simplices(path: str | os.PathLike) -> GmshMesh:
    """Read a Gmsh simplex mesh and split it (:func:`split_simplices`).

    The cells are the linear triangles (2D) or the tetrahedra (3D, 4 or 10
    nodes: quadratic ones give curved cells of degree 2, :func:`curve_split`);
    the physical
    groups one dimension below become face groups, those of the cells' dimension
    cell groups.

    Args:
        path: The ``.msh`` file (4.1 or 2.2, ASCII).

    Returns:
        The split mesh.

    Raises:
        ValueError: If the file has neither tetrahedra nor triangles.
    """
    node_tags, coords, elements, groups, names = _parse(
        Path(path).read_bytes().decode("latin-1")
    )
    quadratic = 11 in elements
    dim = 3 if (4 in elements or quadratic) else 2 if 2 in elements else None
    if dim is None:
        raise ValueError("no tetrahedra nor linear triangles in the file")
    if dim == 3:
        cell_type, face_type = (11, 9) if quadratic else (4, 2)
    else:
        cell_type, face_type = 2, 1
    position = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    position[node_tags] = np.arange(node_tags.shape[0])
    every = position[elements[cell_type][0]]
    simplices = every[:, : dim + 1]
    used, simplices = np.unique(simplices, return_inverse=True)
    simplices = simplices.reshape(-1, dim + 1)
    local = np.full(coords.shape[0], -1, dtype=np.int64)
    local[used] = np.arange(used.shape[0])
    points = coords[used][:, :dim]
    face_groups, cell_groups = {}, {}
    for (gdim, tag), by_type in groups.items():
        name = names.get((gdim, tag), str(tag))
        if gdim == dim and cell_type in by_type:
            cell_groups[name] = np.sort(by_type[cell_type])
        elif gdim == dim - 1 and face_type in by_type:
            face_groups[name] = local[
                position[elements[face_type][0][by_type[face_type]][:, :dim]]
            ]
    split = split_simplices(points, simplices, face_groups, cell_groups)
    if not quadratic:
        return split
    return curve_split(split, coords[every])


# ── Reading ──────────────────────────────────────────────────────────────────


def read_gmsh(path: str | os.PathLike, orient: bool = True) -> GmshMesh:
    """Read a Gmsh ``.msh`` file (format 4.1 or 2.2, ASCII) of quads or hexahedra.

    The cells are the elements of the highest dimension, all complete tensor
    elements of one degree (``Quadrangle`` / ``Hexahedron`` of order 1 to 3, or
    4 for quads). Physical groups of that dimension become cell groups, those
    one dimension below face groups; an unnamed group is named by its tag.

    Args:
        path: The ``.msh`` file.
        orient: Mirror the cells with a negative Jacobian (at the cell centre)
            along their first axis.

    Returns:
        The mesh.
    """
    text = Path(path).read_bytes().decode("latin-1")
    return _convert(*_parse(text), orient=orient)


def from_gmsh_model(orient: bool = True) -> GmshMesh:
    """Read the mesh of the current model of an initialised ``gmsh`` session.

    Written to a temporary ``.msh`` (4.1, ASCII) and read by :func:`read_gmsh`.
    Gmsh writes only the elements of physical groups when any group exists
    (``Mesh.SaveAll``), so give the domain one.

    Args:
        orient: See :func:`read_gmsh`.

    Returns:
        The mesh.
    """
    import gmsh

    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.msh")
        gmsh.write(path)
        return read_gmsh(path, orient=orient)


def _sections(text: str) -> dict[str, str]:
    """``$Name ... $EndName`` bodies (the first of each name)."""
    out: dict[str, str] = {}
    for match in re.finditer(r"^\$(\w+)[ \t\r]*\n(.*?)^\$End\1", text, re.S | re.M):
        out.setdefault(match.group(1), match.group(2))
    return out


def _parse(text: str) -> tuple:
    """Nodes, elements by type and physical groups, whatever the format."""
    sections = _sections(text)
    if "MeshFormat" not in sections:
        raise ValueError("not a Gmsh .msh file (no $MeshFormat section)")
    version, file_type = sections["MeshFormat"].split()[:2]
    if int(file_type) != 0:
        raise ValueError(
            "binary .msh files are not read; write ASCII (Mesh.Binary = 0, or "
            "`gmsh -save -bin 0`)"
        )
    names = {}
    for line in sections.get("PhysicalNames", "").splitlines()[1:]:
        match = re.match(r"\s*(\d+)\s+(-?\d+)\s+\"(.*)\"", line)
        if match:
            names[(int(match.group(1)), int(match.group(2)))] = match.group(3)
    if version.startswith("4"):
        if version != "4.1":
            raise ValueError(f"MSH {version}: only 4.1 and 2.2 are read")
        node_tags, coords = _nodes_41(sections["Nodes"])
        elements, groups = _elements_41(
            sections["Elements"], _entities_41(sections.get("Entities", ""))
        )
    elif version.startswith("2"):
        node_tags, coords = _nodes_22(sections["Nodes"])
        elements, groups = _elements_22(sections["Elements"])
    else:
        raise ValueError(f"MSH {version}: only 4.1 and 2.2 are read")
    return node_tags, coords, elements, groups, names


def _lines(body: str) -> list[str]:
    return [line for line in body.splitlines() if line.strip()]


def _numbers(lines: list[str], dtype: Any) -> np.ndarray:
    """All the numbers on a slice of lines, as one flat array (maybe empty)."""
    return np.array(" ".join(lines).split(), dtype=dtype)


def _nodes_41(body: str) -> tuple[np.ndarray, np.ndarray]:
    lines = _lines(body)
    n_blocks = int(lines[0].split()[0])
    tags, coords, pos = [], [], 1
    for _ in range(n_blocks):
        count = int(lines[pos].split()[3])
        pos += 1
        tags.append(_numbers(lines[pos : pos + count], np.int64))
        pos += count
        # Parametric blocks carry u (v) after x y z: every line of a block alike.
        # An entity may hold no node of its own (a block face meshed by one element).
        values = _numbers(lines[pos : pos + count], float).reshape(
            count, -1 if count else 3
        )
        coords.append(values[:, :3])
        pos += count
    return np.concatenate(tags), np.concatenate(coords)


def _entities_41(body: str) -> dict[tuple[int, int], list[int]]:
    """Physical tags of each entity ``(dim, tag)``."""
    lines = _lines(body)
    if not lines:
        return {}
    counts = [int(c) for c in lines[0].split()[:4]]
    out, pos = {}, 1
    for dim, count in enumerate(counts):
        # A point has its coordinates, a curve, surface or volume its box.
        first = 4 if dim == 0 else 7
        for line in lines[pos : pos + count]:
            tokens = line.split()
            n_phys = int(tokens[first])
            out[(dim, int(tokens[0]))] = [
                int(t) for t in tokens[first + 1 : first + 1 + n_phys]
            ]
        pos += count
    return out


def _elements_41(body: str, entities: dict) -> tuple[dict, dict]:
    """Elements by type ``(nodes, entity)``, groups ``(dim, tag) -> {type: rows}``."""
    lines = _lines(body)
    n_blocks = int(lines[0].split()[0])
    blocks: dict[int, list] = {}
    pos = 1
    for _ in range(n_blocks):
        edim, etag, etype, count = (int(t) for t in lines[pos].split()[:4])
        pos += 1
        if count == 0:
            continue
        data = _numbers(lines[pos : pos + count], np.int64).reshape(count, -1)
        pos += count
        blocks.setdefault(etype, []).append((data[:, 1:], edim, etag))
    elements, groups = {}, {}
    for etype, parts in blocks.items():
        elements[etype] = (
            np.concatenate([p[0] for p in parts]),
            np.concatenate([np.full(p[0].shape[0], p[2]) for p in parts]),
        )
        start = 0
        for nodes, edim, etag in parts:
            rows = np.arange(start, start + nodes.shape[0])
            for phys in entities.get((edim, etag), []):
                groups.setdefault((edim, abs(phys)), {}).setdefault(etype, []).append(
                    rows
                )
            start += nodes.shape[0]
    return elements, _concatenate_groups(groups)


def _nodes_22(body: str) -> tuple[np.ndarray, np.ndarray]:
    lines = _lines(body)
    count = int(lines[0])
    values = _numbers(lines[1 : 1 + count], float).reshape(count, 4)
    return values[:, 0].astype(np.int64), values[:, 1:]


def _elements_22(body: str) -> tuple[dict, dict]:
    """Runs of one type and tag count are read as one array each."""
    lines = _lines(body)
    tokens = _numbers(lines[1:], np.int64)
    pos, parts = 0, []
    while pos < tokens.shape[0]:
        etype, n_tags = int(tokens[pos + 1]), int(tokens[pos + 2])
        if etype not in _ELEMENTS:
            raise ValueError(f"unknown Gmsh element type {etype}")
        width = 3 + n_tags + _ELEMENTS[etype][1]
        rows = tokens[pos : pos + (tokens.shape[0] - pos) // width * width]
        rows = rows.reshape(-1, width)
        same = (rows[:, 1] == etype) & (rows[:, 2] == n_tags)
        length = rows.shape[0] if same.all() else int(np.argmin(same))
        rows = rows[:length]
        physical = rows[:, 3] if n_tags >= 1 else np.zeros(length, dtype=np.int64)
        entity = rows[:, 4] if n_tags >= 2 else np.zeros(length, dtype=np.int64)
        parts.append((etype, rows[:, 3 + n_tags :], entity, physical))
        pos += length * width
    elements, groups = {}, {}
    for etype in dict.fromkeys(p[0] for p in parts):
        mine = [p for p in parts if p[0] == etype]
        elements[etype] = (
            np.concatenate([p[1] for p in mine]),
            np.concatenate([p[2] for p in mine]),
        )
        physical = np.concatenate([p[3] for p in mine])
        for tag in np.unique(physical[physical != 0]):
            key = (_ELEMENTS[etype][0], int(tag))
            groups.setdefault(key, {})[etype] = [np.flatnonzero(physical == tag)]
    return elements, _concatenate_groups(groups)


def _concatenate_groups(groups: dict) -> dict:
    return {
        key: {etype: np.concatenate(rows) for etype, rows in by_type.items()}
        for key, by_type in groups.items()
    }


# ── Conversion ───────────────────────────────────────────────────────────────


def _convert(node_tags, coords, elements, groups, names, orient=True) -> GmshMesh:
    """Cells in tensor order, compact node numbering, named groups."""
    for etype in elements:
        if etype not in _ELEMENTS:
            raise ValueError(f"unknown Gmsh element type {etype}")
    dim = max(_ELEMENTS[t][0] for t in elements)
    top = [t for t in elements if _ELEMENTS[t][0] == dim]
    if dim < 2:
        raise ValueError(
            "no quadrilateral or hexahedral cells in the file; if the model has "
            "physical groups, Gmsh saves only their elements: give the domain one"
        )
    if len(top) != 1 or top[0] not in _TENSOR:
        kinds = ", ".join(
            _INCOMPLETE.get(t, f"type {t}") for t in top if t not in _TENSOR
        )
        raise ValueError(
            f"the {dim}D cells must all be complete quadrilaterals / hexahedra of "
            f"one degree (found {kinds or 'several degrees'}). Recombine "
            "(Mesh.RecombineAll = 1, Mesh.Recombine3DAll or an extrusion with "
            "Recombine), and Mesh.SecondOrderIncomplete = 0 for degree >= 2."
        )
    etype = top[0]
    _, order, tensor = _TENSOR[etype]
    raw, entities = elements[etype]
    # Gmsh tag -> row of `coords`.
    position = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    position[node_tags] = np.arange(node_tags.shape[0])
    rows = position[raw[:, np.argsort(tensor)]]
    # Keep only the nodes the cells use, in tag order.
    used, cells = np.unique(rows, return_inverse=True)
    cells = cells.reshape(rows.shape)
    nodes = coords[used]
    local = np.full(coords.shape[0], -1, dtype=np.int64)
    local[used] = np.arange(used.shape[0])
    if dim == 2:
        span = float(np.ptp(nodes[:, :2], axis=0).max()) or 1.0
        if float(np.ptp(nodes[:, 2])) <= 1e-12 * span:
            nodes = nodes[:, :2]
    nodes = np.ascontiguousarray(nodes)

    n_reflected = 0
    if orient and nodes.shape[1] == dim:
        cells, n_reflected = _orient_positive(nodes, cells, order, dim)

    cell_groups, face_groups = {}, {}
    n_corners = 2 ** (dim - 1)
    for (gdim, tag), by_type in groups.items():
        name = names.get((gdim, tag), str(tag))
        if gdim == dim and etype in by_type:
            cell_groups[name] = np.sort(by_type[etype]).astype(np.intp)
        elif gdim == dim - 1:
            corners = [
                local[position[elements[t][0][r][:, :n_corners]]]
                for t, r in by_type.items()
            ]
            corners = np.concatenate(corners)
            if (corners < 0).any():
                raise ValueError(
                    f"face group {name!r} has nodes that no cell uses: it is not "
                    "on the mesh"
                )
            face_groups[name] = corners
    return GmshMesh(
        nodes, cells, order, dim, cell_groups, face_groups, entities, n_reflected
    )


def _orient_positive(nodes, cells, order, dim) -> tuple[np.ndarray, int]:
    """Mirror along the first axis every cell whose centre Jacobian is negative."""
    corners = nodes[cell_corners(cells, order, dim)]  # (n, 2^dim, dim)
    bits = (np.arange(2**dim)[:, None] >> np.arange(dim - 1, -1, -1)) & 1
    # Column a: mean over the far corners along axis a minus the near ones.
    weights = (2.0 * bits - 1.0) / 2 ** (dim - 1)  # (2^dim, dim)
    jacobian = np.einsum("ncx,ca->nxa", corners, weights)
    negative = np.linalg.det(jacobian) < 0.0
    if not negative.any():
        return cells, 0
    side = order + 1
    grid = cells.reshape((-1,) + (side,) * dim).copy()
    grid[negative] = grid[negative][:, ::-1]
    return grid.reshape(cells.shape), int(negative.sum())
