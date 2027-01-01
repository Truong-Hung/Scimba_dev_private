"""Hexahedral macro-mesh: the 3D counterpart of :class:`MacroMesh`.

Each macro-cell is an order-``p`` Lagrange hexahedron (trilinear for
``p = 1`` or a straight cell), nodes in tensor order, first axis slowest:
``(i (p+1) + j) (p+1) + k`` for the reference node ``(i, j, k) / p``, so the
corners are ``4 i + 2 j + k`` among themselves. Macro face ``f`` is the side
``(axis, is_max) = (f // 2, f % 2)``: west, east, south, north, bottom, top.
The block-structured machinery reads the same fields as in 2D (``cells``,
``order``, ``interface_faces``, ``neighbor_patch``, ``cell_mapping``); see
``linear_approximation/meshes/NOTES.md`` for the orientation of a face between
two patches.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Callable, Sequence

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.mapping.macro_mesh import MacroMesh, _build_cell_edges, _device_rows
from scimba_jax.mapping.quad_mappings import (
    _DEFAULT_NEWTON_ITERS,
    LagrangeQuadMapping,
    _QuadMapping,
    _tensor_corner_indices,
)
from scimba_jax.utils.host_graph import merge_points, pair_sides
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

# The eight reference corners in tensor order `4 i + 2 j + k`.
_HEX_CORNERS = np.array(list(itertools.product((0, 1), repeat=3)), dtype=float)


class TrilinearHexMapping(_QuadMapping):
    """Trilinear map of ``[0,1]^3`` onto a hexahedron with straight edges.

    The inverse is the shared one of :class:`_QuadMapping` (affine seed through
    the centre, then projected Newton in ``[0,1]^3``).

    Args:
        corners: Physical corners ``(8, 3)`` in tensor order ``4 i + 2 j + k``.
        n_newton: Newton polish steps in :meth:`inverse`.
    """

    def __init__(self, corners: Any, n_newton: int = _DEFAULT_NEWTON_ITERS):
        super().__init__(n_newton)
        self.corners = scimba.xp.asarray(corners, dtype=float)

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Trilinear image of a reference point.

        Args:
            p: Reference point ``(u, v, w)``, shape ``(3,)``.

        Returns:
            Physical point, shape ``(3,)``.
        """
        c = self.corners.reshape(2, 2, 2, 3)
        c = c[0] * (1.0 - p[0]) + c[1] * p[0]
        c = c[0] * (1.0 - p[1]) + c[1] * p[1]
        return c[0] * (1.0 - p[2]) + c[1] * p[2]

    def physical_corners(self) -> NDARRAY_TYPE:
        """The corners, in tensor order.

        Returns:
            ``(8, 3)``.
        """
        return self.corners


def _hex_face_corner_slots() -> np.ndarray:
    """``(6, 4)``: the tensor corners of face ``2 axis + is_max``, row-major."""
    slots = []
    for axis in range(3):
        for is_max in (0, 1):
            slots.append(
                [
                    c
                    for c, corner in enumerate(_HEX_CORNERS.astype(int))
                    if corner[axis] == is_max
                ]
            )
    return np.asarray(slots, dtype=int)


@functools.lru_cache(maxsize=16)
def _mirror_perm(order: int) -> np.ndarray:
    """Node permutation reversing the first reference axis of a tensor hexahedron."""
    lattice = np.arange((order + 1) ** 3).reshape((order + 1,) * 3)
    return lattice[::-1].reshape(-1)


def _negative_hexes(corners: np.ndarray) -> np.ndarray:
    """Which hexahedra, given by their 8 tensor corners, have a negative Jacobian."""
    a = corners[:, 4] - corners[:, 0]
    b = corners[:, 2] - corners[:, 0]
    c = corners[:, 1] - corners[:, 0]
    return np.einsum("ni,ni->n", np.cross(a, b), c) < 0.0


def _orient_hexes_positive(
    points: np.ndarray, cells: np.ndarray, order: int = 1
) -> np.ndarray:
    """Mirror the first reference axis of every cell whose Jacobian is negative."""
    negative = _negative_hexes(points[cells[:, _tensor_corner_indices(order, 3)]])
    cells = cells.copy()
    cells[negative] = cells[negative][:, _mirror_perm(order)]
    return cells


def _build_hex_face_connectivity(corners: np.ndarray) -> tuple:
    """Macro adjacency of hexahedra: two cells share a face iff its 4 corners.

    The 2D grouping (`_build_face_connectivity`) with four corners per face:
    faces emitted in order of first appearance, the first of a pair being the
    cell that met the face first. ``corners`` is ``(n_cells, 8)``, tensor order.
    """
    n = corners.shape[0]
    neighbor_patch = -np.ones((n, 6), dtype=int)
    neighbor_face = -np.ones((n, 6), dtype=int)
    if n == 0:
        empty = np.zeros((0, 4), dtype=int)
        return neighbor_patch, neighbor_face, empty, np.zeros((0, 2), dtype=int)
    corners = np.sort(corners[:, _hex_face_corner_slots()], axis=-1).reshape(-1, 4)
    bnd, k1, k2 = pair_sides(
        corners,
        "macro-face shared by {} cells (>2): the hexahedra do not form a "
        "conforming macro-mesh.",
    )
    boundary_faces = np.stack([bnd // 6, bnd % 6], axis=1)
    p1, f1, p2, f2 = k1 // 6, k1 % 6, k2 // 6, k2 % 6
    neighbor_patch[p1, f1], neighbor_face[p1, f1] = p2, f2
    neighbor_patch[p2, f2], neighbor_face[p2, f2] = p1, f1
    interface_faces = np.stack([p1, f1, p2, f2], axis=1)
    return (
        neighbor_patch,
        neighbor_face,
        interface_faces.astype(int).reshape(-1, 4),
        boundary_faces.astype(int).reshape(-1, 2),
    )


@functools.lru_cache(maxsize=16)
def _trilinear_weights(order: int) -> np.ndarray:
    """The 8 corner weights of the trilinear map at a cell's tensor nodes (cached)."""
    return lagrange.tensor_rows(1, lagrange.lattice(order, 3))  # corners 4i+2j+k


def _straight_hexes(coords: np.ndarray, order: int, tol: float) -> np.ndarray:
    """Which cells lie within ``tol`` of their own trilinear interpolant."""
    corners = coords[:, _tensor_corner_indices(order, 3)]  # (n, 8, 3)
    trilinear = np.einsum("mc,ncd->nmd", _trilinear_weights(order), corners)
    return np.max(np.linalg.norm(coords - trilinear, axis=2), axis=1) <= tol


class HexMacroMesh(MacroMesh):
    """Block-structured macro-mesh of order-``p`` Lagrange hexahedra.

    Same fields and constructor as :class:`MacroMesh`; ``neighbor_edge`` holds
    the neighbour's macro FACE and ``neighbor_reversed`` is all False (a 3D
    face has eight orientations, which the block mesh derives from the shared
    corners).

    Args:
        nodes: Node coordinates ``(n_nodes, 3)``.
        cells: Connectivity ``(n_cells, (p+1)^3)`` in tensor order.
        order: Polynomial degree ``p`` of the element geometry.
        mappings: One mapping per macro-cell (:class:`TrilinearHexMapping` or
            a 3D :class:`LagrangeQuadMapping`).
        cell_types: One kind string (``"trilinear"``/``"q{p}"``) per macro-cell.
    """

    def __init__(
        self,
        nodes: Any,
        cells: Any,
        order: int,
        mappings: list[_QuadMapping],
        cell_types: list[str],
    ):
        self.dim = 3
        self.order = int(order)
        self.nodes = np.asarray(nodes, dtype=float)
        self.cells = np.asarray(cells, dtype=int)
        self.mappings = list(mappings)
        self.cell_types = list(cell_types)
        (
            self.neighbor_patch,
            self.neighbor_edge,
            self.interface_faces,
            self.boundary_faces,
        ) = _build_hex_face_connectivity(
            self.cells[:, _tensor_corner_indices(self.order, 3)]
        )
        self.neighbor_reversed = np.zeros_like(self.neighbor_patch, dtype=bool)
        self.cell_edges = _build_cell_edges(self.interface_faces)

    @classmethod
    def from_lagrange(
        cls, points: Any, cells: Any, order: int, tol: float = 1e-10
    ) -> "HexMacroMesh":
        """Build from tensor-ordered Lagrange hexahedra, as ``MacroMesh.from_lagrange``.

        Args:
            points: Node coordinates ``(n_nodes, >=3)`` (first 3 columns used).
            cells: Connectivity ``(n_cells, (p+1)^3)`` in tensor order; a cell
                with a negative Jacobian is mirrored along its first axis.
            order: Polynomial degree ``p``.
            tol: Tolerance under which a cell is treated as straight
                (trilinear); a negative value gives every cell the Lagrange
                mapping, hence one traced signature for all patches.

        Returns:
            The macro-mesh.
        """
        p = int(order)
        points = np.asarray(points, dtype=float)[:, :3]
        cells = _orient_hexes_positive(points, np.asarray(cells, dtype=int), p)
        coords = points[cells]  # (n_cells, (p+1)^3, 3)
        straight = _straight_hexes(coords, p, tol)
        flat = iter(_device_rows(coords[straight][:, _tensor_corner_indices(p, 3)]))
        curved = iter(_device_rows(coords[~straight]))
        mappings: list[_QuadMapping] = [
            TrilinearHexMapping(next(flat))
            if s
            else LagrangeQuadMapping(next(curved), p)
            for s in straight.tolist()
        ]
        cell_types = ["trilinear" if s else f"q{p}" for s in straight.tolist()]
        return cls(points, cells, p, mappings, cell_types)

    @classmethod
    def from_hexahedra(cls, points: Any, cells: Any) -> "HexMacroMesh":
        """Build from node coordinates and tensor-ordered trilinear hexahedra.

        Args:
            points: Node coordinates ``(n_nodes, 3)``.
            cells: Connectivity ``(n_cells, 8)`` in tensor order; a cell with a
                negative Jacobian is mirrored along its first axis.

        Returns:
            The macro-mesh.
        """
        return cls.from_lagrange(points, cells, 1)


# The 24 proper rotations of the cube, as permutations of the tensor corners.
def _cube_rotations() -> list[np.ndarray]:
    """Each rotation as ``perm``: local corner ``c`` sits at standard ``perm[c]``."""
    out = []
    centred = _HEX_CORNERS - 0.5
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            matrix = np.zeros((3, 3))
            for row, (axis, sign) in enumerate(zip(axes, signs)):
                matrix[row, axis] = sign
            if np.linalg.det(matrix) < 0:
                continue
            image = centred @ matrix.T + 0.5
            index = (image @ np.array([4.0, 2.0, 1.0])).round().astype(int)
            out.append(index)
    return out


CUBE_ROTATIONS = _cube_rotations()


def macro_mesh_box(
    blocks: Sequence[int] = (2, 1, 1),
    lower: Sequence[float] = (0.0, 0.0, 0.0),
    upper: Sequence[float] = (1.0, 1.0, 1.0),
    rotations: Sequence[int] | None = None,
    warp: Callable[[np.ndarray], np.ndarray] | None = None,
) -> HexMacroMesh:
    """A box cut into ``blocks[0] x blocks[1] x blocks[2]`` hexahedral patches.

    Args:
        blocks: Patches per direction.
        lower: Lower corner of the box.
        upper: Upper corner of the box.
        rotations: Optional index into :data:`CUBE_ROTATIONS` per patch: the
            patch's local frame is that rotation of the global one (to exercise
            every face orientation between neighbours).
        warp: Optional map applied to the macro nodes ``(n, 3) -> (n, 3)``
            (non-affine patches when it moves interior nodes).

    Returns:
        The macro-mesh.
    """
    blocks = tuple(int(b) for b in blocks)
    axes = [np.linspace(lower[d], upper[d], blocks[d] + 1) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if warp is not None:
        grid = np.asarray(warp(grid), dtype=float)
    shape = tuple(b + 1 for b in blocks)
    cells = []
    for cell in itertools.product(*(range(b) for b in blocks)):
        corners = [
            np.ravel_multi_index(tuple(np.add(cell, c)), shape)
            for c in _HEX_CORNERS.astype(int)
        ]
        cells.append(corners)
    cells = np.asarray(cells, dtype=int)
    if rotations is not None:
        cells = np.stack(
            [row[CUBE_ROTATIONS[int(r)]] for row, r in zip(cells, rotations)]
        )
    return HexMacroMesh.from_hexahedra(grid, cells)


# ── Curved hexahedral macro-meshes from analytic block maps ─────────────────


def hex_macro_mesh_from_maps(
    block_maps: Sequence[Callable[[np.ndarray], np.ndarray]],
    order: int = 2,
    n: int = 1,
    tol: float = 1e-10,
) -> HexMacroMesh:
    """Curved hexahedral macro-mesh from one analytic map per block.

    Each block map sends reference points of ``[0,1]^3`` to physical space
    (numpy ``(m, 3) -> (m, 3)``); the block is cut into ``n^3`` macro-cells,
    each the order-``p`` Lagrange interpolant of the map at its ``(p+1)^3``
    equispaced nodes. Blocks must agree where they touch (the same physical
    points on a shared face); corners are identified by position, every other
    node by the topology (``number_lattice_nodes``), and the agreement of the
    shared nodes is checked.

    Args:
        block_maps: One map ``[0,1]^3 -> R^3`` per block.
        order: Polynomial degree ``p`` of the geometry.
        n: Macro-cells per block edge.
        tol: Straight-cell tolerance of :meth:`HexMacroMesh.from_lagrange`.

    Returns:
        The macro-mesh.

    Raises:
        ValueError: If two blocks disagree on a shared node.
    """
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        number_lattice_nodes,
    )

    p, n = int(order), int(n)
    local = lagrange.lattice(p, 3)  # ((p+1)^3, 3)
    offsets = np.array(list(itertools.product(range(n), repeat=3)), dtype=float)
    reference = (offsets[:, None, :] + local[None]) / n  # (n^3, (p+1)^3, 3)
    coords = np.concatenate(
        [
            np.asarray(block(reference.reshape(-1, 3)), dtype=float).reshape(
                reference.shape
            )
            for block in block_maps
        ]
    )
    corner_cols = _tensor_corner_indices(p, 3)
    negative = _negative_hexes(coords[:, corner_cols])
    coords[negative] = coords[negative][:, _mirror_perm(p)]

    scale = float(np.ptp(coords.reshape(-1, 3), axis=0).max())
    corners = coords[:, corner_cols].reshape(-1, 3)
    corner_ids = merge_points(corners, 1e-9 * scale)[1].reshape(-1, 8)
    table, _, owner = number_lattice_nodes(corner_ids, 3, p)
    points = coords[owner[:, 0], owner[:, 1]]
    gap = float(np.max(np.linalg.norm(coords - points[table], axis=-1)))
    if gap > 1e-9 * scale:
        raise ValueError(
            f"the block maps disagree by {gap:.2e} on a shared node: the blocks "
            "do not describe a conforming macro-mesh."
        )
    return HexMacroMesh.from_lagrange(points, table, p, tol=tol)


def _petal_directions(ref: np.ndarray, axis: int, sign: float, dim: int) -> np.ndarray:
    """Points of the face ``x_axis = sign`` of ``[-1,1]^dim``, from 2 ref coords.

    ``ref[:, 1:dim]`` runs over the face's tangential axes (ascending).
    """
    c = np.empty((ref.shape[0], dim))
    c[:, axis] = sign
    for k, other in enumerate(a for a in range(dim) if a != axis):
        c[:, other] = 2.0 * ref[:, 1 + k] - 1.0
    return c


def _ogrid_blocks(dim: int, inner: float, radius: float, inner_radius: float | None):
    """The O-grid blocks of a ball (``dim``-dimensional) as reference maps.

    Petals blend, along the first reference axis, from the face of the cube
    ``[-inner, inner]^dim`` (or the sphere of radius ``inner_radius``) to the
    sphere of radius ``radius``, through the gnomonic projection: a straight
    cube face maps affinely, so a petal meets the central cube node for node.
    The extra reference axes (``dim < 3``) are returned untouched.
    """

    def petal(axis, sign):
        def block(ref):
            c = _petal_directions(ref, axis, sign, dim)
            unit = c / np.linalg.norm(c, axis=1, keepdims=True)
            u = ref[:, :1]
            start = inner * c if inner_radius is None else inner_radius * unit
            return np.concatenate(
                [(1.0 - u) * start + u * radius * unit, ref[:, dim:]], axis=1
            )

        return block

    blocks = [petal(axis, sign) for axis in range(dim) for sign in (-1.0, 1.0)]
    if inner_radius is None:
        blocks.insert(
            0,
            lambda ref: np.concatenate(
                [inner * (2.0 * ref[:, :dim] - 1.0), ref[:, dim:]], axis=1
            ),
        )
    return blocks


def macro_mesh_ogrid_ball(
    radius: float = 1.0,
    inner: float = 0.4,
    n: int = 1,
    order: int = 2,
    tol: float = 1e-10,
) -> HexMacroMesh:
    """The 7-block O-grid ball: a central cube and 6 curved petals.

    The 3D :func:`macro_mesh_ogrid_disk`; ``n = 1`` gives 7 macro-cells (1
    straight centre, 6 curved).

    Args:
        radius: Ball radius.
        inner: Half-side of the central cube (``inner * sqrt(3) < radius``).
        n: Macro-cells per block edge.
        order: Polynomial degree ``p`` (higher = rounder sphere).
        tol: Straight-cell tolerance; a negative value gives every cell the
            Lagrange mapping, hence one traced signature for all patches.

    Returns:
        The macro-mesh.
    """
    blocks = _ogrid_blocks(3, inner, radius, None)
    return hex_macro_mesh_from_maps(blocks, order, n, tol)


def macro_mesh_spherical_shell(
    inner_radius: float = 0.5,
    radius: float = 1.0,
    n: int = 1,
    order: int = 2,
    tol: float = 1e-10,
) -> HexMacroMesh:
    """The 6-block spherical shell (cubed sphere between two radii).

    Args:
        inner_radius: Radius of the inner sphere.
        radius: Radius of the outer sphere.
        n: Macro-cells per block edge.
        order: Polynomial degree ``p`` of the geometry.
        tol: Straight-cell tolerance (no cell is straight here).

    Returns:
        The macro-mesh (``6 n^3`` curved macro-cells).
    """
    return hex_macro_mesh_from_maps(
        _ogrid_blocks(3, 0.0, radius, inner_radius), order, n, tol
    )


def macro_mesh_ogrid_cylinder(
    radius: float = 1.0,
    height: float = 1.0,
    inner: float = 0.5,
    n: int = 1,
    order: int = 2,
    tol: float = 1e-10,
) -> HexMacroMesh:
    """The 5-block O-grid cylinder: the O-grid disk times ``[0, height]``.

    Args:
        radius: Cylinder radius.
        height: Cylinder height (axis ``z``).
        inner: Half-side of the central square prism.
        n: Macro-cells per block edge.
        order: Polynomial degree ``p`` of the geometry.
        tol: Straight-cell tolerance.

    Returns:
        The macro-mesh.
    """
    blocks = [
        (lambda ref, b=b: b(ref) * np.array([1.0, 1.0, height]))
        for b in _ogrid_blocks(2, inner, radius, None)
    ]
    return hex_macro_mesh_from_maps(blocks, order, n, tol)


def macro_mesh_ogrid_tube(
    radius: Callable[[np.ndarray], np.ndarray],
    length: float,
    n_segments: int,
    center: Callable[[np.ndarray], np.ndarray] | None = None,
    inner: float = 0.5,
    n: int = 1,
    order: int = 2,
    tol: float = 1e-10,
) -> HexMacroMesh:
    """O-grid tube of variable radius along ``z``: ``5 n_segments`` blocks.

    The section at height ``z`` is the O-grid disk of radius ``radius(z)``
    centred at ``center(z)`` (the axis when ``None``): the point of the unit
    O-grid disk ``d`` goes to ``(center(z) + radius(z) d, z)``. The tube is
    cut into ``n_segments`` equal segments of ``[0, length]``, each one the 5
    blocks of :func:`macro_mesh_ogrid_cylinder`; consecutive segments share
    their section, so the mesh is conforming. The central block is the square
    of half-side ``inner radius(z)``.

    The geometry of each macro-cell is the order-``p`` interpolant of this
    map, so ``n_segments`` sets how well the macro-mesh follows ``radius``
    along ``z`` (refined levels split these cells on their own map).

    Args:
        radius: ``z -> R(z) > 0``, numpy, vectorised over ``(m,)``.
        length: Tube length (``z`` in ``[0, length]``).
        n_segments: Number of segments along ``z``.
        center: ``z -> (m, 2)`` centre of the section, numpy; ``None`` for 0.
        inner: Half-side of the central square, relative to the radius.
        n: Macro-cells per block edge (``n^3`` per block).
        order: Polynomial degree ``p`` of the geometry.
        tol: Straight-cell tolerance.

    Returns:
        The macro-mesh (``5 n_segments n^3`` macro-cells).
    """
    disk = _ogrid_blocks(2, inner, 1.0, None)
    breaks = np.linspace(0.0, float(length), int(n_segments) + 1)

    def block(disk_block, z_low, z_high):
        def tube(ref):
            unit = disk_block(ref)[:, :2]
            z = z_low + ref[:, 2] * (z_high - z_low)
            shift = 0.0 if center is None else np.asarray(center(z), dtype=float)
            xy = shift + np.asarray(radius(z), dtype=float)[:, None] * unit
            return np.concatenate([xy, z[:, None]], axis=1)

        return tube

    blocks = [
        block(b, z_low, z_high)
        for z_low, z_high in zip(breaks[:-1], breaks[1:])
        for b in disk
    ]
    return hex_macro_mesh_from_maps(blocks, order, n, tol)
