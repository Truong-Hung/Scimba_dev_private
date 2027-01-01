"""Nested quad-mesh hierarchies for geometric multigrid (exact 1-to-4 splitting).

GMSH meshes the coarsest level; each finer level splits every quad into 4 in
reference space, so the boundary stays the coarse one. Child ``2a+b`` covers
the reference sub-square ``[a/2,(a+1)/2] x [b/2,(b+1)/2]``.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, NamedTuple

import numpy as np

from scimba_jax import lagrange
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class Refinement(NamedTuple):
    """One 1-to-4 refinement step, as plain arrays.

    Attributes:
        points: Node coordinates of the refined mesh ``(n_nodes_fine, 2)``.
        cells: Refined connectivity ``(4 * n_coarse, (p+1)^2)``, tensor order.
        parent_of: ``(4 * n_coarse,)`` coarse-cell index of each fine cell.
        children_of: ``(n_coarse, 4)`` fine children of each coarse cell (``2a+b``).
        max_seam_gap: Largest distance between two cells' evaluations of a shared
            node (round-off; above ~1e-12 the coarse mesh was not conforming).
    """

    points: np.ndarray
    cells: np.ndarray
    parent_of: np.ndarray
    children_of: np.ndarray
    max_seam_gap: float


def refine_lagrange_quads(points: Any, cells: Any, order: int) -> Refinement:
    """Split every order-``p`` Lagrange quad into 4, exactly and conformingly.

    Each cell is resampled on its ``(2p+1)^2`` reference grid; shared edge nodes
    are keyed by the edge's corner ids, with no coordinate matching.

    Args:
        points: Coarse node coordinates ``(n_nodes, >=2)`` (first 2 columns
            used).
        cells: Coarse connectivity ``(n_cells, (p+1)^2)`` in tensor order.
        order: Polynomial degree ``p`` (``>= 1``).

    Returns:
        The :class:`Refinement` (fine points/cells, parenthood, seam measure).

    Raises:
        ValueError: If ``order < 1`` or ``cells`` has the wrong width.
    """
    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    cls = np.asarray(cells, dtype=int)
    if cls.ndim != 2 or cls.shape[1] != (p + 1) ** 2:
        raise ValueError(
            f"cells must have {(p + 1) ** 2} columns for order {p}, got {cls.shape}"
        )
    # The dimension-generic split, on the first two coordinates.
    return refine_lagrange_cells(np.asarray(points, dtype=float)[:, :2], cls, p, 2)


def refine_macro_mesh(
    mesh: MacroMesh, tol: float = 1e-10
) -> tuple[MacroMesh, Refinement]:
    """Refine a macro-mesh by splitting each macro-cell into ``2**dim``.

    Quadrilaterals into 4 (:class:`MacroMesh`), hexahedra into 8
    (``HexMacroMesh``); the fine level is built by the coarse one's own
    ``from_lagrange``.

    Args:
        mesh: The coarse macro-mesh.
        tol: Straight-cell tolerance of ``from_lagrange``; ``0.0`` keeps the
            exact degree-``p`` map on every cell.

    Returns:
        ``(fine_mesh, refinement)``: the refined macro-mesh and the
        :class:`Refinement` carrying the parenthood arrays and the seam measure.
    """
    dim = int(mesh.dim)
    if dim == 2:
        ref = refine_lagrange_quads(mesh.nodes, mesh.cells, mesh.order)
    else:
        ref = refine_lagrange_cells(mesh.nodes, mesh.cells, mesh.order, dim)
    fine = type(mesh).from_lagrange(ref.points, ref.cells, mesh.order, tol=tol)
    return fine, ref


def refine_lagrange_cells(points: Any, cells: Any, order: int, dim: int) -> Refinement:
    """Split every order-``p`` Lagrange cell into ``2**dim``, in any dimension.

    The cell is resampled on its ``(2p+1)^dim`` reference lattice; a lattice
    node shared by several cells gets one id from ``number_lattice_nodes``
    (keyed by the coarse corners and the node's weights on them, so the
    orientation each cell gives a shared edge or face does not matter).

    Args:
        points: Coarse node coordinates ``(n_nodes, ambient_dim)``.
        cells: Coarse connectivity ``(n_cells, (p+1)^dim)`` in tensor order.
        order: Polynomial degree ``p`` (``>= 1``).
        dim: Cell dimension.

    Returns:
        The :class:`Refinement`; child ``a`` of cell ``c`` (``a`` the flat
        index of its half-cell bits, first axis slowest) is fine cell
        ``2**dim * c + a``.

    Raises:
        ValueError: If ``order < 1`` or ``cells`` has the wrong width.
    """
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        cell_corners,
        number_lattice_nodes,
    )

    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    pts = np.asarray(points, dtype=float)
    cls = np.asarray(cells, dtype=int)
    if cls.ndim != 2 or cls.shape[1] != (p + 1) ** dim:
        raise ValueError(
            f"cells must have {(p + 1) ** dim} columns for order {p} in dimension "
            f"{dim}, got {cls.shape}"
        )
    n_cells, n, ambient = cls.shape[0], 2 * p + 1, pts.shape[1]

    # Resample every cell on its (2p+1)^dim lattice, one axis at a time.
    lag = lagrange.rows(p, np.arange(n) / (2.0 * p))  # (2p+1, p+1)
    coarse = pts[cls].reshape((n_cells,) + (p + 1,) * dim + (ambient,))
    grid = _resample(coarse, lag, dim)
    # Coarse nodes copied verbatim, so reuse is bit-exact.
    grid[(slice(None),) + (slice(None, None, 2),) * dim] = coarse
    flat = grid.reshape(n_cells, n**dim, ambient)

    table, n_total, owner = number_lattice_nodes(cell_corners(cls, p, dim), dim, 2 * p)
    fine_points = flat[owner[:, 0], owner[:, 1]]
    max_seam_gap = float(
        np.max(np.linalg.norm(flat - fine_points[table], axis=-1), initial=0.0)
    )

    lattice = table.reshape((n_cells,) + (n,) * dim)
    fine_cells = np.empty((n_cells, 2**dim, (p + 1) ** dim), dtype=int)
    for child, bits in enumerate(itertools.product((0, 1), repeat=dim)):
        window = tuple(slice(b * p, b * p + p + 1) for b in bits)
        block = lattice[(slice(None),) + window]
        fine_cells[:, child] = block.reshape(n_cells, -1)
    fine_cells = fine_cells.reshape(n_cells * 2**dim, -1)

    parent_of = np.repeat(np.arange(n_cells), 2**dim)
    children_of = np.arange(2**dim * n_cells).reshape(n_cells, 2**dim)
    return Refinement(fine_points, fine_cells, parent_of, children_of, max_seam_gap)


def _resample(coarse: np.ndarray, lag: np.ndarray, dim: int) -> np.ndarray:
    """Apply the 1-D resampling matrix along each of the ``dim`` lattice axes."""
    grid = coarse
    for axis in range(1, dim + 1):
        grid = np.moveaxis(np.tensordot(grid, lag, axes=([axis], [1])), -1, axis)
    return grid


def unstructured_mesh_hierarchy(mesh: Any, n_levels: int = 3) -> "MeshHierarchy":
    """Nested ``UnstructuredMesh`` levels, each cell split into ``2**dim``.

    The levels keep the coarse mesh's quadrature, degree, storage, named
    boundary sides and regions.

    Args:
        mesh: The coarsest level, an ``UnstructuredMesh`` (2D quads, 3D hexahedra).
        n_levels: Total number of levels.

    Returns:
        The :class:`MeshHierarchy`, coarsest first.

    Raises:
        ValueError: If ``n_levels < 1``.
    """
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    levels, refinements = [mesh], []
    for _ in range(n_levels - 1):
        coarse = levels[-1]
        ref = refine_lagrange_cells(
            coarse.nodes, coarse.cells, int(coarse.order), int(coarse.dim)
        )
        levels.append(
            type(coarse)(
                nodes=ref.points,
                cells=ref.cells,
                ref_quad=coarse.ref_quad,
                order=coarse.order,
                exact_hessian=coarse.exact_hessian,
                storage=coarse.storage,
                intrinsic_dim=coarse.dim,
            )
        )
        _inherit_groups(coarse, levels[-1])
        refinements.append(ref)
    return MeshHierarchy(levels, refinements)


def _inherit_groups(coarse: Any, fine: Any) -> None:
    """Name the fine level's boundary sides and regions after the coarse ones.

    Fine cell ``2**dim * c + a`` is child ``a`` of cell ``c`` (bits first axis
    slowest) and keeps its parent's reference frame: the children on local
    face ``2 axis + far`` of ``c`` are those with bit ``axis`` equal to
    ``far``, and they see that face as the same local face.
    """
    dim = int(coarse.dim)
    n_children = 2**dim
    for name, cells in getattr(coarse, "cell_groups", {}).items():
        children = n_children * np.asarray(cells)[:, None] + np.arange(n_children)
        fine.label_cells(name, children.ravel())
    groups = getattr(coarse, "boundary_groups", {})
    if not groups:
        return
    # (fine cell, local face) -> fine boundary face.
    external = np.asarray(fine.external_faces_idx)
    face_of = np.full(fine.n_cells_total * 2 * dim, -1, dtype=np.intp)
    face_of[
        np.asarray(fine.faces_left)[external] * 2 * dim
        + np.asarray(fine.faces_left_edge)[external]
    ] = external
    bits = (np.arange(n_children)[:, None] >> np.arange(dim - 1, -1, -1)) & 1
    for name, faces in groups.items():
        faces = np.asarray(faces)
        cells = np.asarray(coarse.faces_left)[faces]
        local = np.asarray(coarse.faces_left_edge)[faces]
        axis, far = local // 2, local % 2
        # (n_faces, n_children): which children touch the face.
        touching = bits[:, axis].T == far[:, None]
        rows, child = np.nonzero(touching)
        fine.label_boundary(
            name, face_of[(n_children * cells[rows] + child) * 2 * dim + local[rows]]
        )


class MeshHierarchy(ScimbaPytree):
    """A stack of nested macro-meshes, coarse to fine, for geometric multigrid.

    ``levels[k+1]`` is ``levels[k]`` with every cell split into ``2^dim``
    children (4 quadrilaterals in 2D, 8 hexahedra in 3D).

    Args:
        levels: The nested meshes, coarsest first (at least one).
        refinements: The ``n_levels - 1`` :class:`Refinement` steps, so that
            ``refinements[k]`` links level ``k`` to level ``k+1``.

    Raises:
        ValueError: If ``levels`` is empty or its length does not match
            ``refinements``.
    """

    # `levels` (scimba.xp mappings) are children; `parents`, `seam_gaps` go to aux_data.
    levels: Any = None
    parents: Any = None
    seam_gaps: Any = None

    def __init__(self, levels: list[MacroMesh], refinements: list[Refinement]):
        if not levels:
            raise ValueError("a MeshHierarchy needs at least one level")
        if len(refinements) != len(levels) - 1:
            raise ValueError(
                f"expected {len(levels) - 1} refinements for {len(levels)} levels, "
                f"got {len(refinements)}"
            )
        self.levels = list(levels)
        self.parents = [np.asarray(r.parent_of, dtype=int) for r in refinements]
        self.seam_gaps = [float(r.max_seam_gap) for r in refinements]

    @property
    def n_levels(self) -> int:
        """Number of levels in the hierarchy.

        Returns:
            The level count (``>= 1``).
        """
        return len(self.levels)

    @property
    def coarsest(self) -> MacroMesh:
        """The coarsest mesh, ``levels[0]``.

        Returns:
            The level-0 :class:`MacroMesh`.
        """
        return self.levels[0]

    @property
    def finest(self) -> MacroMesh:
        """The finest mesh, ``levels[-1]``.

        Returns:
            The last :class:`MacroMesh`.
        """
        return self.levels[-1]

    def __len__(self) -> int:
        """Number of levels."""
        return len(self.levels)

    def __getitem__(self, level: int) -> MacroMesh:
        """Return one level of the hierarchy."""
        return self.levels[level]

    def parent_of(self, level: int) -> np.ndarray:
        """Fine→coarse cell map from ``level`` down to ``level - 1``.

        Args:
            level: Fine level index (``>= 1``).

        Returns:
            ``(n_cells(level),)`` array of cell indices in level ``level - 1``.

        Raises:
            IndexError: If ``level`` is not in ``1 .. n_levels - 1``.
        """
        if not 1 <= level < self.n_levels:
            raise IndexError(f"parent_of expects 1 <= level < {self.n_levels}")
        return self.parents[level - 1]

    def children_of(self, level: int) -> np.ndarray:
        """Coarse→fine cell map from ``level`` up to ``level + 1``.

        Args:
            level: Coarse level index (``0 .. n_levels - 2``).

        Returns:
            ``(n_cells(level), 2**dim)`` array of cell indices in level
            ``level + 1``.

        Raises:
            IndexError: If ``level`` is not in ``0 .. n_levels - 2``.
        """
        if not 0 <= level < self.n_levels - 1:
            raise IndexError(f"children_of expects 0 <= level < {self.n_levels - 1}")
        # Inverted from `parents` rather than stored; 4 children (quads) or
        # 8 (hexahedra), read off the table.
        parent = self.parents[level]
        return np.argsort(parent, kind="stable").reshape(int(parent.max()) + 1, -1)

    def ancestor(self, level: int, cells: Any, target_level: int = 0) -> np.ndarray:
        """Follow the parenthood from ``level`` down to ``target_level``.

        Args:
            level: Level of the given cells.
            cells: Cell index or array of cell indices at ``level``.
            target_level: Coarser level to map onto (default the coarsest).

        Returns:
            The ancestor cell indices at ``target_level`` (same shape as
            ``cells``).

        Raises:
            ValueError: If ``target_level > level``.
        """
        if target_level > level:
            raise ValueError(f"target_level {target_level} is finer than {level}")
        idx = np.asarray(cells, dtype=int)
        for lv in range(level, target_level, -1):
            idx = self.parent_of(lv)[idx]
        return idx

    @property
    def max_seam_gap(self) -> float:
        """Worst node-sharing round-off over all refinement steps.

        Returns:
            ``max`` of the per-step :attr:`Refinement.max_seam_gap` (0.0 for a
            single-level hierarchy).
        """
        return max(self.seam_gaps, default=0.0)

    def __repr__(self) -> str:
        """Summary string."""
        counts = " -> ".join(str(m.n_cells) for m in self.levels)
        return (
            f"MeshHierarchy(n_levels={self.n_levels}, order={self.levels[0].order}, "
            f"cells: {counts}, max_seam_gap={self.max_seam_gap:.2e})"
        )


def mesh_hierarchy(
    coarse: MacroMesh, n_levels: int = 3, tol: float = 1e-10
) -> MeshHierarchy:
    """Build ``n_levels`` nested meshes, each cell split into ``2**dim`` per level.

    Args:
        coarse: The coarsest :class:`MacroMesh` (level 0).
        n_levels: Total number of levels (``1`` returns ``coarse`` alone).
        tol: Straight-cell tolerance passed to :func:`refine_macro_mesh`.

    Returns:
        The :class:`MeshHierarchy`.

    Raises:
        ValueError: If ``n_levels < 1``.
    """
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    levels, refinements = [coarse], []
    for _ in range(n_levels - 1):
        fine, ref = refine_macro_mesh(levels[-1], tol=tol)
        levels.append(fine)
        refinements.append(ref)
    return MeshHierarchy(levels, refinements)


def mesh_hierarchy_from_points(
    boundary: Any,
    n_levels: int = 3,
    order: int = 2,
    mesh_size: float | None = None,
    smooth: bool = True,
    holes: list[Any] | None = None,
    holes_smooth: bool = True,
) -> MeshHierarchy:
    """Nested macro-meshes of the domain enclosed by a boundary point cloud.

    Level ``k`` has cells of size ``mesh_size / 2**k``.

    Args:
        boundary: Ordered boundary points ``(n_pts, 2)`` (first point not
            repeated).
        n_levels: Number of nested levels.
        order: Polynomial degree ``p`` of the element geometry.
        mesh_size: Characteristic length of the **coarsest** level (default:
            ~1/12 of the bounding-box diagonal, as in ``macro_mesh_from_points``).
        smooth: Fit a closed spline through the boundary points if True.
        holes: Optional hole boundaries (each an ordered closed point cloud).
        holes_smooth: Same as ``smooth``, applied to every hole loop.

    Returns:
        The :class:`MeshHierarchy`.
    """
    from scimba_jax.mapping.macro_mesh import macro_mesh_from_points

    coarse = macro_mesh_from_points(
        boundary,
        order=order,
        mesh_size=mesh_size,
        smooth=smooth,
        holes=holes,
        holes_smooth=holes_smooth,
    )
    return mesh_hierarchy(coarse, n_levels)


def mesh_hierarchy_from_curve(
    curve: Callable[[float], Any],
    n_levels: int = 3,
    order: int = 2,
    mesh_size: float | None = None,
    n_boundary: int = 200,
    t_range: tuple[float, float] = (0.0, 1.0),
) -> MeshHierarchy:
    """Nested macro-meshes of the domain bounded by a parametrized closed curve.

    The boundary is resolved at the coarsest level only.

    Args:
        curve: Closed boundary curve ``curve(t) -> (x, y)`` over ``t_range``.
        n_levels: Number of nested levels.
        order: Polynomial degree ``p`` of the element geometry.
        mesh_size: Characteristic length of the **coarsest** level.
        n_boundary: Number of boundary samples.
        t_range: Parameter interval ``(t0, t1)``.

    Returns:
        The :class:`MeshHierarchy`.
    """
    from scimba_jax.mapping.macro_mesh import macro_mesh_from_curve

    coarse = macro_mesh_from_curve(
        curve,
        order=order,
        mesh_size=mesh_size,
        n_boundary=n_boundary,
        t_range=t_range,
    )
    return mesh_hierarchy(coarse, n_levels)


def mesh_hierarchy_ogrid_disk(
    n_levels: int = 3,
    radius: float = 1.0,
    inner: float = 0.5,
    n: int = 1,
    order: int = 2,
    rows: Any = None,
) -> MeshHierarchy:
    """Nested macro-meshes of the O-grid disk (5, 20, 80, ... cells).

    Args:
        n_levels: Number of nested levels.
        radius: Disk radius.
        inner: Half-side of the central square.
        n: Cells per block edge at the coarsest level.
        order: Polynomial degree ``p`` (higher = rounder circle).
        rows: Radii of the coarsest level's outer rows (circles, the last
            ``radius``): a radial grading, each row split in two per level
            (``macro_mesh_ogrid_disk``); None: ``n`` uniform rows.

    Returns:
        The :class:`MeshHierarchy`.
    """
    from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk

    coarse = macro_mesh_ogrid_disk(radius, inner, n, order, rows=rows)
    return mesh_hierarchy(coarse, n_levels)
