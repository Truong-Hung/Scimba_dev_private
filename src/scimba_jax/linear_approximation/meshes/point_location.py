"""Finding which cell holds a point, without inverting every cell's map.

Cells are ranked by a straight-sided merit (planes through their corners),
starting from a background grid and walking by adjacency (``"greedy"`` or
``"rings"``); one Newton on the winner gives the preimage. Not differentiated.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

import scimba
from scimba_jax.linear_approximation.meshes.unstructured_mesh import _corner_positions
from scimba_jax.mapping.mapping import mapped_points
from scimba_jax.utils.host_graph import padded_groups, pair_sides
from scimba_jax.utils.scimba_pytree import stack_pytrees


def _ambient(mesh: Any) -> int:
    """The dimension of the points: 3 on a surface, ``dim`` otherwise."""
    return int(getattr(mesh, "ambient_dim", None) or mesh.dim)


def _is_surface(mesh: Any) -> bool:
    """Whether the cells are 2-D sheets in a larger space (the case written)."""
    return mesh.dim == 2 and _ambient(mesh) != mesh.dim


def surface_corner_planes(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Outward planes through each edge of a surface cell, in its tangent plane.

    A side's plane contains the edge between two corners and the cell's normal,
    so its normal is ``edge x cell_normal``; the merit then measures how far a
    point is outside the cell along the surface.

    Args:
        mesh: A surface mesh (2-D cells, tensor order, ``ambient_dim`` coordinates).

    Returns:
        ``(normals, offsets)`` of shapes ``(n_cells, 4, ambient)`` and
        ``(n_cells, 4)``.
    """
    side = mesh.order + 1
    nodes = np.asarray(mesh.nodes)
    cells = np.asarray(mesh.cells)
    grid = cells.reshape(mesh.n_cells_total, side, side)
    low_low, low_high = nodes[grid[:, 0, 0]], nodes[grid[:, 0, -1]]
    high_low, high_high = nodes[grid[:, -1, 0]], nodes[grid[:, -1, -1]]
    centre = 0.25 * (low_low + low_high + high_low + high_high)
    along_first = (high_low + high_high) - (low_low + low_high)
    along_second = (low_high + high_high) - (low_low + high_low)
    cell_normal = np.cross(along_first, along_second)
    cell_normal /= np.linalg.norm(cell_normal, axis=1, keepdims=True)

    sides = [  # (axis, far) -> its two corners
        (low_low, low_high),
        (high_low, high_high),
        (low_low, high_low),
        (low_high, high_high),
    ]
    normals = np.zeros((mesh.n_cells_total, 4, nodes.shape[1]))
    offsets = np.zeros((mesh.n_cells_total, 4))
    for index, (first, second) in enumerate(sides):
        normal = np.cross(second - first, cell_normal)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        sign = np.sign(np.einsum("cd,cd->c", normal, first - centre))[:, None]
        sign[sign == 0.0] = 1.0
        normal = normal * sign
        normals[:, index] = normal
        offsets[:, index] = np.einsum("cd,cd->c", normal, first)
    return normals, offsets


def surface_neighbours(mesh: Any) -> np.ndarray:
    """``(n_cells, 4)``: the cell sharing each side, itself on a free edge.

    Two cells are neighbours across a side when they share its two corner nodes.

    Args:
        mesh: A surface mesh (welded nodes, tensor order).

    Returns:
        The table, in the order of :func:`surface_corner_planes`.
    """
    side = mesh.order + 1
    grid = np.asarray(mesh.cells).reshape(mesh.n_cells_total, side, side)
    corners = [  # same order as the planes
        (grid[:, 0, 0], grid[:, 0, -1]),
        (grid[:, -1, 0], grid[:, -1, -1]),
        (grid[:, 0, 0], grid[:, -1, 0]),
        (grid[:, 0, -1], grid[:, -1, -1]),
    ]
    n = mesh.n_cells_total
    keys = np.concatenate([np.sort(np.stack(c, 1), axis=1) for c in corners])
    _, a, b = pair_sides(keys, "an edge is shared by {} cells.")
    table = np.tile(np.arange(n)[:, None], (1, 4))
    table[a % n, a // n] = b % n
    table[b % n, b // n] = a % n
    return table


def cell_corner_planes(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Outward planes through each cell's faces, from its CORNER nodes.

    Inside iff every ``n . x - b <= 0``; the merit (sum of the positive parts
    squared) ranks cells, the Newton on the winner decides.

    Args:
        mesh: An :class:`UnstructuredMesh`.

    Returns:
        ``(normals, offsets)`` of shapes ``(n_cells, 2*dim, dim)`` and
        ``(n_cells, 2*dim)``, as numpy arrays.
    """
    if _is_surface(mesh):
        return surface_corner_planes(mesh)
    dim, side = mesh.dim, mesh.order + 1
    nodes = np.asarray(mesh.nodes)
    grid = np.asarray(mesh.cells).reshape((mesh.n_cells_total,) + (side,) * dim)
    centres = nodes[np.asarray(mesh.cells)].mean(axis=1)  # (n_cells, dim)

    normals = np.zeros((mesh.n_cells_total, 2 * dim, dim))
    offsets = np.zeros((mesh.n_cells_total, 2 * dim))
    for axis in range(dim):
        for far, position in enumerate((0, -1)):
            face = np.take(grid, position, axis=1 + axis)
            face = face.reshape(mesh.n_cells_total, -1)
            corners = _corner_positions(side, dim - 1)
            points = nodes[face[:, corners]]  # (n_cells, 2**(dim-1), dim)
            normals[:, 2 * axis + far], offsets[:, 2 * axis + far] = _outward_plane(
                points, centres
            )
    return normals, offsets


def _outward_plane(points: np.ndarray, centres: np.ndarray) -> tuple:
    """``(normal, offset)`` of each corner plane, pointing away from ``centres``."""
    normal = _plane_normal(points)
    sign = np.sign(np.einsum("cd,cd->c", normal, points[:, 0] - centres))
    normal = normal * np.where(sign == 0.0, 1.0, sign)[:, None]
    return normal, np.einsum("cd,cd->c", normal, points[:, 0])


def _plane_normal(points: np.ndarray) -> np.ndarray:
    """Unit normal of the plane through each face's corners, ``(n, dim)``."""
    tangents = points[:, 1:] - points[:, :1]  # (n, n_corners-1, dim)
    # One batched SVD (looping over faces in Python is slow).
    _, _, right = np.linalg.svd(tangents)
    return right[:, -1]


def cell_neighbours(mesh: Any) -> np.ndarray:
    """``(n_cells, 2*dim)``: the cell across each local face, itself on a wall.

    A boundary face points back to the cell itself.

    Args:
        mesh: An :class:`UnstructuredMesh` whose faces are built.

    Returns:
        The table, as a numpy array.

    Raises:
        ValueError: If the mesh has no faces, so no adjacency to read.
    """
    if _is_surface(mesh):
        return surface_neighbours(mesh)
    if not getattr(mesh, "faces_are_built", False):
        raise ValueError(
            "point location needs cell adjacency, which comes from the face "
            "list; this mesh was built with `build_faces=False`."
        )
    table = np.tile(np.arange(mesh.n_cells_total)[:, None], (1, 2 * mesh.dim))
    left = np.asarray(mesh.faces_left)
    right = np.asarray(mesh.faces_right)
    left_face = np.asarray(mesh.faces_left_edge)
    right_face = np.asarray(mesh.faces_right_edge)
    interior = np.asarray(mesh.internal_faces_idx)
    table[left[interior], left_face[interior]] = right[interior]
    table[right[interior], right_face[interior]] = left[interior]
    return table


def background_grid(
    mesh: Any,
    per_axis: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A Cartesian grid over the mesh, each bucket naming one nearby cell.

    A point's bucket is ``floor((x - low) / step)``; the bucket holds the cell
    whose centre is nearest. A starting guess: containment is not checked.

    Args:
        mesh: An :class:`UnstructuredMesh`.
        per_axis: Buckets per axis; ``n_cells ** (1/dim)`` by default.

    Returns:
        ``(low, step, counts, table)``: origin, spacing, shape and flat table.
    """
    nodes = np.asarray(mesh.nodes)
    ambient = _ambient(mesh)
    low, high = nodes.min(axis=0), nodes.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    if per_axis is None:
        # On a surface the buckets still tile the ambient box.
        root = 2.0 if _is_surface(mesh) else float(mesh.dim)
        per_axis = max(int(round(mesh.n_cells_total ** (1.0 / root))), 1)
    counts = np.full(ambient, per_axis, dtype=int)
    cell_nodes = nodes[np.asarray(mesh.cells)]
    if not _is_surface(mesh) and ambient > 1:
        # As many buckets along an axis as cells across it (the mean cell
        # extent), the total kept at the isotropic count.
        extent = (cell_nodes.max(axis=1) - cell_nodes.min(axis=1)).mean(axis=0)
        across = np.maximum(span / np.where(extent > 0, extent, span), 1.0)
        scale = (float(per_axis) ** ambient / np.prod(across)) ** (1.0 / ambient)
        counts = np.maximum(np.round(across * scale).astype(int), 1)
        # an axis with a single cell across keeps one bucket
        counts = np.where(across < 1.5, 1, counts)
    step = span / counts

    centres = cell_nodes.mean(axis=1)
    axes = [low[d] + (np.arange(counts[d]) + 0.5) * step[d] for d in range(ambient)]
    bucket_centres = np.stack(
        [g.reshape(-1) for g in np.meshgrid(*axes, indexing="ij")], axis=-1
    )
    # Nearest cell centre per bucket centre, by KD-tree (O(n log n)).
    _, nearest = cKDTree(centres).query(bucket_centres, k=1)
    return low, step, counts, np.asarray(nearest, dtype=int)


def locator_tables(mesh: Any, buckets: bool = False) -> dict:
    """The mesh-derived tables of a :class:`CellLocator`, computed once.

    Called at mesh construction, so the locator needs no concrete mesh later.
    Independent of the search options.

    Args:
        mesh: the mesh to derive the tables from; must have its faces built.
        buckets: also the candidate grid of the ``"buckets"`` strategy
            (:func:`bucket_candidates`).

    Returns:
        The tables, by name.
    """
    normals, offsets = cell_corner_planes(mesh)
    low, step, counts, table = background_grid(mesh)
    extra = {}
    if buckets:
        b_low, b_step, b_counts, b_table = bucket_candidates(mesh)
        extra = {
            "bucket_low": scimba.xp.asarray(b_low),
            "bucket_step": scimba.xp.asarray(b_step),
            "bucket_counts": b_counts,
            "bucket_table": scimba.xp.asarray(b_table),
            **{
                name: scimba.xp.asarray(value)
                for name, value in (
                    {} if _is_surface(mesh) else cell_merits(mesh)
                ).items()
            },
        }
    return {
        **extra,
        "normals": scimba.xp.asarray(normals),
        "offsets": scimba.xp.asarray(offsets),
        "neighbours": scimba.xp.asarray(cell_neighbours(mesh)),
        "low": scimba.xp.asarray(low),
        "step": scimba.xp.asarray(step),
        # Python ints: `first_guess` reads them to build a flat index.
        "counts": tuple(int(c) for c in np.asarray(counts)),
        "table": scimba.xp.asarray(table),
    }


#: Plain Newton steps that rank the candidate cells of a bucket.
_ROUGH_STEPS = 4
#: Relative distance under which a preimage maps back to its point.
_RESIDUAL_TOL = 1e-8


def _rough_preimage(mesh: Any, cell: Any, point: Any, start: Any = None) -> Any:
    """A cheap preimage of ``point`` in ``cell``: plain Newton from the centre.

    Or from ``start``, a unit-cell point; on a 2D nodal mesh, from the cell's
    corner nearest to the point (moved half a node step inside, not a
    collapsed corner) where it maps closer: in a
    distorted corner of a curved cell the centre's Newton can reach a root of
    the map's extension outside the cell (JET's wall mesh next to the
    X-point: ``(2.04, 1.17)`` for a point at ``(0.97, 0.97)``), and the cell
    ranks below its neighbour.
    """
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        _safe_newton_step,
    )

    forward = mesh._cell_forward(cell)

    def step(y, _):
        delta = _safe_newton_step(scimba.jacfwd(forward)(y), forward(y) - point)
        return scimba.xp.clip(y - delta, -0.5, 1.5), None

    if start is None:
        start = scimba.xp.full((mesh.dim,), 0.5, dtype=point.dtype)
    order = getattr(mesh, "order", None)
    if mesh.dim == 2 and hasattr(mesh, "_nodes_of") and isinstance(order, int):
        if order >= 1:
            # The corners are the images of the unit square's corners, so the
            # seed of corner k is the unit-cell point next to the same corner
            # whatever order the mesh stores its nodes in (a node-index guess
            # paired the wrong corners on the O-grid disk).
            unit = scimba.xp.asarray(
                [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=point.dtype
            )
            corners = scimba.vmap(forward)(unit)
            half = 0.5 / order
            inner = unit + half * (1.0 - 2.0 * unit)
            k = scimba.xp.argmin(scimba.xp.sum((corners - point) ** 2, -1))
            # not a collapsed corner (a pole's): its seed has no angle
            apart = scimba.xp.sum((corners - corners[k]) ** 2, -1)
            size = scimba.xp.max(apart)
            single = scimba.xp.sum(apart <= 1e-20 * size) == 1
            # Newton from both seeds, the choice made on the results: a seed
            # that maps closer can still lead to a root of the map's extension
            # outside the cell (a flat-angle corner of the O-grid disk).
            centre = scimba.lax.scan(step, start, None, length=_ROUGH_STEPS)[0]
            near = scimba.lax.scan(step, inner[k], None, length=_ROUGH_STEPS)[0]

            def score(y):
                outside = scimba.xp.sum(
                    scimba.xp.maximum(-y, 0.0) + scimba.xp.maximum(y - 1.0, 0.0)
                )
                return outside, scimba.xp.sum((forward(y) - point) ** 2)

            out_c, gap_c = score(centre)
            out_n, gap_n = score(near)
            better = single & ((out_n < out_c) | ((out_n == out_c) & (gap_n < gap_c)))
            return scimba.xp.where(better, near, centre)
    return scimba.lax.scan(step, start, None, length=_ROUGH_STEPS)[0]


#: A cell whose corner planes miss its own points by more than this share of its
#: thickness is ranked by its fitted inverse (:func:`cell_merits`).
_CURVED = 0.05

#: On a mesh with curved thin cells: cells taken from the ranking by
#: :func:`cell_merits`, and more of them from the planes'.
_FIT_CANDIDATES, _POLE_CANDIDATES = 2, 4

#: Largest error of a fitted inverse (unit-cell coordinates) that is kept.
_FIT_MISS = 0.25


def cell_merits(mesh: Any) -> dict:
    """What ranks the cells of a bucket where their corner planes do it badly.

    The merit of a cell is how far outside it a point is, read on planes through
    its corners. A curved cell thinner than its edges bulge (layers along a
    wall) is outside its own planes by several cells, and ranks below the wrong
    ones. Such a cell takes a quadratic least-squares fit of its inverse map on a
    lattice of its points, its range widened to hold them, if the fit is good
    (there is none in a pole's cells, which their planes rank well).
    Host only (numpy), built once.

    Args:
        mesh: An :class:`UnstructuredMesh` (volume cells).

    Returns:
        ``{}`` if no cell is that curved, else the tables: ``merit_scale`` ``(n,)``
        (the plane merits to unit-cell units), ``fit_used`` ``(n,)``,
        ``fit_centre`` ``(n, dim)``, ``fit_coef`` ``(n, dim, n_terms)`` (of
        :func:`_quadratic_terms` at ``x - centre``), ``fit_low`` and
        ``fit_high`` ``(n, dim)``.
    """
    dim, order = int(mesh.dim), int(mesh.order)
    if order < 2:
        return {}  # straight edges: the planes are the cell
    cell_nodes = np.asarray(mesh.nodes)[np.asarray(mesh.cells)]
    samples = np.linspace(0.0, 1.0, 2 * order + 1)
    middle, slope = _lagrange_rows(order, np.array([0.5]))
    table = _tensor_rows([_lagrange_rows(order, samples)[0]] * dim)
    lattice = np.stack(np.meshgrid(*[samples] * dim, indexing="ij"), -1)
    lattice = lattice.reshape(-1, dim)
    points = np.einsum("sk,ckd->csd", table, cell_nodes)
    centre = np.einsum("sk,ckd->cd", _tensor_rows([middle] * dim), cell_nodes)
    rows = [
        _tensor_rows([slope if b == a else middle for b in range(dim)])
        for a in range(dim)
    ]
    jac = np.stack([np.einsum("sk,ckd->cd", r, cell_nodes) for r in rows], axis=-1)
    thickness = np.linalg.svd(jac, compute_uv=False)[:, -1]
    thin = np.maximum(thickness, 1e-300)
    normals, offsets = cell_corner_planes(mesh)
    excess = np.einsum("cfd,csd->csf", normals, points).max(axis=1) - offsets
    by_planes = np.maximum(excess, 0.0).max(axis=1) / thin
    curved = np.flatnonzero((by_planes > _CURVED) & (thickness > 0.0))
    if not len(curved):
        return {}
    frame = np.linalg.inv(jac[curved])
    local = np.einsum("cij,csj->csi", frame, points[curved] - centre[curved, None])
    q, r = np.linalg.qr(_quadratic_terms(local, np))
    with np.errstate(all="ignore"):
        coef = np.linalg.solve(r, np.einsum("csm,sd->cmd", q, lattice))
    fitted = np.einsum("csm,cmd->csd", _quadratic_terms(local, np), coef)
    miss = np.abs(fitted - lattice).max(axis=(1, 2))
    good = np.isfinite(miss) & (miss < np.minimum(_FIT_MISS, by_planes[curved]))
    if not good.any():
        return {}
    used, n = curved[good], len(cell_nodes)
    coef = np.swapaxes(coef[good], 1, 2) @ _terms_of_frame(frame[good])
    out = {
        "merit_scale": 1.0 / thin**2,
        "fit_used": np.zeros(n, dtype=bool),
        "fit_centre": np.zeros((n, dim)),
        "fit_coef": np.zeros((n, dim, coef.shape[2])),
        "fit_low": np.zeros((n, dim)),
        "fit_high": np.ones((n, dim)),
    }
    out["fit_used"][used] = True
    out["fit_centre"][used] = centre[used]
    out["fit_coef"][used] = coef
    out["fit_low"][used] = np.minimum(fitted[good].min(axis=1), 0.0)
    out["fit_high"][used] = np.maximum(fitted[good].max(axis=1), 1.0)
    return out


def _lagrange_rows(order: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 1-D Lagrange basis on the equispaced nodes and its derivative at ``t``."""
    powers = np.arange(order + 1)
    inverse = np.linalg.inv(np.linspace(0.0, 1.0, order + 1)[:, None] ** powers)
    slopes = powers * t[:, None] ** np.maximum(powers - 1, 0)
    return (t[:, None] ** powers) @ inverse, slopes @ inverse


def _tensor_rows(factors: list) -> np.ndarray:
    """``(prod samples, prod nodes)``: the tensor product, the first factor slowest."""
    out = factors[0]
    for factor in factors[1:]:
        out = np.kron(out, factor)
    return out


def _quadratic_terms(x: Any, xp: Any) -> Any:
    """``[1, x_i, x_i x_j (i <= j)]`` on the last axis."""
    dim = x.shape[-1]
    pairs = [x[..., i] * x[..., j] for i in range(dim) for j in range(i, dim)]
    ones = xp.ones_like(x[..., 0])
    return xp.stack([ones, *(x[..., i] for i in range(dim)), *pairs], axis=-1)


def _terms_of_frame(frame: np.ndarray) -> np.ndarray:
    """``T`` with ``terms(frame @ d) = T terms(d)``, per cell."""
    n, dim = frame.shape[:2]
    pairs = [(i, j) for i in range(dim) for j in range(i, dim)]
    size = 1 + dim + len(pairs)
    out = np.zeros((n, size, size))
    out[:, 0, 0] = 1.0
    out[:, 1 : 1 + dim, 1 : 1 + dim] = frame
    for row, (i, j) in enumerate(pairs):
        for col, (a, b) in enumerate(pairs):
            term = frame[:, i, a] * frame[:, j, b]
            if a != b:
                term = term + frame[:, i, b] * frame[:, j, a]
            out[:, 1 + dim + row, 1 + dim + col] = term
    return out


def _relative_miss(mesh: Any, cell: Any, x_hat: Any, point: Any) -> Any:
    """How far ``x_hat`` maps from ``point``, over the cell's diameter."""
    nodes = mesh._nodes_of(cell)
    diameter = scimba.xp.max(scimba.xp.linalg.norm(nodes - nodes[0], axis=-1))
    return scimba.xp.linalg.norm(mesh._cell_forward(cell)(x_hat) - point) / diameter


def bucket_candidates(
    mesh: Any, per_cell: float = 2.0, pad: float = 0.1
) -> tuple[np.ndarray, np.ndarray, tuple, np.ndarray]:
    """A Cartesian grid whose buckets list every cell whose box meets them.

    Host only (numpy), built once. A cell's box is the box of its nodes,
    widened by ``pad`` of its extent on each side (a curved edge bulges
    past its nodes). The grid follows the cells across each axis as
    :func:`background_grid` does, with about ``per_cell`` buckets per cell.

    Args:
        mesh: An :class:`UnstructuredMesh` (volume cells).
        per_cell: Buckets per cell.
        pad: Widening of each cell's box, relative to its extent.

    Returns:
        ``(low, step, counts, table)``: the grid and ``(n_buckets, k)``
        candidates, a bucket's list padded with ``-1``.
    """
    nodes = np.asarray(mesh.nodes)
    cell_nodes = nodes[np.asarray(mesh.cells)]
    box_low, box_high = cell_nodes.min(axis=1), cell_nodes.max(axis=1)
    extent = box_high - box_low
    margin = pad * extent + 1e-12 * (1.0 + np.abs(box_high))
    box_low, box_high = box_low - margin, box_high + margin
    low, high = box_low.min(axis=0), box_high.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    dim = nodes.shape[1]
    n_cells = cell_nodes.shape[0]
    mean = extent.mean(axis=0)
    across = np.maximum(span / np.where(mean > 0, mean, span), 1.0)
    scale = (per_cell * n_cells / np.prod(across)) ** (1.0 / dim)
    counts = np.maximum(np.round(across * scale).astype(int), 1)
    step = span / counts
    first = np.clip(np.floor((box_low - low) / step).astype(int), 0, counts - 1)
    last = np.clip(np.floor((box_high - low) / step).astype(int), 0, counts - 1)
    # every (cell, bucket) pair at once: cell c covers prod(widths[c]) buckets
    widths = last - first + 1
    per = np.prod(widths, axis=1)
    owners = np.repeat(np.arange(n_cells), per)
    rank = np.arange(owners.shape[0]) - np.repeat(np.cumsum(per) - per, per)
    index = np.empty((owners.shape[0], dim), dtype=int)
    for a in range(dim - 1, -1, -1):  # mixed radix over the cell's box
        w = widths[owners, a]
        index[:, a] = first[owners, a] + rank % w
        rank = rank // w
    buckets = np.ravel_multi_index(index.T, counts)
    (table,) = padded_groups(buckets, (owners,), int(np.prod(counts)), (-1,))
    return low, step, tuple(int(c) for c in counts), table


class CellLocator:
    """Point location for one mesh, with its tables built once.

    Args:
        mesh: An :class:`UnstructuredMesh`.
        strategy: ``"buckets"`` (the default): the cells whose box meets
            the point's bucket (:func:`bucket_candidates`) are ranked by the
            straight-sided merit (and :func:`cell_merits` where they are curved
            and thin), a few plain Newton steps rank the best
            ``candidates``, the full inverse runs on the two best, a
            preimage must map back to the point; no walk. ``"greedy"`` or
            ``"rings"``: the walks from a background grid's cell, cheaper,
            exact on simple meshes only.
        max_steps: Cap on the exploration.
        tol: Slack on the unit cube for a preimage to count as inside.
        repair_budget: How many misplaced points one call may fix (fixed shape).
        tables: Precomputed locator tables; derived from the mesh here when
            ``None``.
        candidates: Cells inverted per point (``"buckets"``).

    Raises:
        ValueError: For an unknown ``strategy``.
    """

    def __init__(
        self,
        mesh: Any,
        strategy: str = "buckets",
        max_steps: int = 8,
        tol: float = 1e-9,
        repair_budget: int = 32,
        tables: dict | None = None,
        candidates: int = 4,
    ):
        if strategy not in ("greedy", "rings", "buckets"):
            raise ValueError(
                f"strategy must be 'greedy', 'rings' or 'buckets', got {strategy!r}"
            )
        self.mesh = mesh
        self.strategy = strategy
        self.max_steps = int(max_steps)
        self.tol = float(tol)
        self.repair_budget = int(repair_budget)

        # Precomputed by the mesh when it carries them (see `locator_tables`).
        tables = locator_tables(mesh) if tables is None else tables
        self.normals = tables["normals"]
        self.offsets = tables["offsets"]
        self.neighbours = tables["neighbours"]
        self.low = tables["low"]
        self.step = tables["step"]
        self.counts = tables["counts"]
        self.table = tables["table"]
        self.candidates = int(candidates)
        if strategy == "buckets":
            if "bucket_table" not in tables:
                tables = {**tables, **locator_tables(mesh, buckets=True)}
            self.bucket_low = tables["bucket_low"]
            self.bucket_step = tables["bucket_step"]
            self.bucket_counts = tables["bucket_counts"]
            self.bucket_table = tables["bucket_table"]
            # the curved cells' merits (older pickles: none)
            self.fits = {
                k: v for k, v in tables.items() if k.startswith(("fit_", "merit_"))
            }

    # ── The cheap part: how far outside a cell a point is ────────────────

    def outside_measure(
        self, cell: scimba.xp.ndarray, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``sum_f max(0, n_f . x - b_f)^2``: zero inside, growing outside.

        Args:
            cell: Cell index; may be traced.
            point: Physical point, ``(dim,)``.

        Returns:
            The outside measure, zero when the point is inside the cell's
            corner polygon.
        """
        excess = self.normals[cell] @ point - self.offsets[cell]
        return scimba.xp.sum(scimba.xp.maximum(excess, 0.0) ** 2)

    def _fitted(self, cell: scimba.xp.ndarray, point: scimba.xp.ndarray) -> Any:
        """The fitted inverse of ``cell`` at ``point`` (0 where it has none)."""
        shift = point - self.fits["fit_centre"][cell]
        return self.fits["fit_coef"][cell] @ _quadratic_terms(shift, scimba.xp)

    def _rough(self, cell: scimba.xp.ndarray, point: scimba.xp.ndarray) -> Any:
        """:func:`_rough_preimage`, from the fitted inverse where there is one."""
        if not self.fits:
            return _rough_preimage(self.mesh, cell, point)
        fitted = scimba.xp.clip(self._fitted(cell, point), 0.0, 1.0)
        start = scimba.xp.where(self.fits["fit_used"][cell], fitted, 0.5)
        return _rough_preimage(self.mesh, cell, point, start)

    def bucket_merits(self, cell: scimba.xp.ndarray, point: scimba.xp.ndarray) -> tuple:
        """The merits that rank a bucket's cells, one or two of them.

        Args:
            cell: Cell index; may be traced.
            point: Physical point, ``(dim,)``.

        Returns:
            ``(outside_measure,)``, and on a mesh with curved thin cells
            (:func:`cell_merits`) theirs, in unit-cell units.
        """
        planes = self.outside_measure(cell, point)
        if not self.fits:
            return (planes,)
        xp, fits = scimba.xp, self.fits
        y = self._fitted(cell, point)
        outside = xp.maximum(fits["fit_low"][cell] - y, y - fits["fit_high"][cell])
        fitted = xp.sum(xp.maximum(outside, 0.0) ** 2)
        return planes, xp.where(
            fits["fit_used"][cell], fitted, fits["merit_scale"][cell] * planes
        )

    def first_guess(self, point: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The bucket's cell, by index arithmetic.

        Args:
            point: Physical point, ``(dim,)``.

        Returns:
            The bucket's cell index.
        """
        index = scimba.xp.floor((point - self.low) / self.step).astype(scimba.xp.int32)
        index = scimba.xp.clip(
            index, 0, scimba.xp.asarray(self.counts) - 1
        )  # counts: ints
        flat = 0
        for axis in range(_ambient(self.mesh)):
            flat = flat * int(self.counts[axis]) + index[axis]
        return self.table[flat]

    # ── The search ───────────────────────────────────────────────────────

    def _greedy(
        self, point: scimba.xp.ndarray, start: scimba.xp.ndarray | None = None
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """Step to the least-outside neighbour until nothing improves."""
        start = (
            self.first_guess(point)
            if start is None
            else scimba.xp.asarray(start).astype(self.table.dtype)
        )

        def body(state):
            cell, merit, _, step = state
            candidates = scimba.xp.concatenate(
                [cell[scimba.xp.newaxis], self.neighbours[cell]]
            )
            merits = scimba.vmap(lambda c: self.outside_measure(c, point))(candidates)
            best = scimba.xp.argmin(merits)
            new_cell, new_merit = candidates[best], merits[best]
            improved = new_merit < merit
            return (
                scimba.xp.where(improved, new_cell, cell),
                scimba.xp.where(improved, new_merit, merit),
                improved,
                step + 1,
            )

        def keep_going(state):
            _, merit, improved, step = state
            return (merit > 0.0) & improved & (step < self.max_steps)

        cell, merit, _, steps = scimba.lax.while_loop(
            keep_going,
            body,
            (start, self.outside_measure(start, point), True, 0),
        )
        return cell, merit, steps

    def _rings(
        self, point: scimba.xp.ndarray, start: scimba.xp.ndarray | None = None
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """Grow the front by adjacency until one of its cells contains the point."""
        start = (
            self.first_guess(point)
            if start is None
            else scimba.xp.asarray(start).astype(self.table.dtype)
        )

        def body(state):
            cell, merit, step = state
            ring = self.neighbours[cell].reshape(-1)
            candidates = scimba.xp.concatenate(
                [cell[scimba.xp.newaxis], ring, self.neighbours[ring].reshape(-1)]
            )
            merits = scimba.vmap(lambda c: self.outside_measure(c, point))(candidates)
            best = scimba.xp.argmin(merits)
            return candidates[best], merits[best], step + 1

        def keep_going(state):
            _, merit, step = state
            return (merit > 0.0) & (step < self.max_steps)

        cell, merit, steps = scimba.lax.while_loop(
            keep_going, body, (start, self.outside_measure(start, point), 0)
        )
        return cell, merit, steps

    # ── The public call ──────────────────────────────────────────────────

    def locate_one(
        self, point: scimba.xp.ndarray, start: scimba.xp.ndarray | None = None
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """``(cell, x_hat, ok)`` for one point.

        The straight-sided search picks the cell; one Newton gives the preimage.

        Args:
            point: Physical point, ``(dim,)``.
            start: The cell the walk starts from (a hint, e.g. the cell of
                the point at the previous step); the background grid's if None.

        Returns:
            The cell index, the unit-cube preimage, and whether it is inside.
        """
        if self.strategy == "buckets":
            return self._from_bucket(point)
        search = self._greedy if self.strategy == "greedy" else self._rings
        cell, _, _ = search(point, start)
        x_hat = self.mesh._cell_to_unit_hypercube(cell, point[scimba.xp.newaxis, :])[0]
        inside = scimba.xp.all((x_hat >= -self.tol) & (x_hat <= 1.0 + self.tol))
        return cell, x_hat, inside

    def _bucket_chunk(self) -> int:
        """Points per chunk of a batched bucket search (memory rule, not a constant)."""
        k = int(self.bucket_table.shape[1])
        nodes = int(np.prod(np.shape(self.mesh.cells)[1:]))
        dim = int(self.mesh.dim)
        rough = self.candidates
        if self.fits:
            rough += _FIT_CANDIDATES + _POLE_CANDIDATES
        newton = rough * (_ROUGH_STEPS + 2) + 2 * 12
        point_bytes = 8 * (k * (2 * dim + 2) + newton * nodes * dim * (dim + 1))
        return budget_chunk(point_bytes)

    def _from_bucket(self, point: scimba.xp.ndarray) -> tuple:
        """``(cell, x_hat, ok)``: rank the bucket's cells, invert the best ones."""
        index = scimba.xp.floor((point - self.bucket_low) / self.bucket_step)
        index = scimba.xp.clip(
            index.astype(scimba.xp.int32), 0, scimba.xp.asarray(self.bucket_counts) - 1
        )
        flat = 0
        for axis, count in enumerate(self.bucket_counts):
            flat = flat * int(count) + index[axis]
        listed = self.bucket_table[flat]
        valid = listed >= 0
        cells = scimba.xp.where(valid, listed, listed[0])
        merits = scimba.vmap(lambda c: self.bucket_merits(c, point))(cells)
        merits = [scimba.xp.where(valid, merit, scimba.xp.inf) for merit in merits]
        # the best cells of each merit: the planes rank a pole's cells (several
        # thin ones tie), the fits the curved thin ones, first or second
        width = int(listed.shape[0])
        m = min(self.candidates + (_POLE_CANDIDATES if self.fits else 0), width)
        share = [m, min(_FIT_CANDIDATES, width)]
        ranked = [scimba.lax.top_k(-a, n) for a, n in zip(merits, share)]
        top = scimba.xp.concatenate([r[0] for r in ranked])
        best = scimba.xp.concatenate([r[1] for r in ranked])
        best = cells[best]
        if not _is_surface(self.mesh):
            # a few plain Newton steps rank the candidates: how far outside
            # its cell the rough preimage is, and how far it maps from the
            # point (an unconverged one of a wrong cell lies inside it). The
            # padding repeats the first cell: it takes no place.
            rough = scimba.vmap(lambda c: self._rough(c, point))(best)
            outside = scimba.xp.max(
                scimba.xp.maximum(scimba.xp.maximum(-rough, rough - 1.0), 0.0), axis=1
            )
            missed = scimba.vmap(lambda c, y: _relative_miss(self.mesh, c, y, point))(
                best, rough
            )
            score = scimba.xp.where(
                scimba.xp.isfinite(top), outside + missed, scimba.xp.inf
            )
            score = scimba.xp.where(scimba.xp.isnan(score), scimba.xp.inf, score)
            # the full inverse on the two best-ranked: the first that maps back
            order = scimba.xp.argsort(score)[: min(2, len(top))]
            chosen = best[order]
            x_hats = scimba.vmap(
                lambda c, y: self.mesh._cell_to_unit_hypercube(
                    c, point[scimba.xp.newaxis, :], guess=y
                )[0]
            )(chosen, rough[order])
            inside = scimba.xp.all(
                (x_hats >= -self.tol) & (x_hats <= 1.0 + self.tol), axis=1
            )
            # a point outside the mesh can leave the clamped Newton at an
            # interior preimage that does not map back to it
            residual = scimba.vmap(
                lambda c, y: scimba.xp.linalg.norm(
                    self.mesh._cell_forward(c)(y) - point
                )
            )(chosen, x_hats)
            scale = 1.0 + scimba.xp.max(scimba.xp.abs(point))
            good = inside & (residual <= _RESIDUAL_TOL * scale) & valid[0]
            pick = scimba.xp.argmax(good)
            # an unlocated point keeps its best cell, its preimage clamped to
            # the cell (a bounded value next to the mesh, never an extrapolation)
            x_hat = scimba.xp.where(
                good[pick], x_hats[pick], scimba.xp.clip(x_hats[0], 0.0, 1.0)
            )
            return chosen[pick], x_hat, good[pick]
        preimages = scimba.vmap(
            lambda c: self.mesh._cell_to_unit_hypercube(c, point[scimba.xp.newaxis, :])[
                0
            ]
        )(best)
        inside = scimba.xp.all(
            (preimages >= -self.tol) & (preimages <= 1.0 + self.tol), axis=1
        )
        pick = scimba.xp.argmax(inside)
        return best[pick], preimages[pick], inside[pick] & valid[0]

    def _repair_one(
        self,
        point: scimba.xp.ndarray,
        cell: scimba.xp.ndarray,
        x_hat: scimba.xp.ndarray,
        ok: scimba.xp.ndarray,
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """Try the winner's two rings of neighbours with the exact map."""
        ring = self.neighbours[cell].reshape(-1)
        candidates = scimba.xp.concatenate([ring, self.neighbours[ring].reshape(-1)])
        preimages = scimba.vmap(
            lambda c: self.mesh._cell_to_unit_hypercube(c, point[scimba.xp.newaxis, :])[
                0
            ]
        )(candidates)
        inside = scimba.xp.all(
            (preimages >= -self.tol) & (preimages <= 1.0 + self.tol), axis=1
        )
        best = scimba.xp.argmax(inside)
        take = inside[best] & scimba.xp.logical_not(ok)
        return (
            scimba.xp.where(take, candidates[best], cell),
            scimba.xp.where(take, preimages[best], x_hat),
            ok | inside[best],
        )

    def locate_pointwise(
        self, point: scimba.xp.ndarray, candidates: int = 2
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """One point, branch-free: usable inside an outer ``vmap``.

        Ranks every cell by its merit and inverts the best ``candidates`` only;
        with ``"buckets"``, only the cells listed in the point's bucket (the
        same branch-free search as :meth:`locate_one`, independent of the
        mesh size).

        Args:
            point: One physical point, ``(dim,)``.
            candidates: How many of the best-ranked cells to invert.

        Returns:
            ``(cell, x_hat, ok)``.
        """
        point = scimba.lax.stop_gradient(point)
        if self.strategy == "buckets":
            return self._from_bucket(point)
        merits = scimba.vmap(lambda c: self.outside_measure(c, point))(
            scimba.xp.arange(self.mesh.n_cells_total)
        )
        # The `candidates` smallest merits, lower index first on ties.
        _, best = scimba.lax.top_k(-merits, candidates)
        preimages = scimba.vmap(
            lambda c: self.mesh._cell_to_unit_hypercube(c, point[scimba.xp.newaxis, :])[
                0
            ]
        )(best)
        inside = scimba.xp.all(
            (preimages >= -self.tol) & (preimages <= 1.0 + self.tol), axis=1
        )
        # The first one inside, else the best-ranked; `ok` says which.
        pick = scimba.xp.argmax(inside)
        return best[pick], preimages[pick], inside[pick]

    def locate(
        self, points: scimba.xp.ndarray, starts: scimba.xp.ndarray | None = None
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
        """``(cells, x_hat, ok)`` for a batch.

        Under ``stop_gradient``. Failures are repaired on a fixed-size selection
        of ``repair_budget`` points; any surplus comes back with ``ok=False``.

        Args:
            points: Physical points, ``(n, dim)`` or ``(dim,)``.
            starts: Cells the walks start from, ``(n,)`` (or one for one
                point); the background grid's if None.

        Returns:
            The cell indices, the unit-cube preimages, and the ``ok`` flags.
        """
        points = scimba.lax.stop_gradient(scimba.xp.asarray(points))
        if points.ndim == 1:
            cell, x_hat, ok = self.locate_one(points, starts)
            if self.strategy == "buckets":
                return cell, x_hat, ok
            return scimba.lax.cond(
                ok,
                lambda: (cell, x_hat, ok),
                lambda: self._repair_one(points, cell, x_hat, ok),
            )

        if self.strategy == "buckets":  # no walk to repair: a failure is outside
            return chunked_vmap(self.locate_one, points, self._bucket_chunk())
        if starts is None:
            cells, x_hat, ok = scimba.vmap(self.locate_one)(points)
        else:
            cells, x_hat, ok = scimba.vmap(self.locate_one)(points, starts)

        def repair(budget, located):
            cells, x_hat, ok = located
            # Failures first (stable sort on the flag).
            chosen = scimba.xp.argsort(ok.astype(scimba.xp.int32))[:budget]
            fixed_cells, fixed_x_hat, fixed_ok = scimba.vmap(self._repair_one)(
                points[chosen], cells[chosen], x_hat[chosen], ok[chosen]
            )
            return (
                scimba.at(cells)[chosen].set(fixed_cells),
                scimba.at(x_hat)[chosen].set(fixed_x_hat),
                scimba.at(ok)[chosen].set(fixed_ok),
            )

        def unless_all_ok(budget):
            def step(located):
                return scimba.lax.cond(
                    scimba.xp.all(located[2]),
                    lambda: located,
                    lambda: repair(min(budget, points.shape[0]), located),
                )

            return step

        # Failures are few (a point past a curved cell's corner): a small
        # budget first, the full one only if some remain.
        located = unless_all_ok(4)((cells, x_hat, ok))
        return unless_all_ok(self.repair_budget)(located)


def patch_block_planes(
    meshes: list, blocks: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outward corner planes of the sub-blocks of every patch, padded.

    Each patch's unit square is cut into ``blocks`` blocks per axis of its
    global map (independent of its cell count), and each block gets the planes
    through the images of its corners.

    Args:
        meshes: The patches, each a mesh with a global ``mapping``.
        blocks: Blocks per axis; 4 by default.

    Returns:
        ``(normals, offsets, centres)``, shapes ``(n_patches, width, 2*dim,
        dim)``, ``(n_patches, width, 2*dim)`` and ``(n_patches, width, dim)``;
        the blocks a patch lacks are padded far outside.
    """
    dim = int(meshes[0].dim)
    blocks = 4 if blocks is None else int(blocks)
    bits = np.stack(
        [
            g.reshape(-1)
            for g in np.meshgrid(*([np.array([0, 1])] * dim), indexing="ij")
        ],
        axis=-1,
    )  # (2**dim, dim), tensor order
    per_patch = []
    for mesh in meshes:
        shape = (blocks,) * dim
        index = np.stack(np.unravel_index(np.arange(int(np.prod(shape))), shape), 1)
        logical = (index[:, None, :] + bits[None]) / np.asarray(shape, dtype=float)
        corners = np.asarray(
            mapped_points(mesh.mapping, scimba.xp.asarray(logical.reshape(-1, dim)))
        ).reshape(len(index), len(bits), dim)
        centre = corners.mean(axis=1)
        normals = np.zeros((len(index), 2 * dim, dim))
        offsets = np.zeros((len(index), 2 * dim))
        for axis in range(dim):
            for far in (0, 1):
                face = corners[:, bits[:, axis] == far]
                normals[:, 2 * axis + far], offsets[:, 2 * axis + far] = _outward_plane(
                    face, centre
                )
        per_patch.append((normals, offsets, centre))
    width = max(n.shape[0] for n, _, _ in per_patch)
    normals = np.zeros((len(per_patch), width, 2 * dim, dim))
    offsets = np.full((len(per_patch), width, 2 * dim), -1e30)
    centres = np.full((len(per_patch), width, dim), 1e30)
    for p, (n, o, c) in enumerate(per_patch):
        normals[p, : n.shape[0]], offsets[p, : n.shape[0]] = n, o
        centres[p, : n.shape[0]] = c
    return normals, offsets, centres


MEMORY_BUDGET = 256 * 2**20
"""Bytes a batch of points may hold at once when the chunk size is automatic."""


def budget_chunk(point_bytes: int, budget: int = MEMORY_BUDGET) -> int:
    """How many points of ``point_bytes`` each fit the memory budget (64 to 65536)."""
    return int(min(max(budget // (4 * max(int(point_bytes), 1)), 64), 65536))


def chunked_vmap(fn: Any, points: Any, chunk: int) -> Any:
    """``vmap(fn)(points)``, ``chunk`` points at a time.

    One ``vmap`` when the batch fits; else ``lax.map`` over chunks (the last one
    padded by JAX). Traceable, differentiable.

    Args:
        fn: A function of one point (the leading axis of ``points`` is mapped).
        points: ``(n, ...)``.
        chunk: Points per chunk.

    Returns:
        ``fn`` stacked over the points.
    """
    n = int(points.shape[0])
    if n <= chunk:
        return scimba.vmap(fn)(points)
    return scimba.lax.map(fn, points, batch_size=int(chunk))


#: Newton steps of an inverse started from a nearby logical point.
START_STEPS = 4


class BlockCellLocator:
    """Point location on a multi-patch container: which patch, then which cell.

    Patches are ranked by their nearest block (:func:`patch_block_planes`:
    corner planes of sub-blocks of the patch, outside measure, ties by the
    distance to the block centre). The best candidates are inverted through
    their own map and the best-ranked one that maps back onto the point (and
    lands in its unit square) wins.

    :meth:`locate` (a batch) inverts one patch per point and per round, the
    points of one group of patches gathered together (the next candidates only
    for the points the previous round did not place); :meth:`locate_one`
    (branch-free, for use under an outer ``vmap``) inverts the best
    ``candidates`` patches of every group.

    Args:
        container: A ``BlockStructuredScheme`` or anything with ``.meshes``.
        tol: Slack on the unit square, as in :class:`CellLocator`, and the
            relative tolerance of the round trip.
        candidates: Best-ranked patches tried per point (per group in
            :meth:`locate_one`); default 2.
        blocks: Most ranking blocks per axis of a patch (see
            :func:`patch_block_planes`).
    """

    #: Points inverted together in one gathered block of a group.
    gather = 256

    def __init__(
        self,
        container: Any,
        tol: float = 1e-9,
        candidates: int | None = None,
        blocks: int | None = None,
    ):
        self.meshes = list(getattr(container, "meshes", None) or container.mesh.meshes)
        self.tol = float(tol)
        self.dim = int(self.meshes[0].dim)
        self.candidates = min(
            len(self.meshes), 2 if candidates is None else int(candidates)
        )
        normals, offsets, centres = patch_block_planes(self.meshes, blocks)
        real = offsets > -1e29
        # Physical length scale of the round-trip tolerance.
        corners = centres[centres < 1e29]
        self.length_tol = self.tol * float(
            max(np.ptp(corners), np.abs(corners).max(), np.ptp(offsets[real]), 1.0)
        )
        self.normals = scimba.xp.asarray(normals)
        self.offsets = scimba.xp.asarray(offsets)
        self.centres = scimba.xp.asarray(centres)
        # Patches of one structure, stacked: one inverse per group to compile,
        # the patch read by its slot.
        buckets: dict = {}
        for patch, mesh in enumerate(self.meshes):
            leaves, treedef = scimba.tree_util.tree_flatten(mesh)
            key = (treedef, tuple(scimba.xp.shape(leaf) for leaf in leaves))
            buckets.setdefault(key, []).append(patch)
        self.groups = tuple(tuple(patches) for patches in buckets.values())
        group_of, slot_of = (
            np.zeros(len(self.meshes), int),
            np.zeros(len(self.meshes), int),
        )
        for group, patches in enumerate(self.groups):
            group_of[list(patches)] = group
            slot_of[list(patches)] = np.arange(len(patches))
        self.group_of, self.slot_of = group_of, slot_of
        self.stacked = [
            stack_pytrees(*(self.meshes[p] for p in patches)) for patches in self.groups
        ]
        self._programs: dict = {}

    # -- ranking --

    def patch_ranks(self, point: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Per patch, how far ``point`` is outside its nearest block (lower is better).

        Args:
            point: Physical point, ``(dim,)``.

        Returns:
            ``(n_patches,)``: the smallest, over the patch's blocks, of the
            squared excess over the block's corner planes, plus a small
            multiple of the squared distance to the block centre (ties: an
            interface, a point inside several blocks).
        """
        excess = scimba.xp.einsum("pcfd,d->pcf", self.normals, point) - self.offsets
        merit = scimba.xp.sum(scimba.xp.maximum(excess, 0.0) ** 2, axis=-1)
        near = scimba.xp.sum((self.centres - point) ** 2, axis=-1)
        return scimba.xp.min(merit + 1e-6 * near, axis=-1)

    def patch_of(self, point: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The best-ranked patch (a guess: see :meth:`locate_one` for the answer)."""
        return scimba.xp.argmin(self.patch_ranks(point))

    # -- inversion --

    def _invert(self, group: int, slot: Any, point: Any, start: Any = None) -> tuple:
        """``(cell, x_hat, gap)`` of ``point`` through patch ``slot`` of ``group``.

        ``start``: a logical point close to the preimage (a point's seed):
        a few Newton steps from it (``inverse_from``) instead of the map's
        full inverse.
        """
        mesh = scimba.tree.map(
            lambda x: scimba.lax.dynamic_index_in_dim(x, slot, 0, False),
            self.stacked[group],
        )
        # Through the patch's global map first: the logical inverse expects
        # logical coordinates.
        maps = mesh.mapping.mappings
        if start is not None and len(maps) == 1 and hasattr(maps[0], "inverse_from"):
            logical = maps[0].inverse_from(point, start, START_STEPS)[None, :]
        else:
            logical = mesh.mapping.local_inverse_mapping(point[scimba.xp.newaxis, :])
        cell = mesh._cells_from_logical(logical)[1][0]
        x_hat = mesh._cell_to_unit_hypercube(cell, logical)[0]
        back = mesh.mapping.local_mapping(logical)[0]
        return (
            scimba.xp.reshape(cell, ()),
            x_hat,
            scimba.xp.linalg.norm(back - point),
        )

    def _accepted(self, x_hat: Any, gap: Any) -> Any:
        """Whether a preimage is inside the unit cube and maps back onto the point."""
        inside = scimba.xp.all((x_hat >= -self.tol) & (x_hat <= 1.0 + self.tol), -1)
        return inside & (gap <= self.length_tol)

    def locate_one(
        self, point: scimba.xp.ndarray, hint: Any = None
    ) -> tuple[
        scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray
    ]:
        """``(patch, cell, x_hat, ok)`` for one point, branch-free.

        In each group the ``candidates`` best-ranked patches are inverted (one
        traced inverse per group, vmapped over the candidates) and the
        best-ranked one that maps back wins, else the closest.

        Args:
            point: Physical point, ``(dim,)``.
            hint: Optional patch index tried first (ranked best).

        Returns:
            The patch index, cell index, unit-cube preimage, and ``ok``: the
            point is inside the container.
        """
        ranks = self.patch_ranks(point)
        if hint is not None:
            ranks = scimba.xp.where(
                scimba.xp.arange(ranks.shape[0]) == hint, -1.0, ranks
            )
        found = []
        for group, members in enumerate(self.groups):
            member_ranks = ranks[scimba.xp.asarray(np.asarray(members))]
            k = min(self.candidates, len(members))
            _, slots = scimba.lax.top_k(-member_ranks, k)
            members_device = scimba.xp.asarray(np.asarray(members))

            def invert(slot, group=group, member_ranks=member_ranks, m=members_device):
                cell, x_hat, gap = self._invert(group, slot, point)
                return member_ranks[slot], gap, m[slot], cell, x_hat

            found.extend(zip(*scimba.vmap(invert)(slots)))
        if len(found) == 1:
            _, gap, patch, cell, x_hat = found[0]
        else:
            order, gaps, patches, cells, x_hats = (
                scimba.xp.stack([f[i] for f in found]) for i in range(5)
            )
            good = self._accepted(x_hats, gaps)
            pick = scimba.xp.where(
                scimba.xp.any(good),
                scimba.xp.argmin(scimba.xp.where(good, order, scimba.xp.inf)),
                scimba.xp.argmin(gaps),
            )
            gap, patch, cell, x_hat = (
                gaps[pick],
                patches[pick],
                cells[pick],
                x_hats[pick],
            )
        return patch, cell, x_hat, self._accepted(x_hat, gap)

    def _invert_chosen(
        self, points: Any, patches: Any, active: Any, starts: Any = None
    ) -> tuple:
        """``(cell, x_hat, gap)`` of each active point through its chosen patch.

        ``starts``: per point, a logical point to start the inverse from.
        """
        n = int(points.shape[0])
        # blocks as large as the memory budget allows: each round of the loop
        # has a fixed cost (60 000 points in blocks of 256 spent 14 ms in
        # 700 rounds; NOTES)
        size = min(max(self.gather, self.chunk_size()), n)
        cells = scimba.xp.zeros((n + 1,), dtype=scimba.xp.int32)
        x_hat = scimba.xp.zeros((n + 1, self.dim), dtype=points.dtype)
        gap = scimba.xp.full((n + 1,), scimba.xp.inf, dtype=points.dtype)
        group_of = scimba.xp.asarray(self.group_of)[patches]
        slot_of = scimba.xp.asarray(self.slot_of)[patches]
        for group in range(len(self.groups)):
            chosen = active & (group_of == group)
            count = scimba.xp.sum(chosen)
            # the chosen points first, in order (no sort)
            order = scimba.xp.nonzero(chosen, size=n + size, fill_value=0)[0]
            if starts is None:
                invert = scimba.vmap(
                    lambda s, p, st, group=group: self._invert(group, s, p)
                )
            else:
                invert = scimba.vmap(
                    lambda s, p, st, group=group: self._invert(group, s, p, st)
                )
            guesses = points if starts is None else starts

            def body(
                state,
                group=group,
                count=count,
                order=order,
                invert=invert,
                guesses=guesses,
            ):
                i, cells, x_hat, gap = state
                ids = scimba.lax.dynamic_slice_in_dim(order, i * size, size)
                valid = i * size + scimba.xp.arange(size) < count
                c, x, g = invert(slot_of[ids], points[ids], guesses[ids])
                where = scimba.xp.where(valid, ids, n)
                return (
                    i + 1,
                    scimba.at(cells)[where].set(c.astype(cells.dtype)),
                    scimba.at(x_hat)[where].set(x),
                    scimba.at(gap)[where].set(g),
                )

            _, cells, x_hat, gap = scimba.lax.while_loop(
                lambda state, count=count: state[0] * size < count,
                body,
                (0, cells, x_hat, gap),
            )
        return cells[:n], x_hat[:n], gap[:n]

    def _locate_batch(self, points: Any, hint: Any = None) -> tuple:
        """The rounds of :meth:`locate` on one chunk of points."""
        n = int(points.shape[0])
        ranks = scimba.vmap(self.patch_ranks)(points)
        if hint is not None:
            ranks = scimba.xp.where(
                scimba.xp.arange(ranks.shape[1])[None, :] == hint[:, None], -1.0, ranks
            )
        rounds = min(self.candidates + 1, ranks.shape[1])
        _, tried = scimba.lax.top_k(-ranks, rounds)
        ok = scimba.xp.zeros((n,), dtype=bool)
        patch = tried[:, 0]
        cell = scimba.xp.zeros((n,), dtype=scimba.xp.int32)
        x_hat = scimba.xp.zeros((n, self.dim), dtype=points.dtype)
        best = scimba.xp.full((n,), scimba.xp.inf, dtype=points.dtype)
        for r in range(rounds):
            c, x, gap = self._invert_chosen(points, tried[:, r], ~ok)
            good = ~ok & self._accepted(x, gap)
            # Not placed yet: keep the closest candidate seen.
            better = ~ok & (good | (gap < best))
            patch = scimba.xp.where(better, tried[:, r], patch)
            cell = scimba.xp.where(better, c, cell)
            x_hat = scimba.xp.where(better[:, None], x, x_hat)
            best = scimba.xp.where(better, gap, best)
            ok = ok | good
        return patch, cell, x_hat, ok

    def locate(
        self, points: scimba.xp.ndarray, chunk: int | None = None, hint: Any = None
    ) -> tuple[
        scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray
    ]:
        """``(patches, cells, x_hat, ok)`` of a batch, under ``stop_gradient``.

        Args:
            points: Physical points, ``(n, dim)`` or ``(dim,)``.
            chunk: Points located at a time (``lax.map`` over chunks, so the
                memory is that of one chunk); ``None`` fits a budget of
                256 MB, see :meth:`chunk_size`.
            hint: Optional patch index per point (``(n,)``, or one for a single
                point), ranked best: the first patch tried. A wrong hint costs
                one more inverse, never a wrong answer.

        Returns:
            The patch indices, cell indices, unit-cube preimages, and ``ok``
            flags (False: the point is outside the container; the other
            entries are then the closest candidate's).
        """
        points = scimba.lax.stop_gradient(scimba.xp.asarray(points))
        if points.ndim == 1:
            return self.locate_one(points, hint)
        if hint is not None:
            hint = scimba.xp.asarray(hint)
        n = int(points.shape[0])
        size = self.chunk_size(chunk)
        # One compiled program per chunk size (a fresh lambda per call would
        # retrace the ``lax.map`` every time).
        program = self._programs.get((min(size, n), hint is None))
        if program is None:
            program = scimba.jit(
                partial(self._locate_chunks, size=min(size, n)),
            )
            self._programs[(min(size, n), hint is None)] = program
        return program(points, hint)

    def logical_points(self, patches: Any, cells: Any, x_hat: Any) -> Any:
        """The patch-logical points of located ones, ``(n, dim)``.

        The starts of :meth:`locate_from`: a cell and its unit point read in
        the patch's logical square.

        Args:
            patches: ``(n,)``.
            cells: ``(n,)``.
            x_hat: ``(n, dim)``.

        Returns:
            ``(n, dim)``.
        """
        group_of = scimba.xp.asarray(self.group_of)[patches]
        slot_of = scimba.xp.asarray(self.slot_of)[patches]
        out = scimba.xp.zeros_like(x_hat)
        for group in range(len(self.groups)):

            def one(slot, cell, y, group=group):
                mesh = scimba.tree.map(
                    lambda x: scimba.lax.dynamic_index_in_dim(x, slot, 0, False),
                    self.stacked[group],
                )
                return mesh._unit_hypercube_to_cell(cell, y[None, :])[0]

            mine = scimba.vmap(one)(slot_of, cells, x_hat)
            out = scimba.xp.where((group_of == group)[:, None], mine, out)
        return out

    def locate_from(
        self,
        points: Any,
        patches: Any,
        starts: Any,
        spill: int | tuple[int, ...] | None = None,
    ) -> tuple:
        """Locate points known to be near a logical point of a known patch.

        A point moved a little from its seed, whose patch and logical
        point were located once: one inverse through that patch, a few
        Newton steps from that point (``START_STEPS``), instead of the
        ranked rounds of :meth:`locate` (measured, 5-patch O-grid, 46 080
        points: one inverse round 244 ms of 357). The points not found
        there (they crossed into another patch; 1 to 3 % measured: the points
        of the interfaces) are inverted through the best-ranked other patch,
        in a batch sized by their count, and the few left located from
        scratch (``spill``).

        Args:
            points: ``(n, dim)``.
            patches: ``(n,)``, the patch each point starts from.
            starts: ``(n, dim)``, the logical point it starts from.
            spill: The batch sizes of the missed points: their round
                through another patch takes the smallest that holds them
                (none past the largest), the points left are located from
                scratch in rounds of the smallest; ``(n // 64, n // 32,
                n // 16)`` (at least 64).

        Returns:
            ``(patches, cells, x_hat, ok)``, as :meth:`locate`.
        """
        points = scimba.lax.stop_gradient(scimba.xp.asarray(points))
        n = int(points.shape[0])
        patches = scimba.xp.asarray(patches).astype(scimba.xp.int32)
        everyone = scimba.xp.ones((n,), dtype=bool)
        cells, x_hat, gap = self._invert_chosen(points, patches, everyone, starts)
        ok = self._accepted(x_hat, gap)
        if spill is None:
            spill = (max(64, n // 64), max(64, n // 32), max(64, n // 16))
        sizes = sorted({min(n, int(k)) for k in np.atleast_1d(spill)})

        # the few points left after the other patch, located from scratch in
        # rounds of the smallest size (one, nearly always). A switch over the
        # sizes ending in a full location paid that location when the points
        # did not all fit (65 ms), and each size is a location to compile
        # (NOTES)
        def round_(state, size):
            located, missed = state
            count = scimba.xp.sum(missed)
            index = scimba.xp.nonzero(missed, size=size, fill_value=0)[0]
            found = self.locate(points[index])
            where = scimba.xp.where(scimba.xp.arange(size) < count, index, n)
            located = tuple(
                scimba.at(a)[where].set(b.astype(a.dtype), mode="drop")
                for a, b in zip(located, found)
            )
            return located, scimba.at(missed)[where].set(False, mode="drop")

        def rounds(state):
            return scimba.lax.while_loop(
                lambda s: scimba.xp.any(s[1]),
                partial(round_, size=sizes[0]),
                state,
            )[0]

        def neighbours(state, size):
            """The missed points through the best-ranked other patch (one inverse)."""
            located, missed = state
            count = scimba.xp.sum(missed)
            index = scimba.xp.nonzero(missed, size=size, fill_value=0)[0]
            valid = scimba.xp.arange(size) < count
            near = points[index]
            ranks = scimba.vmap(self.patch_ranks)(near)
            ranks = scimba.xp.where(
                scimba.xp.arange(ranks.shape[1])[None, :] == patches[index][:, None],
                scimba.xp.inf,
                ranks,
            )
            other = scimba.xp.argmin(ranks, axis=1).astype(patches.dtype)
            c, x, gap = self._invert_chosen(near, other, valid)
            good = valid & self._accepted(x, gap)
            where = scimba.xp.where(good, index, n)
            found = (other, c, x, good)
            located = tuple(
                scimba.at(a)[where].set(b.astype(a.dtype), mode="drop")
                for a, b in zip(located, found)
            )
            return located, scimba.at(missed)[where].set(False, mode="drop")

        def neighbours_by_count(k, state):
            # paid whole, padding included: the smallest size that holds them
            # (the 1 to 3 % of the interfaces straddle n // 64; NOTES)
            if k == len(sizes):
                return state
            return scimba.lax.cond(
                scimba.xp.sum(state[1]) <= sizes[k],
                lambda: neighbours(state, sizes[k]),
                lambda: neighbours_by_count(k + 1, state),
            )

        def after_neighbours(state):
            state = neighbours_by_count(0, state)
            return scimba.lax.cond(
                scimba.xp.any(state[1]), lambda: rounds(state), lambda: state[0]
            )

        located = (patches, cells, x_hat, ok)
        return scimba.lax.cond(
            scimba.xp.all(ok),
            lambda: located,
            lambda: after_neighbours((located, ~ok)),
        )

    def _locate_chunks(self, points: Any, hint: Any, size: int) -> tuple:
        """:meth:`_locate_batch` ``size`` points at a time (``lax.map``), padded."""
        n = int(points.shape[0])
        if n <= size:
            return self._locate_batch(points, hint)
        pad = (-n) % size
        padded = scimba.xp.concatenate([points, scimba.xp.repeat(points[-1:], pad, 0)])
        args = (padded.reshape(-1, size, points.shape[1]),)
        if hint is not None:
            hint = scimba.xp.concatenate([hint, scimba.xp.repeat(hint[-1:], pad, 0)])
            args += (hint.reshape(-1, size),)
        out = scimba.lax.map(lambda a: self._locate_batch(*a), args)
        return tuple(o.reshape((-1,) + o.shape[2:])[:n] for o in out)

    def point_bytes(self) -> int:
        """Rough bytes one point costs while it is located in a batch.

        The block-plane ranking holds ``(patches, blocks, faces)`` numbers per
        point, and a batched slot read copies the patch's mesh for every point.
        """
        mesh_bytes = max(
            (
                sum(
                    int(leaf.nbytes) // max(int(leaf.shape[0]), 1)
                    for leaf in scimba.tree_util.tree_flatten(stacked)[0]
                    if hasattr(leaf, "nbytes") and getattr(leaf, "ndim", 0) > 0
                )
                for stacked in self.stacked
            ),
            default=0,
        )
        planes = 8 * int(np.prod(self.offsets.shape))
        return mesh_bytes + planes

    def chunk_size(self, chunk: int | None = None, extra_bytes: int = 0) -> int:
        """Points handled at a time: ``chunk``, or the size that fits a memory budget.

        Args:
            chunk: A given size, kept as it is.
            extra_bytes: What one point costs besides its location (the
                evaluation that follows it, for instance).

        Returns:
            The number of points, between 64 and 65536 by default.
        """
        if chunk is not None:
            return max(int(chunk), 1)
        return budget_chunk(self.point_bytes() + int(extra_bytes))
