"""Backward semi-Lagrangian DG with the upstream cells cut by the mesh.

The Lagrange-Galerkin remap of a DG field ``f^n`` by an incompressible flow,
``M c_j = int_{K_j} f^n(X(x)) psi(x) dx = int_{K*_j} f^n(y) psi(X^-1(y)) dy``,
``K*_j = X(K_j)`` the upstream cell. ``f^n`` jumps across the edges of the
mesh, which cut ``K*_j``: a Gauss rule on ``K_j`` integrates that badly, and
the remap is unstable (Morton, Priestley and Suli 1988). Here ``K*_j`` is
cut by the cells it overlaps and each piece is integrated on its own, where
``f^n`` is one polynomial (the semi-Lagrangian DG of Cai, Guo and Qiu):

1. the feet of the mesh VERTICES (shared by the cells, so the upstream
   cells tile the domain: the mass is conserved to round-off); ``K*_j`` is the
   quadrilateral of its corners' feet, straight edges (second order in the
   geometry); from degree 2 on, the feet of the edges' middles too, parabolic
   sides (third order): the thin regions between chords and parabolas
   integrated along the edges, ``X^-1`` that of the quadratic map;
2. the candidate cells: on a structured mesh the 3 x 3 block from the lowest
   of the corners' feet (index arithmetic); on an unstructured one the cells
   sharing a vertex with ``K_j`` while no foot moved further than
   ``CutCellPlan.reach`` (then ``K*_j`` lies in them, nothing located), else
   the cells sharing a vertex with the cells of the four feet
   (``mesh.locate``), at most ``MAX_CANDIDATES``;
3. the pairs (upstream cell, candidate) that meet (separating edges of the
   two quadrilaterals), listed; ``K*_j`` clipped by each candidate, its edges
   taken straight (Sutherland-Hodgman, :func:`clip_by_quad`);
4. each piece sent to its candidate's unit square (vertices by the inverse
   bilinear map, edges straight there: the pieces of a cell tile it), cut in
   a fan of quadrilaterals, a tensor Gauss rule on each of ``f^n |det|`` --
   the candidate's polynomial, no location -- times ``psi o X^-1``, ``X^-1``
   the inverse of the bilinear map of ``K*_j``;
5. the local masses (stored, with the geometry tables, in a
   :class:`CutCellPlan`).

Every shape is fixed. The pairs and the pieces are listed (``nonzero``) and
taken in chunks of fixed size, a chunk beyond the actual count skipped
(``lax.cond``): the cost follows the pieces there are, the memory is that of
a chunk. 2D quadrilaterals only.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.variables.variables_dg import (
    VariablesDG,
    factorise_cell_masses,
    solve_cell_masses,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

#: Candidate cells per upstream cell on an unstructured mesh when its feet
#: are located (more: flagged).
MAX_CANDIDATES = 16
#: Pairs (upstream cell, candidate) and quadrilaterals per chunk.
PAIR_CHUNK, QUAD_CHUNK = 32768, 8192
#: Pieces of more than four vertices per chunk (3 % of them on the diocotron).
MANY_CHUNK = 2048
#: A clipped vertex this close to a clipping line (times the edge's length and
#: the mesh's extent) is on it: round-off would make a polygon lying along the
#: line (a still foot) cross it several times.
CLIP_TOLERANCE = 1e-14
#: A quadrilateral no wider than this in its cell's unit square takes ``p + 2``
#: points across (exact to degree ``2p + 3``: the mass; ``f psi``, of degree
#: ``4p``, to the width to the power ``2p + 5``: 2e-8 for ``Q_2`` at worst).
THIN = 0.25
#: The fan of quadrilaterals of an octagon (a clipped quadrilateral has at
#: most eight vertices; a smaller one repeats its last).
_FAN = np.array([[0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 7]])
#: The corners of a cell in its tensor node order, counter-clockwise in the
#: reference square: ``(0,0), (1,0), (1,1), (0,1)`` (``side`` nodes per edge).
_CORNERS = lambda side: [0, (side - 1) * side, side * side - 1, side - 1]  # noqa: E731


def _cross(a: NDARRAY_TYPE, b: NDARRAY_TYPE) -> NDARRAY_TYPE:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


# -- Clipping: polygons as lists of coordinate arrays ----------------------------


def _clip_convex(xs: list, ys: list, side: list, inside: list) -> tuple[list, list]:
    """One pass on a CONVEX polygon: at most one crossing each way.

    The ``k``-th vertex kept is found by rotating the polygon to its entering
    edge (a masked sum), then come the two crossings: multiply-adds on whole
    arrays, no scatter (the general pass: :func:`_clip_general`).
    """
    xp = scimba.xp
    m = len(xs)
    n_in = sum(inside)
    ax = ay = bx = by = 0.0
    enter = []
    for i in range(m):
        q = (i - 1) % m
        leaves, enters = inside[q] * (1.0 - inside[i]), inside[i] * (1.0 - inside[q])
        gap = side[q] - side[i]
        tau = side[q] / xp.where(gap == 0.0, 1.0, gap)
        cx, cy = xs[q] + tau * (xs[i] - xs[q]), ys[q] + tau * (ys[i] - ys[q])
        ax, ay = ax + leaves * cx, ay + leaves * cy
        bx, by = bx + enters * cx, by + enters * cy
        enter.append(enters)
    # no crossing, all inside: from the first vertex, the last one repeated
    whole = xp.where(n_in == m, 1.0, 0.0)
    enter[0] = enter[0] + whole
    ax, ay = ax + whole * xs[-1], ay + whole * ys[-1]
    bx, by = bx + whole * xs[-1], by + whole * ys[-1]
    out_x, out_y = [], []
    for k in range(m + 1):
        # the k-th: a kept vertex, then the leaving crossing, then the entering
        x, y = xp.where(k == n_in, ax, bx), xp.where(k == n_in, ay, by)
        if k < m:
            kept_x = sum(enter[e] * xs[(e + k) % m] for e in range(m))
            kept_y = sum(enter[e] * ys[(e + k) % m] for e in range(m))
            x, y = xp.where(k < n_in, kept_x, x), xp.where(k < n_in, kept_y, y)
        out_x.append(x)
        out_y.append(y)
    return out_x, out_y


def _clip_general(xs: list, ys: list, side: list, inside: list) -> tuple[list, list]:
    """One pass on any polygon (a non-convex one, along the clipping line).

    Sutherland-Hodgman's emissions compacted by selection; at most two more
    vertices (eight at most), the last one repeated.
    """
    xp = scimba.xp
    m = len(xs)
    size = min(m + 2, 8)
    count = xp.zeros(side[0].shape, dtype=int)
    out_x = [xp.zeros_like(side[0])] * size
    out_y = [xp.zeros_like(side[0])] * size
    for i in range(m):
        q = (i - 1) % m
        gap = side[q] - side[i]
        tau = side[q] / xp.where(gap == 0.0, 1.0, gap)
        cx, cy = xs[q] + tau * (xs[i] - xs[q]), ys[q] + tau * (ys[i] - ys[q])
        for x, y, emitted in (
            (cx, cy, inside[i] != inside[q]),
            (xs[i], ys[i], inside[i] > 0.0),
        ):
            for k in range(size):  # this slot and all after: the last repeated
                here = emitted & (count <= k)
                out_x[k] = xp.where(here, x, out_x[k])
                out_y[k] = xp.where(here, y, out_y[k])
            count = count + emitted
    return out_x, out_y


def _without_repeats(xs: list, ys: list) -> tuple[list, list]:
    """The vertices that differ from the one before, the last one repeated."""
    xp = scimba.xp
    size = len(xs)
    count = xp.zeros(xs[0].shape, dtype=int)
    out_x, out_y = [xp.zeros_like(xs[0])] * size, [xp.zeros_like(xs[0])] * size
    for i in range(size):
        new = (xs[i] != xs[i - 1]) | (ys[i] != ys[i - 1])
        for k in range(size):
            here = new & (count <= k)
            out_x[k] = xp.where(here, xs[i], out_x[k])
            out_y[k] = xp.where(here, ys[i], out_y[k])
        count = count + new
    return out_x, out_y


def clip_by_quad(
    poly: NDARRAY_TYPE, quads: NDARRAY_TYPE, convex: bool = True, scale: Any = 1.0
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """Quadrilaterals clipped by convex quadrilaterals given counter-clockwise.

    Args:
        poly: ``(n, 4, 2)``, the clipped ones.
        quads: ``(n, 4, 2)``, convex, counter-clockwise.
        convex: whether ``poly`` is convex (any orientation).
        scale: the size of the coordinates (the round-off of a side test).

    Returns:
        ``(x, y)``, ``(n, 8)`` each: the vertices of the intersections, the
        last one repeated (all zero when there is none).
    """
    xp = scimba.xp
    one_pass = _clip_convex if convex else _clip_general
    xs, ys = [poly[:, k, 0] for k in range(4)], [poly[:, k, 1] for k in range(4)]
    for e in range(4):
        x0, y0 = quads[:, e, 0], quads[:, e, 1]
        ex, ey = quads[:, (e + 1) % 4, 0] - x0, quads[:, (e + 1) % 4, 1] - y0
        on = -CLIP_TOLERANCE * scale * xp.sqrt(ex * ex + ey * ey)
        side = [ex * (y - y0) - ey * (x - x0) for x, y in zip(xs, ys)]
        inside = [xp.where(s >= on, 1.0, 0.0) for s in side]
        xs, ys = one_pass(xs, ys, side, inside)
        # one program per pass: fused, each vertex would recompute the others'
        xs, ys = scimba.lax.optimization_barrier((xs, ys))
    xs, ys = xs + xs[-1:] * (8 - len(xs)), ys + ys[-1:] * (8 - len(ys))
    # a pass rotates the repeated vertices of the one before into the middle:
    # quadrilaterals of the fan would be empty
    xs, ys = _without_repeats(xs, ys)
    return xp.stack(xs, axis=1), xp.stack(ys, axis=1)


# -- Bilinear cells, on arrays ---------------------------------------------------


def _bilinear_preimage(corners: list, q: tuple, sign: Any) -> tuple:
    """``(u, v)`` of points in convex quadrilaterals, on whole arrays.

    The closed form of :func:`~scimba_jax.mapping.quad_mappings.
    _bilinear_inverse` (same quadratic), its root known: for a point of a
    convex quadrilateral ``2 alpha u + beta`` is the Jacobian's determinant
    there, of the quadrilateral's own orientation ``sign``.

    Args:
        corners: four ``(x, y)`` pairs of arrays, ``(0,0), (1,0), (1,1), (0,1)``.
        q: the points, a pair of arrays.
        sign: +1 or -1, the orientation.

    Returns:
        ``(u, v)``.
    """
    xp = scimba.xp
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = corners
    ax, ay, bx, by = x1 - x0, y1 - y0, x3 - x0, y3 - y0
    cx, cy = x0 - x1 - x3 + x2, y0 - y1 - y3 + y2
    dx, dy = q[0] - x0, q[1] - y0
    alpha = ax * cy - ay * cx
    beta = (ax * by - ay * bx) - (dx * cy - dy * cx)
    gamma = -(dx * by - dy * bx)
    disc = beta * beta - 4.0 * alpha * gamma
    positive = disc > 0.0
    root = sign * xp.where(positive, xp.sqrt(xp.where(positive, disc, 1.0)), 0.0)
    t = beta + root
    direct = sign * beta >= 0.0  # no cancellation in t
    u = xp.where(
        direct,
        -2.0 * gamma / xp.where(t == 0.0, 1.0, t),
        (root - beta) / xp.where(alpha == 0.0, 1.0, 2.0 * alpha),
    )
    wx, wy = bx + u * cx, by + u * cy
    by_x = xp.abs(wx) >= xp.abs(wy)
    w = xp.where(by_x, wx, wy)
    v = xp.where(by_x, dx - u * ax, dy - u * ay) / xp.where(w == 0.0, 1.0, w)
    return u, v


def _bends(unit: tuple, quads: NDARRAY_TYPE) -> list:
    """The offsets of the middles of segments, seen in bilinear unit squares.

    ``F(x, y) = p + u a + v b + u v c``: the preimage of the middle of a
    segment of ends ``F(xi)``, ``F(xi')`` is ``(xi + xi') / 2 + delta``, ``F'
    delta + c delta_u delta_v = c (u' - u)(v' - v) / 4``: one Newton step from
    0 (the rest is of the non-parallelism times ``delta^2``). Symmetric in the
    two ends: the two pieces that share a side bend it alike.

    Args:
        unit: the vertices of polygons in unit coordinates, two ``(n, k)``
            arrays, the last vertex followed by the first.
        quads: ``(n, 4, 2)``, the quadrilaterals.

    Returns:
        ``[delta_u, delta_v]``, ``(n, k)``: side ``i`` from vertex ``i``.
    """
    xp = scimba.xp
    u, v = unit
    u1, v1 = xp.roll(u, -1, axis=1), xp.roll(v, -1, axis=1)
    p = [(quads[:, k, :1], quads[:, k, 1:]) for k in range(4)]
    c = [p[0][d] - p[1][d] - p[3][d] + p[2][d] for d in range(2)]
    mu, mv = 0.5 * (u + u1), 0.5 * (v + v1)
    ja = [p[1][d] - p[0][d] + mv * c[d] for d in range(2)]
    jb = [p[3][d] - p[0][d] + mu * c[d] for d in range(2)]
    det = ja[0] * jb[1] - ja[1] * jb[0]
    load = 0.25 * (u1 - u) * (v1 - v) / xp.where(det == 0.0, 1.0, det)
    return [
        load * (c[0] * jb[1] - c[1] * jb[0]),
        load * (ja[0] * c[1] - ja[1] * c[0]),
    ]


def _orientation(quads: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """+1 or -1: the orientation of quadrilaterals ``(..., 4, 2)``."""
    diagonals = _cross(
        quads[..., 2, :] - quads[..., 0, :], quads[..., 3, :] - quads[..., 1, :]
    )
    return scimba.xp.where(diagonals >= 0.0, 1.0, -1.0)


# -- The tables of a mesh --------------------------------------------------------


def _outer_edges(patch: np.ndarray, edge_of: np.ndarray, counts: np.ndarray) -> Any:
    """Per cell, the edges one cell of its patch holds, the domain's left out."""
    n_cells, width = patch.shape
    listed = np.where(patch[..., None] >= 0, edge_of[patch], -1).reshape(n_cells, -1)
    listed = np.sort(listed, axis=1)
    none = np.full((n_cells, 1), -2)
    before = np.concatenate([none, listed[:, :-1]], axis=1)
    after = np.concatenate([listed[:, 1:], none], axis=1)
    once = (listed != before) & (listed != after) & (listed >= 0)
    once &= counts[np.maximum(listed, 0)] == 2
    keep = np.sort(np.where(once, listed, np.iinfo(listed.dtype).max), axis=1)
    size = max(int(once.sum(axis=1).max()), 1)
    keep = keep[:, :size]
    return np.where(np.arange(size) < once.sum(axis=1)[:, None], keep, -1)


def unstructured_tables(mesh: Any) -> dict:
    """The vertex tables of a 2D unstructured mesh, numpy, cached on the mesh.

    Args:
        mesh: The 2D unstructured mesh.

    Returns:
        ``vertex_nodes`` (the node of each vertex), ``corners`` (``(n_cells,
        4)`` vertices, reference order), ``patches`` (``(n_cells, P)``: the
        cells sharing a vertex with each cell, itself included, -1 padded),
        ``rings`` (``(n_cells, R, 2)``: the vertices of the edges around the
        patch, those of the domain's boundary left out, -1 padded) and
        ``on_boundary`` (per cell: one of its vertices on the boundary).
    """
    cache = mesh.__dict__.get("_scimba_cut_cell_tables")
    if cache is not None:
        return cache
    cells = np.asarray(mesh.cells)
    n_cells = cells.shape[0]
    corner_nodes = cells[:, _CORNERS(mesh.order + 1)]
    vertex_nodes, corners = np.unique(corner_nodes, return_inverse=True)
    corners = corners.reshape(n_cells, 4)
    n_vertices = vertex_nodes.shape[0]
    # vertex -> cells, padded with -1
    flat_v, flat_c = corners.ravel(), np.repeat(np.arange(n_cells), 4)
    order = np.argsort(flat_v, kind="stable")
    flat_v, flat_c = flat_v[order], flat_c[order]
    valence = np.bincount(flat_v, minlength=n_vertices)
    start = np.concatenate([[0], np.cumsum(valence)[:-1]])
    rank = np.arange(flat_v.shape[0]) - start[flat_v]
    around = np.full((n_vertices, valence.max()), -1)
    around[flat_v, rank] = flat_c
    # cell -> the cells sharing a vertex with it (itself included), unique
    patch = np.sort(around[corners].reshape(n_cells, -1), axis=1)
    repeated = np.concatenate(
        [np.zeros((n_cells, 1), bool), patch[:, 1:] == patch[:, :-1]], axis=1
    )
    patch = np.where(repeated | (patch < 0), n_cells, patch)
    patch = np.sort(patch, axis=1)
    width = int(np.max(np.sum(patch < n_cells, axis=1)))
    patch = np.where(patch[:, :width] < n_cells, patch[:, :width], -1)
    # boundary vertices: on an edge one cell holds
    edges = np.concatenate([corners[:, [e, (e + 1) % 4]] for e in range(4)])
    edges = np.sort(edges, axis=1)
    unique, edge_of, counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    boundary_vertex = np.zeros(n_vertices, bool)
    boundary_vertex[unique[counts == 1].ravel()] = True
    edge_of = edge_of.reshape(4, n_cells).T  # (n_cells, 4)
    rings = _outer_edges(patch, edge_of, counts)
    rings = np.where(rings[..., None] >= 0, unique[rings], -1)
    tables = {
        "vertex_nodes": vertex_nodes,
        "corners": corners,
        "patches": patch,
        "rings": rings,
        "on_boundary": np.any(boundary_vertex[corners], axis=1),
    }
    mesh.__dict__["_scimba_cut_cell_tables"] = tables
    return tables


def _segment_distance(p: NDARRAY_TYPE, a: NDARRAY_TYPE, b: NDARRAY_TYPE) -> Any:
    """Distance from points to segments, ``(..., 2)`` each."""
    xp = scimba.xp
    d = b - a
    t = xp.sum((p - a) * d, axis=-1) / xp.maximum(xp.sum(d * d, axis=-1), 1e-300)
    t = xp.clip(t, 0.0, 1.0)[..., None]
    return xp.sqrt(xp.sum((p - a - t * d) ** 2, axis=-1))


def _reaches(quads: NDARRAY_TYPE, vertices: NDARRAY_TYPE, rings: Any) -> NDARRAY_TYPE:
    """Per cell, its distance to the edges around its patch (straight edges)."""
    xp = scimba.xp
    here = rings[..., 0] >= 0
    ends = vertices[xp.asarray(np.maximum(rings, 0))]  # (n_cells, R, 2, 2)

    def one(quad, ends, here):
        following = xp.roll(quad, -1, axis=0)
        to_ring = _segment_distance(
            quad[None, :, :], ends[:, None, 0], ends[:, None, 1]
        )  # (R, 4)
        to_cell = _segment_distance(
            ends[:, :, None, :], quad[None, None], following[None, None]
        )  # (R, 2, 4)
        near = xp.minimum(xp.min(to_ring, axis=1), xp.min(to_cell, axis=(1, 2)))
        return xp.min(xp.where(here, near, xp.inf))

    return scimba.vmap(one)(quads, ends, xp.asarray(here))


def _jacobian_polynomials(mesh: Any, quads: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``det`` of each cell map as a polynomial, ``(n_cells, d, d)`` monomials.

    ``Q_{2g - 1}`` for a cell of degree ``g`` (``g = 1``, the corners' map,
    on a structured mesh), interpolated; its absolute value is used.
    """
    xp = scimba.xp
    order = int(mesh.order) if _is_unstructured(mesh) else 1
    size = 2 * order
    t = np.linspace(0.0, 1.0, size)
    inverse = xp.asarray(np.linalg.inv(np.vander(t, size, increasing=True)))
    points = xp.asarray(np.array([[a, b] for a in t for b in t]))

    def of_corners(quad):
        p00, p10, p11, p01 = quad
        d = p11 - p10 - p01 + p00
        return scimba.vmap(
            lambda xi: _cross(p10 - p00 + xi[1] * d, p01 - p00 + xi[0] * d)
        )(points)

    def of_cell(cell):
        forward = mesh._cell_forward(cell)
        return scimba.vmap(lambda xi: xp.linalg.det(scimba.jacfwd(forward)(xi)))(points)

    if order == 1:
        values = scimba.vmap(of_corners)(quads)
    else:
        values = scimba.vmap(of_cell)(xp.arange(quads.shape[0]))
    values = values.reshape(-1, size, size)
    return xp.einsum("ai,bj,kij->kab", inverse, inverse, values)


class CutCellPlan(ScimbaPytree):
    """The tables of :func:`cut_cell_backward_projection` on one DG space, once.

    The geometry and the masses do not change from a remap to the next: given
    as ``cut_cell_backward_projection(..., plan=plan)`` they travel as data of the
    compiled step (without a plan each remap makes them). Not keyed on the
    geometry: make it again after the mesh moves.

    Args:
        vertices: ``(n_vertices, 2)``.
        corners: ``(n_cells, 4)`` vertices, reference order (numpy).
        determinants: ``(n_cells, d, d)``, ``det`` of the cell maps (monomials).
        mass: the cell masses, factorised.
        mass_kind: how (:func:`~.variables_dg.factorise_cell_masses`).
        reach: unstructured: per cell, how far its vertices may move for its
            upstream cell to lie in its patch; None on a structured mesh.
        patches: unstructured: ``(n_cells, P)``, -1 padded (numpy).
        on_boundary: unstructured: per cell, whether it touches the boundary.
        edges: ``(n_edges, 2)`` vertices, for upstream cells with curved sides
            (the feet of the edges' middles are taken too); None: straight.
        cell_edges: ``(n_cells, 4)``, the edge of each side.
    """

    vertices: Any = dynamic()
    determinants: Any = dynamic()
    mass: Any = dynamic()
    reach: Any = dynamic()

    def __init__(
        self,
        vertices: Any,
        corners: np.ndarray,
        determinants: Any,
        mass: Any,
        mass_kind: str,
        reach: Any = None,
        patches: np.ndarray | None = None,
        on_boundary: np.ndarray | None = None,
        edges: np.ndarray | None = None,
        cell_edges: np.ndarray | None = None,
    ):
        self.vertices = vertices
        self.corners = np.asarray(corners, dtype=np.int32)
        self.determinants = determinants
        self.mass = mass
        self.mass_kind = mass_kind
        self.reach = reach
        self.patches = None if patches is None else patches.astype(np.int32)
        self.on_boundary = on_boundary
        self.edges, self.cell_edges = edges, cell_edges


def cut_cell_plan(variables: Any, curved: bool | None = None) -> CutCellPlan:
    """The :class:`CutCellPlan` of a DG space.

    Args:
        variables: a ``VariablesDG`` on a structured 2D mesh of parallelograms
            or a 2D ``UnstructuredMesh`` of quadrilaterals.
        curved: upstream cells with parabolic sides, through the feet of the
            edges' middles (third order in the geometry, area exact to it);
            None: from degree 2 on.

    Returns:
        The plan.
    """
    xp = scimba.xp
    mesh = variables.mesh
    degree = int(round(np.sqrt(variables.trial_basis.nb_basis))) - 1
    curved = degree >= 2 if curved is None else bool(curved)
    if _is_unstructured(mesh):
        tables = unstructured_tables(mesh)
        vertices = xp.asarray(mesh.nodes)[tables["vertex_nodes"]]
        corners, patches = tables["corners"], tables["patches"]
        on_boundary = tables["on_boundary"]
        reach = _reaches(vertices[xp.asarray(corners)], vertices, tables["rings"])
    else:
        n0, n1 = mesh.n_cells_static
        g0, g1 = np.linspace(0.0, 1.0, n0 + 1), np.linspace(0.0, 1.0, n1 + 1)
        logical = np.stack(np.meshgrid(g0, g1, indexing="ij"), axis=-1).reshape(-1, 2)
        vertices = mesh.mapping.local_mapping(xp.asarray(logical))
        i0, i1 = np.divmod(np.arange(n0 * n1), n1)
        low = i0 * (n1 + 1) + i1
        corners = np.stack([low, low + n1 + 1, low + n1 + 2, low + 1], axis=1)
        reach = patches = on_boundary = None
    quads = vertices[xp.asarray(corners)]
    kind, mass = variables.mass_factorisation or (None, None)
    if kind is None:
        kind = "inverse"
        mass = factorise_cell_masses(VariablesDG._local_mass_matrices(variables), kind)
    return CutCellPlan(
        vertices,
        corners,
        _jacobian_polynomials(mesh, quads),
        mass,
        kind,
        reach,
        patches,
        on_boundary,
        *(_cell_sides(np.asarray(corners)) if curved else ()),
    )


def _cell_sides(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The edges (two vertices each) and the edge of each side of each cell."""
    sides = np.stack([corners, np.roll(corners, -1, axis=1)], axis=-1)
    edges, of_side = np.unique(
        np.sort(sides.reshape(-1, 2), axis=1), axis=0, return_inverse=True
    )
    return edges.astype(np.int32), of_side.reshape(-1, 4).astype(np.int32)


def _is_unstructured(mesh: Any) -> bool:
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        UnstructuredMesh,
    )

    return isinstance(mesh, UnstructuredMesh)


# -- The candidates --------------------------------------------------------------


def _block_candidates(mesh: Any, plan: CutCellPlan, feet: NDARRAY_TYPE) -> tuple:
    """Structured: the 3 x 3 block from ``floor(min)`` of the feet, ``(cand, ok)``."""
    xp = scimba.xp
    n0, n1 = mesh.n_cells_static
    foot_q = mesh.mapping.local_inverse_mapping(feet) * xp.asarray(mesh.n_cells)
    q4 = foot_q[xp.asarray(plan.corners)]  # (n_cells, 4, 2), cell units
    low = xp.floor(xp.min(q4, axis=1)).astype(int)
    # a corner on a line may round to either side: tolerance, not indices
    ok = xp.all(xp.max(q4, axis=1) - low <= 3.0 + 1e-9, axis=1)
    block = np.array([[a, b] for a in range(3) for b in range(3)])
    c0, c1 = low[:, :1] + block[:, 0], low[:, 1:] + block[:, 1]
    inside = (c0 >= 0) & (c0 < n0) & (c1 >= 0) & (c1 < n1)
    return xp.where(inside, c0 * n1 + c1, -1), ok


def _located_candidates(
    mesh: Any, plan: CutCellPlan, feet: NDARRAY_TYPE, quads: NDARRAY_TYPE
) -> tuple:
    """Unstructured: the cells around the cells of the four feet, ``(cand, ok)``."""
    xp = scimba.xp
    n_cells = quads.shape[0]
    patches = xp.asarray(plan.patches)
    foot_cells = mesh.locate(feet)[0]
    low, high = xp.min(quads, axis=1), xp.max(quads, axis=1)

    def one(corner):
        poly = feet[corner]
        listed = xp.sort(patches[foot_cells[corner]].reshape(-1))
        fresh = (listed >= 0) & (listed != xp.roll(listed, 1))
        fresh = scimba.at(fresh)[0].set(listed[0] >= 0)
        fresh &= xp.all(low[listed] <= xp.max(poly, axis=0), axis=1)
        fresh &= xp.all(high[listed] >= xp.min(poly, axis=0), axis=1)
        found = xp.sum(fresh)
        cand = xp.sort(xp.where(fresh, listed, n_cells))[:MAX_CANDIDATES]
        cand = xp.where(cand < n_cells, cand, -1).astype(patches.dtype)
        pad = MAX_CANDIDATES - cand.shape[0]
        return xp.pad(cand, (0, pad), constant_values=-1), found <= MAX_CANDIDATES

    return scimba.vmap(one)(xp.asarray(plan.corners))


def _candidates(
    mesh: Any, plan: CutCellPlan, feet: NDARRAY_TYPE, quads: NDARRAY_TYPE
) -> tuple:
    """The candidate cells of every cell, -1 padded, whether they suffice, those met.

    Args:
        mesh: the mesh.
        plan: the tables.
        feet: the feet of the vertices.
        quads: the cells' corners, reference order.

    Returns:
        ``(cand (n_cells, W), ok (n_cells,), met (n_cells, W))``.
    """
    xp = scimba.xp
    corners = xp.asarray(plan.corners)
    poly = feet[corners]
    ccw = _counter_clockwise(quads)
    if plan.patches is None:
        cand, ok = _block_candidates(mesh, plan, feet)
        return cand, ok, _meeting(poly, ccw, cand)
    moved = xp.sqrt(xp.sum((feet - plan.vertices) ** 2, axis=1))
    near = xp.all(xp.max(moved[corners], axis=1) <= plan.reach)
    width = max(plan.patches.shape[1], MAX_CANDIDATES)

    def widened(cand, ok):
        met = _meeting(poly, ccw, cand)
        pad = ((0, 0), (0, width - cand.shape[1]))
        return xp.pad(cand, pad, constant_values=-1), ok, xp.pad(met, pad)

    def around():
        enough = xp.ones(quads.shape[0], dtype=bool)
        return widened(xp.asarray(plan.patches), enough)

    def located():
        return widened(*_located_candidates(mesh, plan, feet, quads))

    return scimba.lax.cond(near, around, located)


def _counter_clockwise(quads: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """The quadrilaterals in counter-clockwise order."""
    ccw = _orientation(quads) > 0.0
    return scimba.xp.where(ccw[:, None, None], quads, quads[:, ::-1])


def _separated(edges_of: list, points_of: list, sign: Any) -> Any:
    """Whether an edge of quadrilaterals has all the points of others beyond it.

    Args:
        edges_of: four corners, pairs of arrays, the interior on the left of
            each side times ``sign``.
        points_of: four corners, pairs of arrays (broadcast with the others).
        sign: +1 or -1.

    Returns:
        The boolean array.
    """
    xp = scimba.xp
    out = False
    for k in range(4):
        (x0, y0), (x1, y1) = edges_of[k], edges_of[(k + 1) % 4]
        ex, ey = sign * (x1 - x0), sign * (y1 - y0)
        side = [ex * (y - y0) - ey * (x - x0) for x, y in points_of]
        farthest = functools.reduce(xp.maximum, side)  # vectorised, not a reduction
        out = out | (farthest <= 0.0)
    return out


def _meeting(poly: NDARRAY_TYPE, ccw: NDARRAY_TYPE, cand: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """The pairs not separated by an edge of the candidate nor of ``K*_j``."""
    xp = scimba.xp
    q = ccw[xp.maximum(cand, 0)]  # (n_cells, W, 4, 2)
    qs = [(q[:, :, k, 0], q[:, :, k, 1]) for k in range(4)]
    ps = [(poly[:, None, k, 0], poly[:, None, k, 1]) for k in range(4)]
    met = (cand >= 0) & ~_separated(qs, ps, 1.0)
    # an edge of a non-convex K*_j does not separate
    sign = _orientation(poly)
    turn = _cross(xp.roll(poly, -1, axis=1) - poly, xp.roll(poly, -2, axis=1) - poly)
    convex = xp.all(turn * sign[:, None] >= 0.0, axis=1)[:, None]
    return met & ~(convex & _separated(ps, qs, sign[:, None]))


# -- The integrals ---------------------------------------------------------------


def _lagrange_degree(basis: Any) -> int | None:
    """The degree of a scalar tensor Lagrange basis, None for another basis."""
    local = getattr(basis, "local_basis_by_logical", None)
    plain = isinstance(local, LocalBasis) and (
        local.function is local_lagrange_basis_by_logical
    )
    if not plain or int(basis.out_dim) != 1:
        return None
    return int(local.params["order"])


def _basis_at(basis: Any, cells: NDARRAY_TYPE, xi: tuple, forward: Callable) -> list:
    """The shape functions of cells at unit points, arrays ``(n, q, out_dim)``.

    Args:
        basis: the basis.
        cells: ``(n,)``.
        xi: the unit coordinates, two ``(n, q)`` arrays.
        forward: ``cell -> (unit point -> physical point)``, for a basis of
            the physical point.

    Returns:
        One array per function.
    """
    xp = scimba.xp
    degree = _lagrange_degree(basis)
    if degree is not None:
        along = [lagrange.values(t, degree, "axpy") for t in xi]
        return [
            (along[0][..., a] * along[1][..., b])[..., None]
            for a in range(degree + 1)
            for b in range(degree + 1)
        ]
    logical = getattr(basis, "local_basis_by_logical", None)

    def one(cell, x):
        if logical is not None:  # no inverse-map expansion
            return logical(x, cell, basis.mesh)
        return basis_values(basis, cell, forward(cell)(x), x)[0]

    table = scimba.vmap(lambda c, x: scimba.vmap(functools.partial(one, c))(x))(
        cells, xp.stack(xi, axis=-1)
    )
    return [table[:, :, i] for i in range(table.shape[2])]


def _quad_rule(m: int, thin: int | None = None) -> dict:
    """The serendipity functions of a quadrilateral at tensor Gauss points.

    Its four corners' bilinear functions, then the quadratic bubble of each
    side (``c_k -> c_{k+1}``), which carries the side's offset at its middle.

    Args:
        m: Gauss points per direction.
        thin: those of the second direction (from corner 1 to corner 2), if
            not ``m``.

    Returns:
        ``n`` and its derivatives ``da``, ``db``, ``(8, m thin)``, the weights
        ``w``.
    """
    (g, wg), (h, wh) = (
        np.polynomial.legendre.leggauss(k) for k in (m, m if thin is None else thin)
    )
    a, b = (t.ravel() for t in np.meshgrid(g, h, indexing="ij"))
    a, b, weights = 0.5 * (a + 1.0), 0.5 * (b + 1.0), 0.25 * np.outer(wg, wh).ravel()
    ba, bb, da, db = 4 * a * (1 - a), 4 * b * (1 - b), 4 - 8 * a, 4 - 8 * b
    corners = [(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b]
    sides = [ba * (1 - b), bb * a, ba * b, bb * (1 - a)]
    return {
        "n": np.stack(corners + sides),
        "da": np.stack([b - 1, 1 - b, b, -b, da * (1 - b), bb, da * b, -bb]),
        "db": np.stack([a - 1, -a, a, 1 - a, -ba, db * a, ba, db * (1 - a)]),
        "w": weights,
    }


def _quad_integrals(
    variables: Any,
    plan: CutCellPlan,
    quads: NDARRAY_TYPE,
    poly: NDARRAY_TYPE,
    cells: NDARRAY_TYPE,
    cand: NDARRAY_TYPE,
    corners: tuple,
    present: NDARRAY_TYPE,
    m: int,
    offsets: NDARRAY_TYPE | None = None,
    thin: int | None = None,
) -> NDARRAY_TYPE:
    """``int f^n |det| psi o X^-1`` over quadrilaterals of the candidates' unit squares.

    Their sides are parabolas (:func:`_quad_rule`). The Jacobian is signed
    (times the two orientations): a fan integrates a non-convex polygon too.

    Args:
        variables: the DG field ``f^n``.
        plan: the tables.
        quads: ``(n_cells, 4, 2)``, the cells' corners, reference order.
        poly: ``(n_cells, 4, 2)``, the upstream cells' corners.
        cells: ``(n,)``, the cell each quadrilateral is of.
        cand: ``(n,)``, the candidate it lies in.
        corners: its corners' unit coordinates then its sides' offsets, two
            ``(n, 8)`` arrays.
        present: ``(n,)``, False for a padding one.
        m: Gauss points per direction.
        offsets: ``(n_cells, 4, 2)``, the upstream cells' sides' offsets.
        thin: Gauss points of the second direction (:func:`_quad_rule`).

    Returns:
        ``(n, out_dim, nb_basis)``.
    """
    xp = scimba.xp
    rule = _quad_rule(m, thin)
    n4, da, db = (xp.asarray(rule[k]) for k in ("n", "da", "db"))
    xi, eta = corners[0] @ n4, corners[1] @ n4  # (n, m^2)
    area = (corners[0] @ da) * (corners[1] @ db) - (corners[0] @ db) * (corners[1] @ da)
    q, p = quads[cand], poly[cells]
    sign_q, sign_p = _orientation(q), _orientation(p)
    weight = area * xp.asarray(rule["w"]) * (present * sign_q * sign_p)[:, None]
    # |det| of the candidate's map
    table = plan.determinants[cand]
    size = int(table.shape[1])
    det = 0.0
    for a in reversed(range(size)):
        inner = table[:, a, size - 1, None]
        for b in reversed(range(size - 1)):
            inner = inner * eta + table[:, a, b, None]
        det = det * xi + inner
    weight = weight * xp.abs(det)
    # psi o X^-1: the unit point of K_j whose foot is there
    shape = [(1 - xi) * (1 - eta), xi * (1 - eta), xi * eta, (1 - xi) * eta]
    y = tuple(sum(q[:, k, d, None] * shape[k] for k in range(4)) for d in range(2))
    foot = [(p[:, k, 0, None], p[:, k, 1, None]) for k in range(4)]
    back = _bilinear_preimage(foot, y, sign_p[:, None])
    if offsets is not None:
        back = _unbent(back, foot, offsets[cells])
    forward = _forward(variables.mesh)
    phi = _basis_at(variables.trial_basis, cand, (xi, eta), forward)
    coeffs = variables.dofsl[cand]  # (n, nb, v)
    n_var = int(coeffs.shape[-1])
    f = [
        weight * sum(coeffs[:, i, v, None] * phi[i][..., v % phi[i].shape[-1]]
                     for i in range(len(phi)))
        for v in range(n_var)
    ]  # fmt: skip
    psi = _basis_at(variables.test_basis, cells, back, forward)
    return xp.stack(
        [
            xp.stack(
                [xp.sum(f[v] * t[..., v % t.shape[-1]], axis=1) for t in psi], axis=1
            )
            for v in range(n_var)
        ],
        axis=1,
    )


def _fan_sides(z: NDARRAY_TYPE, bend: NDARRAY_TYPE, ends: NDARRAY_TYPE) -> Any:
    """The fan of an octagon with parabolic sides: corners, then offsets.

    Args:
        z: ``(n, 8)``, one coordinate of the vertices (the last one repeated).
        bend: ``(n, 8)``, the offset of each side (vertex to the next).
        ends: ``(n, 8)``, the vertices equal to the last one.

    Returns:
        ``(n, 3, 8)``: the quadrilaterals' four corners, their four sides'
        offsets (the fan's diagonals straight; the octagon's last side is
        that of the last quadrilateral not empty).
    """
    xp = scimba.xp
    none = xp.zeros_like(bend[:, 0])
    last = bend[:, 7]
    sides = [
        [bend[:, 0], bend[:, 1], bend[:, 2], xp.where(ends[:, 3], last, none)],
        [none, bend[:, 3], bend[:, 4], xp.where(ends[:, 5], last, none)],
        [none, bend[:, 5], bend[:, 6], last],
    ]
    return xp.stack(
        [
            xp.stack([z[:, k] for k in fan] + side, axis=1)
            for fan, side in zip(_FAN, sides)
        ],
        axis=1,
    )


class _CurvedSides:
    """The parabolic sides of the upstream cells, from the feet of the middles.

    Args:
        plan: the tables.
        feet: the feet of the vertices.
        middles: ``(n_edges, 2)``, the feet of the edges' middles.
    """

    def __init__(self, plan: CutCellPlan, feet: NDARRAY_TYPE, middles: NDARRAY_TYPE):
        xp = scimba.xp
        held = np.bincount(plan.cell_edges.ravel(), minlength=plan.edges.shape[0])
        self.ends = feet[xp.asarray(plan.edges)]  # (n_edges, 2, 2)
        offset = middles - 0.5 * (self.ends[:, 0] + self.ends[:, 1])
        # the sides on the boundary stay the chords
        self.offset = xp.where(xp.asarray(held == 2)[:, None], offset, 0.0)

    def of_cells(self, plan: CutCellPlan) -> NDARRAY_TYPE:
        """The offset of the middle of each side, ``(n_cells, 4, 2)``."""
        return self.offset[scimba.xp.asarray(plan.cell_edges)]


def _unbent(back: tuple, foot: list, offsets: NDARRAY_TYPE) -> tuple:
    """The unit points of points in quadrilaterals with parabolic sides.

    ``y = B(u, v) + bump(u, v)``: one Newton step of ``B`` from its preimage
    (the bump is of third order in the size, what is left of its square).

    Args:
        back: the bilinear preimages.
        foot: the corners, as in :func:`_bilinear_preimage`.
        offsets: ``(n, 4, 2)``, the sides' middles' offsets.

    Returns:
        ``(u, v)``.
    """
    xp = scimba.xp
    u, v = back
    bu, bv = 4.0 * u * (1.0 - u), 4.0 * v * (1.0 - v)
    side = [bu * (1.0 - v), bv * u, bu * v, bv * (1.0 - u)]
    bump = [sum(side[k] * offsets[:, k, d, None] for k in range(4)) for d in range(2)]
    p00, p10, p11, p01 = foot
    twist = [p00[d] - p10[d] - p01[d] + p11[d] for d in range(2)]
    a = [p10[d] - p00[d] + v * twist[d] for d in range(2)]
    b = [p01[d] - p00[d] + u * twist[d] for d in range(2)]
    det = a[0] * b[1] - a[1] * b[0]
    scale = 1.0 / xp.where(det == 0.0, 1.0, det)
    return (
        u - (bump[0] * b[1] - bump[1] * b[0]) * scale,
        v - (a[0] * bump[1] - a[1] * bump[0]) * scale,
    )


def _side_integrals(
    variables: Any,
    plan: CutCellPlan,
    sides: _CurvedSides,
    quads: NDARRAY_TYPE,
    ccw: NDARRAY_TYPE,
    cand: NDARRAY_TYPE,
) -> NDARRAY_TYPE:
    """``int f^n psi o X^-1`` between the chords and the parabolic sides.

    The region between the chord of an edge's feet and the parabola through
    the foot of its middle, ``t -> chord(t) + lambda 4 t (1 - t) o``, is
    thinner than the cells by two orders: a Gauss rule along the edge, at
    ``lambda = 1/2``, the test functions on the side. The two cells take it
    with opposite signs (the mass is kept).

    Args:
        variables: the DG field ``f^n``.
        plan: the tables.
        sides: the parabolic sides.
        quads: the cells' corners, reference order.
        ccw: the same, counter-clockwise.
        cand: the candidates of the cells.

    Returns:
        ``(n_cells, out_dim, nb_basis)``.
    """
    xp = scimba.xp
    n_cells, n_edges = quads.shape[0], plan.edges.shape[0]
    degree = int(round(np.sqrt(variables.trial_basis.nb_basis))) - 1
    t, w = np.polynomial.legendre.leggauss(degree + 1)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    n = t.shape[0]
    bump = xp.asarray(4.0 * t * (1.0 - t))
    a, along = sides.ends[:, 0], sides.ends[:, 1] - sides.ends[:, 0]
    y = (
        a[:, None]
        + xp.asarray(t)[None, :, None] * along[:, None]
        + 0.5 * bump[None, :, None] * sides.offset[:, None]
    )  # (n_edges, n, 2)
    # the cell of each point, among the candidates of a cell of the edge: the
    # one it is the least outside of (straight sides)
    one_cell = np.zeros(n_edges, dtype=np.int32)
    one_cell[plan.cell_edges.ravel()] = np.repeat(np.arange(n_cells), 4)
    listed = cand[xp.asarray(one_cell)]  # (n_edges, W)
    q = ccw[xp.maximum(listed, 0)]
    corner = [(q[..., k, 0], q[..., k, 1]) for k in range(4)]
    inside = []
    for k in range(n):
        py, px = y[:, k, 1, None], y[:, k, 0, None]
        sides_of = [
            (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)
            for (x0, y0), (x1, y1) in zip(corner, corner[1:] + corner[:1])
        ]
        inside.append(functools.reduce(xp.minimum, sides_of))
    size = sum(
        (x1 - x0) ** 2 + (y1 - y0) ** 2
        for (x0, y0), (x1, y1) in zip(corner, corner[1:] + corner[:1])
    )
    inside = xp.stack(inside, axis=1) / size[:, None]  # (n_edges, n, W)
    best = xp.argmax(xp.where(listed[:, None] >= 0, inside, -xp.inf), axis=2)
    own = xp.take_along_axis(listed, best, axis=1).reshape(-1)
    y = y.reshape(-1, 2)
    q = quads[own]
    xi = _bilinear_preimage(
        [(q[:, k, :1], q[:, k, 1:]) for k in range(4)],
        (y[:, :1], y[:, 1:]),
        _orientation(q)[:, None],
    )
    forward = _forward(variables.mesh)
    phi = _basis_at(variables.trial_basis, own, xi, forward)
    coeffs = variables.dofsl[own]
    nb, n_var = int(coeffs.shape[1]), int(coeffs.shape[2])
    f = [
        sum(
            coeffs[:, i, v, None] * phi[i][..., v % phi[i].shape[-1]] for i in range(nb)
        )
        for v in range(n_var)
    ]
    f = xp.stack(f, axis=-1).reshape(n_edges, n, n_var)
    # what a counter-clockwise cell whose side runs along the edge gains
    gain = -xp.asarray(w) * bump * _cross(along, sides.offset)[:, None]
    f = f * gain[..., None]
    out = xp.zeros((n_cells, n_var, int(variables.trial_basis.nb_basis)), dtype=f.dtype)
    unit = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    cells = xp.arange(n_cells)
    sign = _orientation(quads)
    for k in range(4):
        edge_of = plan.cell_edges[:, k]
        along_it = plan.edges[edge_of, 0] == plan.corners[:, k]
        # the edge's points in the side's own direction (Gauss points: symmetric)
        order = np.where(along_it[:, None], np.arange(n), np.arange(n)[::-1])
        value = f[xp.asarray(edge_of)[:, None], xp.asarray(order)]
        value = (
            value * (sign * xp.asarray(np.where(along_it, 1.0, -1.0)))[:, None, None]
        )
        point = unit[k] + t[:, None] * (unit[(k + 1) % 4] - unit[k])
        at = tuple(
            xp.broadcast_to(xp.asarray(point[:, d]), (n_cells, n)) for d in (0, 1)
        )
        psi = _basis_at(variables.test_basis, cells, at, forward)
        out = out + xp.stack(
            [
                xp.stack(
                    [
                        xp.sum(value[..., v] * z[..., v % z.shape[-1]], axis=1)
                        for z in psi
                    ],
                    axis=1,
                )
                for v in range(n_var)
            ],
            axis=1,
        )
    return out


def _forward(mesh: Any) -> Callable:
    """``cell -> (unit point -> physical point)``, for a basis of the latter."""
    if _is_unstructured(mesh):
        return mesh._cell_forward
    return lambda c: lambda x: mesh._unit_hypercube_to_cell(c, x[None])[0]


def _preimages(x: NDARRAY_TYPE, y: NDARRAY_TYPE, quads: NDARRAY_TYPE) -> tuple:
    """The unit coordinates of points ``(n, k)`` in quadrilaterals ``(n, 4, 2)``."""
    corners = [(quads[:, k, :1], quads[:, k, 1:]) for k in range(4)]
    return _bilinear_preimage(corners, (x, y), _orientation(quads)[:, None])


def _unit_quads(
    x: NDARRAY_TYPE, y: NDARRAY_TYPE, quads: NDARRAY_TYPE, closed: NDARRAY_TYPE
) -> tuple:
    """Quadrilaterals seen in unit squares: corners, then sides' offsets.

    Args:
        x: ``(n, 4)``.
        y: ``(n, 4)``.
        quads: ``(n, 4, 2)``, the cells.
        closed: ``(n,)``, False when the last side is a fan's diagonal (straight).

    Returns:
        ``(u, v)``, ``(n, 8)`` each.
    """
    xp = scimba.xp
    unit = _preimages(x, y, quads)
    bends = _bends(unit, quads)
    last = np.array([False, False, False, True])
    out = []
    for z, bend in zip(unit, bends):
        bend = xp.where(last[None, :] & ~closed[:, None], 0.0, bend)
        out.append(xp.concatenate([z, bend], axis=1))
    return tuple(out)


def _unit_fan(
    x: NDARRAY_TYPE, y: NDARRAY_TYPE, quads: NDARRAY_TYPE, ends: NDARRAY_TYPE
) -> tuple:
    """The fans of octagons seen in unit squares (:func:`_fan_sides`)."""
    unit = _preimages(x, y, quads)
    bends = _bends(unit, quads)
    return tuple(_fan_sides(z, bend, ends) for z, bend in zip(unit, bends))


def _long_side_first(u: NDARRAY_TYPE, v: NDARRAY_TYPE) -> tuple:
    """Quadrilaterals turned so that their first direction is the long one.

    Args:
        u: ``(..., 8)``, one coordinate of the corners, then of the sides'
            offsets.
        v: the other coordinate.

    Returns:
        ``((u, v), width)``, the width the longer of the two short sides.
    """
    xp = scimba.xp

    def length(k):
        du, dv = u[..., (k + 1) % 4] - u[..., k], v[..., (k + 1) % 4] - v[..., k]
        return xp.sqrt(du * du + dv * dv)

    first = xp.maximum(length(0), length(2))
    second = xp.maximum(length(1), length(3))
    turn = (second > first)[..., None]
    turned = np.array([1, 2, 3, 0, 5, 6, 7, 4])
    out = tuple(xp.where(turn, z[..., turned], z) for z in (u, v))
    return out, xp.minimum(first, second)


def _in_chunks(
    body: Callable, count: NDARRAY_TYPE, size: int, chunk: int, carry: Any
) -> Any:
    """``body(start, carry)`` over the chunks of ``size`` slots, ``count`` in use.

    The chunks beyond ``count`` are skipped (``lax.cond``); the loop's length
    is static (``lax.scan``, differentiable).
    """
    n_chunks = -(-size // chunk)

    def step(carry, k):
        start = k * chunk
        carry = scimba.lax.cond(
            start < count, lambda c: body(start, c), lambda c: c, carry
        )
        return carry, None

    if n_chunks == 1:
        return body(0, carry)
    return scimba.lax.scan(step, carry, scimba.xp.arange(n_chunks))[0]


def _listed(mask: NDARRAY_TYPE, chunk: int) -> tuple:
    """The indices of a mask's true entries, padded to whole chunks; their count."""
    size = -(-mask.shape[0] // chunk) * chunk
    index = scimba.xp.nonzero(mask, size=size, fill_value=mask.shape[0])[0]
    return index, scimba.xp.sum(mask)


def _cut_integrals(
    variables: Any,
    plan: CutCellPlan,
    feet: NDARRAY_TYPE,
    cand: NDARRAY_TYPE,
    met: NDARRAY_TYPE,
    m: int,
    convex: bool,
    sides: _CurvedSides | None = None,
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """The right-hand sides of the remap, and the area of each cell's pieces.

    Args:
        variables: the DG field ``f^n``.
        plan: the tables.
        feet: the feet of the vertices.
        cand: ``(n_cells, W)``, the candidates, -1 padded.
        met: ``(n_cells, W)``, those the upstream cell meets.
        m: Gauss points per direction of a quadrilateral.
        convex: whether the upstream cells are taken as convex.
        sides: their parabolic sides, or None.

    Returns:
        ``(rhs (n_cells, out_dim, nb_basis), areas (n_cells,))``.
    """
    xp = scimba.xp
    corners = xp.asarray(plan.corners)
    quads, poly = plan.vertices[corners], feet[corners]
    n_cells, width = cand.shape
    ccw = _counter_clockwise(quads)
    scale = xp.max(xp.abs(plan.vertices))
    pairs, n_pairs = _listed(met.reshape(-1), PAIR_CHUNK)
    flat_cand = cand.reshape(-1)
    n_basis = int(variables.trial_basis.nb_basis)
    degree = int(round(np.sqrt(n_basis))) - 1
    n_var = int(variables.dofsl.shape[-1])
    offsets = None if sides is None else sides.of_cells(plan)

    # points across a thin quadrilateral; in degree 1 the mass needs them all
    thin = degree + 2 if degree >= 2 else None

    def integrals(corner_u, corner_v, pair_of, j, c, points):
        """The body of a loop over chunks of listed quadrilaterals."""
        n_all = corner_u.shape[0]

        def of_chunk(listed, start, rhs):
            k = scimba.lax.dynamic_slice_in_dim(listed, start, QUAD_CHUNK)
            present = k < n_all
            k = xp.where(present, k, 0)
            pair = pair_of(k)
            local = _quad_integrals(
                variables, plan, quads, poly, j[pair], c[pair],
                (corner_u[k], corner_v[k]), present, m, offsets, points,
            )  # fmt: skip
            return scimba.at(rhs)[j[pair]].add(local)

        return of_chunk

    def some_pairs(start, carry):
        rhs, areas = carry
        index = scimba.lax.dynamic_slice_in_dim(pairs, start, PAIR_CHUNK)
        here = index < n_cells * width
        index = xp.where(here, index, 0)
        j, c = index // width, flat_cand[index]
        x, y = clip_by_quad(poly[j], ccw[c], convex, scale)
        following_x, following_y = xp.roll(x, -1, axis=1), xp.roll(y, -1, axis=1)
        area = 0.5 * xp.sum(
            (x - x[:, :1]) * (following_y - y[:, :1])
            - (following_x - x[:, :1]) * (y - y[:, :1]),
            axis=1,
        )
        areas = scimba.at(areas)[j].add(
            xp.where(here, area * _orientation(poly[j]), 0.0)
        )
        ends = (x == x[:, 7:]) & (y == y[:, 7:])  # the last vertex, repeated
        # the first quadrilateral of the fan: the whole piece, nearly always
        u, v = _unit_quads(x[:, :4], y[:, :4], quads[c], closed=ends[:, 3])
        (u, v), across = _long_side_first(u, v)
        some = here & ~ends[:, 1]
        few = (across <= THIN) & (thin is not None)
        for chosen, points in ((some & ~few, None), (some & few, thin)):
            if points is None or thin is not None:
                listed, n_quads = _listed(chosen, QUAD_CHUNK)
                of_chunk = integrals(u, v, lambda k: k, j, c, points)
                rhs = _in_chunks(
                    functools.partial(of_chunk, listed),
                    n_quads, chosen.shape[0], QUAD_CHUNK, rhs,
                )  # fmt: skip
        # the pieces of more than four vertices: the rest of their fans
        many, n_many = _listed(here & ~ends[:, 3], MANY_CHUNK)

        def rest(start, rhs):
            k = scimba.lax.dynamic_slice_in_dim(many, start, MANY_CHUNK)
            present = k < here.shape[0]
            k = xp.where(present, k, 0)
            cell, cand_of = j[k], c[k]
            unit = _unit_fan(x[k], y[k], quads[cand_of], ends[k])
            exists = present[:, None] & ~ends[k][:, np.array([3, 5])]
            pair = xp.repeat(xp.arange(MANY_CHUNK), 2)
            local = _quad_integrals(
                variables, plan, quads, poly, cell[pair], cand_of[pair],
                tuple(z[:, 1:].reshape(-1, 8) for z in unit),
                exists.reshape(-1), m, offsets,
            )  # fmt: skip
            return scimba.at(rhs)[cell[pair]].add(local)

        rhs = _in_chunks(rest, n_many, here.shape[0], MANY_CHUNK, rhs)
        return rhs, areas

    start = (
        xp.zeros((n_cells, n_var, n_basis), dtype=feet.dtype),
        xp.zeros((n_cells,), dtype=feet.dtype),
    )
    rhs, areas = _in_chunks(some_pairs, n_pairs, n_cells * width, PAIR_CHUNK, start)
    if sides is not None:
        rhs = rhs + _side_integrals(variables, plan, sides, quads, ccw, cand)
    return rhs, areas


def _default_points(
    variables: Any, points_per_side: int | None, parallelograms: bool
) -> int:
    """The tensor rule exact for ``f^n psi |det|`` on a still foot, and for the mass.

    ``Q_p x Q_p`` on a bilinear quadrilateral, times its Jacobian: degree
    ``4p + 1`` per direction, ``2p + 1`` points; one more for a bilinear
    ``|det|``. With parabolic sides (a cell that is no parallelogram) ``f^n
    |det|`` times the Jacobian is of degree ``4p + 5``, its terms above
    ``2p + 2`` one power of the sides' bend each: ``2p + 2`` points leave
    the bend to the power ``2p + 2`` in the mass, round-off from ``p = 2`` on;
    one more point (exact) for ``p = 1``.
    """
    if points_per_side is not None:
        return int(points_per_side)
    p = int(round(np.sqrt(variables.trial_basis.nb_basis))) - 1  # (p + 1)^2
    if parallelograms:
        return 2 * p + 1
    return max(2 * p + 2, 5)


def cut_cell_backward_projection(
    variables: object,
    foot: Callable,
    points_per_side: int | None = None,
    plan: CutCellPlan | None = None,
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """The DOFs of ``f^n o X`` projected cell by cell, the upstream cells cut.

    ``f^n`` is ``variables`` itself (its ``dofsl``); ``X`` the foot, a point
    map ``(2,) -> (2,)`` of an incompressible flow (``det grad X = 1``).

    Args:
        variables: a ``VariablesDG`` on a structured 2D mesh of
            parallelograms or a 2D ``UnstructuredMesh`` of quadrilaterals.
        foot: the foot of the characteristic, one point.
        points_per_side: Gauss points per direction of the pieces' rule;
            by default ``2p + 1`` for a ``Q_p`` basis on parallelograms,
            ``max(2p + 2, 5)`` on an unstructured mesh (a still foot is
            exact, the mass kept to round-off).
        plan: the tables of this space (:func:`cut_cell_plan`); made here if
            None.

    Returns:
        ``(dofs, ok)``: the new DOFs (NaN in a flagged cell: its upstream
        cell leaves its candidates), and whether no cell is flagged.
    """
    plan = cut_cell_plan(variables) if plan is None else plan
    m = _default_points(variables, points_per_side, plan.patches is None)
    points = plan.vertices
    if plan.edges is not None:  # and the middles of the edges
        ends = points[scimba.xp.asarray(plan.edges)]
        points = scimba.xp.concatenate([points, 0.5 * (ends[:, 0] + ends[:, 1])])
    feet = scimba.vmap(foot)(points)
    n = plan.vertices.shape[0]
    middles = None if plan.edges is None else feet[n:]
    return _cut_cell_dofs(variables, plan, feet[:n], middles, m)


@functools.partial(scimba.jit, static_argnums=(4,))
def _cut_cell_dofs(
    variables: object,
    plan: CutCellPlan,
    feet: NDARRAY_TYPE,
    middles: NDARRAY_TYPE | None,
    m: int,
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """The compiled remap.

    The upstream cells are first taken as convex; should the pieces of one
    not cover it (a cell the flow made non-convex), they are cut again by the
    general clipping.
    """
    xp = scimba.xp
    poly = feet[xp.asarray(plan.corners)]
    cand, enough, met = _candidates(
        variables.mesh, plan, feet, plan.vertices[xp.asarray(plan.corners)]
    )
    whole = 0.5 * xp.abs(_cross(poly[:, 2] - poly[:, 0], poly[:, 3] - poly[:, 1]))

    def covered(areas):
        # (the boundary cells: the domain's chords)
        ok = xp.abs(areas - whole) <= 1e-10 * whole
        if plan.patches is None:  # a foot may leave the box
            return xp.ones_like(ok)
        return ok | xp.asarray(plan.on_boundary)

    sides = None if middles is None else _CurvedSides(plan, feet, middles)
    rhs, areas = _cut_integrals(variables, plan, feet, cand, met, m, True, sides)
    rhs, areas = scimba.lax.cond(
        xp.all(covered(areas) | ~enough),
        lambda: (rhs, areas),
        lambda: _cut_integrals(variables, plan, feet, cand, met, m, False, sides),
    )
    ok = enough & covered(areas)
    new = xp.transpose(solve_cell_masses(plan.mass, plan.mass_kind, rhs), (0, 2, 1))
    return xp.where(ok[:, None, None], new, xp.nan), xp.all(ok)
