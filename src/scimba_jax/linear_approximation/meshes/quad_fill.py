"""A conforming quadrilateral fill between a cell set's boundary and a polygon.

:func:`conforming_quad_fill` meshes the part of a polygon outside the cells
of a cell set (:mod:`~scimba_jax.linear_approximation.meshes.cell_maps`) with
quadrilaterals whose boundary is the set's free boundary edges (whole, no
node added on them) and the polygon (its vertices are cell vertices, its
sides straight edges).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scimba_jax.linear_approximation.meshes.cell_maps import (
    CoonsCells,
    face_points,
    sampled_cells,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    boundary_cell_faces,
    face_corner_lattice,
)


def _signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _project(points: np.ndarray, polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to a closed polygon and the arc-length position of the foot."""
    a, b = polygon, np.roll(polygon, -1, 0)
    d = b - a
    length = np.linalg.norm(d, axis=1)
    rel = points[:, None, :] - a[None]
    s = np.clip(np.sum(rel * d, -1) / np.maximum(length**2, 1e-300), 0.0, 1.0)
    dist = np.linalg.norm(rel - s[..., None] * d, axis=-1)
    k = np.argmin(dist, axis=1)
    start = np.concatenate([[0.0], np.cumsum(length)])
    rows = np.arange(len(points))
    return dist[rows, k], start[k] + s[rows, k] * length[k]


def _inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    x, y = point
    a, b = polygon, np.roll(polygon, -1, 0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    xs = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(
        b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1]
    )
    return bool(np.sum(crosses & (xs > x)) % 2)


class _Boundary:
    """The inner cells' boundary edges, oriented with the cells on their left."""

    def __init__(self, inner: Any, tol: float | None):
        nodes, cells = sampled_cells([inner], 1, 1, tol)
        cell, face = boundary_cell_faces(cells, 1, 2)
        ends = cells[cell[:, None], face_corner_lattice(2, 1)[face]]  # t = 0, 1
        centre = nodes[cells].mean(1)[cell]
        a, b = nodes[ends[:, 0]], nodes[ends[:, 1]]
        left = (b[:, 0] - a[:, 0]) * (centre[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            centre[:, 0] - a[:, 0]
        ) > 0
        self.reversed = ~left  # walking a -> b means t from 1 to 0
        self.start = np.where(left, ends[:, 0], ends[:, 1])
        self.end = np.where(left, ends[:, 1], ends[:, 0])
        self.cell, self.face, self.nodes = cell, face, nodes
        self.t0 = ends[:, 0]  # the inner face's t = 0 end
        self.mid = np.zeros((len(cell), nodes.shape[1]))
        for f in np.unique(face):
            sel = face == f
            self.mid[sel] = inner.points(face_points(f, np.array([0.5])), cell[sel])[
                :, 0
            ]

    def loops(self) -> list[list[int]]:
        """The boundary loops, as lists of edge indices in walking order."""
        following = {}
        for e, s in enumerate(self.start):
            if s in following:
                raise ValueError(
                    f"the inner cells' boundary touches itself at node {s}: "
                    "not a manifold"
                )
            following[int(s)] = e
        seen, loops = np.zeros(len(self.start), bool), []
        for e0 in range(len(self.start)):
            if seen[e0]:
                continue
            loop, e = [], e0
            while not seen[e]:
                seen[e] = True
                loop.append(e)
                e = following[int(self.end[e])]
            loops.append(loop)
        return loops


def conforming_quad_fill(
    inner: Any,
    polygon: np.ndarray,
    mesh_size: float | None = None,
    growth: float = 0.3,
    gap: float | None = None,
    fill_holes: bool = False,
    on_tol: float | None = None,
    on_ratio: float = 0.25,
    tol: float | None = None,
    algorithms: tuple = (8, 6, 5),
    gmsh_options: dict | None = None,
    smoothing: int = 30,
    verbose: bool = False,
) -> CoonsCells:
    """Quadrilaterals filling a polygon outside a set of cells, conforming to them.

    Args:
        inner: The cells already there (``n_cells``, ``points``), all inside
            the polygon.
        polygon: ``(n, 2)`` the domain's boundary (any orientation; not
            repeated at the end).
        mesh_size: Largest cell size of the coarse fill, before it is cut in
            two (four times the median free inner edge by default).
        growth: Size growth with the distance to the inner cells: a polygon vertex
            at distance ``d`` from the nearest inner node of size ``h`` gets
            ``min(mesh_size, h + growth d)``.
        gap: In a gap thinner than the cells, the coarse fill is at most
            ``gap`` times the gap's width (a polygon vertex: its distance to
            the nearest inner node; an inner node: its distance to the
            polygon), at least a quarter of the inner edges; None (default):
            off.
        fill_holes: Also fill the inner cells' holes (loops oriented clockwise).
        on_tol: Distance under which a point lies on the polygon (``1e-7``
            of the polygon's diameter by default).
        on_ratio: An inner edge whose ends lie on the polygon is a boundary
            edge if its midpoint is within ``on_ratio`` times its length of
            the polygon (it may cut a polygon corner; the largest such
            distance is printed with ``verbose``).
        tol: Node merge distance of the inner cells (``cell_maps.sampled_cells``).
        algorithms: Gmsh 2D algorithms tried in turn until one meshes and
            its odd edges find their paths.
        gmsh_options: Extra Gmsh options ``{name: value}``.
        smoothing: Laplacian smoothing sweeps of the cut fill's interior
            nodes (a move is kept where it does not lower the quality).
        verbose: Print the regions and cell counts.

    Returns:
        The fill, a :class:`~.cell_maps.CoonsCells` whose curved faces come
        from ``inner``.

    Raises:
        ValueError: If the boundary cannot be traced, a free chain has an odd
            number of edges, or Gmsh fails.
    """
    polygon = np.asarray(polygon, dtype=float)
    if _signed_area(polygon) < 0:
        polygon = polygon[::-1].copy()
    diameter = float(np.linalg.norm(polygon.max(0) - polygon.min(0)))
    on_tol = 1e-7 * diameter if on_tol is None else float(on_tol)
    bnd = _Boundary(inner, tol)
    nodes = bnd.nodes
    length = np.linalg.norm(nodes[bnd.end] - nodes[bnd.start], axis=1)
    d_ends = _project(np.vstack([nodes[bnd.start], nodes[bnd.end], bnd.mid]), polygon)[
        0
    ]
    d_ends = d_ends.reshape(3, len(bnd.start))
    # both ends on the polygon and the edge close to it: a curved edge across
    # a polygon corner is on the boundary, a chord across a notch is not
    on = (d_ends[0] < on_tol) & (d_ends[1] < on_tol) & (d_ends[2] < on_ratio * length)
    #: the domain's largest departure from the polygon, along those edges
    deviation = float(np.max(d_ends[2][on], initial=0.0))
    if mesh_size is None:
        mesh_size = 4.0 * float(np.median(length[~on]))
    # size at an inner node: the mean length of its free edges
    size = np.zeros(len(nodes))
    count = np.zeros(len(nodes))
    for ends in (bnd.start, bnd.end):
        np.add.at(size, ends[~on], length[~on])
        np.add.at(count, ends[~on], 1.0)
    size = np.where(count > 0, size / np.maximum(count, 1.0), 0.0)
    if gap is not None:
        # a thin gap to the polygon: the coarse fill no larger than gap x its width
        free = np.nonzero(size > 0)[0]
        width = _project(nodes[free], polygon)[0]
        size[free] = (
            np.minimum(2.0 * size[free], np.maximum(gap * width, 0.25 * size[free]))
            / 2.0
        )

    # chains (free edges between two polygon points) and free loops
    chains, free_loops, hole_loops = [], [], []
    for loop in bnd.loops():
        flags = on[loop]
        if not flags.any():
            ring = nodes[bnd.start[loop]]
            (free_loops if _signed_area(ring) > 0 else hole_loops).append(loop)
            continue
        k0 = int(np.nonzero(flags)[0][0])
        rolled = loop[k0:] + loop[:k0]
        chain = []
        for e in rolled + [rolled[0]]:
            if on[e]:
                if chain:
                    chains.append(chain)
                chain = []
            else:
                chain.append(e)
    # the polygon with the chains' ends inserted
    perimeter = float(np.sum(np.linalg.norm(np.roll(polygon, -1, 0) - polygon, axis=1)))
    vertex_s = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.roll(polygon, -1, 0) - polygon, axis=1))]
    )[:-1]
    ends_nodes = np.array(
        [[bnd.start[c[0]], bnd.end[c[-1]]] for c in chains], dtype=int
    ).reshape(-1, 2)
    if len(ends_nodes):
        dist, s_ends = _project(nodes[ends_nodes.reshape(-1)], polygon)
        if dist.max() > on_tol:
            raise ValueError(f"a chain ends {dist.max():.2e} off the polygon")
        s_ends = s_ends.reshape(-1, 2)

    regions = []  # (outer items, hole loops); item ("chain", k) or ("arc", s0, s1)
    if chains:
        # endpoints in arc-length order: A (chain start, where the walk leaves
        # the polygon) and B (chain end, where it comes back)
        marks = sorted(
            [(s_ends[k, 0], "A", k) for k in range(len(chains))]
            + [(s_ends[k, 1], "B", k) for k in range(len(chains))]
        )
        position = {(kind, k): i for i, (_, kind, k) in enumerate(marks)}
        used = np.zeros(len(chains), bool)
        for k0 in range(len(chains)):
            if used[k0]:
                continue
            items, k = [], k0
            while not used[k]:
                used[k] = True
                items.append(("chain", k))
                i = position[("A", k)]
                nxt = marks[(i + 1) % len(marks)]
                if nxt[1] != "B":
                    raise ValueError(
                        "two chains leave the polygon in a row: the cells overlap "
                        "or a boundary edge on the polygon was missed (on_tol)"
                    )
                items.append(("arc", s_ends[k, 0], s_ends[nxt[2], 1]))
                k = nxt[2]
            regions.append([items, []])
    else:
        regions.append([[("arc", 0.0, perimeter)], []])

    def ring_of(items: list) -> np.ndarray:
        pts = []
        for item in items:
            if item[0] == "chain":
                pts.extend(nodes[bnd.end[e]] for e in reversed(chains[item[1]]))
            else:
                pts.extend(
                    _arc_points(polygon, vertex_s, perimeter, item[1], item[2], on_tol)
                )
        return np.asarray(pts)

    rings = [polygon if not chains else ring_of(items) for items, _ in regions]
    for loop in free_loops:
        point = nodes[bnd.start[loop[0]]]
        owner = [i for i, ring in enumerate(rings) if _inside(point, ring)]
        if len(owner) != 1:
            raise ValueError("a free boundary loop lies in no fill region")
        regions[owner[0]][1].append(loop)
    if fill_holes:
        for loop in hole_loops:
            regions.append([[("loop", loop)], []])
    if verbose:
        print(
            f"fill: {len(regions)} regions, {len(chains)} chains, "
            f"{len(free_loops)} free loops, {len(hole_loops)} holes "
            f"({'filled' if fill_holes else 'kept'}), {int(on.sum())} edges on the "
            f"polygon (at most {deviation:.1e} off it)"
        )
    return _gmsh_fill(
        inner,
        bnd,
        chains,
        regions,
        polygon,
        vertex_s,
        perimeter,
        2.0 * size,
        float(mesh_size),
        float(growth),
        gap,
        algorithms,
        on_tol,
        gmsh_options or {},
        int(smoothing),
        verbose,
    )


def _arc_points(polygon, vertex_s, perimeter, s0, s1, margin=0.0) -> list:
    """Polygon vertices between arc lengths ``s0`` and ``s1`` (CCW), ``margin`` in."""
    span = (s1 - s0) % perimeter
    if span == 0.0:
        span = perimeter
    margin = max(float(margin), 1e-12 * perimeter)
    rel = (vertex_s - s0) % perimeter
    keep = np.nonzero((rel > margin) & (rel < span - margin))[0]
    return [polygon[i] for i in keep[np.argsort(rel[keep])]]


def _gmsh_fill(
    inner,
    bnd,
    chains,
    regions,
    polygon,
    vertex_s,
    perimeter,
    size,
    mesh_size,
    growth,
    gap,
    algorithms,
    on_tol,
    gmsh_options,
    smoothing,
    verbose,
) -> CoonsCells:
    """The coarse fill (Gmsh), every element then cut into quadrilaterals."""
    from scipy.spatial import cKDTree

    from scimba_jax.mapping.macro_mesh import _gmsh_chatter_as_warnings, _gmsh_session

    nodes = bnd.nodes
    used_nodes = np.nonzero(size > 0)[0]
    tree = cKDTree(nodes[used_nodes])
    with _gmsh_session("quad_fill", "conforming_quad_fill") as gmsh:
        geo = gmsh.model.geo
        point_of: dict[int, int] = {}
        pairs: dict[int, tuple] = {}  # fixed line -> (first edge, second edge)
        singles: dict[int, tuple] = {}  # fixed line -> (edge,), never cut

        def inner_point(n: int) -> int:
            if n not in point_of:
                x, y = nodes[n]
                point_of[n] = geo.addPoint(float(x), float(y), 0.0, float(size[n]))
            return point_of[n]

        # a polygon vertex is not coarser than its sides (dense vertices: a
        # graded fill rather than flat elements along the boundary)
        side = np.linalg.norm(np.roll(polygon, -1, 0) - polygon, axis=1)
        vertex_side = np.minimum(side, np.roll(side, 1))
        vertex_tree = cKDTree(polygon)

        def wall_point(x: np.ndarray) -> int:
            d, k = tree.query(x)
            h = min(mesh_size, float(size[used_nodes[k]]) + growth * float(d))
            if gap is not None:
                h = min(h, max(gap * float(d), 0.25 * float(size[used_nodes[k]])))
            dv, kv = vertex_tree.query(x)
            if dv < 1e-12 * perimeter:
                h = min(h, 2.0 * float(vertex_side[kv]))
            return geo.addPoint(float(x[0]), float(x[1]), 0.0, h)

        free_edges = np.concatenate(
            [np.asarray(c, int) for c in chains]
            + [np.asarray(h, int) for _, holes in regions for h in holes]
            + [
                np.asarray(i[1], int)
                for items, _ in regions
                for i in items
                if i[0] == "loop"
            ]
            + [np.zeros(0, int)]
        )
        obstacles = (
            np.vstack([polygon, nodes[bnd.start[free_edges]]]),
            np.vstack([np.roll(polygon, -1, 0), nodes[bnd.end[free_edges]]]),
        )

        def fixed(edges: list) -> list[int]:
            """Inner edges walked backwards (the fill on their left), in pairs."""
            ends = np.asarray(edges, int)
            if np.any(
                _crossings(
                    nodes[bnd.start[ends]],
                    nodes[bnd.end[ends]],
                    polygon,
                    np.roll(polygon, -1, 0),
                )
            ):
                raise ValueError(
                    "an inner edge's chord crosses the polygon (a gap thinner than "
                    "the edge's sagitta): Gmsh's 1D mesh would intersect itself"
                )
            tags = []
            for group in _pairing(list(reversed(edges)), bnd, obstacles):
                a, b = int(bnd.end[group[0]]), int(bnd.start[group[-1]])
                tag = geo.addLine(inner_point(a), inner_point(b))
                (pairs if len(group) == 2 else singles)[tag] = group
                tags.append(tag)
            return tags

        def polyline(points: list[int], closed: bool = False) -> list[int]:
            ends = points[1:] + points[:1] if closed else points[1:]
            return [geo.addLine(p, q) for p, q in zip(points, ends)]

        for items, holes in regions:
            lines = []
            if items[0][0] == "arc" and len(items) == 1:  # the whole polygon
                lines = polyline([wall_point(x) for x in polygon], closed=True)
            for n_item, item in enumerate(items):
                if item[0] == "chain":
                    lines += fixed(chains[item[1]])
                elif item[0] == "loop":
                    lines += fixed(item[1])
                elif len(items) > 1:
                    # from the previous chain's start to the next chain's end
                    a_node = int(bnd.start[chains[items[n_item - 1][1]][0]])
                    b_node = int(
                        bnd.end[chains[items[(n_item + 1) % len(items)][1]][-1]]
                    )
                    arc_xy = _arc_points(
                        polygon, vertex_s, perimeter, item[1], item[2], on_tol
                    )
                    lines += polyline(
                        [inner_point(a_node)]
                        + [wall_point(x) for x in arc_xy]
                        + [inner_point(b_node)]
                    )
            loops = [geo.addCurveLoop(lines)]
            loops += [geo.addCurveLoop(fixed(hole)) for hole in holes]
            geo.addPlaneSurface(loops)
        geo.synchronize()
        for tag in [*pairs, *singles]:
            gmsh.model.mesh.setTransfiniteCurve(tag, 2)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        for name, value in gmsh_options.items():
            gmsh.option.setNumber(name, value)
        split = {}  # fixed line's node pair -> middle inner node
        failure = None
        for algorithm in algorithms:
            gmsh.model.mesh.clear()
            gmsh.option.setNumber("Mesh.Algorithm", algorithm)
            try:
                with _gmsh_chatter_as_warnings("conforming_quad_fill"):
                    gmsh.model.mesh.generate(2)
            except Exception as error:  # Gmsh raises a bare Exception
                failure = error
                continue
            types, _, element_nodes = gmsh.model.mesh.getElements(2)
            kinds = dict(zip([int(t) for t in types], element_nodes))
            elements = [
                np.asarray(kinds.get(k, []), np.int64).reshape(-1, k + 1)
                for k in (2, 3)
            ]
            inner_of = {
                int(gmsh.model.mesh.getNodes(0, p)[0][0]): n
                for n, p in point_of.items()
            }
            node_tags, coords, _ = gmsh.model.mesh.getNodes()
            xyz = np.zeros((int(node_tags.max()) + 1, 2))
            xyz[np.asarray(node_tags, int)] = np.asarray(coords).reshape(-1, 3)[:, :2]
            for tag, (first, _) in pairs.items():
                ends = gmsh.model.mesh.getNodes(1, tag, includeBoundary=True)[0]
                split[frozenset(int(v) for v in ends)] = int(bnd.start[first])
            whole = {
                frozenset(
                    int(v)
                    for v in gmsh.model.mesh.getNodes(1, tag, includeBoundary=True)[0]
                )
                for tag in singles
            }
            for tag, n in inner_of.items():  # bit-exact inner corners
                xyz[tag] = nodes[n]
            elements = _flipped_ears(elements, xyz)
            try:
                fill = _subdivided(
                    inner, bnd, elements, xyz, dict(inner_of), split, whole, smoothing
                )
            except ValueError as error:  # an odd edge's path: another mesh
                failure = error
                continue
            if verbose:
                print(
                    f"fill: Gmsh coarse fill (algorithm {algorithm}) "
                    f"{len(elements[1])} quadrilaterals, {len(elements[0])} triangles, "
                    f"each cut into 4 or 3; {len(whole)} odd inner edges kept whole"
                )
            return fill
    raise ValueError(f"no conforming fill (Gmsh algorithms {algorithms}): {failure}")


def _crossings(
    a: np.ndarray, b: np.ndarray, p: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """Whether segment ``a_i b_i`` properly crosses any segment ``p_j q_j``."""
    if not len(a) or not len(p):
        return np.zeros(len(a), bool)

    def side(o, u, v):
        return (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (
            u[..., 1] - o[..., 1]
        ) * (v[..., 0] - o[..., 0])

    a, b = a[:, None], b[:, None]
    p, q = p[None], q[None]
    tol = (
        1e-12 * float(np.max(np.abs(np.concatenate([a.ravel(), p.ravel()]))) + 1.0) ** 2
    )
    s1, s2 = side(a, b, p), side(a, b, q)
    s3, s4 = side(p, q, a), side(p, q, b)
    hit = (s1 * s2 < -tol) & (s3 * s4 < -tol)
    return np.any(hit, axis=1)


def _pairing(
    edges: list, bnd: Any, obstacles: tuple, max_turn: float = 45.0
) -> list[tuple]:
    """Consecutive inner edges grouped in pairs, as few single edges as possible."""
    nodes = bnd.nodes
    d = nodes[bnd.start[edges]] - nodes[bnd.end[edges]]  # walked backwards
    heading = np.arctan2(d[:, 1], d[:, 0])
    turn = np.degrees((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)
    n = len(edges)
    first, second = np.asarray(edges[:-1]), np.asarray(edges[1:])
    crosses = _crossings(
        nodes[bnd.end[first]], nodes[bnd.start[second]], obstacles[0], obstacles[1]
    )
    turn = np.where(crosses, -np.inf, turn)
    cost, choice = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    cost[0] = 0.0
    for i in range(1, n + 1):
        cost[i], choice[i] = cost[i - 1] + 1.0, 1
        if i >= 2 and turn[i - 2] >= -max_turn and cost[i - 2] < cost[i]:
            cost[i], choice[i] = cost[i - 2], 2
    groups, i = [], n
    while i > 0:
        groups.append(tuple(edges[i - choice[i] : i]))
        i -= choice[i]
    return groups[::-1]


def _whole_paths(elements: list, whole: set, inner_lines: set) -> set:
    """Edges kept whole: each odd inner edge and a path of quads to the boundary."""
    owner: dict = {}
    for kind, cells in enumerate(elements):
        for k, cell in enumerate(cells):
            for i in range(len(cell)):
                key = frozenset((int(cell[i]), int(cell[(i + 1) % len(cell)])))
                owner.setdefault(key, []).append((kind, k))
    kept, used = set(whole), set()
    for start in whole:
        ((kind, k),) = owner[start]
        if kind == 0:
            raise ValueError("an odd inner edge borders a triangle of the coarse fill")
        # breadth-first search over (quad, entry edge), through quads only
        queue, parent, goal = [(k, start)], {(k, start): None}, None
        while queue and goal is None:
            nxt = []
            for k, entry in queue:
                cell = elements[1][k]
                for i in range(4):
                    edge = frozenset((int(cell[i]), int(cell[(i + 1) % 4])))
                    if edge == entry or edge in kept:
                        continue
                    others = [o for o in owner[edge] if o != (1, k)]
                    if not others:
                        if edge not in inner_lines:  # a polygon side
                            goal = (k, entry, edge)
                            break
                        continue
                    kind2, k2 = others[0]
                    if kind2 == 1 and k2 not in used and (k2, edge) not in parent:
                        parent[(k2, edge)] = (k, entry)
                        nxt.append((k2, edge))
                if goal is not None:
                    break
            queue = nxt
        if goal is None:
            raise ValueError(
                "no path of quadrilaterals from an odd inner edge to the boundary"
            )
        k, entry, exit_ = goal
        kept.add(exit_)
        state = (k, entry)
        while state is not None:
            used.add(state[0])
            kept.add(state[1])
            state = parent[state]
    return kept


def _subdivided(
    inner, bnd, elements, xyz, inner_of, split, whole, smoothing
) -> CoonsCells:
    """Every coarse element cut through its edges' midpoints and its centre."""
    kept = _whole_paths(elements, whole, set(split) | set(whole)) if whole else set()
    points = [np.asarray(x) for x in xyz]
    inner_tag = {n: t for t, n in inner_of.items()}
    middle: dict = {}

    def mid(a: int, b: int) -> int:
        key = frozenset((a, b))
        if key in kept:
            return -1
        if key not in middle:
            if key in split:
                n = split[key]
                if n not in inner_tag:
                    points.append(bnd.nodes[n])
                    inner_tag[n] = len(points) - 1
                    inner_of[len(points) - 1] = n
                middle[key] = inner_tag[n]
            else:
                points.append(0.5 * (points[a] + points[b]))
                middle[key] = len(points) - 1
        return middle[key]

    quads = []
    for cells in elements:
        for cell in cells:
            p = np.array([points[v] for v in cell])
            area = np.sum(
                p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]
            )
            cell = [int(v) for v in (cell if area > 0 else cell[::-1])]
            n = len(cell)
            mids = [mid(cell[i], cell[(i + 1) % n]) for i in range(n)]
            n_whole = sum(m < 0 for m in mids)
            if n_whole == 0:
                points.append(p.mean(0))
                g = len(points) - 1
                quads += [[cell[i], mids[i], g, mids[i - 1]] for i in range(n)]
                continue
            if n != 4 or n_whole != 2:
                raise ValueError(f"a coarse element with {n_whole} whole edges of {n}")
            w = [i for i in range(4) if mids[i] < 0]
            if w[1] - w[0] == 2:  # opposite whole edges: two quads, mid to mid
                i = (w[0] + 1) % 4  # the first cut edge
                quads += [
                    [cell[i], mids[i], mids[(i + 2) % 4], cell[(i + 3) % 4]],
                    [mids[i], cell[(i + 1) % 4], cell[(i + 2) % 4], mids[(i + 2) % 4]],
                ]
                continue
            # adjacent whole edges meeting at corner c: three quads around g
            c = 0 if w == [0, 3] else w[0] + 1
            c0, c1, c2, c3 = (cell[(c + r) % 4] for r in range(4))
            m2, m3 = mids[(c + 1) % 4], mids[(c + 2) % 4]
            points.append(p.mean(0))
            g = len(points) - 1
            quads += [[c0, c1, m2, g], [m2, c2, m3, g], [m3, c3, c0, g]]
    quads = np.asarray(quads, dtype=np.int64)
    xyz = _smoothed(quads, np.asarray(points), smoothing)
    tensor = quads[:, [0, 3, 1, 2]]  # counter-clockwise -> tensor corner order
    edge_of = {}
    for e, (a, b) in enumerate(zip(bnd.start, bnd.end)):
        edge_of[(int(a), int(b))] = edge_of[(int(b), int(a))] = e
    rows = []
    # local face -> its tensor corners, in increasing tangential coordinate
    for face, (i, j) in {0: (0, 1), 1: (2, 3), 2: (0, 2), 3: (1, 3)}.items():
        for c in range(len(tensor)):
            a = inner_of.get(int(tensor[c, i]))
            b = inner_of.get(int(tensor[c, j]))
            e = None if a is None or b is None else edge_of.get((a, b))
            if e is not None:
                rows.append(
                    (c, face, int(bnd.cell[e]), int(bnd.face[e]), int(a != bnd.t0[e]))
                )
    return CoonsCells(xyz[tensor], inner, np.asarray(rows, dtype=int).reshape(-1, 5))


def _corner_quality(points: np.ndarray) -> float:
    """Smallest scaled Jacobian at the corners of a polygon (counter-clockwise)."""
    return float(_cell_quality(np.arange(len(points))[None], points)[0])


def _cell_quality(quads: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Smallest corner quality (scaled Jacobian) of each counter-clockwise quad."""
    p = xyz[quads]
    nxt, prv = np.roll(p, -1, 1) - p, np.roll(p, 1, 1) - p
    cross = nxt[..., 0] * prv[..., 1] - nxt[..., 1] * prv[..., 0]
    norms = np.linalg.norm(nxt, axis=-1) * np.linalg.norm(prv, axis=-1)
    return np.min(cross / np.maximum(norms, 1e-300), axis=1)


def _smoothed(quads: np.ndarray, xyz: np.ndarray, iterations: int) -> np.ndarray:
    """Laplacian smoothing of the interior nodes, a move kept where it helps."""
    if iterations <= 0:
        return xyz
    edges = np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    key = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = np.zeros(len(xyz), bool)
    boundary[key[counts[inverse] == 1].ravel()] = True
    used = np.zeros(len(xyz), bool)
    used[quads.ravel()] = True
    free = used & ~boundary
    both = np.concatenate([edges, edges[:, ::-1]])
    degree = np.bincount(both[:, 0], minlength=len(xyz)).astype(float)
    cell_of = np.repeat(np.arange(len(quads)), 4)
    xyz = xyz.copy()
    for _ in range(iterations):
        total = np.zeros_like(xyz)
        np.add.at(total, both[:, 0], xyz[both[:, 1]])
        target = np.where(free[:, None], total / np.maximum(degree, 1.0)[:, None], xyz)
        before = _cell_quality(quads, xyz)
        trial = target
        after = _cell_quality(quads, trial)
        worst_before = np.full(len(xyz), np.inf)
        worst_after = np.full(len(xyz), np.inf)
        np.minimum.at(worst_before, quads.ravel(), before[cell_of])
        np.minimum.at(worst_after, quads.ravel(), after[cell_of])
        keep = free & (worst_after >= worst_before)
        if not keep.any():
            break
        xyz[keep] = trial[keep]
    return xyz


def _flipped_ears(elements: list, xyz: np.ndarray, flat: float = 150.0) -> list:
    """Re-cut the cells with two boundary edges at a nearly straight vertex."""

    def ccw(cell: list) -> list:
        p = xyz[cell]
        area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        return list(cell) if area > 0 else list(cell[::-1])

    cells = [ccw([int(v) for v in c]) for kind in elements for c in kind]
    limit = np.sin(np.radians(180.0 - flat))
    owner: dict = {}
    for k, cell in enumerate(cells):
        for i in range(len(cell)):
            owner.setdefault(
                frozenset((cell[i], cell[(i + 1) % len(cell)])), []
            ).append(k)
    for k in range(len(cells)):
        cell = cells[k]
        if len(cell) != 4:
            continue
        # a quadrilateral flat at a boundary vertex: two triangles
        for i in range(4):
            a, v, b, c = (cell[(i + r) % 4] for r in (-1, 0, 1, 2))
            quality = _corner_quality(xyz[[v, b, c, a]])
            if (
                len(owner[frozenset((a, v))]) == 1
                and len(owner[frozenset((v, b))]) == 1
                and quality < limit
                and min(_corner_quality(xyz[t]) for t in ([a, v, c], [v, b, c]))
                > quality
            ):
                cells[k] = [a, v, c]
                cells.append([v, b, c])
                break
    done: set = set()
    while True:
        owner: dict = {}
        for k, cell in enumerate(cells):
            for i in range(len(cell)):
                owner.setdefault(
                    frozenset((cell[i], cell[(i + 1) % len(cell)])), []
                ).append(k)
        target = None
        for k, cell in enumerate(cells):
            if len(cell) != 3:
                continue
            if tuple(sorted(cell)) in done:
                continue
            for i in range(3):
                a, v, b = cell[i - 1], cell[i], cell[(i + 1) % 3]
                if (
                    len(owner[frozenset((a, v))]) == 1
                    and len(owner[frozenset((v, b))]) == 1
                    and len(owner[frozenset((a, b))]) == 2
                    and _corner_quality(xyz[[v, b, a]]) < limit
                ):
                    target = (k, a, v, b)
                    break
            if target is not None:
                break
        if target is None:
            break
        k, a, v, b = target
        done.add(tuple(sorted(cells[k])))
        j = [o for o in owner[frozenset((a, b))] if o != k][0]
        n = cells[j]
        s = n.index(b)
        rest = [n[(s + r) % len(n)] for r in range(1, len(n) - 1)]  # after b, before a
        if len(rest) == 1:
            options = [[[a, v, rest[0]], [v, b, rest[0]]]]
        else:
            n1, n2 = rest
            options = [[[v, b, n1], [n1, n2, a, v]], [[v, b, n1, n2], [n2, a, v]]]
        current = min(_corner_quality(xyz[c]) for c in (cells[k], cells[j]))
        best = max(options, key=lambda o: min(_corner_quality(xyz[c]) for c in o))
        if min(_corner_quality(xyz[c]) for c in best) > current:
            cells = [c for idx, c in enumerate(cells) if idx not in (k, j)] + best
    triangles = np.asarray([c for c in cells if len(c) == 3], np.int64).reshape(-1, 3)
    quads = np.asarray([c for c in cells if len(c) == 4], np.int64).reshape(-1, 4)
    return [triangles, quads]
