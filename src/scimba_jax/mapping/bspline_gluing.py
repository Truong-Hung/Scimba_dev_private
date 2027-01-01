"""G^1 gluing of tensor-product B-spline patches (``numpy``, set-up code).

A multi-patch geometry is a dictionary of :class:`BSplineSurface` s and the
list of its interfaces, which the construction of the patches knows (which
edge meets which, and which way): :func:`edge_interface` turns that into the
change of parameter between the two edges (one may be a sub-curve of the
other). The knot vectors along each interface are then made equal by exact
knot insertion (:func:`conform`), and :func:`glue_g1` makes the
cross-boundary derivatives of the two sides colinear along the whole
interface (the isoparametric lines that cross it keep their tangent) by
moving only the control points next to it (Tokamesh, Inria RR-9230, eq. 32).

Edges are named ``"u0"``, ``"u1"`` (``u = 0, 1``, along ``v``), ``"v0"``,
``"v1"`` (``v = 0, 1``, along ``u``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from scimba_jax.mapping.bsplines import (
    BSplineCurve,
    BSplineSurface,
    clamped,
    insert_knot,
)
from scimba_jax.splines.knots import greville, multiplicity

EDGES = ("u0", "u1", "v0", "v1")
_GLUE_TOL = 1e-11
"""Two knots of the patches being glued closer than this are one knot."""


def _axis(edge: str) -> int:
    """The direction held fixed on ``edge`` (0 for ``u``, 1 for ``v``)."""
    return 0 if edge[0] == "u" else 1


def _knots(surface: BSplineSurface, axis: int) -> np.ndarray:
    return np.asarray(surface.knots_u if axis == 0 else surface.knots_v)


def clamped_surface(surface: BSplineSurface) -> BSplineSurface:
    """A surface with its periodic directions made open, the same surface.

    Args:
        surface: A surface.

    Returns:
        The surface with clamped knots in every direction (:func:`clamped`
        on each line of control points); a periodic direction becomes a slit
        whose two edges coincide.
    """
    points = np.asarray(surface.control_points)
    knots = [_knots(surface, 0), _knots(surface, 1)]
    for axis in (0, 1):
        if not surface.periodic[axis]:
            continue
        lines = np.moveaxis(points, axis, 0)
        curves = [
            clamped(
                BSplineCurve(
                    lines[:, k], knots[axis], surface.degrees[axis], periodic=True
                )
            )
            for k in range(lines.shape[1])
        ]
        lines = np.stack([np.asarray(c.control_points) for c in curves], 1)
        points = np.moveaxis(lines, 0, axis)
        knots[axis] = np.asarray(curves[0].knots)
    return BSplineSurface(points, knots[0], knots[1], surface.degrees)


def insert_surface_knot(
    surface: BSplineSurface, axis: int, u: float, times: int = 1
) -> BSplineSurface:
    """A knot inserted in one direction of an open surface, the same surface.

    Args:
        surface: An open (clamped) surface.
        axis: 0 for ``u``, 1 for ``v``.
        u: The knot.
        times: How many times.

    Returns:
        The surface with the new knot.
    """
    points = np.moveaxis(np.asarray(surface.control_points), axis, 0)
    knots, points = insert_knot(
        _knots(surface, axis), points, surface.degrees[axis], u, times
    )
    points = np.moveaxis(points, 0, axis)
    other = _knots(surface, 1 - axis)
    pair = (knots, other) if axis == 0 else (other, knots)
    return BSplineSurface(points, *pair, surface.degrees)


def edge_curve(surface: BSplineSurface, edge: str) -> BSplineCurve:
    """The boundary curve of an open surface on ``edge``.

    Args:
        surface: An open surface.
        edge: ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``.

    Returns:
        The curve, parametrised by the other variable.
    """
    axis = _axis(edge)
    points = np.moveaxis(np.asarray(surface.control_points), axis, 0)
    row = points[0] if edge[1] == "0" else points[-1]
    return BSplineCurve(row, _knots(surface, 1 - axis), surface.degrees[1 - axis])


def _edge_uv(edge: str, w: np.ndarray) -> np.ndarray:
    uv = np.empty((len(w), 2))
    axis = _axis(edge)
    uv[:, axis] = 0.0 if edge[1] == "0" else 1.0
    uv[:, 1 - axis] = w
    return uv


def _outward(surface: BSplineSurface, edge: str, w: np.ndarray) -> tuple:
    """Points of ``edge`` and the cross-boundary derivative pointing out."""
    d = np.asarray(surface.derivatives(np.asarray(_edge_uv(edge, w)), 1))
    cross = d[1, 0] if _axis(edge) == 0 else d[0, 1]
    return d[0, 0], (cross if edge[1] == "1" else -cross)


class Interface(NamedTuple):
    """Two edges (or parts of them) that are one curve.

    On the common part, edge ``b`` at ``alpha w + beta`` is edge ``a`` at
    ``w``, for ``w`` in ``range_a``.

    Args:
        a: Name of the first patch.
        edge_a: Its edge.
        b: Name of the second patch (``a`` itself for a slit).
        edge_b: Its edge.
        alpha: Slope of the change of parameter (negative: reversed).
        beta: Its offset.
        range_a: ``(w0, w1)`` the common part in ``a``'s parameter.
    """

    a: str
    edge_a: str
    b: str
    edge_b: str
    alpha: float
    beta: float
    range_a: tuple[float, float]

    def to_b(self, w: Any) -> Any:
        """``a``'s edge parameter mapped to ``b``'s."""
        return self.alpha * np.asarray(w) + self.beta

    @property
    def range_b(self) -> tuple[float, float]:
        """The common part in ``b``'s parameter, increasing."""
        ends = sorted(self.to_b(np.asarray(self.range_a)))
        return float(ends[0]), float(ends[1])


def _project(curve: BSplineCurve, points: np.ndarray, guess: np.ndarray, n=4):
    """Newton on the parameter of the closest point of ``curve``."""
    w = guess.copy()
    for _ in range(n):
        d = np.asarray(curve.derivatives(np.asarray(w), 2))
        r = d[0] - points
        num = np.sum(r * d[1], 1)
        den = np.sum(d[1] * d[1], 1) + np.sum(r * d[2], 1)
        w = np.clip(w - num / np.where(np.abs(den) > 0, den, 1.0), 0.0, 1.0)
    d = np.asarray(curve(np.asarray(w)))
    return w, np.linalg.norm(d - points, axis=1)


def edge_interface(
    surfaces: dict,
    a: str,
    edge_a: str,
    b: str,
    edge_b: str,
    reverse: bool = False,
    tol: float = 1e-7,
) -> Interface:
    """The interface between two edges known to share a stretch of curve.

    The caller says which edges meet and whether they run the same way (what
    the construction of the patches knows, e.g. from a Reeb graph). One
    edge may be a sub-curve of the other (an exact split); the change of
    parameter is found from the ends: each end of one edge that lies on the
    other is projected on it (Newton, to rounding).

    Args:
        surfaces: ``{name: BSplineSurface}``, open.
        a: The first patch.
        edge_a: Its edge.
        b: The second patch (``a`` itself for a slit).
        edge_b: Its edge.
        reverse: Whether ``b``'s edge runs against ``a``'s.
        tol: Distance under which an end lies on the other edge, relative to
            the length of the edges' control polygon.

    Returns:
        The interface.

    Raises:
        ValueError: If no stretch is common to the two edges.
    """
    ca, cb = edge_curve(surfaces[a], edge_a), edge_curve(surfaces[b], edge_b)
    size = float(
        np.sum(np.linalg.norm(np.diff(np.asarray(ca.control_points), axis=0), axis=1))
    )
    dense = np.linspace(0.0, 1.0, 2001)
    pairs = []
    for this, other, flip in ((ca, cb, False), (cb, ca, True)):
        ends = np.asarray(this(np.array([0.0, 1.0])))
        samples = np.asarray(other(dense))
        guess = dense[
            np.argmin(np.linalg.norm(samples[None] - ends[:, None], axis=2), 1)
        ]
        w, dist = _project(other, ends, guess)
        # a closed edge (a periodic direction made open) has its seam at
        # both 0 and 1: an end landing there pairs with both
        closed = np.linalg.norm(samples[0] - samples[-1]) < tol * size
        for end, (wk, dk) in zip((0.0, 1.0), zip(w, dist)):
            if dk >= tol * size:
                continue
            at = [0.0, 1.0] if closed and min(wk, 1.0 - wk) < 1e-6 else [float(wk)]
            pairs.extend((x, end) if flip else (end, x) for x in at)
    best = None
    for i, (wa0, wb0) in enumerate(pairs):
        for wa1, wb1 in pairs[i + 1 :]:
            if abs(wa1 - wa0) < 1e-9:
                continue
            alpha = (wb1 - wb0) / (wa1 - wa0)
            if (alpha < 0) != reverse or abs(alpha) < 1e-9:
                continue
            if best is None or abs(wa1 - wa0) > best[0]:
                best = (abs(wa1 - wa0), alpha, wb0 - alpha * wa0)
    if best is None:
        raise ValueError(f"{a}.{edge_a} and {b}.{edge_b} share no stretch of curve")
    _, alpha, beta = best
    lo, hi = sorted([(0.0 - beta) / alpha, (1.0 - beta) / alpha])
    snap = [
        float(np.round(r)) if abs(r - np.round(r)) < 1e-9 else float(r)
        for r in (max(0.0, lo), min(1.0, hi))
    ]
    f = Interface(a, edge_a, b, edge_b, float(alpha), float(beta), (snap[0], snap[1]))
    w = np.linspace(*f.range_a, 64)
    gap = np.linalg.norm(np.asarray(ca(w)) - np.asarray(cb(f.to_b(w))), axis=1)
    if np.max(gap) > 1e-2 * size:
        raise ValueError(
            f"{a}.{edge_a} and {b}.{edge_b}: {np.max(gap):.2e} apart on their "
            "common part"
        )
    return f


def _interior(knots: np.ndarray, lo: float, hi: float) -> list:
    """``(knot, multiplicity)`` of the knots strictly inside ``[lo, hi]``."""
    return [
        (float(u), multiplicity(knots, u, _GLUE_TOL))
        for u in np.unique(knots)
        if lo + 1e-11 < u < hi - 1e-11
    ]


def _insert_up_to(surface: BSplineSurface, axis: int, u: float, m: int):
    """``u`` inserted until its multiplicity is ``m`` (at most the degree)."""
    if not 1e-12 < u < 1.0 - 1e-12:
        return surface, False
    have = multiplicity(_knots(surface, axis), u, _GLUE_TOL)
    want = min(m, surface.degrees[axis])
    if have >= want:
        return surface, False
    return insert_surface_knot(surface, axis, u, want - have), True


def conform(surfaces: dict, interfaces: list, max_rounds: int = 20) -> dict:
    """Knots inserted until both sides of every interface share their knots.

    The knot insertion is exact. Each side gets the other's knots on the
    common part, and the ends of the common part that are inside an edge
    get multiplicity ``p``: the edge's control points split there, and
    those of the common part match the other side's one to one. Then the
    matched edge control points are set to their mean, which closes a small
    gap between two patches built separately.

    Args:
        surfaces: ``{name: BSplineSurface}``, open.
        interfaces: The interfaces (:func:`edge_interface`).
        max_rounds: Passes over the interfaces (a knot inserted on one side
            of a patch shows on its other interfaces).

    Returns:
        The refined surfaces, their interfaces ``C^0``.

    Raises:
        RuntimeError: If the knots still change after ``max_rounds``.
    """
    surfaces = dict(surfaces)
    for _ in range(max_rounds):
        changed = False
        for f in interfaces:
            from_b = lambda x, f=f: (np.asarray(x) - f.beta) / f.alpha  # noqa: E731
            sides = (
                (f.a, f.edge_a, f.range_a, f.b, f.edge_b, f.range_b, from_b),
                (f.b, f.edge_b, f.range_b, f.a, f.edge_a, f.range_a, f.to_b),
            )
            for dst, e_dst, r_dst, src, e_src, r_src, to_dst in sides:
                ax_d, ax_s = 1 - _axis(e_dst), 1 - _axis(e_src)
                wanted = [(end, surfaces[dst].degrees[ax_d]) for end in r_dst]
                wanted += [
                    (float(to_dst(u)), m)
                    for u, m in _interior(_knots(surfaces[src], ax_s), *r_src)
                ]
                for u, m in wanted:
                    surfaces[dst], did = _insert_up_to(surfaces[dst], ax_d, u, m)
                    changed |= did
        if not changed:
            return _snap(surfaces, interfaces)
    raise RuntimeError("the knot vectors did not settle")


def _snap(surfaces: dict, interfaces: list) -> dict:
    """The matched edge control points of each interface set to their mean.

    That makes the interfaces ``C^0``; the ends of the common part
    (corners) are left.
    """
    points = {k: np.array(s.control_points) for k, s in surfaces.items()}
    for f in interfaces:
        pairs = matched_columns(surfaces, f, tol=np.inf)[1:-1]
        ea = _rows(points[f.a], f.edge_a)[0]
        eb = _rows(points[f.b], f.edge_b)[0]
        mean = 0.5 * (ea[pairs[:, 0]] + eb[pairs[:, 1]])
        ea[pairs[:, 0]] = mean
        eb[pairs[:, 1]] = mean
    return {
        k: BSplineSurface(points[k], s.knots_u, s.knots_v, s.degrees)
        for k, s in surfaces.items()
    }


def matched_columns(surfaces: dict, f: Interface, tol: float = 1e-9) -> np.ndarray:
    """The edge control points of ``a`` and ``b`` that match on the common part.

    Args:
        surfaces: ``{name: BSplineSurface}``, conformed (:func:`conform`).
        f: The interface.
        tol: Largest distance allowed between matched points, relative to
            the size of the edge (``inf``: no check).

    Returns:
        ``(m, 2)`` their indices along the two edges, in ``a``'s order.

    Raises:
        ValueError: If the two sides do not have the same control points
            there (not conformed, or not the same curve).
    """
    sa, sb = surfaces[f.a], surfaces[f.b]
    ax_a, ax_b = 1 - _axis(f.edge_a), 1 - _axis(f.edge_b)
    ga = greville(_knots(sa, ax_a), sa.degrees[ax_a])
    gb = greville(_knots(sb, ax_b), sb.degrees[ax_b])
    lo, hi = f.range_a
    ia = np.flatnonzero((ga > lo - 1e-10) & (ga < hi + 1e-10))
    lo_b, hi_b = f.range_b
    ib = np.flatnonzero((gb > lo_b - 1e-10) & (gb < hi_b + 1e-10))
    if f.alpha < 0:
        ib = ib[::-1]
    if len(ia) != len(ib):
        raise ValueError(f"{f.a}.{f.edge_a} / {f.b}.{f.edge_b}: not conforming")
    pa = np.asarray(edge_curve(sa, f.edge_a).control_points)[ia]
    pb = np.asarray(edge_curve(sb, f.edge_b).control_points)[ib]
    scale = max(1.0, float(np.ptp(pa)))
    if np.max(np.linalg.norm(pa - pb, axis=1)) > tol * scale:
        raise ValueError(
            f"{f.a}.{f.edge_a} / {f.b}.{f.edge_b}: the edge control points differ "
            f"by {np.max(np.linalg.norm(pa - pb, axis=1)):.2e}"
        )
    return np.stack([ia, ib], 1)


def _rows(points: np.ndarray, edge: str) -> tuple[np.ndarray, np.ndarray]:
    """Views on the edge's control points and the next line inwards."""
    lines = np.moveaxis(points, _axis(edge), 0)
    return (lines[0], lines[1]) if edge[1] == "0" else (lines[-1], lines[-2])


def _end_factor(surface: BSplineSurface, edge: str) -> float:
    """``c`` with outward derivative ``c (edge row - next row)``."""
    axis = _axis(edge)
    knots, p = _knots(surface, axis), surface.degrees[axis]
    span = knots[p + 1] - knots[1] if edge[1] == "0" else knots[-2] - knots[-(p + 2)]
    return p / span


def _line_index(shape: tuple, edge: str, j: Any, depth: int) -> tuple:
    """``(i, j)`` indices of control points along a line parallel to an edge.

    The ``j``-th points of the line ``depth`` away from ``edge`` (0: the
    edge itself, 1: the next line inwards).
    """
    j = np.asarray(j)
    n = shape[_axis(edge)]
    k = depth if edge[1] == "0" else n - 1 - depth
    k = np.full_like(j, k)
    return (k, j) if _axis(edge) == 0 else (j, k)


def _coincident_groups(surfaces: dict, interfaces: list) -> dict:
    """``{(name, i, j): group}``: the control points that are one point.

    Union-find over the matched edge control points of every interface.
    """
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f in interfaces:
        pairs = matched_columns(surfaces, f)
        sa = np.asarray(surfaces[f.a].control_points).shape
        sb = np.asarray(surfaces[f.b].control_points).shape
        ia = _line_index(sa, f.edge_a, pairs[:, 0], 0)
        ib = _line_index(sb, f.edge_b, pairs[:, 1], 0)
        for k in range(len(pairs)):
            ka = (f.a, int(ia[0][k]), int(ia[1][k]))
            kb = (f.b, int(ib[0][k]), int(ib[1][k]))
            parent[find(ka)] = find(kb)
    groups: dict = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    return {x: groups[find(x)] for x in parent}


def glue_g1(
    surfaces: dict,
    interfaces: list,
    singular: Any = (),
    radius: float = 0.0,
    fixed_edges: Any = (),
    singular_pairs: int = 0,
    chained: bool = False,
) -> tuple[dict, list]:
    """Cross-boundary derivatives made colinear along every interface.

    For an interface, at each pair of matched edge control points ``j``, the
    two sides' cross-boundary vectors (out of ``a``: ``a_j``, into ``b``:
    ``b_j``, from the control points next to the edge) are replaced by one
    field ``D_j``: its direction the bisector of ``a_j`` and ``b_j``, its
    length ``sqrt(|a_j| |b_j|)``. Side ``a`` then gets ``kappa_a D_j`` and
    side ``b`` ``kappa_b D_j``, ``kappa`` one constant per side (the median
    of its old lengths over the new ones): the two derivatives are
    proportional with a constant ratio along the whole interface, which is
    exact ``G^1`` (Tokamesh eq. 32), and ``C^1`` after a linear change of
    variable across. Gluing an interface that is already so changes nothing.

    The ratio being one constant, the ends of the common part are glued too:
    their control point next to the edge lies on the edge across (a corner),
    and moves with every control point that coincides with it in the other
    patches, so the interfaces stay ``C^0``. A control point on one of the
    ``fixed_edges`` (curves that must stay, such as imposed flux surfaces)
    never moves: at such a pair the derivatives stay the patches' own.

    A control point that an earlier interface has already placed or rests
    on (two interfaces meeting at a vertex) stays where it is, and its partner
    across is placed from it with the same ratio: still exact. When both
    are placed already the pair is left. Around an X-point (eight patch
    corners at one vertex) the constraints cannot all hold, and next to it
    a bisector field can push control points across the corner's edges
    (measured on ITER: folds): the pairs whose edge control point is within
    ``radius`` of a ``singular`` vertex are left as they are. With
    :func:`refine_corners` first, that zone is a few small knot spans.

    With ``singular_pairs``, the pairs next to an end at a singular vertex are
    left by count instead (the first ``singular_pairs`` from that end): after
    :func:`refine_corners` with ``decouple``, the first two pairs act on the
    corner's own knot span only, so the loss stays in the cells at the vertex
    whatever their size.

    With ``chained``, an interface that already has pairs placed on both
    sides by earlier ones (at a vertex where it continues an interface glued
    before, e.g. a slit after the seam it starts from) takes their ratio
    instead of its own: across a regular vertex of valence 4 the two
    interfaces of one line need one ratio for the geometry to be ``C^1`` there
    (the two cells on each side share the derivative along the line).

    Args:
        surfaces: ``{name: BSplineSurface}``, open and conformed
            (:func:`conform`), without T-junctions (:func:`split_junctions`).
        interfaces: The interfaces, in order of priority.
        singular: ``(k, 2)`` vertices where ``G^1`` is given up (X-points).
        radius: The distance to them within which nothing is glued.
        fixed_edges: ``(name, edge)`` whose control points never move.
        singular_pairs: Pairs left next to an end at a singular vertex,
            counted from that end (0: the radius only).
        chained: Take the ratio of the pairs already placed on both sides.

    Returns:
        ``(surfaces, moved)``: the glued surfaces and, per interface, the
        number of matched pairs that were glued.
    """
    points = {k: np.array(s.control_points) for k, s in surfaces.items()}
    groups = _coincident_groups(surfaces, interfaces)
    fixed = set()
    for name, edge in fixed_edges:
        shape = points[name].shape
        j = np.arange(shape[1 - _axis(edge)])
        i0, j0 = _line_index(shape, edge, j, 0)
        for x in zip(i0, j0):
            key = (name, int(x[0]), int(x[1]))
            fixed.update(groups.get(key, [key]))
    locked: set = set()
    singular = np.asarray(singular, dtype=float).reshape(-1, 2)
    moved = []
    for f in interfaces:
        pairs = matched_columns(surfaces, f)
        sa, sb = points[f.a].shape, points[f.b].shape
        ea_i = _line_index(sa, f.edge_a, pairs[:, 0], 0)
        na_i = _line_index(sa, f.edge_a, pairs[:, 0], 1)
        eb_i = _line_index(sb, f.edge_b, pairs[:, 1], 0)
        nb_i = _line_index(sb, f.edge_b, pairs[:, 1], 1)
        ea, na = points[f.a][ea_i], points[f.a][na_i]
        eb, nb = points[f.b][eb_i], points[f.b][nb_i]
        keys_a = [(f.a, int(i), int(j)) for i, j in zip(*na_i)]
        keys_b = [(f.b, int(i), int(j)) for i, j in zip(*nb_i)]
        members_a = [groups.get(k, [k]) for k in keys_a]
        members_b = [groups.get(k, [k]) for k in keys_b]
        ok = np.array(
            [
                not any(m in fixed for m in ga + gb)
                for ga, gb in zip(members_a, members_b)
            ]
        )
        if len(singular):
            dist = np.linalg.norm(ea[:, None] - singular[None], axis=2)
            ok &= np.all(dist > radius, axis=1)
            if singular_pairs > 0:
                at = np.min(dist, axis=1) <= 1e-9 * max(1.0, float(np.ptp(ea)))
                depth = min(singular_pairs, len(ok))
                if at[0]:
                    ok[:depth] = False
                if at[-1]:
                    ok[len(ok) - depth :] = False
        la = np.array([any(m in locked for m in g) for g in members_a])
        lb = np.array([any(m in locked for m in g) for g in members_b])
        ca = _end_factor(surfaces[f.a], f.edge_a)
        cb = _end_factor(surfaces[f.b], f.edge_b)
        va = ca * (ea - na)  # out of a
        vb = cb * (nb - eb)  # into b
        len_a = np.linalg.norm(va, axis=1)
        len_b = np.linalg.norm(vb, axis=1)
        both = ok & ~la & ~lb
        only_a = ok & la & ~lb  # a placed already: b follows
        only_b = ok & ~la & lb
        new_a, new_b = na.copy(), nb.copy()
        # the ratio |d_b| / |d_a| along the interface
        ratio = float(np.median((len_b / len_a)[ok])) if ok.any() else 1.0
        placed = ok & la & lb  # both sides placed by earlier interfaces
        given = None
        if chained and placed.any():
            given = float(np.median((len_b / len_a)[placed]))
        if given is not None:
            ratio = given
        if both.any():
            direction = va / len_a[:, None] + vb / len_b[:, None]
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            length = np.sqrt(len_a * len_b)
            kappa_a = float(np.median((len_a / length)[both]))
            kappa_b = float(np.median((len_b / length)[both]))
            if given is not None:
                # the given ratio, the product of the two constants kept
                mean = np.sqrt(kappa_a * kappa_b)
                kappa_a, kappa_b = mean / np.sqrt(given), mean * np.sqrt(given)
            ratio = kappa_b / kappa_a
            field = (length[:, None] * direction)[both]
            new_a[both] = ea[both] - kappa_a * field / ca
            new_b[both] = eb[both] + kappa_b * field / cb
        new_b[only_a] = eb[only_a] + ratio * va[only_a] / cb
        new_a[only_b] = ea[only_b] - vb[only_b] / (ratio * ca)
        glued = both | only_a | only_b
        for k in np.flatnonzero(glued):
            for key, new, members in (
                (keys_a[k], new_a[k], members_a[k]),
                (keys_b[k], new_b[k], members_b[k]),
            ):
                # from the current position: both ends of a closed interface
                # can be one point
                shift = new - points[key[0]][key[1], key[2]]
                for name, i, j in members:
                    points[name][i, j] += shift
                locked.update(members)
            # the edge points this pair rests on must stay for it to hold
            for name, idx in ((f.a, ea_i), (f.b, eb_i)):
                key = (name, int(idx[0][k]), int(idx[1][k]))
                locked.update(groups.get(key, [key]))
        moved.append(int(glued.sum()))
    glued = {
        k: BSplineSurface(points[k], s.knots_u, s.knots_v, s.degrees)
        for k, s in surfaces.items()
    }
    return glued, moved


def refine_corners(
    surfaces: dict,
    point: Any,
    levels: int = 3,
    tol: float = 1e-9,
    decouple: bool = False,
) -> dict:
    """Knots inserted next to every patch corner that sits at ``point``.

    In each direction, at a half, a quarter, ... of the knot span that
    touches the corner (exact). Where ``G^1`` cannot hold (an X-point), the
    loss is confined to the spans next to the corner: this makes them small.

    With ``decouple``, the knot that ends the corner's span (after the
    levels) is raised to multiplicity 2 in each direction (exact, the map
    ``C^1`` there). Of a cubic's control points along an edge, the first two
    then act on that span only, and the third one, the first that reaches
    the next cell, sits on no other edge: the two interfaces at the corner
    are glued independently from their third pair on (the point next to the
    corner on both lines is no longer shared), and ``glue_g1`` with
    ``singular_pairs=2`` leaves the loss in the corner's own cell
    (cells on the knots: the cells at the vertex, ``C^0`` there anyway).

    Args:
        surfaces: ``{name: BSplineSurface}``, open.
        point: The vertex.
        levels: Knots inserted per direction and corner.
        tol: Distance under which a corner is at ``point``.
        decouple: Raise the knot ending the corner's span to multiplicity 2.

    Returns:
        The refined surfaces.
    """
    point = np.asarray(point, dtype=float)
    out = {}
    for name, surface in surfaces.items():
        corners = np.asarray(surface.control_points)[[0, 0, -1, -1], [0, -1, 0, -1]]
        at = np.linalg.norm(corners - point, axis=1) < tol * max(
            1.0, float(np.linalg.norm(point))
        )
        for axis in (0, 1):
            # (u at 0 or 1) for each corner: (0,0), (0,1), (1,0), (1,1)
            ends = {
                (0.0 if k < 2 else 1.0) if axis == 0 else (0.0 if k % 2 == 0 else 1.0)
                for k in np.flatnonzero(at)
            }
            for end in ends:
                knots = np.unique(_knots(surface, axis))
                span = knots[1] - knots[0] if end == 0.0 else knots[-1] - knots[-2]
                for k in range(1, levels + 1):
                    u = span / 2**k if end == 0.0 else 1.0 - span / 2**k
                    surface, _ = _insert_up_to(surface, axis, u, 1)
                if decouple:
                    knots = np.unique(_knots(surface, axis))
                    u = knots[1] if end == 0.0 else knots[-2]
                    surface, _ = _insert_up_to(surface, axis, float(u), 2)
        out[name] = surface
    return out


def split_surface(
    surface: BSplineSurface, axis: int, u: float
) -> tuple[BSplineSurface, BSplineSurface]:
    """An open surface cut at ``u`` in one direction, each part on ``[0, 1]``.

    Exact: ``u`` is inserted up to multiplicity ``p``.

    Args:
        surface: An open surface.
        axis: 0 to cut at ``u = const``, 1 at ``v = const``.
        u: The cut, in ``(0, 1)``.

    Returns:
        ``(below, above)``: the parts before and after ``u``.
    """
    p = surface.degrees[axis]
    surface, _ = _insert_up_to(surface, axis, u, p)
    knots = _knots(surface, axis)
    first = int(np.flatnonzero(np.isclose(knots, u, rtol=0.0, atol=1e-11))[0])
    points = np.moveaxis(np.asarray(surface.control_points), axis, 0)
    other = _knots(surface, 1 - axis)
    parts = []
    for k, q in (
        (np.concatenate([knots[: first + p], [u]]) / u, points[:first]),
        ((np.concatenate([[u], knots[first:]]) - u) / (1.0 - u), points[first - 1 :]),
    ):
        q = np.moveaxis(q, 0, axis)
        pair = (k, other) if axis == 0 else (other, k)
        parts.append(BSplineSurface(q, *pair, surface.degrees))
    return parts[0], parts[1]


def split_junctions(surfaces: dict, specs: list) -> tuple[dict, list]:
    """Interfaces from their specifications, with no T-junction left.

    Where a common part ends inside an edge (one edge is a sub-curve of the
    other), the longer side's patch is cut there (:func:`split_surface`):
    the piece along the common part keeps its name, the rest becomes
    ``name + "_tail"``, and the cut is a new interface between them. Every
    interface then joins two whole edges, and each vertex has the corners
    of the patches around it, as in a block-structured mesh.

    Args:
        surfaces: ``{name: BSplineSurface}``, open.
        specs: ``(a, edge_a, b, edge_b, reverse)`` per interface (the
            arguments of :func:`edge_interface`), in order of priority.

    Returns:
        ``(surfaces, interfaces)``.
    """
    surfaces = dict(surfaces)
    specs = list(specs)
    k = 0
    while k < len(specs):
        f = edge_interface(surfaces, *specs[k])
        for name, edge, rng in ((f.a, f.edge_a, f.range_a), (f.b, f.edge_b, f.range_b)):
            cuts = [r for r in rng if 1e-9 < r < 1.0 - 1e-9]
            if not cuts:
                continue
            axis = 1 - _axis(edge)
            below, above = split_surface(surfaces[name], axis, cuts[0])
            keep_below = rng[1] <= cuts[0] + 1e-9
            tail = name + "_tail"
            surfaces[name], surfaces[tail] = (
                (below, above) if keep_below else (above, below)
            )
            end = "v" if axis == 1 else "u"
            specs.append(
                (
                    name,
                    end + ("1" if keep_below else "0"),
                    tail,
                    end + ("0" if keep_below else "1"),
                    False,
                )
            )
            break
        else:
            k += 1
            continue
        # the patch changed: start again (its other interfaces moved too)
        k = 0
    return surfaces, [edge_interface(surfaces, *spec) for spec in specs]


class InterfaceDefect(NamedTuple):
    """Continuity across one interface, sampled along it.

    Args:
        points: ``(m, 2)`` points of the interface.
        gap: ``(m,)`` distance between the two sides (``C^0``).
        angle: ``(m,)`` angle in degrees between the cross-boundary
            derivatives out of ``a`` and into ``b`` (0 for ``G^1``).
    """

    points: np.ndarray
    gap: np.ndarray
    angle: np.ndarray


def interface_defects(surfaces: dict, f: Interface, n: int = 2001) -> InterfaceDefect:
    """How far an interface is from ``C^0`` and from ``G^1``.

    Args:
        surfaces: ``{name: BSplineSurface}``.
        f: The interface.
        n: Samples along it.

    Returns:
        The defects.
    """
    w = np.linspace(*f.range_a, n)
    xa, va = _outward(surfaces[f.a], f.edge_a, w)
    xb, vb = _outward(surfaces[f.b], f.edge_b, f.to_b(w))
    cos = -np.sum(va * vb, 1) / (
        np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
    )
    return InterfaceDefect(
        xa, np.linalg.norm(xa - xb, axis=1), np.degrees(np.arccos(np.clip(cos, -1, 1)))
    )
