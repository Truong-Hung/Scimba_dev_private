"""Structured extraction operators: vertex frames with scaling factors (HB, plan 2.6).

An isoparametric Hermite-Bezier mesh (the note of Guillard and Nkonga, JOREK)
writes the local coefficient of element ``e`` at its vertex ``v`` as a scaled
global vector: ``x_e^(p)(v) = sum_r beta^{p,r}_{e,v} X^r_v``, ``X^0_v`` the
point, ``X^r_v`` (``r >= 1``) the vertex frame vectors. The same ``E`` serves
the geometry and the solution. Here: the chain of 1D elements (a curve, or
one direction of a structured patch) and the quadrilateral mesh of 2D
elements (:func:`hermite_bezier_frame_extraction`, with the edge check of
plan 2.6: ``C^1`` if and only if the ratio of the two elements' normal
factors is the same at both ends of every edge). The polar and
extraordinary-vertex builders of plan 2.9 come with step S9.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator

__all__ = [
    "QUAD_CORNERS",
    "FrameEdges",
    "compact_frame_geometry",
    "frame_kept_columns",
    "FrameExtraction",
    "hermite_bezier_frame_extraction",
    "RefinedFrame",
    "frame_extraction_on_patches",
    "frame_weights",
    "isoparametric_patches",
    "refine_frame_mesh",
    "vertex_frame_extraction",
]


@dataclass(frozen=True)
class FrameExtraction:
    """A vertex-frame ``E`` and where its scaling factors sit.

    Attributes:
        extraction: The operator (no determining set: every derivative row
            carries a factor).
        entries: ``(n_beta, 2)`` ``(flat local row, global column)`` of each
            factor in ``E``, the positions ``fit_field`` may fit.
        labels: Per factor, ``(element, end, order p, frame vector r)`` for
            a chain (``(n_beta, 4)``), ``(element, corner, q_s, q_t, r_s,
            r_t)`` for quadrilaterals (``(n_beta, 6)``).
        n_per_vertex: Global DOFs per vertex (``n + 1`` for a chain,
            ``(n + 1)^2`` for quadrilaterals: the point and the frame vectors).
        edges: The interior edges and their check (:class:`FrameEdges`),
            ``None`` for a chain.
        poles: The pole vertices (:func:`hermite_bezier_frame_extraction`).
        kept: With poles, the columns of the full layout (``n_per_vertex``
            slots per vertex) that the operator keeps: the unused fourth
            slot of every pole is dropped. ``None`` without poles.
    """

    extraction: ExtractionOperator
    entries: np.ndarray
    labels: np.ndarray
    n_per_vertex: int
    edges: Any = None
    poles: tuple = ()
    kept: Any = None

    def compact_geometry(self, geometry: Any) -> np.ndarray:
        """The geometry DOFs in this operator's columns (poles' slots filled).

        Args:
            geometry: ``(n_vertices * n_per_vertex, 2)`` the points and frame
                vectors in the full layout.

        Returns:
            ``(n_global, 2)``: with poles, slots 1 and 2 of every pole hold
            the gradients of the coordinates, ``(1, 0)`` and ``(0, 1)``, and
            the unused slots are dropped.
        """
        return compact_frame_geometry(geometry, self.n_per_vertex, self.poles)


def _sparse_block(rows, cols, vals, n_rows: int, n_cols: int) -> Any:
    """One element's rows of ``E``, sparse."""
    import scipy.sparse as sp

    return sp.csr_matrix((vals, (rows, cols)), shape=(n_rows, n_cols))


def vertex_frame_extraction(
    n_elements: int,
    order: int,
    betas: Any = None,
    coupling: str = "diagonal",
    periodic: bool = False,
) -> FrameExtraction:
    """``E`` of a chain of 1D HB elements whose vertices carry a point and a frame.

    Element ``e`` has vertices ``e`` and ``e + 1`` (``0`` again at the end of a
    periodic chain); its local coefficients are those of a one-cell HB
    ``FieldSpace`` (``k (n + 1) + p``: end ``k``, derivative order ``p`` along
    the element's own parameter). Global DOF ``v (n + 1) + r``: the point
    (``r = 0``) and the frame vector ``X^r_v``. Rows:

    - ``p = 0``: the point, weight 1;
    - ``p >= 1``: ``beta^{p,p} X^p_v`` (``"diagonal"``), or
      ``sum_{r=1..p} beta^{p,r} X^r_v`` (``"triangular"``: a second derivative
      picks up a multiple of the first, as a reparametrisation does).

    Args:
        n_elements: Number of elements.
        order: HB order ``n`` (degree ``2n + 1``).
        betas: ``(n_elements, 2, n, n)`` factors ``[e, k, p - 1, r - 1]``
            (lower triangle read), or ``None`` (ones).
        coupling: ``"diagonal"`` or ``"triangular"``.
        periodic: A closed chain (the last vertex is the first).

    Returns:
        The :class:`FrameExtraction`.

    Raises:
        ValueError: For an unknown coupling or a wrong ``betas`` shape.
    """
    if coupling not in ("diagonal", "triangular"):
        raise ValueError(f"unknown coupling {coupling!r}")
    n = int(order)
    per_vertex = n + 1
    n_vertices = n_elements if periodic else n_elements + 1
    if betas is None:
        betas = np.ones((n_elements, 2, n, n))
    betas = np.asarray(betas, dtype=float)
    if betas.shape != (n_elements, 2, n, n):
        raise ValueError(f"betas must be {(n_elements, 2, n, n)}, got {betas.shape}")
    local_size = 2 * per_vertex
    matrices, entries, labels = [], [], []
    for e in range(n_elements):
        rows, cols, vals = [], [], []
        for k in (0, 1):
            v = (e + k) % n_vertices
            rows.append(k * per_vertex)
            cols.append(v * per_vertex)
            vals.append(1.0)
            for p in range(1, n + 1):
                row = k * per_vertex + p
                frames = [p] if coupling == "diagonal" else range(1, p + 1)
                for r in frames:
                    col = v * per_vertex + r
                    rows.append(row)
                    cols.append(col)
                    vals.append(betas[e, k, p - 1, r - 1])
                    entries.append((e * local_size + row, col))
                    labels.append((e, k, p, r))
        matrices.append(
            _sparse_block(rows, cols, vals, local_size, n_vertices * per_vertex)
        )
    extraction = ExtractionOperator.from_matrices(
        matrices, None, n_global=n_vertices * per_vertex
    )
    return FrameExtraction(
        extraction=extraction,
        entries=np.asarray(entries, dtype=np.int64).reshape(-1, 2),
        labels=np.asarray(labels, dtype=np.int64).reshape(-1, 4),
        n_per_vertex=per_vertex,
    )


# ── Quadrilateral elements (plan 2.6, step S5) ─────────────────────────────

#: The corners of a quadrilateral element, ``(k_s, k_t)`` in C order: the
#: order of ``cells[e]`` in :func:`hermite_bezier_frame_extraction`.
QUAD_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))

# Side (axis, is_max) -> its two corners, in increasing order of the other axis.
_SIDE_CORNERS = {
    (0, False): (0, 1),
    (0, True): (2, 3),
    (1, False): (0, 2),
    (1, True): (1, 3),
}


@dataclass(frozen=True)
class FrameEdges:
    """The interior edges of a quadrilateral frame mesh, checked (plan 2.6).

    Along an edge shared by elements ``e`` and ``f``, the cross derivative of
    each is a sum over the two ends of its normal factor there times fixed
    fields of the edge parameter. The space is ``C^1`` across the edge if
    and only if ``rho = beta^f_n / beta^e_n`` is the same at both ends (then
    ``d_n u_f = rho d_n u_e`` for the geometry and for every ``u``); with
    ``rho_0 != rho_1`` it is ``C^1`` at the two vertices only.

    Attributes:
        interfaces: One ``InterfaceSpec`` per interior edge (``e``, its side,
            ``f``, its side, ``order`` the HB order ``n``): the input of
            ``continuity.continuity_extraction`` on the same elements.
        vertices: ``(n_if, 2)`` the edge's two vertices (in ``e``'s order).
        ratio: ``(n_if, 2)`` ``rho`` at the two ends.
        ratio_variation: ``(n_if,)`` ``|rho_1 - rho_0| / max |rho|``, zero on
            a ``C^1`` edge (``inf`` when the normal axes follow different
            vertex directions).
        trace_defect: ``(n_if,)`` mismatch of the two elements' tangential
            factors (or frame directions), relative: non-zero means not even
            ``C^0``.
        higher_order_defect: ``(n_if,)`` for ``n >= 2``, the largest
            ``|B^f_n[p, r] - rho^p B^e_n[p, r]|`` (relative to ``rho^p``) over
            ``p >= 2``: zero when the normal variable changes affinely, the
            sufficient condition for ``C^n`` checked here.
    """

    interfaces: list
    vertices: np.ndarray
    ratio: np.ndarray
    ratio_variation: np.ndarray
    trace_defect: np.ndarray
    higher_order_defect: np.ndarray

    def varying(self, tol: float = 1e-10) -> list:
        """The edges whose ratio varies (``C^1`` at their vertices only).

        Args:
            tol: Relative tolerance.

        Returns:
            Their indices in :attr:`interfaces`.
        """
        return [int(i) for i in np.where(self.ratio_variation > tol)[0]]


def _factor_blocks(betas: np.ndarray, n: int) -> np.ndarray:
    """``(n_e, 4, 2, n + 1, n + 1)`` factor blocks, ``B[0, 0] = 1``."""
    blocks = np.zeros(betas.shape[:3] + (n + 1, n + 1))
    blocks[..., 0, 0] = 1.0
    if betas.ndim == 3:
        # A reparametrisation's scaling: d^p / ds^p = beta^p d^p / dX^p.
        power = np.ones_like(betas)
        for p in range(1, n + 1):
            power = power * betas
            blocks[..., p, p] = power
    else:
        lower = np.tril(np.ones((n, n), dtype=bool))
        blocks[..., 1:, 1:] = np.where(lower, betas, 0.0)
    return blocks


def _edge_owners(cells: np.ndarray) -> dict:
    """Sorted vertex pair -> the ``(element, side)`` that have it."""
    owners = {}
    for e, cell in enumerate(cells):
        for side, (c0, c1) in _SIDE_CORNERS.items():
            key = tuple(sorted((int(cell[c0]), int(cell[c1]))))
            if key[0] == key[1]:
                continue
            owners.setdefault(key, []).append((e, side))
    return owners


def _one_edge(
    cells, blocks, directions, n, e, side_e, f, side_f, poles=frozenset()
) -> tuple:
    """``(ends, rho (2,), trace defect, higher-order defect)`` of one edge."""
    ends = [int(cells[e][c]) for c in _SIDE_CORNERS[side_e]]
    corner = {}
    for elem, side in ((e, side_e), (f, side_f)):
        for c in _SIDE_CORNERS[side]:
            corner[(elem, int(cells[elem][c]))] = c
    # +1 when the element's tangential axis runs from ends[0] to ends[1].
    f_start = int(cells[f][_SIDE_CORNERS[side_f][0]])
    orient = {e: 1.0, f: 1.0 if f_start == ends[0] else -1.0}
    rho, trace, higher = [], 0.0, 0.0
    for v in ends:
        if v in poles:
            rho.append(None)
            continue
        ce, cf = corner[(e, v)], corner[(f, v)]
        ne, nf = side_e[0], side_f[0]
        te, tf = 1 - ne, 1 - nf
        if directions[e, ce, te] != directions[f, cf, tf]:
            trace = np.inf
        if directions[e, ce, ne] != directions[f, cf, nf]:
            rho.append(np.nan)
            continue
        powers = np.arange(n + 1)[:, None]
        t_e = orient[e] ** powers * blocks[e, ce, te]
        t_f = orient[f] ** powers * blocks[f, cf, tf]
        scale = max(float(np.abs(t_e).max()), 1e-300)
        trace = max(trace, float(np.abs(t_e - t_f).max()) / scale)
        b_e, b_f = blocks[e, ce, ne], blocks[f, cf, nf]
        r = float(b_f[1, 1] / b_e[1, 1])
        rho.append(r)
        for p in range(2, n + 1):
            gap = float(np.abs(b_f[p, 1 : p + 1] - r**p * b_e[p, 1 : p + 1]).max())
            higher = max(higher, gap / max(abs(r) ** p, 1e-300))
    if any(r is None for r in rho):
        known = [r for r in rho if r is not None]
        rho = [known[0] if known else 1.0] * 2
    return ends, np.array(rho), trace, higher


def _check_edges(cells, blocks, directions, n, poles=frozenset()) -> FrameEdges:
    """The interior edges and the conditions of plan 2.6 on each."""
    from scimba_jax.linear_approximation.basis.continuity import InterfaceSpec

    interfaces, vertices, ratios, variation, trace, higher = [], [], [], [], [], []
    for key, sides in _edge_owners(cells).items():
        if len(sides) == 1:
            continue
        if len(sides) > 2:
            raise ValueError(f"edge {key} is shared by {len(sides)} elements.")
        (e, side_e), (f, side_f) = sides
        ends, rho, t, h = _one_edge(
            cells, blocks, directions, n, e, side_e, f, side_f, poles
        )
        if np.isnan(rho).any():
            var = np.inf
        else:
            var = float(abs(rho[1] - rho[0]) / max(float(np.abs(rho).max()), 1e-300))
        interfaces.append(InterfaceSpec(e, side_e, f, side_f, n))
        vertices.append(ends)
        ratios.append(rho)
        variation.append(var)
        trace.append(t)
        higher.append(h)
    return FrameEdges(
        interfaces=interfaces,
        vertices=np.asarray(vertices, dtype=np.int64).reshape(-1, 2),
        ratio=np.asarray(ratios, dtype=float).reshape(-1, 2),
        ratio_variation=np.asarray(variation, dtype=float),
        trace_defect=np.asarray(trace, dtype=float),
        higher_order_defect=np.asarray(higher, dtype=float),
    )


def _refuse_edges(edges: FrameEdges, n: int, tol: float) -> None:
    """Raise on the first condition of plan 2.6 that an edge fails."""
    bad = np.where(edges.trace_defect > tol)[0]
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"{bad.size} edge(s) are not even C^0, e.g. between vertices "
            f"{tuple(edges.vertices[i])}: the two elements' tangential factors "
            f"(or frame directions) differ (defect {edges.trace_defect[i]:.1e})."
        )
    bad = edges.varying(tol)
    if bad:
        i = bad[0]
        raise ValueError(
            f"{len(bad)} edge(s) have a normal-factor ratio that varies along "
            f"them, e.g. between vertices {tuple(edges.vertices[i])} (rho "
            f"{edges.ratio[i, 0]:.6g} then {edges.ratio[i, 1]:.6g}): the space is "
            "C^1 at their vertices only (plan 2.6). Make the ratio constant per "
            "edge, or pass check='report'."
        )
    bad = np.where(edges.higher_order_defect > tol)[0]
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"{bad.size} edge(s) have higher-order normal factors that do not "
            f"follow the first-order ratio, e.g. between vertices "
            f"{tuple(edges.vertices[i])} (defect {edges.higher_order_defect[i]:.1e}"
            f"): not C^{n} by an affine change of the normal variable. Pass "
            "check='report' to keep it."
        )


def frame_kept_columns(n_vertices: int, order: int, poles: Any = ()) -> np.ndarray:
    """The columns of the full vertex layout that a frame ``E`` with poles keeps.

    A pole carries three global DOFs (slots 0, 1, 2 of its ``(n + 1)^2``);
    its last slot is dropped.

    Args:
        n_vertices: Number of vertices.
        order: HB order ``n`` (poles: ``n = 1``).
        poles: The pole vertices.

    Returns:
        The kept columns, increasing.
    """
    per_vertex = (int(order) + 1) ** 2
    keep = np.ones(int(n_vertices) * per_vertex, dtype=bool)
    for v in poles:
        keep[int(v) * per_vertex + 3] = False
    return np.flatnonzero(keep)


def compact_frame_geometry(
    geometry: Any, per_vertex: int, poles: Any = ()
) -> np.ndarray:
    """Geometry DOFs of the full layout in the columns of a frame ``E`` with poles.

    The coordinates are fields too: at a pole their three DOFs are the point
    and the gradients ``(1, 0)`` and ``(0, 1)`` of ``x`` and ``y``.

    Args:
        geometry: ``(n_vertices * per_vertex, 2)`` the points and frame
            vectors (the rows at a pole's slots 1 and 2 are replaced).
        per_vertex: DOFs per vertex of the full layout (4 at ``n = 1``).
        poles: The pole vertices.

    Returns:
        The geometry without the dropped slots.
    """
    out = np.array(geometry, dtype=float)
    for v in poles:
        out[int(v) * per_vertex + 1] = (1.0, 0.0)
        out[int(v) * per_vertex + 2] = (0.0, 1.0)
    n_vertices = out.shape[0] // per_vertex
    if not len(poles):
        return out
    return out[
        frame_kept_columns(n_vertices, int(round(np.sqrt(per_vertex))) - 1, poles)
    ]


def _radial_axis(cells: np.ndarray, e: int, k: int) -> int:
    """The axis along which a pole corner leaves the pole."""
    collapsed_t = cells[e, k] == cells[e, k ^ 1]
    collapsed_s = cells[e, k] == cells[e, k ^ 2]
    if collapsed_t == collapsed_s:
        raise ValueError(
            f"element {e} corner {k} is on a pole but exactly one of its sides "
            "through that corner must collapse onto the pole."
        )
    return 0 if collapsed_t else 1


def _pole_rows(cells, pole_jets, e, k, v, per_vertex) -> tuple:
    """``(rows, cols, vals)`` of one pole corner of a bicubic element."""
    k_s, k_t = QUAD_CORNERS[k]
    a = _radial_axis(cells, e, k)

    def row(q_s, q_t):
        return (k_s * 2 + q_s) * 4 + k_t * 2 + q_t

    first = row(1, 0) if a == 0 else row(0, 1)
    rows, cols, vals = [row(0, 0)], [v * per_vertex], [1.0]
    for r, jet in ((first, pole_jets[e, k, 0]), (row(1, 1), pole_jets[e, k, 1])):
        for slot in (0, 1):
            if jet[slot] != 0.0:
                rows.append(r)
                cols.append(v * per_vertex + 1 + slot)
                vals.append(float(jet[slot]))
    return rows, cols, vals


def hermite_bezier_frame_extraction(
    cells: Any,
    order: int,
    betas: Any = None,
    directions: Any = None,
    n_vertices: int | None = None,
    check: str = "raise",
    tol: float = 1e-10,
    poles: Any = None,
    pole_jets: Any = None,
) -> FrameExtraction:
    """``E`` of a mesh of quadrilateral HB elements with vertex frames (plan 2.6).

    The isoparametric HB mesh of the note (JOREK): every vertex carries
    ``(n + 1)^2`` global DOFs, the point ``X^(0, 0)_v`` and the frame
    vectors ``X^(r_u, r_v)_v`` (derivatives along the vertex's two
    directions ``u`` and ``v``), numbered ``v (n + 1)^2 + r_u (n + 1) + r_v``.
    Element ``e`` is a one-cell HB patch on ``[0, 1]^2``
    (``FieldSpace.uniform("hermite_bezier", (n, n), (1, 1))``: local
    coefficient ``(k_s (n + 1) + q_s) 2 (n + 1) + k_t (n + 1) + q_t`` at
    corner ``(k_s, k_t)``, the derivative of order ``(q_s, q_t)`` along the
    element's own axes). Its coefficient at a corner is the tensor product
    of one factor block per axis,
    ``x_e^(q_s, q_t) = sum_(r_s, r_t) B_s[q_s, r_s] B_t[q_t, r_t] X_v^(r)``,
    with ``B[0, 0] = 1`` (the point), ``B[p, r] = beta^(p, r)`` for
    ``1 <= r <= p``, and ``r`` read along the vertex direction that the
    element's axis follows there (``directions``). The same ``E`` maps the
    geometry DOFs to the element maps and the solution DOFs to the element
    fields.

    Interior edges are checked (:class:`FrameEdges`): the tangential factors
    of the two elements must agree (else not ``C^0``) and the ratio of their
    first-order normal factors must be the same at both ends (else ``C^1``
    at the two vertices only, plan 2.6); for ``n >= 2`` the normal factors
    must follow an affine change of the normal variable (``B^f[p, r] =
    rho^p B^e[p, r]``, sufficient for ``C^n``).

    Args:
        cells: ``(n_e, 4)`` vertex indices at the corners
            :data:`QUAD_CORNERS`, ``(k_s, k_t) = (0, 0), (0, 1), (1, 0),
            (1, 1)``.
        order: HB order ``n`` (degree ``2n + 1``).
        betas: ``(n_e, 4, 2)`` one factor per corner and element axis, read
            as a reparametrisation's scaling ``B[p, p] = beta^p`` (inside a
            structured patch the betas are its logical cell sizes); or
            ``(n_e, 4, 2, n, n)``, ``B[p, r]`` at ``[..., p - 1, r - 1]``
            (lower triangle read: a higher derivative may pick up lower
            frame vectors, the G^n coupling of the note); ``None``: ones.
        directions: ``(n_e, 4, 2)`` the vertex direction (0: ``u``, 1:
            ``v``) that each element axis follows at each corner; ``None``:
            axis ``a`` follows direction ``a`` everywhere.
        n_vertices: Number of vertices (``cells.max() + 1`` by default).
        check: ``"raise"``: refuse an edge that fails the conditions above;
            ``"report"``: record them in ``edges`` only.
        tol: Relative tolerance of the checks.
        poles: Vertices that are poles (the magnetic axis of a closed core):
            every element corner there has a side collapsed onto the pole
            (``F_t = 0`` along it), the elements around the pole share the
            one vertex. The field is ``C^1`` there with three global DOFs
            (Bhole et al., JCP 471, 2022): slot 0 the value ``u_0``, slots 1
            and 2 the gradient ``b = (u_x, u_y)``, slot 3 dropped (see
            :attr:`FrameExtraction.kept`). The corner's local coefficients
            are ``u = u_0``, ``u_r = b . F_r``, ``u_t = 0`` and ``u_{rt} = b
            . F_{rt}`` (``r`` the radial axis of the corner, ``t`` the
            collapsed one), read from ``pole_jets``; the geometry is the
            same operator with ``b = e_x, e_y`` for the coordinates
            (:meth:`FrameExtraction.compact_geometry`). Bicubic (``n = 1``)
            only. The betas and directions at a pole corner are not read;
            an edge ending on a pole is checked at its other end only. The
            geometry must be ``G^1`` across the radial edges (``F_{rt}`` of
            the two elements related by the edge's constant ratio), which
            makes the field ``C^1`` there.
        pole_jets: ``(n_e, 4, 2, 2)``, at a pole corner ``[e, k, 0]`` the
            derivative ``F_r`` of the element map along its radial axis and
            ``[e, k, 1]`` the mixed derivative ``F_{rt}``; read at pole
            corners only.

    Returns:
        The :class:`FrameExtraction` (no masters: every derivative row carries
        a factor), with ``edges``.

    Raises:
        ValueError: For wrong shapes, a corner whose two axes follow one
            vertex direction, an unknown ``check``, a pole corner without
            exactly one collapsed side or without ``pole_jets``, or
            (``check="raise"``) an edge that fails the conditions.
        NotImplementedError: For poles with ``order != 1``.
    """
    if check not in ("raise", "report"):
        raise ValueError(f"check must be 'raise' or 'report', got {check!r}")
    n = int(order)
    cells = np.asarray(cells, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] != 4:
        raise ValueError(f"cells must be (n_e, 4), got {cells.shape}")
    n_e = cells.shape[0]
    n_vertices = int(cells.max()) + 1 if n_vertices is None else int(n_vertices)
    betas = np.ones((n_e, 4, 2)) if betas is None else np.asarray(betas, dtype=float)
    if betas.shape not in ((n_e, 4, 2), (n_e, 4, 2, n, n)):
        raise ValueError(
            f"betas must be {(n_e, 4, 2)} or {(n_e, 4, 2, n, n)}, got {betas.shape}"
        )
    if directions is None:
        directions = np.broadcast_to(np.arange(2), (n_e, 4, 2))
    directions = np.asarray(directions, dtype=np.int64)
    if directions.shape != (n_e, 4, 2) or np.any(
        np.sort(directions, axis=-1) != np.arange(2)
    ):
        raise ValueError(
            "directions must be (n_e, 4, 2), the two axes of each corner "
            "following the two vertex directions (0 and 1) once each."
        )
    blocks = _factor_blocks(betas, n)
    per = n + 1
    per_vertex = per * per
    local_size = (2 * per) ** 2
    pole_set = frozenset(int(v) for v in (() if poles is None else poles))
    if pole_set:
        if n != 1:
            raise NotImplementedError("a C^1 pole is written for bicubic HB (n = 1).")
        if pole_jets is None:
            raise ValueError("poles need pole_jets, (n_e, 4, 2, 2).")
        pole_jets = np.asarray(pole_jets, dtype=float)
        if pole_jets.shape != (n_e, 4, 2, 2):
            raise ValueError(
                f"pole_jets must be {(n_e, 4, 2, 2)}, got {pole_jets.shape}"
            )
        kept = frame_kept_columns(n_vertices, n, pole_set)
    else:
        kept = np.arange(n_vertices * per_vertex)
    column = np.full(n_vertices * per_vertex, -1, dtype=np.int64)
    column[kept] = np.arange(kept.size)
    matrices, entries, labels = [], [], []
    for e in range(n_e):
        rows, cols, vals = [], [], []
        for k, (k_s, k_t) in enumerate(QUAD_CORNERS):
            v = int(cells[e, k])
            if v in pole_set:
                r_, c_, w_ = _pole_rows(cells, pole_jets, e, k, v, per_vertex)
                rows += r_
                cols += c_
                vals += w_
                continue
            b_s, b_t = blocks[e, k, 0], blocks[e, k, 1]
            swapped = bool(directions[e, k, 0] == 1)
            for q_s in range(per):
                for q_t in range(per):
                    row = (k_s * per + q_s) * 2 * per + k_t * per + q_t
                    for r_s in range(q_s + 1):
                        for r_t in range(q_t + 1):
                            w = b_s[q_s, r_s] * b_t[q_t, r_t]
                            if w == 0.0:
                                continue
                            r_u, r_v = (r_t, r_s) if swapped else (r_s, r_t)
                            col = v * per_vertex + r_u * per + r_v
                            rows.append(row)
                            cols.append(col)
                            vals.append(w)
                            if q_s + q_t:
                                entries.append((e * local_size + row, col))
                                labels.append((e, k, q_s, q_t, r_s, r_t))
        matrices.append(_sparse_block(rows, column[cols], vals, local_size, kept.size))
    edges = _check_edges(cells, blocks, directions, n, pole_set)
    if check == "raise":
        _refuse_edges(edges, n, tol)
    extraction = ExtractionOperator.from_matrices(matrices, None, n_global=kept.size)
    entries = np.asarray(entries, dtype=np.int64).reshape(-1, 2)
    entries[:, 1] = column[entries[:, 1]]
    return FrameExtraction(
        extraction=extraction,
        entries=entries,
        labels=np.asarray(labels, dtype=np.int64).reshape(-1, 6),
        n_per_vertex=per_vertex,
        edges=edges,
        poles=tuple(sorted(pole_set)),
        kept=kept if pole_set else None,
    )


def _traced_factor_blocks(betas: Any, n: int) -> Any:
    """The factor blocks of traced betas (repeated products, no power)."""
    import scimba

    xp = scimba.xp
    betas = xp.asarray(betas)
    shape = tuple(betas.shape[:3])
    one = xp.ones(shape + (1, 1))
    if betas.ndim == 3:
        diagonal, power = [xp.ones(shape)], xp.ones(shape)
        for _ in range(n):
            power = power * betas
            diagonal.append(power)
        eye = np.eye(n + 1)
        return xp.stack(diagonal, axis=-1)[..., None, :] * xp.asarray(eye)
    lower = np.tril(np.ones((n, n)))
    inner = betas * xp.asarray(lower)
    top = xp.concatenate([one, xp.zeros(shape + (1, n))], axis=-1)
    bottom = xp.concatenate([xp.zeros(shape + (n, 1)), inner], axis=-1)
    return xp.concatenate([top, bottom], axis=-2)


def frame_weights(
    frame: FrameExtraction,
    betas: Any,
    order: int,
    extraction: Any = None,
    local_order: Any = None,
) -> tuple:
    """The weighted blocks of a frame ``E`` for other scaling factors (traceable).

    The topology (cells, directions, which entries exist) is ``frame``'s; the
    entries are ``B_s[q_s, r_s] B_t[q_t, r_t]`` of the factor blocks made
    from ``betas`` in the trace (``frame.labels`` and ``frame.entries`` say
    where each goes). With ``frame.extraction.with_weights`` this is the
    ``E`` of a geometry differentiated or batched in its betas. ``frame``
    must have been built with factors that keep every derivative row
    weighted (no factor equal to 1: such a row reads as a plain gather).

    Args:
        frame: A :func:`hermite_bezier_frame_extraction` result.
        betas: ``(n_e, 4, 2)`` or ``(n_e, 4, 2, n, n)``, as there.
        order: The HB order ``n``.
        extraction: The operator whose weights are made (``frame.extraction``
            by default): the same rows in another local order, e.g. the
            container's (the patch space's numbering).
        local_order: With ``extraction``: ``local_order[i]`` is the frame row
            of the element's local row ``i``.

    Returns:
        One ``(m, k)`` weight block per element, as ``extraction.weights``.

    Raises:
        ValueError: If an entry of ``frame`` sits on a plain gather row.
    """
    import scimba

    xp = scimba.xp
    n = int(order)
    rows = frame.entries[:, 0]
    if extraction is None:
        extraction = frame.extraction
    elif local_order is not None:
        local = frame.extraction.sizes[0]
        inverse = np.argsort(np.asarray(local_order))
        rows = (rows // local) * local + inverse[rows % local]
    positions = extraction.entry_positions(rows, frame.entries[:, 1])
    n_rows = sum(extraction.sizes)
    if np.any(positions < n_rows):
        raise ValueError(
            "an entry of this frame E is a plain gather (a factor equal to 1 "
            "in the reference): build the reference with factors other than 1."
        )
    labels = frame.labels
    blocks = _traced_factor_blocks(betas, n)
    e, k = labels[:, 0], labels[:, 1]
    values = (
        blocks[e, k, 0, labels[:, 2], labels[:, 4]]
        * blocks[e, k, 1, labels[:, 3], labels[:, 5]]
    )
    m, width = extraction.weights[0].shape
    flat = scimba.at(xp.zeros((len(extraction.weights) * m * width,)))[
        xp.asarray(positions - n_rows)
    ].set(values)
    stacked = xp.reshape(flat, (-1, m, width))
    return tuple(stacked[p] for p in range(len(extraction.weights)))


def isoparametric_patches(frame: FrameExtraction, geometry: Any) -> list:
    """The elements of a quadrilateral frame mesh as patches of the generic builder.

    Each element's map is its HB field ``x_e = E_e X``, through the same
    ``E`` as the solution (isoparametric).

    Args:
        frame: A :func:`hermite_bezier_frame_extraction` result.
        geometry: ``(N, D)`` global geometry DOFs (points and frame vectors,
            numbered as ``E``'s columns).

    Returns:
        One ``FieldPatchSpace`` per element, its map a ``FieldPatchMapping``.
    """
    import scimba
    from scimba_jax.linear_approximation.basis.continuity import FieldPatchSpace
    from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace

    n = int(round(np.sqrt(frame.n_per_vertex))) - 1
    space = FieldSpace.uniform("hermite_bezier", (n, n), (1, 1))
    geometry = scimba.xp.asarray(np.asarray(geometry, dtype=float))
    with scimba.ensure_compile_time_eval():
        parts = frame.extraction.apply(geometry)
    return [
        FieldPatchSpace(space, FieldPatchMapping(space, np.asarray(part)))
        for part in parts
    ]


@dataclass(frozen=True)
class RefinedFrame:
    """A quadrilateral frame mesh split into ``2^l x 2^l`` children per element.

    Attributes:
        cells: ``(n_c, 4)`` the children's vertices (coarse vertices first,
            then edge points, then element points, numbered as they appear).
        blocks: ``(n_c, 4, 2, n, n)`` the children's factor blocks
            (``betas`` of :func:`hermite_bezier_frame_extraction`).
        directions: ``(n_c, 4, 2)`` the vertex direction of each child axis.
        parents: ``(n_c,)`` the coarse element of each child.
        positions: ``(n_c, 2)`` its index ``(i, j)`` in the parent's
            ``k x k`` grid of children.
        k: Children per side and per coarse element (``2^l``).
        poles: The pole vertices (those of the coarse mesh: the points that
            the refinement adds on a collapsed side are the pole itself).
        pole_jets: ``(n_c, 4, 2, 2)`` the children's pole jets, as in
            :func:`hermite_bezier_frame_extraction` (the coarse side function
            ``F_r(0, t)`` is the cubic Hermite interpolant of its ends'
            data, the children's are its values at their corners, scaled),
            ``None`` without poles.
    """

    cells: np.ndarray
    blocks: np.ndarray
    directions: np.ndarray
    parents: np.ndarray
    positions: np.ndarray
    k: int
    poles: tuple = ()
    pole_jets: Any = None


def _one_refinement(cells, blocks, directions, n, poles=frozenset()):
    """One bisection of every element (``blocks`` full, ``(n_e, 4, 2, n+1, n+1)``)."""
    n_e = cells.shape[0]
    n_vertices = int(cells.max()) + 1
    owners = _edge_owners(cells)
    edge_ids = {key: n_vertices + i for i, key in enumerate(owners)}
    centre0 = n_vertices + len(owners)
    powers = np.arange(n + 1)
    half = 0.5**powers

    def corner_of(point):
        return {(0, 0): 0, (0, 2): 1, (2, 0): 2, (2, 2): 3}.get(point)

    def edge_relation(e, side):
        """The point of the edge of ``e`` on ``side``, and the owner's factors.

        For a non-owner: the owner's ``(element, side)`` and ``(tau, rho)``.
        """
        c0, c1 = _SIDE_CORNERS[side]
        key = tuple(sorted((int(cells[e][c0]), int(cells[e][c1]))))
        sides = owners[key]
        owner, owner_side = sides[0]
        if owner == e:
            return edge_ids[key], None
        _, rho, _, _ = _one_edge(
            cells, blocks, directions, n, owner, owner_side, e, side, poles
        )
        start = int(cells[e][_SIDE_CORNERS[side][0]])
        owner_start = int(cells[owner][_SIDE_CORNERS[owner_side][0]])
        tau = 1.0 if start == owner_start else -1.0
        return edge_ids[key], (owner, owner_side, tau, float(rho[0]))

    new_cells, new_blocks, new_dirs, parents, positions = [], [], [], [], []
    identity = np.zeros((n + 1, n + 1))
    identity[powers, powers] = 1.0
    for e in range(n_e):
        for i in range(2):
            for j in range(2):
                cell, block, direction = [], [], []
                for k_s, k_t in QUAD_CORNERS:
                    point = (i + k_s, j + k_t)
                    corner = corner_of(point)
                    if corner is not None:
                        cell.append(int(cells[e][corner]))
                        block.append(half[:, None] * blocks[e, corner])
                        direction.append(directions[e, corner])
                        continue
                    if point == (1, 1):
                        cell.append(centre0 + e)
                        block.append(np.stack([identity, identity]))
                        direction.append(np.arange(2))
                        continue
                    # an edge point: the side whose normal coordinate is 0 or 2
                    axis = 0 if point[0] != 1 else 1
                    side = (axis, point[axis] == 2)
                    c0, c1 = _SIDE_CORNERS[side]
                    if cells[e][c0] == cells[e][c1]:
                        # a side collapsed on a pole: its points are the pole
                        cell.append(int(cells[e][c0]))
                        block.append(np.stack([identity, identity]))
                        direction.append(np.arange(2))
                        continue
                    vertex, relation = edge_relation(e, side)
                    cell.append(vertex)
                    if relation is None:
                        block.append(np.stack([identity, identity]))
                        direction.append(np.arange(2))
                        continue
                    _, owner_side, tau, rho = relation
                    normal, owner_normal = axis, owner_side[0]
                    factors = np.zeros((2, n + 1, n + 1))
                    factors[normal][powers, powers] = rho**powers
                    factors[1 - normal][powers, powers] = tau**powers
                    dirs = np.zeros(2, dtype=np.int64)
                    dirs[normal] = owner_normal
                    dirs[1 - normal] = 1 - owner_normal
                    block.append(factors)
                    direction.append(dirs)
                new_cells.append(cell)
                new_blocks.append(np.stack(block))
                new_dirs.append(np.stack(direction))
                parents.append(e)
                positions.append((i, j))
    return (
        np.asarray(new_cells, dtype=np.int64),
        np.asarray(new_blocks),
        np.asarray(new_dirs, dtype=np.int64),
        np.asarray(parents, dtype=np.int64),
        np.asarray(positions, dtype=np.int64),
    )


def _child_pole_jets(cells, poles, pole_jets, refined_cells, parents, positions, k):
    """Pole jets of the children of :func:`refine_frame_mesh` (``(n_c, 4, 2, 2)``)."""
    out = np.zeros((refined_cells.shape[0], 4, 2, 2))
    for c, (p, pos) in enumerate(zip(parents, positions)):
        for kk, corner in enumerate(QUAD_CORNERS):
            if int(refined_cells[c, kk]) not in poles:
                continue
            for side, (c0, c1) in _SIDE_CORNERS.items():
                axis, is_max = side
                if cells[p, c0] != cells[p, c1] or int(cells[p, c0]) not in poles:
                    continue
                if pos[axis] + corner[axis] != (k if is_max else 0):
                    continue
                tau = (pos[1 - axis] + corner[1 - axis]) / k
                j0, m0 = pole_jets[p, c0, 0], pole_jets[p, c0, 1]
                j1, m1 = pole_jets[p, c1, 0], pole_jets[p, c1, 1]
                g = (
                    (2 * tau**3 - 3 * tau**2 + 1) * j0
                    + (tau**3 - 2 * tau**2 + tau) * m0
                    + (-2 * tau**3 + 3 * tau**2) * j1
                    + (tau**3 - tau**2) * m1
                )
                dg = (
                    (6 * tau**2 - 6 * tau) * j0
                    + (3 * tau**2 - 4 * tau + 1) * m0
                    + (-6 * tau**2 + 6 * tau) * j1
                    + (3 * tau**2 - 2 * tau) * m1
                )
                out[c, kk, 0] = g / k
                out[c, kk, 1] = dg / k**2
                break
    return out


def refine_frame_mesh(
    cells: Any,
    order: int,
    betas: Any = None,
    directions: Any = None,
    levels: int = 1,
    poles: Any = None,
    pole_jets: Any = None,
) -> RefinedFrame:
    """Split every element of a quadrilateral frame mesh into ``2^l x 2^l`` children.

    The children are elements of a frame mesh of the same kind (plan 2.7):
    their maps are the parents' restricted (the geometry is the coarse one,
    exactly), the coarse vertices keep their frames, each new vertex takes
    the child-scale frame of one element touching it, and the factors
    follow (:func:`_one_refinement`). On a mesh whose edges pass the checks
    of plan 2.6 (constant ratio, affine normal change) the refined space
    contains the coarse one, so ``P = R_f P_loc E_c`` is exact.

    Args:
        cells: ``(n_e, 4)`` the coarse elements' vertices.
        order: HB order ``n``.
        betas: As in :func:`hermite_bezier_frame_extraction`.
        directions: As in :func:`hermite_bezier_frame_extraction`.
        levels: Bisections ``l``.
        poles: As in :func:`hermite_bezier_frame_extraction`.
        pole_jets: The coarse elements' pole jets, as there.

    Returns:
        The :class:`RefinedFrame` (with the children's ``pole_jets``).

    Raises:
        ValueError: For poles without ``pole_jets``.
    """
    n = int(order)
    cells = np.asarray(cells, dtype=np.int64)
    pole_set = frozenset(int(v) for v in (() if poles is None else poles))
    if pole_set and pole_jets is None:
        raise ValueError("poles need pole_jets, (n_e, 4, 2, 2).")
    coarse_cells = cells
    n_e = cells.shape[0]
    betas = np.ones((n_e, 4, 2)) if betas is None else np.asarray(betas, dtype=float)
    blocks = _factor_blocks(betas, n)
    if directions is None:
        directions = np.broadcast_to(np.arange(2), (n_e, 4, 2))
    directions = np.asarray(directions, dtype=np.int64)
    parents = np.arange(n_e)
    positions = np.zeros((n_e, 2), dtype=np.int64)
    for _ in range(int(levels)):
        cells, blocks, directions, up, pos = _one_refinement(
            cells, blocks, directions, n, pole_set
        )
        positions = 2 * positions[up] + pos
        parents = parents[up]
    k = 2 ** int(levels)
    child_jets = None
    if pole_set:
        child_jets = _child_pole_jets(
            coarse_cells,
            pole_set,
            np.asarray(pole_jets, dtype=float),
            cells,
            parents,
            positions,
            k,
        )
    return RefinedFrame(
        cells=cells,
        blocks=blocks[..., 1:, 1:],
        directions=directions,
        parents=parents,
        positions=positions,
        k=k,
        poles=tuple(sorted(pole_set)),
        pole_jets=child_jets,
    )


def frame_extraction_on_patches(
    refined: RefinedFrame, order: int, connectivity: Any, check: str = "raise"
) -> ExtractionOperator:
    """The refined frame's ``E`` on the coarse elements as ``k x k`` HB patches.

    A container keeps one patch per coarse element (its map, its
    parametric HB space on ``k x k`` cells); the patch's DOF at a grid
    vertex, a derivative along the patch's logical axes, is ``k^|q|`` times
    the child-scale derivative that the children's frame ``E`` gives. Read
    through the patch space's ``connectivity`` (cell, local function) ->
    patch DOF, so no numbering is assumed.

    Args:
        refined: :func:`refine_frame_mesh` of the coarse frame mesh.
        order: HB order ``n``.
        connectivity: ``(k^2, 4 (n + 1)^2)`` the connectivity of one patch
            space (every patch has the same, cells in C order, local
            functions in the C order of the 1D factors as the frame's rows).
        check: Passed to :func:`hermite_bezier_frame_extraction`.

    Returns:
        The patch-to-global operator (no masters; the container builds its
        left inverse).
    """
    import scipy.sparse as sp

    n = int(order)
    per = n + 1
    k = int(refined.k)
    frame = hermite_bezier_frame_extraction(
        refined.cells,
        n,
        refined.blocks,
        refined.directions,
        check=check,
        poles=refined.poles,
        pole_jets=refined.pole_jets,
    )
    extraction = frame.extraction
    conn = np.asarray(connectivity, dtype=np.int64)
    n_patch_dofs = int(conn.max()) + 1
    child_of = {
        (int(p), int(i), int(j)): c
        for c, (p, (i, j)) in enumerate(zip(refined.parents, refined.positions))
    }
    n_parents = int(refined.parents.max()) + 1
    matrices = []
    for p in range(n_parents):
        rows = [None] * n_patch_dofs
        for cell in range(k * k):
            i, j = divmod(cell, k)
            child = extraction.patch_matrix(child_of[(p, i, j)])
            for k_s, k_t in QUAD_CORNERS:
                for q_s in range(per):
                    for q_t in range(per):
                        # the cell's local functions and the frame's rows
                        # share the C order of the 1D factors
                        frame_row = (k_s * per + q_s) * 2 * per + k_t * per + q_t
                        dof = int(conn[cell, frame_row])
                        if rows[dof] is None:
                            rows[dof] = child[frame_row] * float(k) ** (q_s + q_t)
        matrices.append(sp.vstack(rows).tocsr())
    return ExtractionOperator.from_matrices(
        matrices, None, n_global=extraction.n_global
    )
