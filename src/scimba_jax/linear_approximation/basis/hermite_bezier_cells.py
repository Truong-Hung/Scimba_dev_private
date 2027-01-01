"""Bicubic Hermite-Bezier elements on a list of quadrilateral cells (JOREK-like).

The solver sees cells and shared vertices only, as JOREK's grid (a list of
Bezier quadrilaterals with shared nodes): no patches. Every cell is one
bicubic HB element on ``[0, 1]^2`` whose 16 local functions are
``H_{j_s}(y_s) H_{j_t}(y_t)``, ``j = 2 k + q`` (corner ``k`` in ``{0, 1}``,
derivative order ``q`` in ``{0, 1}``, :func:`hermite_bezier_1d`), local index
``4 j_s + j_t``. A vertex carries the global DOFs: the value, one derivative
per frame vector and the twist; a cell reads each of its 16 local
coefficients as ONE global DOF times a scale (the element size factor of
JOREK, ``beta``):

    theta_c[l] = scale[c, l] * U[connectivity[c, l]].

The space is therefore a scaled gather (no extraction matrix): the scales
sit in the basis (``scale[c, l] H_l``), the connectivity in the usual DOF
table, and any CG-FEM scheme of scimba assembles it with one ``vmap`` over
the cells.

Which slots share a global DOF is decided by a weighted union of the 16
corner slots of every cell (:func:`hermite_cell_frames`):

- the value: one per vertex (``C^0`` everywhere);
- the derivative along a shared edge, at both of its ends: one per edge end
  (the edge traces agree, ``C^0`` across every edge);
- across a ``C^1`` edge, the derivatives across it and the twists at both
  ends: the two corners then read one frame (a regular vertex of valence 4
  joined by ``C^1`` edges has one frame: point, two vectors, twist).

An edge is ``C^1`` when the geometry is ``G^1`` across it in the HB sense
(the cross derivatives parallel with ONE ratio along the edge, the twists
consistent) and none of its ends is a singular vertex (declared, e.g. an
X-point or a corner of the boundary, or a pole: a vertex on a collapsed
side). At a singular vertex every corner keeps its own cross derivative and
twist: the field is ``C^0`` there, the JOREK level at its X-points and axis.
On a collapsed side (a pole) the derivative along the side is the zero
function (scale 0): the field is constant along it.

The frame of a class is the jet of one of its slots (the representative);
the others' scales are the projections of their jets onto it, checked to a
tolerance, and the twist's scale is the product of the corner's two
derivative scales. The same scaled gather maps the frames to the cells'
maps (isoparametric), which is how the geometry of a cell is a bicubic HB
map of its corner jets (:class:`HermiteCells`).

Design, measurements and the flux-aligned use: basis NOTES ("HB on a cell
list"), doc_math page 08.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import LocalBasis, _unit_point
from scimba_jax.linear_approximation.basis.dof_map import (
    DofMap,
    DofTable,
    _boundary_faces_of,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    hermite_bezier_1d,
    hermite_bezier_1d_numpy,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.utils.scimba_pytree import dynamic

__all__ = [
    "CellFrames",
    "HermiteBezierCellDofMap",
    "HermiteBezierCellMesh",
    "HermiteCells",
    "hermite_bezier_cell_basis",
    "hermite_bezier_cell_mesh",
    "hermite_cell_frames",
    "hermite_cell_interpolant",
    "hermite_cells_hierarchy",
    "local_slot",
]

#: Corners in tensor order ``k = 2 k_s + k_t``.
CORNERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
#: Jet order ``q``: value, ``d_s``, ``d_t``, ``d_st``
#: (``q_s = q & 1``, ``q_t = q >> 1``).
JETS = ((0, 0), (1, 0), (0, 1), (1, 1))
#: Corners of local side ``2 axis + far`` (the ``UnstructuredMesh`` face numbering).
SIDE_CORNERS = np.array([[0, 1], [2, 3], [0, 2], [1, 3]])
#: The jet along each side (its tangent) and across it.
SIDE_TANGENT = np.array([2, 2, 1, 1])
SIDE_NORMAL = np.array([1, 1, 2, 2])
#: Default relative tolerance of the frame checks (gluing-level misfits are 1e-8).
FRAME_TOL = 1e-6


def local_slot(corner: Any, jet: Any) -> Any:
    """Local index ``4 (2 k_s + q_s) + 2 k_t + q_t`` of corner ``k``, jet ``q``.

    Args:
        corner: Corner(s) ``k = 2 k_s + k_t``.
        jet: Jet index(es) ``q`` (:data:`JETS`).

    Returns:
        The local function index (numpy).
    """
    corner, jet = np.asarray(corner), np.asarray(jet)
    k_s, k_t = corner // 2, corner % 2
    q_s, q_t = jet & 1, jet >> 1
    return 4 * (2 * k_s + q_s) + 2 * k_t + q_t


#: ``SLOTS[k, q]``: the local index of every corner and jet.
SLOTS = local_slot(np.arange(4)[:, None], np.arange(4)[None, :])


def _hermite_tables(y: np.ndarray, derivative: int = 0) -> np.ndarray:
    """``(n, 4)`` the 1D HB functions (or a derivative) at points ``y``."""
    return hermite_bezier_1d_numpy(np.asarray(y, dtype=float), 1, derivative)


# ── Cells as bicubic HB maps of their corner jets ───────────────────────────


class HermiteCells:
    """Cells whose maps are the bicubic HB maps of their corner jets.

    A cell set (``n_cells``, ``points``) for the samplers of
    ``meshes/cell_maps.py``: with the jets of a spline map at its knot-span
    corners, the cell IS that map (a cubic spline is one bicubic polynomial
    per span). Two cells that share an edge with the same end points and
    tangents share its curve (the edge trace is the cubic Hermite of its
    ends), so the sampled mesh is conforming.

    Args:
        jets: ``(n_cells, 4, 4, dim)``: corner ``k`` (:data:`CORNERS`), jet
            ``q`` (:data:`JETS`), the derivatives with respect to the cell's
            reference coordinates ``y`` in ``[0, 1]^2``.

    Raises:
        ValueError: If ``jets`` is not ``(n, 4, 4, dim)``.
    """

    def __init__(self, jets: np.ndarray):
        self.jets = np.asarray(jets, dtype=float)
        if self.jets.ndim != 4 or self.jets.shape[1:3] != (4, 4):
            raise ValueError(f"jets must be (n, 4, 4, dim), got {self.jets.shape}")

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return int(self.jets.shape[0])

    @property
    def coefficients(self) -> np.ndarray:
        """``(n, 16, dim)`` the local HB coefficients (index :func:`local_slot`)."""
        out = np.empty((self.n_cells, 16, self.jets.shape[-1]))
        out[:, SLOTS.reshape(-1)] = self.jets.reshape(self.n_cells, 16, -1)
        return out

    @classmethod
    def from_bezier(cls, control: np.ndarray) -> "HermiteCells":
        """The cells of bicubic Bezier control nets ``(n, 4, 4, dim)``.

        Args:
            control: ``P[c, i, j]``, ``i`` along the reference axis 0.

        Returns:
            The same maps as HB cells (exact: both are bicubic).
        """
        p = np.asarray(control, dtype=float)
        jets = np.empty((p.shape[0], 4, 4, p.shape[-1]))
        for k, (a, b) in enumerate(CORNERS):
            i0, i1 = (0, 1) if a == 0 else (3, 2)
            j0, j1 = (0, 1) if b == 0 else (3, 2)
            si, sj = (1.0 if a == 0 else -1.0), (1.0 if b == 0 else -1.0)
            jets[:, k, 0] = p[:, i0, j0]
            jets[:, k, 1] = 3.0 * si * (p[:, i1, j0] - p[:, i0, j0])
            jets[:, k, 2] = 3.0 * sj * (p[:, i0, j1] - p[:, i0, j0])
            jets[:, k, 3] = (
                9.0
                * si
                * sj
                * (p[:, i1, j1] - p[:, i1, j0] - p[:, i0, j1] + p[:, i0, j0])
            )
        return cls(jets)

    def _evaluate(self, y_s: np.ndarray, y_t: np.ndarray, cells: Any, ds: int, dt: int):
        coefficients = self.coefficients[cells].reshape(len(cells), 4, 4, -1)
        hs = _hermite_tables(y_s, ds)  # (m, 4)
        ht = _hermite_tables(y_t, dt)
        return np.einsum("cijd,mi,mj->cmd", coefficients, hs, ht)

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """``(n_cells, n_points, dim)`` the images of reference points.

        Args:
            x_ref: ``(n_points, 2)`` points of ``[0, 1]^2``.
            cells: Cell indices (all by default).

        Returns:
            The physical points.
        """
        x_ref = np.asarray(x_ref, dtype=float).reshape(-1, 2)
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        return self._evaluate(x_ref[:, 0], x_ref[:, 1], cells, 0, 0)

    def refined(self, refine: int) -> "HermiteCells":
        """Every cell cut ``refine x refine``, children ``c refine^2 + m``.

        ``m`` is the order of ``cell_maps.sampled_cells`` (Morton for powers of
        two, row-major otherwise), so the children match the sampled mesh.

        Args:
            refine: Sub-cells per direction.

        Returns:
            The children's jets (exact: restrictions of the bicubic maps).
        """
        from scimba_jax.linear_approximation.meshes.cell_maps import _morton

        r = int(refine)
        if r == 1:
            return self
        i, j = np.meshgrid(np.arange(r), np.arange(r), indexing="ij")
        i, j = i.reshape(-1), j.reshape(-1)
        order = np.empty(r * r, int)
        order[_morton(r)] = np.arange(r * r)  # row-major sub-cell of child m
        i, j = i[order], j[order]
        n, dim = self.n_cells, self.jets.shape[-1]
        jets = np.empty((n, r * r, 4, 4, dim))
        coefficients = self.coefficients.reshape(n, 4, 4, dim)
        for k, (a, b) in enumerate(CORNERS):
            ys, yt = (i + a) / r, (j + b) / r
            for q, (q_s, q_t) in enumerate(JETS):
                hs = _hermite_tables(ys, q_s) / r**q_s  # (r^2, 4)
                ht = _hermite_tables(yt, q_t) / r**q_t
                jets[:, :, k, q] = np.einsum("cijd,mi,mj->cmd", coefficients, hs, ht)
        return HermiteCells(jets.reshape(n * r * r, 4, 4, dim))


def subdivision_matrices(refine: int) -> np.ndarray:
    """``(refine^2, 16, 16)``: a child's local HB coefficients from its parent's.

    Child ``m = a_0 refine + a_1`` (the nested transfers' order) on
    ``[a_0, a_0 + 1] x [a_1, a_1 + 1] / refine``; its derivatives are taken in
    its own reference coordinates (a factor ``1 / refine`` per order).

    Args:
        refine: Children per direction.

    Returns:
        The matrices, rows and columns in the local order (:func:`local_slot`).
    """
    # Local: the transfer package imports this module.
    from scimba_jax.linear_approximation.transfer.hermite_bezier import (
        hermite_bezier_child_values,
    )

    r = int(refine)
    # the 1D rows j = 2 k + q, slopes in the child's own coordinates
    rows = hermite_bezier_child_values(1, r) / np.tile([1.0, r], 2)[:, None]
    out = np.empty((r * r, 16, 16))
    for a0 in range(r):
        for a1 in range(r):
            out[a0 * r + a1] = np.kron(rows[a0], rows[a1])
    return out


# ── Frames: which slots share a DOF, and their scales ───────────────────────


class CellFrames(NamedTuple):
    """The scaled gather of an HB cell list (:func:`hermite_cell_frames`).

    Args:
        connectivity: ``(n, 16)`` the global DOF each local function reads.
        scales: ``(n, 16)`` its scale (0: the zero function of a collapsed
            side, which reads the corner's value DOF).
        n_dofs: Number of global DOFs.
        geometry: ``(n_dofs, dim)`` each DOF's frame vector: the vertex for a
            value DOF, the frame vector for a derivative, the twist vector.
        point: ``(n_dofs, dim)`` the vertex each DOF sits at.
        kind: ``(n_dofs,)`` 0 value, 1 derivative, 2 twist.
        vertex: ``(n_dofs,)`` the vertex index.
        representative: ``(n_dofs, 2)`` a ``(cell, local index)`` reading the
            DOF with a nonzero scale (interpolation, injection).
        side_c1: ``(n, 4)`` whether local side ``2 axis + far`` is a ``C^1``
            interior edge.
        report: Counts and largest defects (``edges``, ``c1``, ``c0``,
            ``frame_defect``, ``twist_defect``, ``tangent_defect``).
    """

    connectivity: np.ndarray
    scales: np.ndarray
    n_dofs: int
    geometry: np.ndarray
    point: np.ndarray
    kind: np.ndarray
    vertex: np.ndarray
    representative: np.ndarray
    side_c1: np.ndarray
    report: dict


def cell_edges(cell_vertices: np.ndarray) -> tuple:
    """The interior edges of a quadrilateral cell list.

    Args:
        cell_vertices: ``(n, 4)`` vertex of each corner (:data:`CORNERS`).

    Returns:
        ``(pairs, collapsed)``: ``pairs (m, 2, 2)`` the two ``(cell, side)``
        of each interior edge; ``collapsed (n, 4)`` the sides whose two
        corners are one vertex (a pole).

    Raises:
        ValueError: If an edge is shared by more than two cells.
    """
    v = np.asarray(cell_vertices, dtype=np.int64)
    a, b = v[:, SIDE_CORNERS[:, 0]], v[:, SIDE_CORNERS[:, 1]]
    collapsed = a == b
    lo, hi = np.minimum(a, b).reshape(-1), np.maximum(a, b).reshape(-1)
    sides = np.nonzero(~collapsed.reshape(-1))[0]
    order = sides[np.lexsort((hi[sides], lo[sides]))]
    key = lo[order] * (int(v.max()) + 1) + hi[order]
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    counts = np.diff(np.r_[starts, key.size])
    if np.any(counts > 2):
        raise ValueError(
            f"{int(np.sum(counts > 2))} edges are shared by more than two cells."
        )
    first = order[starts[counts == 2]]
    second = order[starts[counts == 2] + 1]
    pairs = np.stack(
        [np.stack(np.divmod(first, 4), -1), np.stack(np.divmod(second, 4), -1)], 1
    )
    return pairs, collapsed


def _ends(v: np.ndarray, pairs: np.ndarray) -> tuple:
    """The two corners of each pair's cells at both ends, ``(m, 2)`` each."""
    c0, s0 = pairs[:, 0, 0], pairs[:, 0, 1]
    c1, s1 = pairs[:, 1, 0], pairs[:, 1, 1]
    k0 = SIDE_CORNERS[s0]  # (m, 2): the first cell's corners, end e
    w = v[c0[:, None], k0]  # the end vertices
    other = SIDE_CORNERS[s1]
    match = v[c1[:, None], other[:, :1]] == w  # (m, 2) first of the other side?
    k1 = np.where(match, other[:, :1], other[:, 1:])
    return k0, k1


def _norm(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(x * x, axis=-1))


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(a . b) / (b . b)`` (0 where ``b`` vanishes)."""
    bb = np.sum(b * b, -1)
    return np.where(bb > 0, np.sum(a * b, -1) / np.where(bb > 0, bb, 1.0), 0.0)


def _edge_c1(jets, pairs, k0, k1, singular_end, tol) -> tuple:
    """Whether each interior edge is ``C^1`` (geometric test), and its defects."""
    c0, s0 = pairs[:, 0, 0], pairs[:, 0, 1]
    c1, s1 = pairs[:, 1, 0], pairs[:, 1, 1]
    ja = jets[c0[:, None], k0]  # (m, 2, 4, dim)
    jb = jets[c1[:, None], k1]
    ta, na = SIDE_TANGENT[s0][:, None], SIDE_NORMAL[s0][:, None]
    tb, nb = SIDE_TANGENT[s1][:, None], SIDE_NORMAL[s1][:, None]
    pick = np.arange(2)[None, :]
    rows = np.arange(len(pairs))[:, None]
    fa_t, fa_n, fa_x = ja[rows, pick, ta], ja[rows, pick, na], ja[rows, pick, 3]
    fb_t, fb_n, fb_x = jb[rows, pick, tb], jb[rows, pick, nb], jb[rows, pick, 3]
    o = _ratio(fb_t, fa_t)  # (m, 2)
    rho = _ratio(fb_n, fa_n)
    size_b = np.maximum(_norm(fb_t), 1e-300)
    tangent = _norm(fb_t - o[..., None] * fa_t) / size_b
    normal = _norm(fb_n - rho[..., None] * fa_n) / np.maximum(_norm(fb_n), 1e-300)
    twist = _norm(fb_x - (o * rho)[..., None] * fa_x) / np.maximum(
        _norm(fb_t) * _norm(fb_n), 1e-300
    )
    same_o = np.abs(o[:, 0] - o[:, 1]) <= tol * np.abs(o[:, 0])
    same_rho = np.abs(rho[:, 0] - rho[:, 1]) <= tol * np.abs(rho[:, 0])
    c1 = (
        np.all(normal <= tol, 1)
        & np.all(twist <= tol, 1)
        & same_rho
        & np.all(np.abs(rho) > 0, 1)
        & ~np.any(singular_end, 1)
    )
    affine = np.abs(o[:, 0] - o[:, 1]) / np.maximum(np.abs(o[:, 0]), 1e-300)
    return (
        c1 & same_o,
        float(np.max(tangent, initial=0.0)),
        float(np.max(affine, initial=0.0)),
    )


def hermite_cell_frames(
    jets: np.ndarray,
    cell_vertices: np.ndarray,
    singular: Any = (),
    side_c1: np.ndarray | None = None,
    tol: float = FRAME_TOL,
) -> CellFrames:
    """The scaled gather of bicubic HB cells (module docstring).

    Args:
        jets: ``(n, 4, 4, dim)`` corner jets (:class:`HermiteCells`).
        cell_vertices: ``(n, 4)`` the vertex of each corner; a vertex that two
            corners of a cell share is a pole (collapsed side).
        singular: Vertices where the field is only ``C^0`` (X-points, corners
            of the boundary). Poles are added.
        side_c1: ``(n, 4)`` the ``C^1`` interior sides, to take instead of
            the geometric test (a refined level inherits its parent's).
        tol: Relative tolerance of the tests and of the frame fits.

    Returns:
        The :class:`CellFrames`.

    Raises:
        ValueError: If two cells sharing an edge do not trace the same curve
            (non-affine change of parameter), or a frame does not fit its
            class within ``tol``.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    jets = np.asarray(jets, dtype=float)
    v = np.asarray(cell_vertices, dtype=np.int64)
    n, dim = jets.shape[0], jets.shape[-1]
    pairs, collapsed = cell_edges(v)
    k0, k1 = _ends(v, pairs)
    poles = np.unique(v[:, SIDE_CORNERS[:, 0]][collapsed])
    singular_set = np.zeros(int(v.max()) + 1, dtype=bool)
    singular_set[np.asarray(list(singular), dtype=np.int64)] = True
    singular_set[poles] = True
    c0_, s0 = pairs[:, 0, 0], pairs[:, 0, 1]
    c1_, s1 = pairs[:, 1, 0], pairs[:, 1, 1]
    end_vertex = v[c0_[:, None], k0]
    if side_c1 is None:
        c1, tangent_defect, affine_defect = _edge_c1(
            jets, pairs, k0, k1, singular_set[end_vertex], tol
        )
        if affine_defect > 1e3 * tol:
            raise ValueError(
                f"two cells share an edge with a non-affine change of parameter "
                f"(ratio of tangents differs by {affine_defect:.1e} along it): "
                "their edge curves differ."
            )
    else:
        side_c1 = np.asarray(side_c1, dtype=bool)
        c1 = side_c1[c0_, s0] & side_c1[c1_, s1] & ~np.any(singular_set[end_vertex], 1)
        tangent_defect = affine_defect = 0.0
    # slot graph on the 16 n local functions (values handled by vertex)
    a_t = c0_[:, None] * 16 + SLOTS[k0, SIDE_TANGENT[s0][:, None]]
    b_t = c1_[:, None] * 16 + SLOTS[k1, SIDE_TANGENT[s1][:, None]]
    links = [np.stack([a_t.reshape(-1), b_t.reshape(-1)], 1)]
    sel = np.nonzero(c1)[0]
    if sel.size:
        for jet_a, jet_b in ((SIDE_NORMAL[s0], SIDE_NORMAL[s1]), (3, 3)):
            ja = np.broadcast_to(
                np.asarray(jet_a)[sel, None] if np.ndim(jet_a) else jet_a, (sel.size, 2)
            )
            jb = np.broadcast_to(
                np.asarray(jet_b)[sel, None] if np.ndim(jet_b) else jet_b, (sel.size, 2)
            )
            a_ = c0_[sel, None] * 16 + SLOTS[k0[sel], ja]
            b_ = c1_[sel, None] * 16 + SLOTS[k1[sel], jb]
            links.append(np.stack([a_.reshape(-1), b_.reshape(-1)], 1))
    links = np.concatenate(links)
    size = 16 * n
    graph = coo_matrix(
        (np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(size, size)
    ).tocsr()
    _, label = connected_components(graph, directed=False)
    label = label.reshape(n, 16)
    # zero slots: the derivative along a collapsed side, at both its corners
    zero = np.zeros((n, 16), dtype=bool)
    cc, ss = np.nonzero(collapsed)
    for e in range(2):
        zero[cc, SLOTS[SIDE_CORNERS[ss, e], SIDE_TANGENT[ss]]] = True
    corner_of = np.empty(16, int)
    jet_of = np.empty(16, int)
    corner_of[SLOTS.reshape(-1)] = np.repeat(np.arange(4), 4)
    jet_of[SLOTS.reshape(-1)] = np.tile(np.arange(4), 4)
    slot_vertex = v[:, corner_of]  # (n, 16)
    slot_jet = np.broadcast_to(jet_of, (n, 16))
    value = slot_jet == 0
    # classes: values by vertex, the others by component (negative ids apart)
    cls = np.where(value, -1 - slot_vertex, label)
    live = ~zero
    keys, inverse = np.unique(cls[live], return_inverse=True)
    flat_cells, flat_slots = np.nonzero(live)
    kind_of = np.where(value[live], 0, np.where(slot_jet[live] == 3, 2, 1))
    vertex_of = slot_vertex[live]
    # per class: its vertex, kind and representative (first live member)
    member = np.arange(inverse.size)
    first = np.full(keys.size, inverse.size, dtype=np.int64)
    np.minimum.at(first, inverse, member)
    cls_vertex, cls_kind = vertex_of[first], kind_of[first]
    mixed = np.zeros(keys.size, dtype=bool)
    np.logical_or.at(mixed, inverse, kind_of != cls_kind[inverse])
    if mixed.any():
        raise ValueError("a DOF class mixes derivative and twist slots.")
    # DOF order: vertex major, then kind, then class
    dof_order = np.lexsort((np.arange(keys.size), cls_kind, cls_vertex))
    dof_of_class = np.empty(keys.size, dtype=np.int64)
    dof_of_class[dof_order] = np.arange(keys.size)
    connectivity = np.empty((n, 16), dtype=np.int64)
    connectivity[live] = dof_of_class[inverse]
    # a zero slot reads its corner's value DOF (any DOF would do: scale 0)
    connectivity_value = np.empty((n, 4), dtype=np.int64)
    connectivity_value[:] = connectivity[:, SLOTS[:, 0]]
    zc, zs = np.nonzero(zero)
    connectivity[zc, zs] = connectivity_value[zc, corner_of[zs]]
    # the corner's own same-axis check: its two derivative slots in two classes
    d_s = connectivity[:, SLOTS[:, 1]]
    d_t = connectivity[:, SLOTS[:, 2]]
    both = (d_s == d_t) & ~zero[:, SLOTS[:, 1]] & ~zero[:, SLOTS[:, 2]]
    if both.any():
        raise ValueError(
            "a corner's two derivatives fell into one frame vector (an "
            "extraordinary vertex joined by C^1 edges): declare it singular."
        )
    # frames: the representative's jet; scales: projections onto it
    slot_jets = jets[:, corner_of, jet_of]  # (n, 16, dim)
    rep_cell, rep_slot = flat_cells[first], flat_slots[first]
    rep_jet = slot_jets[rep_cell, rep_slot]  # (n_cls, dim)
    scales = np.zeros((n, 16))
    scales[live & value] = 1.0
    deriv = live & (slot_jet != 0) & (slot_jet != 3)
    frame = rep_jet[inverse]  # per live member, its class's representative jet
    member_jet = slot_jets[flat_cells, flat_slots]
    is_deriv = deriv[flat_cells, flat_slots]
    proj = _ratio(member_jet, frame)
    scales[flat_cells[is_deriv], flat_slots[is_deriv]] = proj[is_deriv]
    resid = _norm(member_jet - proj[:, None] * frame) / np.maximum(
        _norm(member_jet), 1e-300
    )
    frame_defect = float(np.max(resid[is_deriv], initial=0.0))
    # value classes: every member at the same point
    is_value = value[flat_cells, flat_slots]
    spread = _norm(member_jet - frame)[is_value]
    extent = float(np.max(_norm(jets[:, :, 0] - jets[:, :1, 0]), initial=1.0)) or 1.0
    point_defect = float(np.max(spread, initial=0.0)) / extent
    # twists: scale = product of the corner's derivative scales (a zero slot
    # counts 1), the frame the representative's twist over its product
    b_s = scales[:, SLOTS[:, 1]]
    b_t = scales[:, SLOTS[:, 2]]
    b_s = np.where(zero[:, SLOTS[:, 1]], 1.0, b_s)
    b_t = np.where(zero[:, SLOTS[:, 2]], 1.0, b_t)
    tw = SLOTS[:, 3]
    scales[:, tw] = b_s * b_t
    geometry = np.empty((keys.size, dim))
    geometry[:] = rep_jet
    is_twist = cls_kind == 2
    rep_scale = scales[rep_cell, rep_slot]
    geometry[is_twist] = rep_jet[is_twist] / rep_scale[is_twist, None]
    twist_members = ~is_value & ~is_deriv
    predicted = scales[flat_cells, flat_slots][:, None] * geometry[inverse]
    jet_s = slot_jets[flat_cells, SLOTS[corner_of[flat_slots], 1]]
    jet_t = slot_jets[flat_cells, SLOTS[corner_of[flat_slots], 2]]
    norm_x = np.maximum(np.maximum(_norm(jet_s), _norm(jet_t)) ** 2, 1e-300)
    twist_resid = _norm(member_jet - predicted) / norm_x
    twist_defect = float(np.max(twist_resid[twist_members], initial=0.0))
    if max(frame_defect, twist_defect, point_defect) > tol:
        raise ValueError(
            f"a frame does not fit its class: derivative {frame_defect:.1e}, "
            f"twist {twist_defect:.1e}, point {point_defect:.1e} (tol {tol:.0e})."
        )
    # per DOF, in the DOF order
    side_flags = np.zeros((n, 4), dtype=bool)
    side_flags[c0_[c1], s0[c1]] = True
    side_flags[c1_[c1], s1[c1]] = True
    dof_geometry = geometry[dof_order]
    points = jets[rep_cell, corner_of[rep_slot], 0]
    return CellFrames(
        connectivity=connectivity,
        scales=scales,
        n_dofs=int(keys.size),
        geometry=dof_geometry,
        point=points[dof_order],
        kind=cls_kind[dof_order].astype(np.int64),
        vertex=cls_vertex[dof_order].astype(np.int64),
        representative=np.stack([rep_cell, rep_slot], 1)[dof_order],
        side_c1=side_flags,
        report={
            "edges": int(len(pairs)),
            "c1": int(np.sum(c1)),
            "c0": int(len(pairs) - np.sum(c1)),
            "poles": int(poles.size),
            "singular": int(np.sum(singular_set)),
            "frame_defect": frame_defect,
            "twist_defect": twist_defect,
            "point_defect": point_defect,
            "tangent_defect": tangent_defect,
            "affine_defect": affine_defect,
        },
    )


# ── The mesh, the basis and the DOF map ─────────────────────────────────────


class HermiteBezierCellMesh(UnstructuredMesh):
    """An ``UnstructuredMesh`` of degree 3 whose cells are HB elements with frames.

    The Lagrange nodes of degree 3 sample the cells' bicubic maps, so the mesh
    geometry IS the HB geometry; the element size factors (``hb_scales``,
    ``(n, 16)``, a pytree leaf) are read by the basis, the rest of the frames
    (:class:`CellFrames`, host data) by the DOF map.

    Args:
        nodes: Lagrange nodes (``cell_maps.sampled_cells`` of the cells, ``q = 3``).
        cells: Their connectivity.
        ref_quad: Reference quadrature.
        frames: The :class:`CellFrames` of the cells.
        hermite_cells: The :class:`HermiteCells` the mesh samples.
        **kwargs: Passed to ``UnstructuredMesh``.
    """

    hb_scales = dynamic()
    _scimba_static_caches = UnstructuredMesh._scimba_static_caches + (
        "_hb_frames",
        "_hb_cells",
    )

    def __init__(
        self,
        nodes: np.ndarray,
        cells: np.ndarray,
        ref_quad: Any,
        frames: CellFrames,
        hermite_cells: HermiteCells,
        **kwargs: Any,
    ):
        super().__init__(nodes, cells, ref_quad, order=3, **kwargs)
        self.hb_scales = scimba.xp.asarray(frames.scales)
        # opaque holders: a NamedTuple in a static cache is taken apart by the
        # generic flatten (scimba CLAUDE.md, "private caches")
        self.__dict__["_hb_frames"] = _Opaque(frames)
        self.__dict__["_hb_cells"] = _Opaque(hermite_cells)

    @property
    def frames(self) -> CellFrames:
        """The :class:`CellFrames` (host data)."""
        return self.__dict__["_hb_frames"].value

    @property
    def hermite_cells(self) -> HermiteCells:
        """The :class:`HermiteCells` of the mesh."""
        return self.__dict__["_hb_cells"].value


class _Opaque:
    """A host object kept whole through the pytree round trips (no ``__eq__``)."""

    __slots__ = ("value",)

    def __init__(self, value: Any):
        self.value = value


def _corner_vertices(cells: np.ndarray) -> np.ndarray:
    """``(n, 4)`` the corner nodes of degree-3 cells, in :data:`CORNERS` order."""
    return np.asarray(cells)[:, [0, 3, 12, 15]]


def _vertices_near(nodes: np.ndarray, points: Any, tol: float) -> np.ndarray:
    """The nodes within ``tol`` of each point (all of them)."""
    points = np.asarray(points, dtype=float).reshape(-1, nodes.shape[-1])
    if points.size == 0:
        return np.zeros(0, dtype=np.int64)
    d = np.linalg.norm(nodes[None, :, :] - points[:, None, :], axis=-1)
    return np.unique(np.nonzero(d <= tol)[1])


def hermite_bezier_cell_mesh(
    hermite_cells: HermiteCells,
    ref_quad: Any,
    refine: int = 1,
    singular_points: Any = (),
    side_c1: np.ndarray | None = None,
    tol: float = FRAME_TOL,
    merge_tol: float | None = None,
    **kwargs: Any,
) -> HermiteBezierCellMesh:
    """The HB cell mesh of a cell set, each cell cut ``refine x refine``.

    Args:
        hermite_cells: The cells (:class:`HermiteCells`).
        ref_quad: Reference quadrature (5 x 5 Gauss points or more).
        refine: Sub-cells per cell and direction (children ``c refine^2 + m``).
        singular_points: ``(k, dim)`` points where the field is ``C^0`` only
            (X-points, corners of the boundary); poles are found.
        side_c1: ``(n, 4)`` the ``C^1`` sides of the cells at ``refine = 1``
            (inherited by the sub-cells; interior sub-cell sides are ``C^1``);
            None: the geometric test at this level.
        tol: Frame tolerance (:func:`hermite_cell_frames`).
        merge_tol: Node merge distance (``sampled_cells``).
        **kwargs: Passed to ``UnstructuredMesh``.

    Returns:
        The :class:`HermiteBezierCellMesh`.
    """
    from scimba_jax.linear_approximation.meshes.cell_maps import _morton, sampled_cells

    r = int(refine)
    nodes, cells = sampled_cells([hermite_cells], 3, r, merge_tol, collapsed=True)
    fine = hermite_cells.refined(r)
    corner_vertices = _corner_vertices(cells)
    extent = float(np.linalg.norm(nodes.max(0) - nodes.min(0)))
    singular = _vertices_near(nodes, singular_points, 1e-9 * extent)
    inherited = None
    if side_c1 is not None:
        side_c1 = np.asarray(side_c1, dtype=bool)
        i, j = np.meshgrid(np.arange(r), np.arange(r), indexing="ij")
        i, j = i.reshape(-1), j.reshape(-1)
        order = np.empty(r * r, int)
        order[_morton(r)] = np.arange(r * r)
        i, j = i[order], j[order]  # sub-cell (i, j) of child m
        on = np.stack([i == 0, i == r - 1, j == 0, j == r - 1], 1)  # (r^2, 4)
        parent = np.repeat(np.arange(hermite_cells.n_cells), r * r)
        on = np.tile(on, (hermite_cells.n_cells, 1))
        inherited = np.where(on, side_c1[parent], True)
    frames = hermite_cell_frames(
        fine.jets, corner_vertices, singular, side_c1=inherited, tol=tol
    )
    return HermiteBezierCellMesh(nodes, cells, ref_quad, frames, fine, **kwargs)


def hermite_cells_hierarchy(
    hermite_cells: HermiteCells,
    ref_quad: Any,
    refines: Any = (1, 2),
    singular_points: Any = (),
    tol: float = FRAME_TOL,
    coarse_order: int | None = None,
    lagrange_quad: Any = None,
    merge_tol: float | None = None,
    **kwargs: Any,
) -> Any:
    """Nested HB cell meshes at ``refines`` (each dividing the next).

    The coarsest level classifies the edges (geometric test), the others
    inherit it, so the spaces are nested and the cellwise subdivision is the
    exact prolongation (``transfer.hermite_bezier_cells``).

    Args:
        hermite_cells: The cells at ``refine = 1``.
        ref_quad: Reference quadrature.
        refines: Increasing refinements, or the finest one alone (an
            integer: ``cell_maps.refinement_chain``, ratio 2 above).
        singular_points: As in :func:`hermite_bezier_cell_mesh`.
        tol: Frame tolerance.
        coarse_order: A nodal Lagrange level of this degree under the first
            one, on the same cells (children table the identity,
            ``LagrangeToHermiteCellTransfer``): a small coarsest level for the
            cycle's dense factorisation when the HB cells cannot coarsen.
        lagrange_quad: Its quadrature (``ref_quad`` by default).
        merge_tol: Node merge distance (``sampled_cells``).
        **kwargs: Passed to the meshes.

    Returns:
        A ``MeshHierarchy``, coarse first.
    """
    from scimba_jax.linear_approximation.meshes.cell_maps import (
        _children,
        unstructured_from_cells,
    )
    from scimba_jax.mapping.mesh_hierarchy import MeshHierarchy, Refinement

    if np.ndim(refines) == 0:
        from scimba_jax.linear_approximation.meshes.cell_maps import refinement_chain

        refines = refinement_chain(int(refines))
    refines = [int(r) for r in refines]
    base = hermite_bezier_cell_mesh(
        hermite_cells, ref_quad, 1, singular_points, None, tol, merge_tol, **kwargs
    )
    side_c1 = base.frames.side_c1
    levels, steps = [], []
    if coarse_order is not None:
        lagrange = unstructured_from_cells(
            [hermite_cells],
            int(coarse_order),
            lagrange_quad or ref_quad,
            refines[0],
            merge_tol,
            collapsed=True,
            **kwargs,
        )
        levels.append(lagrange)
    for level, r in enumerate(refines):
        mesh = (
            base
            if r == 1
            else hermite_bezier_cell_mesh(
                hermite_cells,
                ref_quad,
                r,
                singular_points,
                side_c1,
                tol,
                merge_tol,
                **kwargs,
            )
        )
        if levels and level == 0:  # the same cells, the Lagrange level below
            n = levels[-1].n_cells_total
            identity = np.arange(n)
            steps.append(
                Refinement(mesh.nodes, mesh.cells, identity, identity[:, None], 0.0)
            )
        elif levels:
            children = _children(hermite_cells.n_cells, refines[level - 1], r)
            parent = np.empty(children.size, int)
            parent[children.reshape(-1)] = np.repeat(
                np.arange(children.shape[0]), children.shape[1]
            )
            steps.append(Refinement(mesh.nodes, mesh.cells, parent, children, 0.0))
        levels.append(mesh)
    return MeshHierarchy(levels, steps)


def local_hermite_cell_basis_by_logical(
    y: scimba.xp.ndarray, i: Any, mesh: Any, out_dim: int = 1
) -> scimba.xp.ndarray:
    """The 16 scaled bicubic HB functions of cell ``i`` at a unit-cell point.

    Args:
        y: ``(2,)`` unit-cell coordinates.
        i: Cell index (may be traced).
        mesh: A :class:`HermiteBezierCellMesh` (its ``hb_scales``).
        out_dim: Number of unknowns.

    Returns:
        ``(16, out_dim)``.
    """
    hs = hermite_bezier_1d(y[0], 1)
    ht = hermite_bezier_1d(y[1], 1)
    phi = (hs[:, None] * ht[None, :]).reshape(-1) * mesh.hb_scales[i]
    return scimba.xp.repeat(phi[:, scimba.xp.newaxis], out_dim, axis=-1)


def local_hermite_cell_basis(
    coords: scimba.xp.ndarray, i: Any, mesh: Any, out_dim: int = 1
) -> scimba.xp.ndarray:
    """The same at a physical point (the cell's inverse map).

    Args:
        coords: ``(dim,)`` physical coordinates.
        i: Cell index.
        mesh: The mesh.
        out_dim: Number of unknowns.

    Returns:
        ``(16, out_dim)``.
    """
    y, _ = _unit_point(coords, i, mesh)
    return local_hermite_cell_basis_by_logical(y, i, mesh, out_dim)


def hermite_bezier_cell_basis(
    mesh: HermiteBezierCellMesh, out_dim: int = 1
) -> AnalyticBasis:
    """The bicubic HB basis of a cell mesh (glue with :class:`HermiteBezierCellDofMap`).

    Args:
        mesh: The :class:`HermiteBezierCellMesh`.
        out_dim: Number of unknowns.

    Returns:
        The basis (16 functions per cell, ``hermite_frame="cells"``).
    """
    return AnalyticBasis(
        nb_basis=16,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=LocalBasis(local_hermite_cell_basis, out_dim=out_dim),
        local_basis_by_logical=LocalBasis(
            local_hermite_cell_basis_by_logical, out_dim=out_dim
        ),
        basis_type="scalar" if out_dim == 1 else "vec",
        hermite_order=1,
        hermite_frame="cells",
    )


class HermiteBezierCellDofMap(DofMap):
    """The global vertex DOFs of :func:`hermite_bezier_cell_basis` (its frames).

    Dirichlet: the DOFs read by a boundary face's trace (the value and the
    derivative along the face at its two corners), set to ``g`` and
    ``grad g . X`` (``X`` the DOF's frame vector), which the datum determines.

    Args:
        basis: The HB cell basis.

    Raises:
        ValueError: If the mesh carries no frames.
    """

    def __init__(self, basis: Any):
        super().__init__(basis)
        if not isinstance(self.mesh, HermiteBezierCellMesh):
            raise ValueError(
                "HermiteBezierCellDofMap needs a HermiteBezierCellMesh, got "
                f"{type(self.mesh).__name__}."
            )
        self.frames = self.mesh.frames

    def build(self) -> DofTable:
        """The DOF table.

        Returns:
            Connectivity ``(n, 16)`` and the DOF count.
        """
        return DofTable(
            connectivity=np.asarray(self.frames.connectivity, dtype=np.int64),
            signs=None,
            n_dofs_total=int(self.frames.n_dofs),
            n_coeff_per_dof=self.basis.out_dim,
        )

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """The DOFs of the traces on a boundary.

        Args:
            name: ``"boundary"`` or a labelled side.

        Returns:
            Sorted global DOFs.
        """
        owners, faces = _boundary_faces_of(self.mesh, name)
        faces = np.asarray(faces, dtype=np.int64)
        owners = np.asarray(owners, dtype=np.int64)
        if owners.size == 0:
            return np.zeros(0, dtype=np.int64)
        corners = SIDE_CORNERS[faces]  # (m, 2)
        jets = np.stack([np.zeros_like(faces), SIDE_TANGENT[faces]], 1)  # (m, 2)
        slots = SLOTS[corners[:, :, None], jets[:, None, :]].reshape(len(faces), 4)
        scales = self.frames.scales[owners[:, None], slots]
        dofs = self.frames.connectivity[owners[:, None], slots]
        return np.unique(dofs[scales != 0.0])

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """The vertex of each DOF.

        Args:
            bnd_indices: Global DOFs.

        Returns:
            ``(n, dim)``.
        """
        return np.asarray(self.frames.point)[np.asarray(bnd_indices, dtype=np.int64)]

    def dirichlet_values(
        self, value_fn: Any, positions: Any, indices: np.ndarray
    ) -> scimba.xp.ndarray:
        """``g`` for a value DOF, ``grad g . X`` for a derivative DOF.

        Args:
            value_fn: The datum ``g`` (one point -> ``(out_dim,)``).
            positions: ``(n, dim)`` the DOFs' vertices (may be traced).
            indices: The DOFs (numpy).

        Returns:
            ``(n, out_dim)``.

        Raises:
            ValueError: If a twist DOF is asked for (no trace reads one).
        """
        indices = np.asarray(indices, dtype=np.int64)
        kind = self.frames.kind[indices]
        if np.any(kind == 2):
            raise ValueError("a twist DOF is not set by a Dirichlet datum.")
        frame = scimba.xp.asarray(
            np.where(kind[:, None] == 1, self.frames.geometry[indices], 0.0)
        )
        is_value = scimba.xp.asarray((kind == 0)[:, None].astype(float))

        def one(x, d, w):
            g = scimba.xp.reshape(value_fn(x), (-1,))
            grad = scimba.jacfwd(lambda z: scimba.xp.reshape(value_fn(z), (-1,)))(x)
            return w * g + (1.0 - w) * (grad @ d)

        return scimba.vmap(one)(positions, frame, is_value)

    def interpolant(self, value_fn: Any) -> scimba.xp.ndarray:
        """The HB interpolant's DOFs of ``g``, ``(n_dofs, out_dim)``.

        Args:
            value_fn: ``g`` (one point -> ``(out_dim,)``).

        Returns:
            The DOFs (the jets of ``g o F`` at the representative corners,
            divided by their scales).
        """
        return hermite_cell_interpolant(self.mesh, value_fn)


def hermite_cell_interpolant(
    mesh: HermiteBezierCellMesh, value_fn: Any
) -> scimba.xp.ndarray:
    """The HB interpolant of ``g`` on a cell mesh, ``(n_dofs, out_dim)``.

    Each DOF from one representative slot ``(c, l)``: the jet ``d^q (g o F_c)``
    at its corner divided by the slot's scale (``F_c`` the cell's HB map).

    Args:
        mesh: The :class:`HermiteBezierCellMesh`.
        value_fn: ``g`` (one point -> ``(out_dim,)`` or scalar).

    Returns:
        The DOFs.
    """
    frames = mesh.frames
    jets = mesh.hermite_cells.jets
    corner_of = np.empty(16, int)
    jet_of = np.empty(16, int)
    corner_of[SLOTS.reshape(-1)] = np.repeat(np.arange(4), 4)
    jet_of[SLOTS.reshape(-1)] = np.tile(np.arange(4), 4)
    cell, slot = frames.representative[:, 0], frames.representative[:, 1]
    corner_jets = jets[cell, corner_of[slot]]  # (n_dofs, 4, dim)
    q = jet_of[slot]
    weights = np.zeros((len(q), 4))
    weights[np.arange(len(q)), q] = 1.0
    scale = frames.scales[cell, slot]

    def g(z):
        return scimba.xp.reshape(value_fn(z), (-1,))

    def one(j, w, s):
        x, fs, ft, fst = j[0], j[1], j[2], j[3]
        val = g(x)
        grad = scimba.jacfwd(g)(x)  # (out, dim)
        hess = scimba.jacfwd(scimba.jacfwd(g))(x)  # (out, dim, dim)
        jet = scimba.xp.stack(
            [
                val,
                grad @ fs,
                grad @ ft,
                grad @ fst + scimba.xp.einsum("oij,i,j->o", hess, fs, ft),
            ]
        )  # (4, out)
        return (w @ jet) / s

    return scimba.jit(scimba.vmap(one))(
        scimba.xp.asarray(corner_jets),
        scimba.xp.asarray(weights),
        scimba.xp.asarray(scale),
    )
