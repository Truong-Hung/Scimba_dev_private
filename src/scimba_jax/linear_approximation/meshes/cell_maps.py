"""Unstructured meshes from cell maps: patch pieces, Coons quads, one cell list.

A *cell set* is any object with ``n_cells`` and ``points(x_ref, cells=None)``
returning the images of reference points ``x_ref`` in ``[0, 1]^2`` through
each cell's map.

:func:`unstructured_from_cells` samples every cell of every set at the
nodes of its ``refine x refine`` sub-cells of degree ``order`` and merges the
nodes shared by several cells (by position, within a tolerance) into one
:class:`UnstructuredMesh`. :func:`cells_hierarchy` stacks such meshes as a
nested :class:`~scimba_jax.mapping.mesh_hierarchy.MeshHierarchy`.
"""

from __future__ import annotations

import itertools
from typing import Any, NamedTuple

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
)
from scimba_jax.splines.bernstein import (
    bernstein_rows,
    chebyshev_points,
    de_casteljau_halves,
)
from scimba_jax.splines.evaluation import design_rows
from scimba_jax.utils.host_graph import merge_points  # noqa: F401 (re-exported)


def _evaluate_mapping(mapping: Any, y: Any) -> Any:
    """Map a batch of parameters through one patch map (jitted below)."""
    return scimba.vmap(mapping.forward)(y)


# Module-level jit: pieces with the same map structure share one program.
_evaluate_mapping_jit = scimba.jit(_evaluate_mapping)


class PatchCells:
    """The cells of block-structured pieces, each through its patch's map.

    Piece ``p`` is cut into ``n_cells[p] = (n_0, n_1)`` uniform cells of its
    unit parameter square, or along given breaks; local cell ``(i, j)``
    (``i`` along the first parameter) is global cell ``offset[p] + i n_1 + j``.

    Args:
        mappings: One map per piece, with ``forward(y)`` for ``y`` in ``[0, 1]^2``
            (the ``mappings`` of a :class:`~scimba_jax.mapping.macro_mesh.MacroMesh`).
        n_cells: ``(n_0, n_1)`` cells per piece (ignored where ``breaks`` is
            given).
        breaks: Per piece, ``(b_0, b_1)`` increasing breakpoints from 0 to 1
            in each parameter (a spline's knots, so that every cell is one
            polynomial piece of the map), or None for uniform cells.
    """

    def __init__(self, mappings: list, n_cells: list, breaks: list | None = None):
        self.mappings = list(mappings)
        counts = np.asarray(n_cells, dtype=int).reshape(-1, 2)
        if breaks is None:
            breaks = [None] * len(self.mappings)
        self.breaks = [
            tuple(np.linspace(0.0, 1.0, n + 1) for n in count)
            if b is None
            else tuple(np.asarray(v, dtype=float) for v in b)
            for count, b in zip(counts, breaks)
        ]
        self.counts = np.asarray([[len(b0) - 1, len(b1) - 1] for b0, b1 in self.breaks])
        sizes = self.counts[:, 0] * self.counts[:, 1]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])

    @property
    def n_cells(self) -> int:
        """Number of cells.

        Returns:
            The cells of all pieces.
        """
        return int(self.offsets[-1])

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The images of reference points through the maps of some cells.

        Args:
            x_ref: ``(n_points, 2)`` points of the reference square.
            cells: Global cell indices (all cells by default).

        Returns:
            ``(n_cells, n_points, dim)`` physical points.
        """
        x_ref = np.asarray(x_ref, dtype=float)
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        patch = np.searchsorted(self.offsets, cells, side="right") - 1
        local = cells - self.offsets[patch]
        out = None
        for p in np.unique(patch):
            rows = np.nonzero(patch == p)[0]
            n_1 = self.counts[p, 1]
            i, j = local[rows] // n_1, local[rows] % n_1
            b0, b1 = self.breaks[p]
            y = np.stack(
                [
                    b0[i][:, None] + (b0[i + 1] - b0[i])[:, None] * x_ref[None, :, 0],
                    b1[j][:, None] + (b1[j + 1] - b1[j])[:, None] * x_ref[None, :, 1],
                ],
                axis=-1,
            ).reshape(-1, 2)
            mapping = self.mappings[p]
            # a pytree map goes through one jitted program per structure; a
            # plain object (a test map, a lambda holder) is evaluated eagerly
            evaluate = (
                _evaluate_mapping_jit
                if hasattr(mapping, "tree_flatten")
                else _evaluate_mapping
            )
            x = np.asarray(evaluate(mapping, scimba.xp.asarray(y)))
            if out is None:
                out = np.empty((len(cells), len(x_ref), x.shape[-1]))
            out[rows] = x.reshape(len(rows), len(x_ref), -1)
        return out


class SplineSurfaceCells:
    """The cells of tensor B-spline surfaces, rectangles of per-surface breaks.

    Surface ``p`` is cut along ``breaks[p] = (b_0, b_1)`` (any increasing
    values from 0 to 1, typically its knots); local cell ``(i, j)`` is global
    cell ``offset[p] + i n_1 + j``. The maps are evaluated on the host from
    the control points. ``flipped[p]`` reverses the cells' second reference
    coordinate (``y_1 -> 1 - y_1``), for a surface whose Jacobian is
    negative: the cells are then counter-clockwise.

    Args:
        surfaces: Objects with ``control_points`` ``(n_0, n_1, dim)``,
            ``knots_u``, ``knots_v`` (clamped) and ``degrees``
            (:class:`~scimba_jax.mapping.bsplines.BSplineSurface`).
        breaks: Per surface, ``(b_0, b_1)`` breakpoints in its parameters.
        flipped: Per surface, whether the second reference coordinate is
            reversed (None: no surface).
    """

    def __init__(self, surfaces: list, breaks: list, flipped: list | None = None):
        self.surfaces = list(surfaces)
        self.breaks = [tuple(np.asarray(v, dtype=float) for v in b) for b in breaks]
        self.flipped = (
            np.zeros(len(self.surfaces), bool)
            if flipped is None
            else (np.asarray(flipped, dtype=bool))
        )
        self._nets = [
            (
                np.asarray(s.knots_u, dtype=float),
                np.asarray(s.knots_v, dtype=float),
                tuple(int(d) for d in s.degrees),
                np.asarray(s.control_points, dtype=float),
            )
            for s in self.surfaces
        ]
        self.counts = np.asarray(
            [[len(b0) - 1, len(b1) - 1] for b0, b1 in self.breaks], dtype=int
        ).reshape(-1, 2)
        sizes = self.counts[:, 0] * self.counts[:, 1]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)

    @property
    def n_cells(self) -> int:
        """Number of cells.

        Returns:
            The cells of all surfaces.
        """
        return int(self.offsets[-1])

    def locate(self, cells: np.ndarray | None = None) -> tuple:
        """Surface, local index and parameter box of some cells.

        Args:
            cells: Global cell indices (all cells by default).

        Returns:
            ``(surface (n,), ij (n, 2), box (n, 4))``, ``box`` the
            ``(u0, u1, v0, v1)`` of each cell in its surface's parameters.
        """
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        patch = np.searchsorted(self.offsets, cells, side="right") - 1
        local = cells - self.offsets[patch]
        n_1 = self.counts[patch, 1]
        i, j = local // n_1, local % n_1
        box = np.empty((len(cells), 4))
        for p in np.unique(patch):
            rows = patch == p
            b0, b1 = self.breaks[p]
            box[rows] = np.stack(
                [b0[i[rows]], b0[i[rows] + 1], b1[j[rows]], b1[j[rows] + 1]], 1
            )
        return patch, np.stack([i, j], 1), box

    def jets(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> tuple:
        """The maps of some cells and their reference Jacobians at ``x_ref``.

        Args:
            x_ref: ``(n_points, 2)`` points of the reference square.
            cells: Global cell indices (all cells by default).

        Returns:
            ``(x, dx)``: ``(n_cells, n_points, dim)`` the images and
            ``(n_cells, n_points, dim, 2)`` their derivatives along the
            reference axes.
        """
        return self._evaluate(x_ref, cells, derivatives=True)

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The images of reference points through the maps of some cells.

        Args:
            x_ref: ``(n_points, 2)`` points of the reference square.
            cells: Global cell indices (all cells by default).

        Returns:
            ``(n_cells, n_points, dim)`` physical points.
        """
        return self._evaluate(x_ref, cells, derivatives=False)[0]

    def _evaluate(self, x_ref: Any, cells: Any, derivatives: bool) -> tuple:
        """Values (and reference derivatives) of the cells' maps, surface by surface."""
        x_ref = np.asarray(x_ref, dtype=float).reshape(-1, 2)
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        patch, _, box = self.locate(cells)
        dim = self._nets[0][3].shape[-1] if self._nets else 2
        out = np.empty((len(cells), len(x_ref), dim))
        jac = np.empty((len(cells), len(x_ref), dim, 2)) if derivatives else None
        for p in np.unique(patch):
            rows = np.nonzero(patch == p)[0]
            b = box[rows]
            a1 = 1.0 - x_ref[:, 1] if self.flipped[p] else x_ref[:, 1]
            u = b[:, :1] + (b[:, 1:2] - b[:, :1]) * x_ref[None, :, 0]
            v = b[:, 2:3] + (b[:, 3:4] - b[:, 2:3]) * a1[None, :]
            x, x_u, x_v = _surface_jets(self._nets[p], u, v, derivatives)
            out[rows] = x.reshape(len(rows), len(x_ref), dim)
            if derivatives:
                scale_u = np.repeat(b[:, 1] - b[:, 0], len(x_ref))[:, None]
                scale_v = np.repeat(b[:, 3] - b[:, 2], len(x_ref))[:, None]
                if self.flipped[p]:
                    scale_v = -scale_v
                jac[rows] = np.stack([x_u * scale_u, x_v * scale_v], -1).reshape(
                    len(rows), len(x_ref), dim, 2
                )
        return out, jac


def _surface_jets(net: tuple, u: Any, v: Any, derivatives: bool) -> tuple:
    """A B-spline surface's points (and ``x_u``, ``x_v``) at ``(u, v)``, flat."""
    ku, kv, (du, dv), ctrl = net
    # tensor points: the unique parameters per direction, then a gather
    uu, iu = np.unique(u, return_inverse=True)
    vv, iv = np.unique(v, return_inverse=True)
    iu, iv = iu.reshape(-1), iv.reshape(-1)
    bv = design_rows(kv, dv, vv)
    half = np.einsum("ua,abd->ubd", design_rows(ku, du, uu), ctrl)  # (n_u, n_1, dim)
    x = np.einsum("kbd,kb->kd", half[iu], bv[iv])
    if not derivatives:
        return x, None, None
    d_half = np.einsum("ua,abd->ubd", design_rows(ku, du, uu, 1), ctrl)
    x_u = np.einsum("kbd,kb->kd", d_half[iu], bv[iv])
    x_v = np.einsum("kbd,kb->kd", half[iu], design_rows(kv, dv, vv, 1)[iv])
    return x, x_u, x_v


class SurfaceQuadCells:
    """Cells of B-spline surfaces over quadrilaterals of their parameters.

    Cell ``c`` maps the reference square bilinearly onto the parameter
    quadrilateral ``quads[c]`` (corners at ``(0, 0), (0, 1), (1, 0), (1, 1)``)
    of surface ``surface[c]``, then through the surface. A rectangle is the
    :class:`SplineSurfaceCells` cell of that box (flip included).

    Args:
        surfaces: As :class:`SplineSurfaceCells`.
        surface: ``(n_cells,)`` the surface of each cell.
        quads: ``(n_cells, 4, 2)`` the parameter corners ``(u, v)``.
    """

    def __init__(self, surfaces: list, surface: np.ndarray, quads: np.ndarray):
        self.surfaces = list(surfaces)
        self.surface = np.asarray(surface, dtype=int)
        self.quads = np.asarray(quads, dtype=float)
        self._nets = SplineSurfaceCells(
            self.surfaces, [((0.0, 1.0), (0.0, 1.0))] * len(self.surfaces)
        )._nets

    @property
    def n_cells(self) -> int:
        """Number of cells (the quadrilaterals)."""
        return int(len(self.surface))

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The images of reference points (see :class:`SplineSurfaceCells`)."""
        return self._evaluate(x_ref, cells, derivatives=False)[0]

    def jets(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> tuple:
        """The maps and reference Jacobians (see :class:`SplineSurfaceCells`)."""
        return self._evaluate(x_ref, cells, derivatives=True)

    def _evaluate(self, x_ref: Any, cells: Any, derivatives: bool) -> tuple:
        x_ref = np.asarray(x_ref, dtype=float).reshape(-1, 2)
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        a, b = x_ref[:, 0], x_ref[:, 1]
        weights = np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], 1)
        d_a = np.stack([-(1 - b), -b, 1 - b, b], 1)
        d_b = np.stack([-(1 - a), 1 - a, -a, a], 1)
        q = self.quads[cells]  # (n, 4, 2)
        params = np.einsum("mk,nkd->nmd", weights, q)
        dim = self._nets[0][3].shape[-1] if self._nets else 2
        out = np.empty((len(cells), len(x_ref), dim))
        jac = np.empty((len(cells), len(x_ref), dim, 2)) if derivatives else None
        for p in np.unique(self.surface[cells]):
            rows = np.nonzero(self.surface[cells] == p)[0]
            x, x_u, x_v = _surface_jets(
                self._nets[p], params[rows, :, 0], params[rows, :, 1], derivatives
            )
            out[rows] = x.reshape(len(rows), len(x_ref), dim)
            if derivatives:
                # chain rule: d(u, v)/dy from the bilinear map
                du = np.stack(
                    [np.einsum("mk,nk->nm", d, q[rows, :, 0]) for d in (d_a, d_b)], -1
                )
                dv = np.stack(
                    [np.einsum("mk,nk->nm", d, q[rows, :, 1]) for d in (d_a, d_b)], -1
                )
                x_u = x_u.reshape(len(rows), len(x_ref), dim, 1)
                x_v = x_v.reshape(len(rows), len(x_ref), dim, 1)
                jac[rows] = x_u * du[:, :, None] + x_v * dv[:, :, None]
        return out, jac


class StackedCells:
    """Cell sets one after the other (cells of ``parts[0]`` first).

    Args:
        parts: Cell sets (``points``; ``jets`` if used).
    """

    def __init__(self, parts: list):
        self.parts = list(parts)
        self.offsets = np.concatenate(
            [[0], np.cumsum([int(p.n_cells) for p in self.parts])]
        )

    @property
    def n_cells(self) -> int:
        """Number of cells (all parts)."""
        return int(self.offsets[-1])

    def _evaluate(self, name: str, x_ref: Any, cells: Any) -> tuple:
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        part = np.searchsorted(self.offsets, cells, side="right") - 1
        out: list = []
        for k in np.unique(part):
            rows = np.nonzero(part == k)[0]
            got = getattr(self.parts[k], name)(x_ref, cells[rows] - self.offsets[k])
            got = got if isinstance(got, tuple) else (got,)
            if not out:
                out = [np.empty((len(cells),) + g.shape[1:]) for g in got]
            for o, g in zip(out, got):
                o[rows] = g
        return tuple(out)

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The images of reference points (see :class:`PatchCells`)."""
        return self._evaluate("points", x_ref, cells)[0]

    def jets(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> tuple:
        """The maps and reference Jacobians (see :class:`SplineSurfaceCells`)."""
        return self._evaluate("jets", x_ref, cells)


def face_points(face: int, t: np.ndarray) -> np.ndarray:
    """Reference points on local face ``2 * axis + far`` at tangential ``t``.

    Args:
        face: The local face (``(-x, +x, -y, +y)`` = ``0, 1, 2, 3``).
        t: ``(n,)`` tangential coordinates (the other axis).

    Returns:
        ``(n, 2)`` reference points.
    """
    axis, far = divmod(int(face), 2)
    y = np.empty((len(t), 2))
    y[:, axis] = float(far)
    y[:, 1 - axis] = t
    return y


class CoonsCells:
    """Quadrilaterals with straight edges, or edges borrowed from other cells.

    The map of a cell is the Coons patch of its four edges: the bilinear map
    of its corners plus, for each curved face, the edge's departure from its
    chord blended linearly across the cell. A curved face of cell ``c``
    (local face ``f``, tangential coordinate ``t``) is the face ``src_face``
    of cell ``src_cell`` of ``source`` at ``t`` (``1 - t`` if reversed): the
    two cells then share the same curve, and the sampled nodes along it are
    the same points.

    Args:
        corners: ``(n_cells, 4, dim)`` corners, tensor order (flat ``2 b_0 +
            b_1``, ``b_a = 1`` at the far end of axis ``a``).
        source: The set the curved faces come from, or None.
        curved: ``(m, 5)`` integer rows ``(cell, face, src_cell, src_face,
            reversed)``.
    """

    def __init__(self, corners: np.ndarray, source: Any = None, curved: Any = None):
        self.corners = np.asarray(corners, dtype=float)
        self.source = source
        self.curved = (
            np.zeros((0, 5), int) if curved is None else np.asarray(curved, int)
        )

    @property
    def n_cells(self) -> int:
        """Number of cells.

        Returns:
            The rows of :attr:`corners`.
        """
        return int(self.corners.shape[0])

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The images of reference points through the Coons maps of some cells.

        Args:
            x_ref: ``(n_points, 2)`` points of the reference square.
            cells: Cell indices (all cells by default).

        Returns:
            ``(n_cells, n_points, dim)`` physical points.
        """
        return self.jets(x_ref, cells, derivatives=False)[0]

    def jets(
        self,
        x_ref: np.ndarray,
        cells: np.ndarray | None = None,
        derivatives: bool = True,
    ) -> tuple:
        """The Coons maps and their reference Jacobians at ``x_ref``.

        A curved face's term is ``blend(x_axis) (curve(t) - chord(t))``; its
        derivatives take the source's Jacobian along the borrowed face (the
        source needs ``jets``).

        Args:
            x_ref: ``(n_points, 2)`` points of the reference square.
            cells: Cell indices (all cells by default).
            derivatives: Also the Jacobians.

        Returns:
            ``(x (n, m, dim), dx (n, m, dim, 2))`` (``dx`` None without
            ``derivatives``).
        """
        x_ref = np.asarray(x_ref, dtype=float).reshape(-1, 2)
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        u, v = x_ref[:, 0], x_ref[:, 1]
        c = self.corners[cells]
        weights = np.stack([(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v], 1)
        out = np.einsum("pk,ckd->cpd", weights, c)
        jac = None
        if derivatives:
            d_u = np.stack([-(1 - v), -v, 1 - v, v], 1)
            d_v = np.stack([-(1 - u), 1 - u, -u, u], 1)
            jac = np.stack(
                [np.einsum("pk,ckd->cpd", d_u, c), np.einsum("pk,ckd->cpd", d_v, c)],
                -1,
            )
        if not len(self.curved):
            return out, jac
        row_of = np.full(self.n_cells, -1)
        row_of[cells] = np.arange(len(cells))
        rows = self.curved[row_of[self.curved[:, 0]] >= 0]
        # face f = 2 axis + far: tangential t is the other axis, the blend
        # is 1 - x_axis at the near face and x_axis at the far one
        corner_pair = {0: (0, 1), 1: (2, 3), 2: (0, 2), 3: (1, 3)}
        for face in range(4):
            axis, far = divmod(face, 2)
            t = x_ref[:, 1 - axis]
            blend = x_ref[:, axis] if far else 1.0 - x_ref[:, axis]
            for src_face in range(4):
                for reversed_ in (0, 1):
                    sel = rows[
                        (rows[:, 1] == face)
                        & (rows[:, 3] == src_face)
                        & (rows[:, 4] == reversed_)
                    ]
                    if not len(sel):
                        continue
                    s = 1.0 - t if reversed_ else t
                    y = face_points(src_face, s)
                    if derivatives:
                        curve, src_jac = self.source.jets(y, sel[:, 2])
                        # d curve / d t: the source's derivative along its face
                        tangent = src_jac[..., 1 - src_face // 2]
                        tangent = -tangent if reversed_ else tangent
                    else:
                        curve = self.source.points(y, sel[:, 2])
                    a, b = corner_pair[face]
                    ca = self.corners[sel[:, 0], a][:, None]
                    cb = self.corners[sel[:, 0], b][:, None]
                    chord = (1.0 - t)[None, :, None] * ca + t[None, :, None] * cb
                    rows_out = row_of[sel[:, 0]]
                    out[rows_out] += blend[None, :, None] * (curve - chord)
                    if not derivatives:
                        continue
                    d_blend = 1.0 if far else -1.0
                    jac[rows_out, :, :, axis] += d_blend * (curve - chord)
                    jac[rows_out, :, :, 1 - axis] += blend[None, :, None] * (
                        tangent - (cb - ca)
                    )
        return out, jac


class BezierCells:
    """Cells given by tensor Bezier control nets (any degree, one per direction).

    Args:
        nets: ``(n_cells, p + 1, p + 1, dim)``, ``[c, i, j]`` the control
            point of ``B_i(y_0) B_j(y_1)``.
    """

    def __init__(self, nets: np.ndarray):
        self.nets = np.asarray(nets, dtype=float)

    @property
    def n_cells(self) -> int:
        """Number of cells.

        Returns:
            The rows of :attr:`nets`.
        """
        return int(self.nets.shape[0])

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """``(n_cells, n_points, dim)`` the images of reference points.

        Args:
            x_ref: ``(n_points, 2)`` points of ``[0, 1]^2``.
            cells: Cell indices (all by default).

        Returns:
            The physical points.
        """
        return self.jets(x_ref, cells, derivatives=False)[0]

    def jets(
        self,
        x_ref: np.ndarray,
        cells: np.ndarray | None = None,
        derivatives: bool = True,
    ) -> tuple:
        """The maps and their reference Jacobians at ``x_ref``.

        Args:
            x_ref: ``(n_points, 2)`` reference points.
            cells: Cell indices (all by default).
            derivatives: Also the Jacobians.

        Returns:
            ``(x (n, m, dim), dx (n, m, dim, 2))`` (``dx`` None without
            ``derivatives``).
        """
        x_ref = np.asarray(x_ref, dtype=float).reshape(-1, 2)
        nets = self.nets if cells is None else self.nets[np.asarray(cells, int)]
        p = nets.shape[1] - 1
        b0, b1 = bernstein_rows(p, x_ref[:, 0]), bernstein_rows(p, x_ref[:, 1])
        out = np.einsum("cijd,mi,mj->cmd", nets, b0, b1)
        if not derivatives:
            return out, None
        d0 = np.einsum("cijd,mi,mj->cmd", nets, bernstein_rows(p, x_ref[:, 0], 1), b1)
        d1 = np.einsum("cijd,mi,mj->cmd", nets, b0, bernstein_rows(p, x_ref[:, 1], 1))
        return out, np.stack([d0, d1], -1)


class ReplacedCells:
    """A cell set whose cells ``cells`` are those of another set (same order).

    Args:
        base: The cell set (``points``; ``jets`` if used).
        cells: ``(m,)`` the replaced cells of ``base``.
        replacement: A cell set of ``m`` cells, the new maps in that order.
    """

    def __init__(self, base: Any, cells: np.ndarray, replacement: Any):
        self.base = base
        self.cells = np.asarray(cells, dtype=int)
        self.replacement = replacement
        self.row = np.full(int(base.n_cells), -1)
        self.row[self.cells] = np.arange(len(self.cells))

    @property
    def n_cells(self) -> int:
        """Number of cells (the base's)."""
        return int(self.base.n_cells)

    def _evaluate(self, name: str, x_ref: Any, cells: Any) -> tuple:
        cells = np.arange(self.n_cells) if cells is None else np.asarray(cells, int)
        rows = self.row[cells]
        new = rows >= 0
        parts = []
        for source, idx in ((self.base, cells[~new]), (self.replacement, rows[new])):
            if not len(idx):
                parts.append(None)
                continue
            got = getattr(source, name)(x_ref, idx)
            parts.append(got if isinstance(got, tuple) else (got,))
        ref = parts[0] if parts[0] is not None else parts[1]
        out = []
        for k, item in enumerate(ref):
            full = np.empty((len(cells),) + item.shape[1:])
            if parts[0] is not None:
                full[~new] = parts[0][k]
            if parts[1] is not None:
                full[new] = parts[1][k]
            out.append(full)
        return tuple(out)

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The images of reference points (see :class:`PatchCells`)."""
        return self._evaluate("points", x_ref, cells)[0]

    def jets(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> tuple:
        """The maps and reference Jacobians (see :class:`SplineSurfaceCells`)."""
        return self._evaluate("jets", x_ref, cells)


class SubsetCells:
    """Some cells of another cell set, renumbered ``0 .. m - 1`` in that order.

    Args:
        base: The cell set (``points``; ``jets`` if used).
        cells: ``(m,)`` the cells kept.
    """

    def __init__(self, base: Any, cells: np.ndarray):
        self.base = base
        self.cells = np.asarray(cells, dtype=int)

    @property
    def n_cells(self) -> int:
        """Number of cells (kept)."""
        return int(len(self.cells))

    def _of(self, cells: Any) -> np.ndarray:
        return self.cells if cells is None else self.cells[np.asarray(cells, int)]

    def points(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The images of reference points (see :class:`PatchCells`)."""
        return self.base.points(x_ref, self._of(cells))

    def jets(self, x_ref: np.ndarray, cells: np.ndarray | None = None) -> tuple:
        """The maps and reference Jacobians (see :class:`SplineSurfaceCells`)."""
        return self.base.jets(x_ref, self._of(cells))


def certified_bezier(
    nets: np.ndarray, depth: int = 3, flat: np.ndarray | None = None
) -> np.ndarray:
    """Whether ``det J > 0`` on each whole Bezier cell (Bernstein bound).

    For a 2D tensor net of degree ``p``, ``det J`` has degree ``2 p - 1`` in
    each reference variable; its tensor Bernstein coefficients (from values at
    ``2 p`` points per direction) all positive certify it, the square cut in
    four ``depth`` times where they are not (:func:`certified_cells` for
    nodal cells). The sign is positive (not the cell's median one).

    Args:
        nets: ``(n, p + 1, p + 1, 2)`` control nets.
        depth: Subdivisions of the bound.
        flat: ``(n, 4)`` corners (reference order ``(0, 0), (0, 1), (1, 0),
            (1, 1)``) where ``det J = 0`` is allowed (a flat corner on a
            straight boundary: the two sides there are collinear).

    Returns:
        ``(n,)`` True where certified.
    """
    nets = np.asarray(nets, dtype=float)
    p = nets.shape[1] - 1
    d = 2 * p - 1
    x = chebyshev_points(d + 1)
    inverse = np.linalg.inv(bernstein_rows(d, x))
    grid = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    _, jac = BezierCells(nets).jets(grid)
    det = (jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]).reshape(
        -1, d + 1, d + 1
    )
    coef = np.einsum("ai,cij,bj->cab", inverse, det, inverse)
    # the tolerance against the cell's size (a cell squeezed flat has a tiny
    # det J all of one sign: not certified)
    side = np.linalg.norm(nets[:, -1, -1] - nets[:, 0, 0], axis=-1) + np.linalg.norm(
        nets[:, -1, 0] - nets[:, 0, -1], axis=-1
    )
    scale = np.maximum(np.max(np.abs(coef), axis=(1, 2)), 1e-4 * side**2)
    flat = np.zeros((len(coef), 4), bool) if flat is None else np.asarray(flat, bool)
    return np.array(
        [
            _bernstein_positive(c, 1e-9 * s, depth, f)
            for c, s, f in zip(coef, scale, flat)
        ],
        dtype=bool,
    )


class CellCriteria(NamedTuple):
    """Measurable quality of a cell set (:func:`cell_criteria`).

    Args:
        area: ``(n,)`` the cells' areas (4 x 4 Gauss points).
        aspect: ``(n,)`` the longer over the shorter of the mean lengths of
            the two pairs of opposite faces (curved lengths).
        jacobian_ratio: ``(n,)`` the smallest over the largest ``det J`` on a
            5 x 5 grid of the reference square, corners included (1 for a
            parallelogram, 0 at a collapsed corner, negative where it folds).
        neighbour_ratio: ``(n,)`` the smallest ratio of the smaller to the
            larger area of the cell and a neighbour through a face (1 for a
            cell with no neighbour).
    """

    area: np.ndarray
    aspect: np.ndarray
    jacobian_ratio: np.ndarray
    neighbour_ratio: np.ndarray

    def summary(self, cells: Any = None) -> dict:
        """The worst values over some cells (all by default).

        Args:
            cells: Cell indices or a mask.

        Returns:
            ``{"cells", "min_area_ratio", "max_aspect", "min_jacobian_ratio",
            "min_area_over_median"}``.
        """
        sel = np.arange(len(self.area)) if cells is None else np.asarray(cells)
        if sel.dtype == bool:
            sel = np.flatnonzero(sel)
        area = self.area[sel]
        return dict(
            cells=int(len(sel)),
            min_area_ratio=float(self.neighbour_ratio[sel].min()),
            max_aspect=float(self.aspect[sel].max()),
            min_jacobian_ratio=float(self.jacobian_ratio[sel].min()),
            min_area_over_median=float(area.min() / np.median(area)),
        )


def cell_criteria(cells: Any, tol: float | None = None) -> CellCriteria:
    """The size grading, aspect and Jacobian spread of a cell set.

    Neighbours share a face: its two corners, merged by position within
    ``tol``. The Jacobians are the set's ``jets`` (central differences of
    ``points`` for a set without them).

    Args:
        cells: A cell set (``points``, ``jets`` if it has them).
        tol: The corners' merge distance (``1e-9`` of the bounding box's
            diagonal by default).

    Returns:
        The :class:`CellCriteria`.
    """
    g, w = np.polynomial.legendre.leggauss(4)
    g, w = 0.5 * (g + 1.0), 0.5 * w
    grid = np.linspace(0.0, 1.0, 5)
    y = np.concatenate(
        [
            np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2),
            np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2),
        ]
    )
    jac = _reference_jacobians(cells, y)
    det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    area = np.abs(det[:, :16] @ np.outer(w, w).reshape(-1))
    sampled = det[:, 16:]
    sign = np.sign(np.median(sampled, axis=1, keepdims=True))
    sign[sign == 0] = 1.0
    sampled = sign * sampled
    ratio = sampled.min(1) / np.maximum(sampled.max(1), 1e-300)
    # faces 2 axis + far: the curved lengths, from 17 points each
    t = np.linspace(0.0, 1.0, 17)
    lengths = np.stack(
        [
            np.linalg.norm(
                np.diff(cells.points(face_points(f, t)), axis=1), axis=-1
            ).sum(1)
            for f in range(4)
        ],
        1,
    )
    across = 0.5 * (lengths[:, 0] + lengths[:, 1])  # faces x_0 = 0, 1
    along = 0.5 * (lengths[:, 2] + lengths[:, 3])
    aspect = np.maximum(across, along) / np.maximum(np.minimum(across, along), 1e-300)
    corners = cells.points(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    flat = corners.reshape(-1, corners.shape[-1])
    if tol is None:
        tol = 1e-9 * float(np.linalg.norm(flat.max(0) - flat.min(0)))
    _, index = merge_points(flat, tol)
    vertex = index.reshape(-1, 4)
    pairs = vertex[:, [[0, 1], [2, 3], [0, 2], [1, 3]]]
    keys = np.sort(pairs.reshape(-1, 2), 1)
    owner = np.repeat(np.arange(len(vertex)), 4)
    proper = keys[:, 0] != keys[:, 1]
    keys, owner = keys[proper], owner[proper]
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    keys, owner = keys[order], owner[order]
    same = np.all(keys[1:] == keys[:-1], axis=1)
    a, b = owner[:-1][same], owner[1:][same]
    pair_ratio = np.minimum(area[a], area[b]) / np.maximum(
        np.maximum(area[a], area[b]), 1e-300
    )
    neighbour = np.ones(len(area))
    np.minimum.at(neighbour, a, pair_ratio)
    np.minimum.at(neighbour, b, pair_ratio)
    return CellCriteria(area, aspect, ratio, neighbour)


def _reference_jacobians(cells: Any, y: np.ndarray) -> np.ndarray:
    """``(n, m, dim, 2)`` the reference Jacobians: ``jets``, else differences."""
    if hasattr(cells, "jets"):
        try:
            return np.asarray(cells.jets(y)[1])
        except (AttributeError, NotImplementedError):
            pass
    h = 1e-6
    out = []
    for a in range(2):
        step = np.zeros(2)
        step[a] = h
        lo, hi = np.clip(y - step, 0.0, 1.0), np.clip(y + step, 0.0, 1.0)
        out.append(
            (cells.points(hi) - cells.points(lo)) / (hi[:, a] - lo[:, a])[None, :, None]
        )
    return np.stack(out, -1)


def _morton(r: int) -> np.ndarray:
    """``(r, r)`` sub-cell order: children of a cell consecutive, at every level."""
    k = int(round(np.log2(r)))
    i, j = np.meshgrid(np.arange(r), np.arange(r), indexing="ij")
    if 2**k != r:
        return (i * r + j).reshape(-1)
    code = np.zeros_like(i)
    for bit in range(k):
        code |= ((i >> bit) & 1) << (2 * bit + 1) | ((j >> bit) & 1) << (2 * bit)
    return code.reshape(-1)


def sampled_cells(
    cell_sets: list,
    order: int,
    refine: int = 1,
    tol: float | None = None,
    collapsed: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and connectivity of every set's cells, cut and of degree ``order``.

    Args:
        cell_sets: Cell sets (``n_cells``, ``points``).
        order: The degree ``q`` of the Lagrange cells.
        refine: Sub-cells per cell and direction.
        tol: Merge distance for nodes shared between cells (``1e-9`` of the
            bounding box diagonal by default).
        collapsed: Accept cells with one collapsed edge (a polar cap's cells
            at a pole): the edge's nodes are then one node, shared by every
            cell around the pole.
            Two collapsed edges in a cell are refused either way.

    Returns:
        ``(nodes, cells)``; set ``k``'s cell ``c`` gives cells
        ``(offset_k + c) refine^2 + m``, ``m`` the :func:`_morton` order.

    Raises:
        ValueError: If a cell has two corners merged (a collapsed edge) and
            ``collapsed`` is False, or more than two.
    """
    q, r = int(order), int(refine)
    n = r * q + 1
    t = np.arange(n) / (n - 1)
    x_ref = np.stack(np.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    lattice = np.concatenate([np.asarray(f.points(x_ref)) for f in cell_sets])
    n_coarse = lattice.shape[0]
    flat = lattice.reshape(-1, lattice.shape[-1])
    if tol is None:
        tol = 1e-9 * float(np.linalg.norm(flat.max(0) - flat.min(0)))
    nodes, index = merge_points(flat, tol)
    # sub-cell (i, j): lattice nodes (i q + a, j q + b), tensor order
    a = np.arange(q + 1)
    local = (a[:, None] * n + a[None, :]).reshape(-1)
    i, j = np.meshgrid(np.arange(r), np.arange(r), indexing="ij")
    start = (i * q * n + j * q).reshape(-1)
    sub = np.empty((r * r, (q + 1) ** 2), int)
    sub[_morton(r)] = start[:, None] + local[None, :]
    cells = index[
        (np.arange(n_coarse)[:, None, None] * n * n + sub[None]).reshape(
            n_coarse * r * r, -1
        )
    ]
    corners = cells[:, [0, q, q * (q + 1), (q + 1) ** 2 - 1]]
    n_equal = np.sum(np.diff(np.sort(corners, 1), axis=1) == 0, 1)
    refused = n_equal > (1 if collapsed else 0)
    if np.any(refused):
        bad = int(np.sum(refused))
        raise ValueError(
            f"{bad} cells have two corners merged (a collapsed edge, e.g. a pole): "
            "an unstructured cell needs four distinct corners, or three with "
            "collapsed=True"
        )
    return nodes, cells


def unstructured_from_cells(
    cell_sets: list,
    order: int,
    ref_quad: Any,
    refine: int = 1,
    tol: float | None = None,
    collapsed: bool = False,
    **mesh_kwargs: Any,
) -> UnstructuredMesh:
    """One :class:`UnstructuredMesh` of degree ``order`` from cell sets.

    Args:
        cell_sets: Cell sets (:class:`PatchCells`, :class:`CoonsCells`...).
        order: Geometric (and nodal) degree ``q``.
        ref_quad: Reference-cell quadrature.
        refine: Sub-cells per cell and direction.
        tol: Merge distance (see :func:`sampled_cells`).
        collapsed: Accept a collapsed edge per cell (see :func:`sampled_cells`).
        **mesh_kwargs: Passed to :class:`UnstructuredMesh`.

    Returns:
        The mesh.
    """
    nodes, cells = sampled_cells(cell_sets, order, refine, tol, collapsed)
    return UnstructuredMesh(nodes, cells, ref_quad, order=order, **mesh_kwargs)


def _children(n_cells: int, coarse: int, fine: int) -> np.ndarray:
    """``(n_cells coarse^2, k^2)``: children of the level-``coarse`` sub-cells."""
    if fine % coarse:
        raise ValueError(f"refine {coarse} does not divide refine {fine}.")
    k = fine // coarse
    mc, mf = _morton(coarse), _morton(fine)
    # position of sub-cell (i, j) of the fine lattice, (i, j) row-major
    out = np.empty((coarse * coarse, k * k), int)
    for a0 in range(k):
        for a1 in range(k):
            i, j = np.meshgrid(np.arange(coarse), np.arange(coarse), indexing="ij")
            i, j = i.reshape(-1), j.reshape(-1)
            out[mc[i * coarse + j], a0 * k + a1] = mf[(k * i + a0) * fine + k * j + a1]
    base = np.arange(n_cells)[:, None, None]
    return (base * fine * fine + out[None]).reshape(n_cells * coarse * coarse, k * k)


def refinement_chain(refine: int) -> tuple:
    """The refinements of a nested hierarchy up to ``refine``: ratio 2 above.

    ``refine = m 2^k`` (``m`` odd) gives ``(1, m, 2 m, ..., m 2^k)``: every
    step of the fine levels halves the cells, the odd factor is the first,
    coarsest step.

    Args:
        refine: The finest refinement, a positive integer.

    Returns:
        The increasing refinements, from 1.

    Raises:
        ValueError: If ``refine`` is not positive.
    """
    refine = int(refine)
    if refine < 1:
        raise ValueError(f"a refinement is a positive integer, got {refine}.")
    odd = refine
    while odd % 2 == 0:
        odd //= 2
    chain = [1] if odd == 1 else [1, odd]
    while chain[-1] < refine:
        chain.append(2 * chain[-1])
    return tuple(chain)


def cells_hierarchy(
    cell_sets: list,
    order: int,
    ref_quad: Any,
    n_levels: int | None = None,
    tol: float | None = None,
    coarse_order: int | None = None,
    refines: Any = None,
    collapsed: bool = False,
    **mesh_kwargs: Any,
) -> Any:
    """Nested meshes at ``refine = 1, 2, ..., 2^(n_levels - 1)``, or at ``refines``.

    Each level is sampled from the cell maps; the children of a cell are
    those of its sub-cells (``4 c + a`` between powers of two, the
    convention of ``unstructured_mesh_hierarchy``; any integer ratio ``k``,
    ``k^2`` children, otherwise), so the nested transfers apply.

    Args:
        cell_sets: Cell sets.
        order: Degree ``q``.
        ref_quad: Reference-cell quadrature.
        n_levels: Number of levels of degree ``order`` (``refine = 2^l``).
        tol: Merge distance.
        coarse_order: A degree below ``order``: one more level under them,
            the same cells at that degree (a p-multigrid level, children
            table the identity, ``NestedDegreeTransfer``).
        refines: Increasing refinements of the levels of degree ``order``,
            each dividing the next (``(1, 3)``, ``(1, 2, 4)``...), or the
            finest one alone (an integer: :func:`refinement_chain`); replaces
            ``n_levels``.
        collapsed: Accept a collapsed edge per cell (:func:`sampled_cells`).
        **mesh_kwargs: Passed to :class:`UnstructuredMesh`.

    Returns:
        The :class:`~scimba_jax.mapping.mesh_hierarchy.MeshHierarchy`, coarse first.

    Raises:
        ValueError: If neither ``n_levels`` nor ``refines`` is given, or a
            refinement does not divide the next.
    """
    from scimba_jax.mapping.mesh_hierarchy import MeshHierarchy, Refinement

    if refines is None:
        if n_levels is None:
            raise ValueError("give n_levels or refines.")
        refines = [2**level for level in range(n_levels)]
    if np.ndim(refines) == 0:
        refines = refinement_chain(int(refines))
    refines = [int(r) for r in refines]
    n_base = sum(int(c.n_cells) for c in cell_sets)
    levels, steps = [], []
    if coarse_order is not None and coarse_order < order:
        levels.append(
            unstructured_from_cells(
                cell_sets,
                coarse_order,
                ref_quad,
                refines[0],
                tol,
                collapsed,
                **mesh_kwargs,
            )
        )
    for level, refine in enumerate(refines):
        mesh = unstructured_from_cells(
            cell_sets, order, ref_quad, refine, tol, collapsed, **mesh_kwargs
        )
        if levels and level == 0:  # the same cells at a lower degree
            n_coarse = levels[-1].n_cells_total
            steps.append(
                Refinement(
                    mesh.nodes,
                    mesh.cells,
                    np.arange(n_coarse),
                    np.arange(n_coarse)[:, None],
                    0.0,
                )
            )
        elif levels:
            children = _children(n_base, refines[level - 1], refine)
            parent = np.empty(children.size, int)
            parent[children.reshape(-1)] = np.repeat(
                np.arange(children.shape[0]), children.shape[1]
            )
            steps.append(Refinement(mesh.nodes, mesh.cells, parent, children, 0.0))
        levels.append(mesh)
    return MeshHierarchy(levels, steps)


def _jacobians(mesh: UnstructuredMesh, x_ref: Any) -> Any:
    def one(cell):
        forward = mesh._cell_forward(cell)
        return scimba.vmap(scimba.jacfwd(forward))(x_ref)

    return scimba.vmap(one)(scimba.xp.arange(mesh.n_cells_total))


_jacobians_jit = scimba.jit(_jacobians)


def cell_quality(mesh: UnstructuredMesh, x_ref: Any = None) -> dict:
    """``det J`` and the scaled Jacobian of every cell at reference points.

    The scaled Jacobian is ``det J / prod_a |d_a x|`` (1 for a rectangle or a
    box, 0 for a flat corner, negative where the cell folds).

    Args:
        mesh: A 2D or 3D mesh (quadrilaterals or hexahedra).
        x_ref: ``(n, dim)`` reference points (the mesh's quadrature points
            and the corners by default).

    Returns:
        ``{"det": (n_cells, n), "scaled": (n_cells, n), "folded": cells whose
        determinant changes sign or vanishes, "aspect": (n_cells, n) the
        ratio of the longer to the shorter side derivative}``.
    """
    dim = int(mesh.dim)
    if x_ref is None:
        corners = np.array(list(itertools.product((0.0, 1.0), repeat=dim)))
        x_ref = np.vstack([np.asarray(mesh.ref_quad.volumic_points), corners])
    jac = np.asarray(_jacobians_jit(mesh, scimba.xp.asarray(np.asarray(x_ref))))
    det = np.linalg.det(jac)
    sides = np.linalg.norm(jac, axis=-2)  # (n_cells, n, dim): |d_a x|
    sign = np.sign(np.median(det, axis=1, keepdims=True))
    sign[sign == 0] = 1.0
    scaled = sign * det / np.maximum(np.prod(sides, axis=-1), 1e-300)
    folded = np.nonzero(np.min(scaled, axis=1) <= 0.0)[0]
    aspect = np.max(sides, axis=-1) / np.maximum(np.min(sides, axis=-1), 1e-300)
    return {"det": det, "scaled": scaled, "folded": folded, "aspect": aspect}


def certified_cells(mesh: UnstructuredMesh, depth: int = 3) -> np.ndarray:
    """Whether each cell's map is certified free of folds (Bernstein bound).

    For a nodal cell of degree ``q`` in each direction, ``det J`` is a
    polynomial of degree ``2 q - 1`` in each reference variable. Its tensor
    Bernstein coefficients on the unit square (from its values at ``2 q``
    points per direction) all of one sign certify that ``det J`` keeps that
    sign on the whole cell. Where the bound is not met the square is cut in
    four (de Casteljau at 1/2) and each part checked, ``depth`` times. The
    sign is the cell's median one.

    Args:
        mesh: A 2D mesh of degree ``q``.
        depth: Subdivisions of the bound.

    Returns:
        ``(n_cells,)`` True where certified.
    """
    q = int(mesh.order)
    d = 2 * q - 1
    x = chebyshev_points(d + 1)
    inverse = np.linalg.inv(bernstein_rows(d, x))
    grid = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    jac = np.asarray(_jacobians_jit(mesh, scimba.xp.asarray(grid)))
    det = (jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]).reshape(
        -1, d + 1, d + 1
    )
    coef = np.einsum("ai,cij,bj->cab", inverse, det, inverse)
    sign = np.sign(np.median(det.reshape(len(det), -1), axis=1))
    sign[sign == 0] = 1.0
    coef = sign[:, None, None] * coef
    scale = np.max(np.abs(coef), axis=(1, 2))
    out = np.zeros(len(coef), dtype=bool)
    for c in range(len(coef)):
        out[c] = _bernstein_positive(coef[c], 1e-12 * scale[c], depth)
    return out


def _bernstein_positive(
    c: np.ndarray, tol: float, depth: int, flat: Any = (False,) * 4
) -> bool:
    """All coefficients above ``tol``, or so on the four halves, ``depth`` times."""
    flat = tuple(bool(f) for f in flat)
    rows, cols = [0, 0, -1, -1], [0, -1, 0, -1]
    ok = c > tol
    for k in range(4):
        if flat[k]:
            ok[rows[k], cols[k]] = c[rows[k], cols[k]] > -tol
    if np.all(ok):
        return True
    corner = c[rows, cols]
    bad_corner = (corner <= tol) & ~np.array(flat) | (corner <= -tol)
    if depth <= 0 or np.any(bad_corner):
        # a corner value is det J itself there: not positive, not certified
        return False
    for a, half in enumerate(de_casteljau_halves(c, 0)):
        for b, quarter in enumerate(de_casteljau_halves(half, 1)):
            # the quarter at corner (a, b) of the square keeps that corner
            keep = [False] * 4
            keep[2 * a + b] = flat[2 * a + b]
            if not _bernstein_positive(quarter, tol, depth - 1, keep):
                return False
    return True
