"""Point conditions at singular points of a multipatch space (plan section 2.9).

Two kinds of singular points, written as constraint rows that the generic
builder of :mod:`~scimba_jax.linear_approximation.basis.continuity` adds to
the interface rows (same clusters, same echelon form, same ``E``):

- an extraordinary vertex (``nu != 4`` patches around an interior point):
  :class:`VertexSpec` equates the physical jets of every patch at the
  point. With ``order=2`` on top of ``C^1`` interfaces, this is the ``C^2``
  super-smoothness of Kapl, Sangalli and Takacs: the space has 6 DOFs at
  the vertex (value, gradient, Hessian) whatever the valence and the
  geometry. The exact ``C^1`` space alone has ``nu + 3`` (measured: the
  Hessians of two sectors differ by a rank-one term across each edge, and
  the ``nu`` terms sum to zero, three conditions);
- a pole (patch sides collapsed to one point, a polar patch with no hole):
  :class:`PoleSpec` makes the field ``C^0`` (one value along every
  collapsed side) or ``C^1`` there (the normal derivative along the side
  equals ``b . d_n F`` for one vector ``b``, the gradient at the pole), the
  polar construction of Toshniwal, Speleers and Hughes (2017) and of Bhole
  et al. (2022) for HB: 1 or 3 DOFs at the pole. ``C^1`` needs ``d_n F`` on
  the collapsed side in the space's trace (an isoparametric polar map);
  otherwise it would lock the gradient to 0, and it is refused.

:func:`block_singular_points` finds both on a ``BlockStructuredMesh``, and
:func:`block_continuity` gives the interfaces and point conditions of a
selectable construction (``"c0"`` by default at both, decision Q3).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    InterfaceSpec,
    _many_basis_jets,
    _many_map_jets,
    _physical_jets,
    _side_points,
    block_interfaces,
    multi_indices,
    robust_svd,
)

__all__ = [
    "PoleSpec",
    "SingularPoints",
    "VertexSpec",
    "block_continuity",
    "block_singular_points",
]

#: The constructions :func:`block_continuity` offers at an extraordinary vertex.
VERTEX_CONSTRUCTIONS = ("c0", "c1", "c2")
#: The constructions it offers at a pole.
POLE_CONSTRUCTIONS = ("c0", "c1")


def _row_scale(space: Any, jac: np.ndarray, k: int, dim: int) -> np.ndarray:
    """``h^|alpha|`` per point and row, ``h`` a cell's physical size."""
    size = np.array([len(br) - 1 for br in space.breaks], dtype=float)
    h = np.max(np.linalg.norm(jac, axis=1) / size[None, :], axis=1)  # (m,)
    # The rows of _physical_jets: value, gradient, the Hessian's upper triangle.
    counts = (1, dim, dim * (dim + 1) // 2)[: k + 1]
    orders = np.concatenate([np.full(n, j) for j, n in enumerate(counts)])
    return h[:, None] ** orders[None, :]


def _coo(blocks: list, n_rows: int) -> tuple:
    """Stack ``(row, cols (r, w), values (r, w))`` blocks into COO triplets."""
    rr, cc, vv = [], [], []
    for rows, cols, values in blocks:
        rr.append(np.repeat(rows, cols.shape[1]))
        cc.append(cols.reshape(-1))
        vv.append(values.reshape(-1))
    if not rr:
        return (np.zeros(0, np.int64),) * 2 + (np.zeros(0),)
    return np.concatenate(rr), np.concatenate(cc), np.concatenate(vv)


@dataclass(frozen=True)
class VertexSpec:
    """Patches meeting at one point, whose physical jets are equated there.

    Attributes:
        corners: ``((patch, corner), ...)``, ``corner`` the reference corner
            of ``[0, 1]^d`` at the point, a tuple of 0 / 1.
        order: The highest physical derivative order equated (2: the ``C^2``
            super-smoothness of an extraordinary vertex).
        node: The macro node (recorded, -1 if unknown).
    """

    corners: tuple
    order: int = 2
    node: int = -1

    def rows(
        self,
        spaces: Sequence[Any],
        offsets: np.ndarray,
        per_cell: int | None = None,
        rng: Any = None,
        n_random: int = 0,
    ) -> tuple:
        """The constraint rows: each patch's jets minus the first patch's.

        Args:
            spaces: The patches (:class:`~...continuity.PatchSpace`).
            offsets: Flat offset of each patch's local coefficients.
            per_cell: Unused (a point condition).
            rng: Unused (the rows are exact at the point).
            n_random: Unused.

        Returns:
            ``(rows, cols, values, n_rows, positions)`` as the interface rows.
        """
        k = int(self.order)
        jets, scale = [], None
        for patch, corner in self.corners:
            space = spaces[patch]
            y = np.asarray(corner, dtype=float)[None, :]
            cols, values = space.basis_jets(y, k)
            _, jac, hess = space.map_jets(y)
            phys = _physical_jets(values, jac, hess, space.dim, k)[0]  # (n_r, w)
            if scale is None:  # one scale per row: the first patch's cell size
                scale = _row_scale(space, jac, k, space.dim)[0][:, None]
            jets.append((cols[0] + offsets[patch], phys * scale))
        n_r = jets[0][1].shape[0]
        blocks = []
        for i, (cols, phys) in enumerate(jets[1:]):
            ref_cols, ref = jets[0]
            row_ids = i * n_r + np.arange(n_r)
            both = np.concatenate([cols, ref_cols])
            vals = np.concatenate([phys, -ref], axis=1)
            norm = np.abs(vals).max(axis=1, keepdims=True)
            vals = vals / np.where(norm > 0.0, norm, 1.0)
            vals[np.abs(vals) < 1e-14] = 0.0
            blocks.append((row_ids, np.broadcast_to(both, vals.shape), vals))
        n_rows = n_r * (len(jets) - 1)
        rr, cc, vv = _coo(blocks, n_rows)
        dim = spaces[self.corners[0][0]].dim
        return rr, cc, vv, n_rows, np.zeros((n_rows, dim - 1))


def _directions(g: np.ndarray, dim: int) -> np.ndarray:
    """``(n, dim - 1)`` angles of the directions ``g`` (2D: one, 3D: two)."""
    if dim == 2:
        return np.arctan2(g[:, 1], g[:, 0])[:, None]
    unit = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)
    return np.stack(
        [np.arctan2(unit[:, 1], unit[:, 0]), np.arccos(np.clip(unit[:, 2], -1, 1))], 1
    )


@dataclass(frozen=True)
class PoleSpec:
    """Patch sides collapsed to one point (a pole): ``C^0`` or ``C^1`` there.

    Order 0: the value is the same at every point of every side. Order 1,
    in addition: the derivative normal to the side (the radial one) is
    ``b . d_n F`` with one ``b`` for all sides, which makes the field
    ``u(x) = u_0 + b . (x - x_0) + O(|x - x_0|^2)`` near the pole: ``C^1``
    with gradient ``b``. The rows of order 1 are ``Q^T D``, ``D`` the
    normal derivatives at the sample points, ``Q`` an orthonormal basis of
    the complement of the two (or three) columns of ``d_n F`` there.

    Attributes:
        sides: ``((patch, (axis, is_max)), ...)``, the collapsed sides.
        order: 0 (``C^0``, 1 DOF at the pole) or 1 (``C^1``, ``1 + D``).
        point: The pole's coordinates (recorded).
    """

    sides: tuple
    order: int = 1
    point: tuple = ()

    def _samples(self, spaces, per_cell, rng, n_random) -> list:
        """Per side: ``(patch, y, cols, values (m, n_alpha, w), jac)``."""
        ys = [
            _side_points(
                spaces[patch], tuple(side), per_cell or spaces[patch].degree + 2, rng,
                n_random,
            )
            for patch, side in self.sides
        ]  # fmt: skip
        requests = [(patch, y) for (patch, _), y in zip(self.sides, ys)]
        # every side in a few calls (continuity._many_*: one per side before)
        basis = _many_basis_jets(spaces, requests, 1)
        jets = _many_map_jets(spaces, requests)
        return [
            (patch, side, y, cols, values, jac)
            for (patch, side), y, (cols, values), (_, jac, _) in zip(
                self.sides, ys, basis, jets
            )
        ]

    def rows(
        self,
        spaces: Sequence[Any],
        offsets: np.ndarray,
        per_cell: int | None = None,
        rng: Any = None,
        n_random: int = 0,
    ) -> tuple:
        """The constraint rows (value differences, then projected normal derivatives).

        Args:
            spaces: The patches.
            offsets: Flat offset of each patch's local coefficients.
            per_cell: Sample points per side cell (``degree + 2`` by default).
            rng: A ``numpy`` generator for random points (the a posteriori
                check), with ``n_random`` per side.
            n_random: With ``rng``.

        Returns:
            ``(rows, cols, values, n_rows, positions)`` as the interface rows.

        Raises:
            ValueError: For an order other than 0 or 1, or at order 1 when
                the map's normal derivative on the collapsed sides is not in
                the space's trace (``C^1`` would lock the gradient).
        """
        if self.order not in (0, 1):
            raise ValueError(f"a pole takes order 0 or 1, got {self.order}.")
        samples = self._samples(spaces, per_cell, rng, n_random)
        dim = spaces[self.sides[0][0]].dim
        n_local = int(offsets[-1])
        zero = (0,) * dim
        value_slot = multi_indices(dim, 1).index(zero)
        # Values: every sample minus the first one.
        cols = np.concatenate([c + offsets[p] for p, _, _, c, _, _ in samples])
        vals = np.concatenate([v[:, value_slot] for *_, v, _ in samples])
        ref_c, ref_v = cols[0], vals[0]
        n_value = cols.shape[0] - 1
        blocks = []
        for i in range(n_value):
            both = np.concatenate([cols[i + 1], ref_c])
            v = np.concatenate([vals[i + 1], -ref_v])
            v = v / max(np.abs(v).max(), 1e-300)
            blocks.append((np.full(1, i), both[None, :], v[None, :]))
        rr, cc, vv = _coo(blocks, n_value)
        if self.order == 0:
            return rr, cc, vv, n_value, np.zeros((n_value, dim - 1))
        # Normal derivatives d_n u and d_n F at every sample.
        import scipy.sparse as sp

        d_rows, g_rows = [], []
        for patch, side, _, c, v, jac in samples:
            axis = int(side[0])
            unit = tuple(int(a == axis) for a in range(dim))
            slot = multi_indices(dim, 1).index(unit)
            m, w = c.shape
            d_rows.append(
                sp.csr_matrix(
                    (
                        v[:, slot].reshape(-1),
                        (np.repeat(np.arange(m), w), (c + offsets[patch]).reshape(-1)),
                    ),
                    shape=(m, n_local),
                )
            )
            g_rows.append(jac[:, :, axis])
        # densified on the columns used only: over every local DOF it was
        # (points x n_local), 5 GB on a refined flux-aligned mesh (basis NOTES)
        d = sp.vstack(d_rows).tocsr()
        d.sum_duplicates()
        d.eliminate_zeros()
        g = np.vstack(g_rows)  # (n_pts, D)
        used = np.unique(d.indices)
        d_used = d[:, used].toarray()
        # d_n F must be a normal derivative of the space: else C^1 locks.
        fit = np.linalg.lstsq(d_used, g, rcond=None)[0]
        defect = float(np.abs(d_used @ fit - g).max() / np.abs(g).max())
        if defect > 1e-9:
            raise ValueError(
                f"C^1 at a pole needs the map's normal derivative on the "
                f"collapsed sides in the space's trace (misfit {defect:.1e}): use "
                "an isoparametric polar map (a FieldPatchMapping in the "
                "solution's space, e.g. macro_mesh_polar_disk) or C^0 there."
            )
        _, sv, _ = robust_svd(g, full_matrices=False)
        rank = int(np.sum(sv > 1e-12 * sv[0]))
        # Local form of "D c in the span of the columns of g" (basis NOTES,
        # "Local rows of the C^1 pole"): ``rank`` reference samples R with
        # independent g (pivoted QR), then each other sample's row
        # D_i - W_i D_R, W = g G_R^+. The same constraint space as Q^T D (Q
        # the complement of span g), but each row reads two samples' DOFs,
        # so the dissection can cut the pole along its angle.
        from scipy.linalg import qr

        _, _, pivots = qr(g.T, pivoting=True, mode="economic")
        ref = np.sort(pivots[:rank])
        weights = g @ np.linalg.pinv(g[ref])  # (n_pts, rank)
        d_s = d[:, used].tocsr()
        local = (d_s - sp.csr_matrix(weights) @ d_s[ref]).tocsr()
        others = np.setdiff1d(np.arange(d_s.shape[0]), ref)
        local = local[others].tocoo()
        scale = np.zeros(local.shape[0])
        np.maximum.at(scale, local.row, np.abs(local.data))
        keep = scale > 1e-13 * max(float(scale.max(initial=0.0)), 1e-300)
        values = local.data / np.where(scale[local.row] > 0.0, scale[local.row], 1.0)
        on = keep[local.row] & (np.abs(values) >= 1e-14)
        renumber = np.cumsum(keep) - 1
        n_d = int(keep.sum())
        rr = np.concatenate([rr, renumber[local.row[on]] + n_value])
        cc = np.concatenate([cc, used[local.col[on]]])
        vv = np.concatenate([vv, values[on]])
        n_rows = n_value + n_d
        # each row placed at its sample's direction about the pole (the
        # radial direction d_n F), the value rows at theirs too
        angle = _directions(g, dim)
        where = np.concatenate([angle[1 : n_value + 1], angle[others][keep]])
        return rr, cc, vv, n_rows, where


# ── Singular points of a block-structured mesh ─────────────────────────────


@dataclass
class SingularPoints:
    """The singular points of a block-structured mesh.

    Attributes:
        vertices: ``(node, ((patch, corner), ...))`` per interior macro node
            whose valence (patches around it) is not ``2^d``.
        poles: ``(point, ((patch, side), ...))`` per point that whole patch
            sides collapse to.
    """

    vertices: list
    poles: list


def _corner_of(macro: Any, patch: int) -> dict:
    """Macro node -> reference corner of ``patch`` (tensor-ordered cells)."""
    dim, p = int(macro.dim), int(macro.order)
    strides = p * (p + 1) ** np.arange(dim - 1, -1, -1)
    cell = np.asarray(macro.cells)[patch]
    out = {}
    for corner in itertools.product((0, 1), repeat=dim):
        out.setdefault(int(cell[np.array(corner) @ strides]), corner)
    return out


def block_singular_points(block_mesh: Any, tol: float = 1e-10) -> SingularPoints:
    """Extraordinary vertices and poles of a block-structured mesh's macro-mesh.

    A pole: a boundary side whose image is one point (its corners and its
    midpoint within ``tol`` times the domain's size); sides collapsing to the
    same point are one pole. An extraordinary vertex: a macro node on no
    boundary side, shared by a number of patches other than ``2^d``.

    Args:
        block_mesh: A ``BlockStructuredMesh`` (or its ``MacroMesh``).
        tol: Relative tolerance of "one point".

    Returns:
        The :class:`SingularPoints`.
    """
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        macro_face_side,
        side_corner_nodes,
    )

    macro = getattr(block_mesh, "macro", block_mesh)
    if hasattr(macro, "require_whole_edges"):
        macro.require_whole_edges("block_singular_points")
    dim = int(macro.dim)
    nodes = np.asarray(macro.nodes)
    size = float(np.ptp(nodes, axis=0).max()) or 1.0
    poles: list = []
    on_boundary = set()
    for patch, face in np.asarray(macro.boundary_faces):
        patch, face = int(patch), int(face)
        corners = side_corner_nodes(macro, patch, face).reshape(-1)
        axis, is_max = macro_face_side(dim, face)
        y = np.full(dim, 0.5)
        y[axis] = float(is_max)
        mid = np.asarray(macro.mappings[patch].forward(scimba.xp.asarray(y)))
        points = np.vstack([nodes[corners], mid[None, :]])
        if np.ptp(points, axis=0).max() <= tol * size:
            point = points.mean(axis=0)
            for i, (where, sides) in enumerate(poles):
                if np.abs(where - point).max() <= tol * size:
                    poles[i] = (where, sides + ((patch, (axis, is_max)),))
                    break
            else:
                poles.append((point, ((patch, (axis, is_max)),)))
            continue
        on_boundary.update(int(n) for n in corners)
    vertices = []
    around: dict = {}
    for patch in range(int(macro.n_cells)):
        for node, corner in _corner_of(macro, patch).items():
            around.setdefault(node, []).append((patch, corner))
    pole_points = [where for where, _ in poles]
    for node, corners in sorted(around.items()):
        if node in on_boundary or len(corners) == 2**dim:
            continue
        if any(np.abs(nodes[node] - w).max() <= tol * size for w in pole_points):
            continue
        vertices.append((node, tuple(corners)))
    return SingularPoints(vertices, poles)


def block_continuity(
    block_mesh: Any,
    order: int = 1,
    vertex: str = "c0",
    pole: str = "c0",
    kind: str = "jets",
) -> tuple:
    """Interfaces and point conditions of a block mesh with singular points.

    ``C^order`` across every interface, except as asked at the singular
    points (plan 2.9). ``vertex``, at each extraordinary vertex:

    - ``"c0"`` (default, decision Q3): the interfaces through the vertex are
      glued ``C^0`` (what Tokamesh does at the X-point: ``C^1`` is lost in
      the patches around it);
    - ``"c1"``: the exact ``C^1`` space of the interfaces alone; its
      dimension at the vertex depends on the valence (``nu + 3`` when the
      edges at the vertex are pairwise independent, so 6 for ``nu = 3``);
    - ``"c2"``: ``C^1`` with ``C^2`` super-smoothness at the vertex (Kapl,
      Sangalli and Takacs): 6 DOFs there for every valence.

    ``pole``, at each pole: ``"c0"`` (default, one value) or ``"c1"`` (value
    and gradient, 3 DOFs in 2D; needs an isoparametric polar map).

    Args:
        block_mesh: A ``BlockStructuredMesh``.
        order: The continuity across the interfaces (0 or 1 with singular
            points; any without).
        vertex: One of :data:`VERTEX_CONSTRUCTIONS`.
        pole: One of :data:`POLE_CONSTRUCTIONS`.
        kind: The kind of interface rows (:class:`~...continuity.InterfaceSpec`).

    Returns:
        ``(interfaces, points)``, both to give to
        :func:`~...continuity.continuity_extraction` (``points=``).

    Raises:
        ValueError: For an unknown construction.
        NotImplementedError: For ``order >= 2`` with a singular point (the
            vertex and pole conditions of ``C^2`` spaces are not written).
    """
    if vertex not in VERTEX_CONSTRUCTIONS:
        raise ValueError(
            f"vertex must be one of {VERTEX_CONSTRUCTIONS}, got {vertex!r}"
        )
    if pole not in POLE_CONSTRUCTIONS:
        raise ValueError(f"pole must be one of {POLE_CONSTRUCTIONS}, got {pole!r}")
    interfaces = block_interfaces(block_mesh, order, kind)
    found = block_singular_points(block_mesh)
    if not found.vertices and not found.poles:
        return interfaces, []
    if order >= 2:
        raise NotImplementedError(
            "C^2 spaces at extraordinary vertices or poles are not written "
            "(plan 2.9 covers C^1)."
        )
    points: list = []
    if order >= 1 and vertex == "c0":
        nodes_of = {node for node, _ in found.vertices}
        out = []
        for spec in interfaces:
            ends = _side_nodes(block_mesh, spec.patch_a, spec.side_a)
            if nodes_of & ends:
                spec = InterfaceSpec(
                    spec.patch_a, spec.side_a, spec.patch_b, spec.side_b, 0, spec.kind
                )
            out.append(spec)
        interfaces = out
    elif order >= 1 and vertex == "c2":
        points.extend(VertexSpec(corners, 2, node) for node, corners in found.vertices)
    p_order = 1 if (pole == "c1" and order >= 1) else 0
    points.extend(
        PoleSpec(sides, p_order, tuple(float(c) for c in where))
        for where, sides in found.poles
    )
    return interfaces, points


def _side_nodes(block_mesh: Any, patch: int, side: Sequence) -> set:
    """The macro nodes at the corners of one side of a patch."""
    macro = getattr(block_mesh, "macro", block_mesh)
    dim, p = int(macro.dim), int(macro.order)
    strides = p * (p + 1) ** np.arange(dim - 1, -1, -1)
    axis, is_max = side
    cell = np.asarray(macro.cells)[patch]
    return {
        int(cell[np.array(c) @ strides])
        for c in itertools.product((0, 1), repeat=dim)
        if c[axis] == int(is_max)
    }
