"""Auxiliary space preconditioner (Hiptmair-Xu) of the spline H(curl) and H(div).

For ``A = alpha K + tau M`` on the multipatch spline space ``V1`` (``K`` the
curl-curl or grad-div stiffness, ``M`` the mass), the preconditioner is

    B = S^-1 + Pi B_vec Pi^T + D B_0 D^T

* ``S`` is a smoother of ``V1`` itself, here the patchwise Kronecker inverse
  of the mass (:class:`SplineMassInverse`) scaled by ``1 / lambda_max(S0 A)``,
  or a point Jacobi;
* ``Pi`` is the commuting projection ``Pi_1`` applied to vector H1 splines
  ``(V0)^2`` (Cartesian components), through the covariant (H(curl)) or
  contravariant (H(div)) pull-back of each patch map
  (:class:`SplineVectorInterpolation`);
* ``D`` is the discrete gradient (H(curl)) or rot (H(div)) ``V0 -> V1`` of the
  sequence;
* ``B_vec`` and ``B_0`` are one V-cycle of the existing H1 multigrid on
  ``alpha K0 + tau M0`` (each Cartesian component) and ``tau K0``
  (``D^T M D = K0`` exactly).

The structure (index tables, 1D rows, 1D inverses) is host numpy built once
from the sequence; the values (pull-back weights, mass scalings) are arrays,
and every apply is one program whatever the number of patches: the patches
and components are padded to one block shape and mapped together. The
mathematics, the choices and the measurements are in
``solvers/doc_math/09_spline_auxiliary_space.html`` and in the solvers NOTES
("Spline auxiliary space preconditioner").
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax import splines
from scimba_jax.linear_approximation.basis.derham import SparseIncidence
from scimba_jax.linear_approximation.basis.spline_multipatch import (
    _component_layout,
    _jacobian_at,
    member_factors,
    side_trace_dofs,
)
from scimba_jax.linear_approximation.solvers.preconditioners import (
    AbstractPreconditioner,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

#: The two members this module serves, and the H1 member they come from.
VECTOR_KINDS = ("hcurl", "hdiv")
#: The bases ``S0`` of the smoother of ``V1`` (:class:`SplineAuxiliarySpace`).
SMOOTHERS = ("scaled-mass", "jacobi")
COARSE_BLOCKS = "galerkin"


# -- host helpers -------------------------------------------------------------------


def _band_rows(knots: np.ndarray, degree: int, points: np.ndarray) -> tuple:
    """B-spline rows at ``points`` as ``(values (m, p + 1), start (m,))``."""
    dense = splines.design_rows(knots, degree, points)
    n = dense.shape[1]
    clipped = np.clip(points, knots[degree], knots[n])
    span = np.clip(np.searchsorted(knots, clipped, side="right") - 1, degree, n - 1)
    start = span - degree
    cols = start[:, None] + np.arange(degree + 1)
    values = dense[np.arange(points.size)[:, None], cols]
    rebuilt = np.zeros_like(dense)
    np.put_along_axis(rebuilt, cols, values, axis=1)
    if np.abs(rebuilt - dense).max() > 1e-12:  # pragma: no cover - a knot reader bug
        raise RuntimeError("B-spline rows wider than p + 1 entries.")
    return values, start


def _factor_rows(knots: np.ndarray, degree: int, reduced: bool, points: np.ndarray):
    """Dense rows of one factor family at ``points``."""
    rows = splines.design_rows(knots, degree, points)
    if not reduced:
        return rows
    return rows * splines.dspline_scale(knots, degree)


def factor_mass_1d(knots: np.ndarray, degree: int, reduced: bool) -> np.ndarray:
    """The 1D Gram matrix of a factor family on ``[0, 1]`` (exact Gauss rule).

    Args:
        knots: The factor's knot vector (``member_factors``: on a reduced
            axis already the knots of degree ``p - 1``).
        degree: The factor degree (``p`` or ``p - 1`` when reduced).
        reduced: D-spline normalisation.

    Returns:
        ``(n, n)`` symmetric positive definite matrix.
    """
    points, weights = splines.gauss_on_breaks(splines.breaks_of(knots), degree + 1)
    rows = _factor_rows(knots, degree, reduced, points)
    return rows.T @ (weights[:, None] * rows)


def _jacobians(mapping: Any, points: np.ndarray) -> np.ndarray:
    """``dF/du`` of a patch map at ``(m, 2)`` parameters, ``(m, 2, 2)`` (host)."""
    from scimba_jax.mapping.field_mapping import padded_fields
    from scimba_jax.utils.padded_batch import padded_call

    maps = getattr(mapping, "mappings", None)
    if maps is not None and len(maps) == 1 and callable(getattr(maps[0], "jets", None)):
        # a field map: its first jets, the programs the container's cell
        # geometry already compiled (jacfwd of the map was 2 s on JET)
        jets = scimba.to_numpy(maps[0].jets(np.asarray(points, float), 1))
        return np.stack([jets[1, 0], jets[0, 1]], axis=-1)[:, :2, :2]
    padded = padded_fields(mapping)
    jac = padded_call(lambda y: _jacobian_at(padded, y), np.asarray(points, float))
    return np.asarray(jac)[:, :2, :2]


def _patch_jacobians(mapping: Any, g0: np.ndarray, g1: np.ndarray) -> np.ndarray:
    """``dF/du`` of a patch map on the tensor grid ``g0 x g1``, ``(m0, m1, 2, 2)``."""
    m0, m1 = np.meshgrid(g0, g1, indexing="ij")
    points = np.stack([m0.ravel(), m1.ravel()], axis=-1)
    return _jacobians(mapping, points).reshape(g0.size, g1.size, 2, 2)


def pullback_weights(jac: np.ndarray, kind: str) -> np.ndarray:
    """``W[..., c, d]``: logical component ``c`` of the pull-back of ``e_d``.

    H(curl) (covariant, ``J^T u``): ``W_cd = J_dc``. H(div) (contravariant
    flux density, ``|det J| J^-1 u``): ``W_cd = |det J| (J^-1)_cd``.

    Args:
        jac: ``(..., 2, 2)`` with ``jac[..., d, c] = dF_d / du_c``.
        kind: ``"hcurl"`` or ``"hdiv"``.

    Returns:
        ``(..., 2, 2)``.
    """
    if kind == "hcurl":
        return np.swapaxes(jac, -1, -2)
    det = np.linalg.det(jac)
    return np.abs(det)[..., None, None] * np.linalg.inv(jac)


def mass_weight_diagonal(jac: np.ndarray, kind: str) -> np.ndarray:
    """``w_cc``: the diagonal of the mass weight of a vector member, ``(..., 2)``.

    H(curl): ``|det J| (J^-1 J^-T)_cc``; H(div): ``(J^T J)_cc / |det J|``.

    Args:
        jac: ``(..., 2, 2)`` Jacobians.
        kind: ``"hcurl"`` or ``"hdiv"``.

    Returns:
        The diagonal of the weight per logical component.
    """
    det = np.abs(np.linalg.det(jac))
    if kind == "hcurl":
        inverse = np.linalg.inv(jac)
        return det[..., None] * np.einsum("...ci,...ci->...c", inverse, inverse)
    return np.einsum("...dc,...dc->...c", jac, jac) / det[..., None]


def _reduced_axes(kind: str, component: int) -> tuple[bool, bool]:
    if kind == "hcurl":
        return tuple(d == component for d in range(2))
    return tuple(d != component for d in range(2))


def _pad(arrays: list, shape: tuple, fill: Any = 0, dtype: Any = float) -> np.ndarray:
    out = np.full((len(arrays),) + tuple(shape), fill, dtype=dtype)
    for k, a in enumerate(arrays):
        out[(k,) + tuple(slice(0, s) for s in np.shape(a))] = a
    return out


def _global_tables(seq: Any, kind: str, boundary: bool) -> tuple:
    """Per patch: global index and ``sign / multiplicity`` of each local DOF.

    Only the copies of weight +-1 count (``R_avg``). A weighted row of a
    nested segment's fine trace (sign 0 in the gather) is left out of the
    patch blocks: index ``n_global`` (the padding slot), coefficient 0
    (notes/spline_segments_nested_c1_plan.md, S3).
    """
    extraction = seq.extraction[kind]
    n_global = int(extraction.n_global)
    signs = (
        [None] * extraction.n_patches
        if extraction.signs is None
        else [np.asarray(s.array, dtype=float) for s in extraction.signs]
    )
    counts = np.zeros(n_global)
    for q in range(extraction.n_patches):
        index = np.asarray(extraction.index[q].array)
        np.add.at(counts, index if signs[q] is None else index[signs[q] != 0], 1.0)
    held = np.zeros(n_global, dtype=bool)
    if boundary:
        held[seq.boundary_dofs(kind)] = True
    out = []
    for q in range(extraction.n_patches):
        index = np.asarray(extraction.index[q].array, dtype=np.int64)
        sign = np.ones(index.size) if signs[q] is None else signs[q]
        copy = sign != 0.0
        coef = np.where(
            held[index] | ~copy, 0.0, sign / np.where(copy, counts[index], 1)
        )
        out.append((np.where(copy, index, n_global), coef))
    return out, n_global, held


#: Two boundary tangents of one H1 DOF are parallel below this ``|t1 x t2|``
#: (unit vectors): the boundary is smooth there (round-off of the map's jets,
#: 1e-14 measured on the O-grid circle); above it the DOF is a corner.
_PARALLEL = 1e-8


def _boundary_points(seq: Any) -> list:
    """Per patch ``(uv, axis, dofs)``: the boundary H1 DOFs at their Greville points."""
    from scimba_jax.mapping.macro_mesh import EDGE_NORMAL, EDGE_TANGENT_AXIS

    p, r = seq.degree, seq.regularity
    index = seq.extraction["h1"].index
    out = {}
    for patch, mesh in enumerate(seq.block_mesh.meshes):
        ranges = seq.block_mesh.boundary_face_ranges(patch)
        if not ranges:
            continue
        knots = [k for k, _, _ in member_factors(mesh, "h1", p, r)[0]]
        counts = tuple(splines.n_functions(k, p) for k in knots)
        points, axes, local = [], [], []
        for side, cells in ranges:
            (flat,) = side_trace_dofs(mesh, "h1", p, r, side, cells)
            t, (a, value) = EDGE_TANGENT_AXIS[side], EDGE_NORMAL[side]
            along = np.unravel_index(flat, counts)[t]
            uv = np.empty((flat.size, 2))
            uv[:, t] = splines.greville(knots[t], p)[along]
            uv[:, a] = value
            points.append(uv)
            axes.append(np.full(flat.size, t))
            local.append(flat)
        dofs = np.asarray(index[patch].array)[np.concatenate(local)]
        out[patch] = (np.concatenate(points), np.concatenate(axes), dofs)
    return out


def slip_frames(seq: Any, kind: str) -> Any:
    """Per global H1 DOF, the projector onto the vectors the auxiliary space keeps.

    The auxiliary vector space of an essential H(curl) (H(div)) condition is
    the vector H1 splines whose tangential (normal) component vanishes on the
    boundary, the normal (tangential) one left free (solvers notes
    ``spline_auxiliary_space.md``: with both components held, ``(H1_0)^2``,
    the iteration counts grow at the domain corners). Interior DOF: the
    identity; boundary DOF: ``d d^T`` with ``d`` the unit normal (H(curl)) or
    tangent (H(div)) of the boundary at its Greville point; a DOF where two
    boundary sides meet with different tangents (a corner of the domain): 0.

    Args:
        seq: The sequence, or a list of sequences of one layout (the levels
            of a hierarchy: the map is evaluated once per patch for all).
        kind: ``"hcurl"`` or ``"hdiv"``.

    Returns:
        ``(n_h1, 2, 2)`` symmetric projectors (a list for a list).
    """
    seqs = seq if isinstance(seq, (list, tuple)) else [seq]
    tables = [_boundary_points(one) for one in seqs]
    macro = seqs[0].block_mesh.macro
    tangents = [{} for _ in seqs]
    for patch in sorted({q for table in tables for q in table}):
        held = [(k, table[patch]) for k, table in enumerate(tables) if patch in table]
        uv = np.concatenate([t[0] for _, t in held])
        axis = np.concatenate([t[1] for _, t in held])
        jac = _jacobians(macro.cell_mapping(patch).as_mapping(), uv)
        tangent = jac[np.arange(uv.shape[0]), :, axis]
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        splits = np.cumsum([t[0].shape[0] for _, t in held])[:-1]
        for (k, _), part in zip(held, np.split(tangent, splits)):
            tangents[k][patch] = part
    out = [
        _frames_from_tangents(one, kind, table, found)
        for one, table, found in zip(seqs, tables, tangents)
    ]
    return out if isinstance(seq, (list, tuple)) else out[0]


def _frames_from_tangents(seq: Any, kind: str, table: dict, found: dict) -> np.ndarray:
    n0 = seq.n_global("h1")
    frames = np.broadcast_to(np.eye(2), (n0, 2, 2)).copy()
    if not table:
        return frames
    dofs = np.concatenate([table[q][2] for q in sorted(table)])
    tangents = np.concatenate([found[q] for q in sorted(table)])
    order = np.argsort(dofs, kind="stable")
    dofs, tangents = dofs[order], tangents[order]
    first = np.r_[True, dofs[1:] != dofs[:-1]]
    reference = tangents[first][np.cumsum(first) - 1]
    cross = np.abs(reference[:, 0] * tangents[:, 1] - reference[:, 1] * tangents[:, 0])
    corner = np.zeros(n0, dtype=bool)
    np.logical_or.at(corner, dofs, cross > _PARALLEL)
    t = tangents[first]
    d = np.stack([-t[:, 1], t[:, 0]], axis=1) if kind == "hcurl" else t
    frames[dofs[first]] = d[:, :, None] * d[:, None, :]
    frames[corner] = 0.0
    return frames


def vector_frames(seqs: list, kind: str, essential: bool, slip: bool = True) -> list:
    """The frames of the vector auxiliary space for a boundary condition.

    Args:
        seqs: The sequences of the levels.
        kind: ``"hcurl"`` or ``"hdiv"``.
        essential: The operator holds the essential condition; ``False``:
            the identity everywhere (natural conditions, ``(H1)^2``).
        slip: :func:`slip_frames`; ``False``: 0 on every boundary DOF
            (``(H1_0)^2``).

    Returns:
        One ``(n_h1, 2, 2)`` per sequence.
    """
    if essential and slip:
        return slip_frames(list(seqs), kind)
    out = []
    for seq in seqs:
        frames = np.broadcast_to(np.eye(2), (seq.n_global("h1"), 2, 2)).copy()
        if essential:
            frames[seq.boundary_dofs("h1")] = 0.0
        out.append(frames)
    return out


# -- the patchwise Kronecker mass inverse ----------------------------------------------


class SplineMassInverse(ScimbaPytree):
    """``R_avg blockdiag(D_b M_b^-1 D_b) R_avg^T``: the mass inverse patch by patch.

    One block per (patch, component). ``M_b = M_b0 (x) M_b1`` is the parametric
    mass of the component's factors (B-splines, D-splines on reduced axes),
    inverted direction by direction (dense 1D inverses); ``D_b`` is the
    diagonal ``sqrt(diag M_true / diag M_b)`` with ``diag M_true`` the
    diagonal of the mapped mass of the patch, ``int w_cc phi_i^2`` (the
    component's own weight, :func:`mass_weight_diagonal`). ``R_avg`` sums the
    copies of an interface DOF with weight ``sign / multiplicity`` on both
    sides, so an interface function counts once. Boundary DOFs are zero. On a
    nested segment the fine side's weighted trace DOFs are left out (the
    coarse side's copy alone, :func:`_global_tables`): ``kappa(B M)`` stays
    bounded in ``h`` (measured 2.9-3.3 against 2.1-2.5 on the matching
    T-junction, notes/spline_segments_nested_c1_plan.md S3), and
    ``mass_diagonal`` misses the fine side's share of those DOFs.

    Args:
        seq: The :class:`~...spline_multipatch.SplineDeRham` sequence.
        kind: ``"hcurl"`` or ``"hdiv"``.
        scaled: Apply ``D`` (the mapped weight); ``False``: the parametric
            Kronecker inverse alone.
        boundary: Zero the essential boundary DOFs.

    Attributes:
        inverse0: ``(n_blocks, N0, N0)`` 1D inverses of axis 0, zero padded.
        inverse1: ``(n_blocks, N1, N1)``.
        scale: ``(n_blocks, N0, N1)`` the diagonal ``D_b``.
        coef: ``(n_blocks, N0 * N1)`` ``sign / multiplicity`` (0: padding or
            boundary).
        index: ``(n_blocks, N0 * N1)`` global DOF (``n_global``: padding), host.
        n_global: Global dimension.
        mass_diagonal: ``(n_global,)`` the diagonal of the mapped mass (0 on
            the boundary DOFs), host; ``None`` unscaled.

    Raises:
        ValueError: On an unknown member.
    """

    inverse0: Any = None
    inverse1: Any = None
    scale: Any = None
    coef: Any = None

    def __init__(self, seq: Any, kind: str, scaled: bool = True, boundary: bool = True):
        if kind not in VECTOR_KINDS:
            raise ValueError(f"kind must be one of {VECTOR_KINDS}, got {kind!r}.")
        tables, n_global, _ = _global_tables(seq, kind, boundary)
        p, r = seq.degree, seq.regularity
        inv0, inv1, scales, coefs, indices = [], [], [], [], []
        diagonal = np.zeros(n_global + 1)
        for patch, mesh in enumerate(seq.block_mesh.meshes):
            factors = member_factors(mesh, kind, p, r)
            counts, offsets = _component_layout(factors)
            mapping = seq.block_mesh.macro.cell_mapping(patch).as_mapping()
            index, coef = tables[patch]
            for c, factor in enumerate(factors):
                masses = [factor_mass_1d(k, q, red) for k, q, red in factor]
                inv0.append(np.linalg.inv(masses[0]))
                inv1.append(np.linalg.inv(masses[1]))
                local = slice(offsets[c], offsets[c + 1])
                if scaled:
                    hat = np.outer(np.diag(masses[0]), np.diag(masses[1]))
                    true = self._true_diagonal(factor, mapping, kind, c)
                    scales.append(np.sqrt(hat / true))
                    target = np.where(coef[local] == 0.0, n_global, index[local])
                    np.add.at(diagonal, target, true.reshape(-1))
                else:
                    scales.append(np.ones(counts[c]))
                coefs.append(coef[local].reshape(counts[c]))
                indices.append(index[local].reshape(counts[c]))
        n0 = max(a.shape[0] for a in inv0)
        n1 = max(a.shape[0] for a in inv1)
        xp = scimba.xp
        self.inverse0 = xp.asarray(_pad(inv0, (n0, n0)))
        self.inverse1 = xp.asarray(_pad(inv1, (n1, n1)))
        self.scale = xp.asarray(_pad(scales, (n0, n1)))
        self.coef = xp.asarray(_pad(coefs, (n0, n1)).reshape(len(coefs), -1))
        self.index = _pad(indices, (n0, n1), n_global, np.int64).reshape(
            len(indices), -1
        )
        self.n_global = int(n_global)
        self.shape = (int(n0), int(n1))
        # diag of the mapped mass, global (0 on the boundary DOFs): host.
        self.mass_diagonal = diagonal[:n_global] if scaled else None

    @staticmethod
    def _true_diagonal(factor: list, mapping: Any, kind: str, c: int) -> np.ndarray:
        """``diag M_true = int w_cc phi^2`` of one block (host, Gauss rule)."""
        grids, squares = [], []
        for knots, q, red in factor:
            points, weights = splines.gauss_on_breaks(splines.breaks_of(knots), q + 2)
            rows = _factor_rows(knots, q, red, points)
            grids.append(points)
            squares.append(weights[:, None] * rows**2)
        weight = mass_weight_diagonal(_patch_jacobians(mapping, *grids), kind)[..., c]
        return squares[0].T @ weight @ squares[1]

    def __call__(self, r: Any) -> Any:
        """``B_M r``.

        Args:
            r: ``(n_global,)``.

        Returns:
            ``(n_global,)``.
        """
        return _mass_apply(self, r)


def _mass_block(x, inverse0, inverse1, scale):
    return scale * (inverse0 @ (scale * x) @ inverse1.T)


@scimba.jit
def _mass_apply(op: SplineMassInverse, r: Any) -> Any:
    xp = scimba.xp
    extended = xp.concatenate([r, xp.zeros(1, dtype=r.dtype)])
    n_blocks = op.coef.shape[0]
    local = (extended[op.index] * op.coef).reshape((n_blocks,) + op.shape)
    out = scimba.vmap(_mass_block)(local, op.inverse0, op.inverse1, op.scale)
    out = (out.reshape(n_blocks, -1) * op.coef).reshape(-1)
    summed = scimba.ops.segment_sum(
        out, xp.asarray(op.index.reshape(-1)), num_segments=op.n_global + 1
    )
    return summed[: op.n_global]


# -- the interpolation from vector H1 -------------------------------------------------


class _PiGroup(ScimbaPytree):
    """The blocks of :class:`SplineVectorInterpolation` padded to one shape."""

    rows0: Any = None
    rows1: Any = None
    weights: Any = None
    quad0: Any = None
    inverse0: Any = None
    inverse1: Any = None
    coef: Any = None
    weighted_values: Any = None

    def __init__(self, blocks: list, n0: int, n1: int, p: int):
        m0 = max(b[0][0]["points"].size for b in blocks)
        m1 = max(b[0][1]["points"].size for b in blocks)
        t0 = max(b[2].shape[0] for b in blocks)
        t1 = max(b[2].shape[1] for b in blocks)
        s0 = max(b[4].shape[0] for b in blocks)
        s1 = max(b[4].shape[1] for b in blocks)
        xp = scimba.xp
        nb = len(blocks)
        self.rows0 = xp.asarray(_pad([b[0][0]["rows"][0] for b in blocks], (m0, p + 1)))
        self.rows1 = xp.asarray(_pad([b[0][1]["rows"][0] for b in blocks], (m1, p + 1)))
        self.start0 = _pad([b[0][0]["rows"][1] for b in blocks], (m0,), 0, np.int64)
        self.start1 = _pad([b[0][1]["rows"][1] for b in blocks], (m1,), 0, np.int64)
        self.weights = xp.asarray(_pad([b[1] for b in blocks], (2, m0, m1)))
        self.quad0 = xp.asarray(_pad([b[0][0]["quad"] for b in blocks], (m0,)))
        self.interval0 = _pad([b[0][0]["interval"] for b in blocks], (m0,), 0, np.int64)
        self.inverse0 = xp.asarray(_pad([b[0][0]["inverse"] for b in blocks], (t0, t0)))
        self.inverse1 = xp.asarray(_pad([b[0][1]["inverse"] for b in blocks], (t1, t1)))
        self.coef = xp.asarray(_pad([b[3] for b in blocks], (t0, t1)).reshape(nb, -1))
        self.index = _pad([b[2] for b in blocks], (t0, t1), n1, np.int64).reshape(
            nb, -1
        )
        self.source = _pad([b[4] for b in blocks], (s0, s1), n0, np.int64)
        # a nested segment's fine H1 trace: z there is a weighted sum of the
        # coarse side's DOFs (the H1 extraction's weighted rows)
        k = max(b[5][0].shape[0] for b in blocks)
        self.weighted_values = None
        if k:
            w = max(b[5][1].shape[1] for b in blocks)
            self.weighted_position = _pad(
                [b[5][0][:, 0] * s1 + b[5][0][:, 1] for b in blocks], (k,), 0, np.int64
            )
            self.weighted_source = _pad([b[5][1] for b in blocks], (k, w), n0, np.int64)
            self.weighted_values = xp.asarray(_pad([b[5][2] for b in blocks], (k, w)))
        self.n_global = int(n1)
        self.n_h1 = int(n0)
        self.degree = int(p)
        self.target_shape = (int(t0), int(t1))


def _weighted_rows(extraction: Any, patch: int, counts: tuple) -> tuple:
    """A patch's weighted H1 rows: ``((m, 2) local (i, j), (m, w) cols, (m, w) w)``."""
    if extraction.rows is None or not extraction.n_weighted[patch]:
        empty = np.zeros((0, 1))
        return np.zeros((0, 2), dtype=np.int64), empty.astype(np.int64), empty
    m = extraction.n_weighted[patch]
    rows = np.asarray(extraction.rows[patch].array)[:m]
    return (
        np.stack(np.unravel_index(rows, counts), axis=1),
        np.asarray(extraction.cols[patch].array)[:m],
        np.asarray(extraction.weights[patch])[:m],
    )


class SplineVectorInterpolation(ScimbaPytree):
    """``Pi``: the commuting projection ``Pi_1`` of a vector H1 spline field.

    ``z = (z_x, z_y)``, each in the global H1 space ``V0``, is pulled back on
    each patch (``W_cd z_d``, :func:`pullback_weights`) and projected with the
    patch's ``Pi_1^pw`` (histopolation along the reduced axis, Greville
    interpolation along the other), then averaged across the interfaces
    (``R_avg``). On a continuous ``z`` the broken projection is conforming
    already, so the averaging only removes round-off.

    One block per (patch, component), turned so that axis 0 is always the
    histopolated one (its Gauss points are the many ones): every block pads
    to one shape ``(M0 points x M1 = Greville)``.

    Args:
        seq: The sequence.
        kind: ``"hcurl"`` or ``"hdiv"``.
        boundary: Zero the essential boundary DOFs of ``V1``. Every DOF of
            ``V0`` is a source: what the auxiliary space keeps at the boundary
            is the business of its frames (:func:`slip_frames`).

    Attributes:
        groups: The blocks grouped by orientation (``T0 >= T1`` or not), each
            group padded to its own shape (:class:`_PiGroup`), with:
        rows0, rows1: ``(n_blocks, M_a, p + 1)`` B-spline values of ``V0``.
        start0, start1: ``(n_blocks, M_a)`` first function of each row (host).
        weights: ``(n_blocks, 2, M0, M1)`` pull-back weights ``W_cd``.
        quad0: ``(n_blocks, M0)`` Gauss weights; ``interval0`` their
            Greville interval (host).
        inverse0, inverse1: dense 1D inverses (histopolation, collocation).
        coef, index: the averaging into the global ``V1`` numbering.
        source: ``(n_blocks, S0, S1)`` global ``V0`` index of each local
            function (``n0``: padding, and a nested segment's fine H1 trace),
            host.
        weighted_position, weighted_source, weighted_values: a nested
            segment's fine H1 trace functions (the weighted rows of the H1
            extraction): their flat local slot, the global ``V0`` DOFs they
            read and the weights, ``(n_blocks, K)``, ``(n_blocks, K, W)``
            twice; ``weighted_values`` is ``None`` without nested segments.

    Raises:
        ValueError: On an unknown member.
    """

    groups: Any = None

    def __init__(self, seq: Any, kind: str, boundary: bool = True):
        if kind not in VECTOR_KINDS:
            raise ValueError(f"kind must be one of {VECTOR_KINDS}, got {kind!r}.")
        p, r = seq.degree, seq.regularity
        tables, n1, _ = _global_tables(seq, kind, boundary)
        h1_tables, n0, _ = _global_tables(seq, "h1", False)
        h1_extraction = seq.extraction["h1"]
        blocks = []
        for patch, mesh in enumerate(seq.block_mesh.meshes):
            h1 = member_factors(mesh, "h1", p, r)[0]
            factors = member_factors(mesh, kind, p, r)
            counts, offsets = _component_layout(factors)
            projections = seq.patch_projections(patch)
            mapping = seq.block_mesh.macro.cell_mapping(patch).as_mapping()
            index, coef = tables[patch]
            h1_counts = tuple(splines.n_functions(k, p) for k, _, _ in h1)
            source = np.asarray(h1_tables[patch][0]).reshape(h1_counts)
            weighted = _weighted_rows(h1_extraction, patch, h1_counts)
            for c in range(2):
                reduced = _reduced_axes(kind, c)
                axes = []
                for a in range(2):
                    proj = projections.axes[a]
                    if reduced[a]:
                        integrate = proj.integrate.tocoo()
                        order = np.argsort(integrate.col)
                        axes.append(
                            dict(
                                points=proj.points,
                                interval=integrate.row[order],
                                quad=integrate.data[order],
                                inverse=np.linalg.inv(proj.histopolation.toarray()),
                            )
                        )
                    else:
                        axes.append(
                            dict(
                                points=proj.greville,
                                interval=None,
                                quad=None,
                                inverse=np.linalg.inv(proj.collocation.toarray()),
                            )
                        )
                    axes[-1]["rows"] = _band_rows(h1[a][0], p, axes[-1]["points"])
                weights = pullback_weights(
                    _patch_jacobians(mapping, axes[0]["points"], axes[1]["points"]),
                    kind,
                )[..., c, :]  # (m0, m1, d)
                weights = np.moveaxis(weights, -1, 0)  # (d, m0, m1)
                local = slice(offsets[c], offsets[c + 1])
                target_index = index[local].reshape(counts[c])
                target_coef = coef[local].reshape(counts[c])
                src, wsrc = source, weighted
                if not reduced[0]:  # turn: the histopolated axis first
                    axes = axes[::-1]
                    weights = np.swapaxes(weights, 1, 2)
                    target_index, target_coef = target_index.T, target_coef.T
                    src = source.T
                    wsrc = (weighted[0][:, ::-1],) + weighted[1:]
                blocks.append((axes, weights, target_index, target_coef, src, wsrc))
        # one group per shape of the turned blocks (no padding): a long thin
        # patch turned both ways padded to one shape is mostly padding (JET:
        # 12x), and so are the small patches padded to the largest of their
        # orientation (JET n = 4: 5x); the shapes are those of the layout's
        # patches, the same at every refinement (solvers notes)
        groups: dict = {}
        for block in blocks:
            groups.setdefault(block[2].shape, []).append(block)
        self.groups = [_PiGroup(g, n0, n1, p) for _, g in sorted(groups.items())]
        self.n_global = int(n1)
        self.n_h1 = int(n0)
        self.degree = int(p)

    def __matmul__(self, z: Any) -> Any:
        """``Pi z``.

        Args:
            z: ``(n_h1, 2)`` Cartesian components.

        Returns:
            ``(n_global,)``.
        """
        return _interpolation_apply(self, z)

    def rmatvec(self, r: Any) -> Any:
        """``Pi^T r``.

        Args:
            r: ``(n_global,)``.

        Returns:
            ``(n_h1, 2)``.
        """
        return _interpolation_transpose(self, r)


def _interpolation_block(
    z,
    rows0,
    start0,
    rows1,
    start1,
    weights,
    quad0,
    interval0,
    inverse0,
    inverse1,
    shape,
):
    """One block of ``Pi``: ``z (S0, S1, 2) -> (T0, T1)``."""
    xp = scimba.xp
    width = rows0.shape[-1]
    x = sum(
        rows0[:, k, None, None] * z[start0 + k] for k in range(width)
    )  # (M0, S1, 2)
    x = sum(
        rows1[None, :, k, None] * x[:, start1 + k] for k in range(width)
    )  # (M0, M1, 2)
    v = xp.einsum("dqs,qsd->qs", weights, x)
    v = scimba.ops.segment_sum(quad0[:, None] * v, interval0, num_segments=shape[0])
    v = v[:, : shape[1]]  # the interpolated axis: points = Greville, padded alike
    return inverse0 @ v @ inverse1.T


def _interpolation_block_t(
    y,
    rows0,
    start0,
    rows1,
    start1,
    weights,
    quad0,
    interval0,
    inverse0,
    inverse1,
    sizes,
):
    """The transpose of :func:`_interpolation_block`: ``(T0, T1) -> (S0, S1, 2)``."""
    xp = scimba.xp
    s0, s1, m1 = sizes
    width = rows0.shape[-1]
    v = inverse0.T @ y @ inverse1  # (T0, T1)
    v = quad0[:, None] * v[interval0]  # (M0, T1)
    v = xp.concatenate([v, xp.zeros((v.shape[0], m1 - v.shape[1]), dtype=v.dtype)], 1)
    x = xp.einsum("dqs,qs->sqd", weights, v)  # (M1, M0, 2): axis 1 first
    z1 = sum(
        scimba.ops.segment_sum(rows1[:, k, None, None] * x, start1 + k, num_segments=s1)
        for k in range(width)
    )  # (S1, M0, 2)
    z1 = xp.swapaxes(z1, 0, 1)  # (M0, S1, 2)
    return sum(
        scimba.ops.segment_sum(
            rows0[:, k, None, None] * z1, start0 + k, num_segments=s0
        )
        for k in range(width)
    )


def _block_args(op: _PiGroup) -> tuple:
    xp = scimba.xp
    return (
        op.rows0,
        xp.asarray(op.start0),
        op.rows1,
        xp.asarray(op.start1),
        op.weights,
        op.quad0,
        xp.asarray(op.interval0),
        op.inverse0,
        op.inverse1,
    )


@scimba.jit
def _interpolation_apply(op: SplineVectorInterpolation, z: Any) -> Any:
    return sum(_group_apply(group, z) for group in op.groups)[: op.n_global]


def _group_apply(op: _PiGroup, z: Any) -> Any:
    xp = scimba.xp
    extended = xp.concatenate([z, xp.zeros((1, 2), dtype=z.dtype)])
    local = extended[xp.asarray(op.source)]  # (nb, S0, S1, 2)
    if op.weighted_values is not None:  # nested segments: the fine H1 traces
        nb, s0, s1, _ = local.shape
        values = xp.einsum(
            "bkw,bkwd->bkd",
            op.weighted_values,
            extended[xp.asarray(op.weighted_source)],
        )
        slots = op.weighted_position + s0 * s1 * np.arange(nb)[:, None]
        local = local + scimba.ops.segment_sum(
            values.reshape(-1, 2),
            xp.asarray(slots.reshape(-1)),
            num_segments=nb * s0 * s1,
        ).reshape(local.shape)
    t0, t1 = op.target_shape
    if op.rows1.shape[1] < t1:  # pragma: no cover - Greville count is the target count
        raise RuntimeError("interpolated axis shorter than its target.")

    def block(zb, *args):
        return _interpolation_block(zb, *args, (t0, t1))

    out = scimba.vmap(block)(local, *_block_args(op))
    flat = (out.reshape(out.shape[0], -1) * op.coef).reshape(-1)
    return scimba.ops.segment_sum(
        flat, xp.asarray(op.index.reshape(-1)), num_segments=op.n_global + 1
    )


@scimba.jit
def _interpolation_transpose(op: SplineVectorInterpolation, r: Any) -> Any:
    return sum(_group_transpose(group, r) for group in op.groups)[: op.n_h1]


def _group_transpose(op: _PiGroup, r: Any) -> Any:
    xp = scimba.xp
    extended = xp.concatenate([r, xp.zeros(1, dtype=r.dtype)])
    nb = op.coef.shape[0]
    y = (extended[xp.asarray(op.index)] * op.coef).reshape((nb,) + op.target_shape)
    sizes = (op.source.shape[1], op.source.shape[2], op.rows1.shape[1])

    def block(yb, *args):
        return _interpolation_block_t(yb, *args, sizes)

    out = scimba.vmap(block)(y, *_block_args(op))  # (nb, S0, S1, 2)
    summed = scimba.ops.segment_sum(
        out.reshape(-1, 2),
        xp.asarray(op.source.reshape(-1)),
        num_segments=op.n_h1 + 1,
    )
    if op.weighted_values is not None:  # nested segments: the fine H1 traces
        s0s1 = out.shape[1] * out.shape[2]
        slots = op.weighted_position + s0s1 * np.arange(nb)[:, None]
        at = out.reshape(-1, 2)[xp.asarray(slots)]  # (nb, k, 2)
        parts = op.weighted_values[..., None] * at[:, :, None, :]  # (nb, k, w, 2)
        summed = summed + scimba.ops.segment_sum(
            parts.reshape(-1, 2),
            xp.asarray(op.weighted_source.reshape(-1)),
            num_segments=op.n_h1 + 1,
        )
    return summed


# -- the vector H1 cycle with slip frames -------------------------------------------


def _by_component(function: Callable) -> Callable:
    """A scalar map ``(n,) -> (n,)`` applied to both columns of ``(n, 2)``."""
    return scimba.vmap(function, in_axes=1, out_axes=1)


def _framed(frames: Any, z: Any) -> Any:
    """``Q z`` node by node: ``(n, 2, 2) x (n, 2)``."""
    return scimba.xp.einsum("nab,nb->na", frames, z)


class SlipVectorCycle(ScimbaPytree):
    """One V-cycle of the vector H1 problem on the slip space of each level.

    The space of level ``k`` is ``Q_k (V0_k)^2``: Cartesian vector H1 splines
    restricted node by node by the projectors of :func:`slip_frames`. Its
    operator is ``Q_k (V_k x I) Q_k`` with ``V_k`` the level's scalar operator
    (natural conditions); the transfers are the scalar ones per component,
    framed (``Q_{k+1} P_k Q_k``); the smoother is the degree-``nu`` Chebyshev
    polynomial of the framed scalar smoother ``Q (S_k x I) Q`` (``S_k`` the
    inner smoother of the scalar cycle, a Schwarz sweep over cell closures),
    its bound measured once per level; the coarsest level is a dense inverse
    of its framed operator. Every scalar piece comes from the scalar
    multigrid ``mg``; the frames couple the components on the boundary nodes
    only.

    Args:
        mg: The scalar :class:`~.multigrid.MG` (natural conditions, a
            Chebyshev smoother with an inner one), set up.
        frames: One ``(n_k, 2, 2)`` array per level, coarse first.

    Raises:
        ValueError: If the frames do not match the levels.
    """

    mg: Any = None
    frames: Any = None
    bounds: Any = None
    coarse_inverse: Any = None

    def __init__(self, mg: Any, frames: list):
        levels = mg.hierarchy.levels
        if len(frames) != len(levels) or any(
            f.shape[0] != level.n_dofs for f, level in zip(frames, levels)
        ):
            raise ValueError("one (n_dofs, 2, 2) frame per level, coarse first.")
        xp = scimba.xp
        self.mg = mg
        self.frames = tuple(xp.asarray(f) for f in frames)
        self.degree = int(mg.nu_pre)
        states = mg._states
        self.ratios = tuple(
            1.0 if k == 0 else float(states[k].extra[1] / states[k].extra[0])
            for k in range(len(levels))
        )
        from scimba_jax.linear_approximation.transfer.hierarchy import (
            assemble_level_operator,
        )

        scalar = np.asarray(assemble_level_operator(levels[0]))
        q = np.asarray(frames[0])
        n = scalar.shape[0]
        framed = np.einsum("iab,ij,jbc->iajc", q, scalar, q).reshape(2 * n, 2 * n)
        block = np.zeros((n, 2, n, 2))
        block[np.arange(n), :, np.arange(n), :] = q
        block = block.reshape(2 * n, 2 * n)
        inverse = np.linalg.inv(framed + np.eye(2 * n) - block)
        self.coarse_inverse = xp.asarray(block @ inverse @ block)
        rng = np.random.default_rng(0)
        starts = tuple(
            xp.asarray(rng.normal(size=(level.n_dofs, 2))) for level in levels
        )
        self.bounds = _slip_bounds(self, starts)

    def operator(self, k: int, u: Any) -> Any:
        """``Q_k (V_k x I) Q_k u``.

        Args:
            k: Level.
            u: ``(n_k, 2)``.

        Returns:
            ``(n_k, 2)``.
        """
        q = self.frames[k]
        matvec = self.mg.hierarchy.levels[k].matvec
        return _framed(q, _by_component(matvec)(_framed(q, u)))

    def base(self, k: int, r: Any) -> Any:
        """``Q_k (S_k x I) Q_k r``, the framed inner smoother.

        Args:
            k: Level (``>= 1``).
            r: ``(n_k, 2)``.

        Returns:
            ``(n_k, 2)``.
        """
        q = self.frames[k]
        return _framed(q, _by_component(self.mg._states[k].apply)(_framed(q, r)))

    def _smooth(self, k: int, b: Any) -> Any:
        return chebyshev_smoother_apply(
            lambda v: self.operator(k, v),
            lambda _, r: self.base(k, r),
            None,
            self.bounds[k],
            b,
            self.degree,
            self.ratios[k],
        )

    def _cycle(self, k: int, b: Any) -> Any:
        if k == 0:
            return (self.coarse_inverse @ b.reshape(-1)).reshape(b.shape)
        hierarchy = self.mg.hierarchy
        u = self._smooth(k, b)
        residual = b - self.operator(k, u)
        coarse = _framed(
            self.frames[k - 1],
            _by_component(lambda v: hierarchy.restrict_dual_flat(k - 1, v))(
                _framed(self.frames[k], residual)
            ),
        )
        correction = self._cycle(k - 1, coarse)
        u = u + _framed(
            self.frames[k],
            _by_component(lambda v: hierarchy.prolong_flat(k - 1, v))(correction),
        )
        return u + self._smooth(k, b - self.operator(k, u))

    def build(self) -> Callable:
        """``r -> e``, one cycle from zero, ``(n, 2) -> (n, 2)``.

        Returns:
            The action (symmetric positive semi-definite, range ``Q``).
        """
        top = len(self.frames) - 1
        return lambda r: self._cycle(top, _framed(self.frames[top], r))


@scimba.jit
def _slip_bounds(cycle: SlipVectorCycle, starts: tuple) -> Any:
    """``lambda_max(Q S Q . Q V Q)`` per level (30 normalised products), one program."""
    xp = scimba.xp
    out = [xp.ones(())]
    for k in range(1, len(starts)):

        def step(v, _, k=k):
            w = cycle.base(k, cycle.operator(k, v))
            norm = xp.linalg.norm(w)
            return w / norm, norm

        start = _framed(cycle.frames[k], starts[k])
        _, norms = scimba.lax.scan(step, start / xp.linalg.norm(start), None, length=30)
        out.append(norms[-1])
    return xp.stack(out)


# -- the preconditioner -------------------------------------------------------------


def spline_derivative(seq: Any, kind: str, boundary: bool = True) -> SparseIncidence:
    """The global gradient (H(curl)) or rot (H(div)) of the sequence, ``V0 -> V1``.

    With ``boundary``, the columns of the boundary H1 DOFs are dropped: the
    potential vanishes on the boundary (``H1_0``), so its image has a zero
    tangential (normal) trace and never reaches a held DOF of ``V1``.

    Args:
        seq: The sequence.
        kind: ``"hcurl"`` or ``"hdiv"``.
        boundary: Drop the boundary columns.

    Returns:
        A :class:`~...derham.SparseIncidence`.
    """
    matrix = seq.derivative[("h1", kind)].tocoo()
    rows, cols, values = matrix.row, matrix.col, matrix.data
    if boundary:
        held = np.zeros(matrix.shape[1], dtype=bool)
        held[seq.boundary_dofs("h1")] = True
        keep = ~held[cols]
        rows, cols, values = rows[keep], cols[keep], values[keep]
    return SparseIncidence(values.astype(float), rows, cols, matrix.shape)


def _jacobi_base(inverse_diagonal: Any, r: Any) -> Any:
    return inverse_diagonal * r


def _scaled_mass_base(data: tuple, r: Any) -> Any:
    mass, scale = data
    return scale * _mass_apply(mass, scale * r)


def _power_bound_body(matvec: Callable, base: Callable, data: Any, start: Any) -> Any:
    """``lambda_max(S0 A)`` by 30 normalised products (``S0 = base(data, .)``)."""

    def step(v, _):
        w = base(data, matvec(v))
        norm = scimba.xp.linalg.norm(w)
        return w / norm, norm

    _, norms = scimba.lax.scan(
        step, start / scimba.xp.linalg.norm(start), None, length=30
    )
    return norms[-1]


_power_bound_static = scimba.jit(_power_bound_body, static_argnums=(0, 1))
_power_bound_traced = scimba.jit(_power_bound_body, static_argnums=(1,))


def _power_bound(matvec: Callable, base: Callable, data: Any, start: Any) -> Any:
    """One compiled power iteration."""
    if isinstance(matvec, ScimbaPytree):
        return _power_bound_traced(matvec, base, data, start)
    return _power_bound_static(matvec, base, data, start)


def chebyshev_smoother_apply(
    matvec: Callable,
    base: Callable,
    data: Any,
    bound: Any,
    r: Any,
    degree: int,
    ratio: float,
) -> Any:
    """``q(S0 A) S0 r``: ``degree`` Chebyshev steps on ``A x = r`` from zero.

    The polynomial damps the spectrum of ``S0 A`` on
    ``[bound / ratio, 1.1 bound]`` (``bound`` its measured largest
    eigenvalue). ``1 - t q(t)`` is the scaled Chebyshev polynomial, so
    ``q > 0`` on ``(0, 1.1 bound]``: the result is symmetric positive definite
    whenever ``S0`` is.

    Args:
        matvec: ``v -> A v``.
        base: ``(data, r) -> S0 r``.
        data: The data of ``S0``.
        bound: ``lambda_max(S0 A)``.
        r: The residual.
        degree: Polynomial degree (1: ``S0 r`` scaled).
        ratio: Width of the damped interval.

    Returns:
        The correction.
    """
    upper = 1.1 * bound
    lower = bound / ratio
    theta, delta = 0.5 * (upper + lower), 0.5 * (upper - lower)
    sigma = theta / delta
    rho = 1.0 / sigma
    d = base(data, r) / theta
    x = d
    for _ in range(1, degree):
        rho_next = 1.0 / (2.0 * sigma - rho)
        d = rho_next * rho * d + 2.0 * rho_next / delta * base(data, r - matvec(x))
        x = x + d
        rho = rho_next
    return x


class SplineAuxiliarySpace(ScimbaPytree, AbstractPreconditioner):
    """The Hiptmair-Xu preconditioner of a spline H(curl) or H(div) operator.

    ``B r = S^-1 r + Pi B_vec Pi^T r + D B_0 D^T r`` (``combine="additive"``),
    or the symmetric product of the same corrections in the order
    ``S, D, Pi, D, S`` (``"multiplicative"``, the default). ``S^-1`` is a
    Chebyshev polynomial (:func:`chebyshev_smoother_apply`) of ``S0 A``, with
    ``S0`` the inverse diagonal of ``A`` (``"jacobi"``) or ``s B_M s``, with
    ``B_M`` the patchwise Kronecker mass inverse (:class:`SplineMassInverse`)
    and ``s = sqrt(diag M / diag A)`` (``"scaled-mass"``, the default: flat
    on graded meshes; the unscaled ``B_M`` was removed, it grew there);
    the bound of ``S0 A`` is measured once by a power iteration. Held
    (boundary) DOFs pass through unchanged: the container's rows there are the
    identity. Why: solvers notes ``spline_auxiliary_space.md``.

    Args:
        seq: The :class:`~...spline_multipatch.SplineDeRham` sequence of the
            finest level.
        kind: ``"hcurl"`` or ``"hdiv"``.
        matvec: The operator ``v -> A v`` (flat, global DOFs of the container
            ``seq.container(kind, ...)``).
        scalar_mg: An H1 :class:`~.multigrid.MG` on ``tau K0`` (the potential
            space; any H1 preconditioner ``build() -> r -> e``).
        vector_mg: The vector cycle, a :class:`SlipVectorCycle` (its frames
            select the vector auxiliary space), or an H1 MG on
            ``alpha K0 + tau M0`` applied to each Cartesian component.
        diagonal: The operator's diagonal, flat.
        smoother: One of :data:`SMOOTHERS`.
        combine: ``"multiplicative"`` or ``"additive"``.
        degree: Degree of the Chebyshev polynomial of the smoother.
        ratio: Width of its damped interval.
        essential: The operator holds the homogeneous essential condition
            (tangential / normal trace) on the whole boundary; the auxiliary
            spaces are then ``H1_0``. ``False``: natural conditions.

    Raises:
        ValueError: On an unknown member, smoother or combination, or a
            smoother that reads the diagonal without it.
    """

    wants_operator = False

    interpolation: Any = None
    derivative: Any = None
    mass: Any = None
    scalar_mg: Any = None
    vector_mg: Any = None
    inverse_diagonal: Any = None
    mass_scale: Any = None
    bound: Any = None
    free: Any = None

    def __init__(
        self,
        seq: Any,
        kind: str,
        matvec: Callable,
        scalar_mg: Any,
        vector_mg: Any,
        diagonal: Any = None,
        smoother: str = "scaled-mass",
        combine: str = "multiplicative",
        degree: int = 3,
        ratio: float = 30.0,
        essential: bool = True,
    ):
        if kind not in VECTOR_KINDS:
            raise ValueError(f"kind must be one of {VECTOR_KINDS}, got {kind!r}.")
        if smoother not in SMOOTHERS:
            raise ValueError(f"smoother must be one of {SMOOTHERS}, got {smoother!r}.")
        if combine not in ("additive", "multiplicative"):
            raise ValueError(
                f"combine must be additive/multiplicative, got {combine!r}."
            )
        if diagonal is None:
            raise ValueError(f"smoother={smoother!r} needs the operator's diagonal.")
        xp = scimba.xp
        self.kind = kind
        self.smoother = smoother
        self.combine = combine
        self.degree = int(degree)
        self.ratio = float(ratio)
        self.interpolation = SplineVectorInterpolation(seq, kind, essential)
        self.derivative = spline_derivative(seq, kind, essential)
        free = np.ones(seq.n_global(kind))
        if essential:
            free[seq.boundary_dofs(kind)] = 0.0
        self.free = xp.asarray(free)
        self.mass = (
            SplineMassInverse(seq, kind, boundary=essential)
            if smoother != "jacobi"
            else None
        )
        self.inverse_diagonal = (
            None if diagonal is None else self.free / xp.asarray(diagonal).reshape(-1)
        )
        self.mass_scale = None
        if smoother == "scaled-mass":
            ratio = self.mass.mass_diagonal * np.asarray(self.inverse_diagonal)
            self.mass_scale = xp.asarray(np.sqrt(np.maximum(ratio, 0.0)))
        self.scalar_mg = scalar_mg
        self.vector_mg = vector_mg
        self._matvec = matvec
        start = xp.asarray(np.random.default_rng(0).normal(size=free.size)) * self.free
        base, data = self._base()
        self.bound = _power_bound(matvec, base, data, start)

    def _base(self) -> tuple:
        """``(function, data)`` of the unscaled smoother ``S0``."""
        if self.smoother == "scaled-mass":
            return _scaled_mass_base, (self.mass, self.mass_scale)
        return _jacobi_base, self.inverse_diagonal

    def corrections(self) -> tuple:
        """``(smoother, gradient part, interpolation part)``, each ``r -> e``."""
        scalar = self.scalar_mg.build()
        if isinstance(self.vector_mg, SlipVectorCycle):
            vector = self.vector_mg.build()
        else:
            vector = _by_component(self.vector_mg.build())
        free = self.free
        base, data = self._base()
        matvec = self._matvec

        def smooth(r):
            return chebyshev_smoother_apply(
                matvec, base, data, self.bound, free * r, self.degree, self.ratio
            )

        def gradient(r):
            return self.derivative @ scalar(self.derivative.rmatvec(r))

        def interpolation(r):
            return self.interpolation @ vector(self.interpolation.rmatvec(free * r))

        return smooth, gradient, interpolation

    def build(
        self,
        scheme_pytree: Any = None,
        dofsl: Any = None,
        residual_fn: Any = None,
        jvp_fn: Any = None,
    ) -> Callable:
        """``r -> B r``.

        Args:
            scheme_pytree: Ignored.
            dofsl: Ignored.
            residual_fn: Ignored.
            jvp_fn: Ignored.

        Returns:
            The action of the preconditioner, flat.
        """
        smooth, gradient, interpolation = self.corrections()
        free, held = self.free, 1.0 - self.free
        if self.combine == "additive":

            def apply(r):
                return smooth(r) + gradient(r) + interpolation(r) + held * r

            return apply
        matvec = self._matvec

        def apply(r):
            x = smooth(r)
            for part in (gradient, interpolation, gradient, smooth):
                x = x + free * part(r - matvec(x))
            return x + held * r

        return apply


# -- building it from a layout -------------------------------------------------------

_AUX_FORMS: dict = {}


@functools.cache
def _scaled_identity_field(alpha: Callable) -> Callable:
    """``x -> alpha(x) I_2``, one function per coefficient field (shared treedefs)."""

    def coefficient(x: Any) -> Any:
        return scimba.xp.reshape(alpha(x), ()) * scimba.xp.eye(2)

    return coefficient


def auxiliary_forms(alpha: Any, tau: float, shift: float = 0.0) -> tuple:
    """The H1 weak forms of the two auxiliary problems, shared per ``(alpha, tau)``.

    Args:
        alpha: Coefficient of the curl-curl (grad-div) term: a number, or a
            field ``x -> (1,)`` (it then weights the vector auxiliary
            stiffness, ``(alpha grad u, grad v)``; the scalar potential's form
            does not read it).
        tau: Coefficient of the mass term.
        shift: A mass term ``shift * tau (u, v)`` added to the scalar form,
            for natural conditions (the potential's Laplacian is otherwise
            singular: the constants).

    Returns:
        ``(scalar, vector)``: ``tau (grad u, grad v)`` (``D^T A D`` exactly) and
        ``alpha (grad u, grad v) + tau (u, v)`` (one Cartesian component).
    """
    from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
        constant_array,
        scaled_identity_matrix,
    )
    from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
        EllipticWeakForm,
    )

    field = callable(alpha)
    key = (alpha if field else float(alpha), float(tau), float(shift))
    if key not in _AUX_FORMS:
        zero = constant_array((0.0,))
        _AUX_FORMS[key] = (
            EllipticWeakForm(
                dim=2,
                A=scaled_identity_matrix(2, float(tau)),
                c=constant_array((float(shift * tau),)) if shift else None,
                f=zero,
            ),
            EllipticWeakForm(
                dim=2,
                A=(
                    _scaled_identity_field(alpha)
                    if field
                    else scaled_identity_matrix(2, float(alpha))
                ),
                c=constant_array((float(tau),)),
                f=zero,
            ),
        )
    return _AUX_FORMS[key]


def h1_chebyshev_smoother() -> Any:
    """The H1 smoother of the auxiliary cycles: Chebyshev over cell closures.

    Returns:
        The smoother the spline H1 multigrid uses (flat in ``h``, splines NOTES).
    """
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz
    from scimba_jax.linear_approximation.solvers.smoothers import (
        ChebyshevSmoother,
        cell_closure_patches,
    )

    return ChebyshevSmoother(
        lower_fraction=None,
        inner=Schwarz(
            patches=cell_closure_patches,
            combine="additive",
            local_solver="inverse",
            scaling="multiplicity",
        ),
    )


def auxiliary_cycles(
    layout: Callable,
    degree: int,
    n_fine: int,
    levels: int,
    alpha: float = 1.0,
    tau: float = 1.0,
    essential: bool = True,
    h1_smoother: Any = None,
    nu: int = 2,
) -> tuple:
    """The sequences of the levels and the two H1 cycles of the auxiliary spaces.

    Both hierarchies have Galerkin coarse levels (``COARSE_BLOCKS``): the
    coarse containers are never assembled, their set-up compiles nothing per
    level but the projections.

    Args:
        layout: ``n -> block mesh``, nested in ``n``.
        degree: H1 degree ``p``.
        n_fine: Cells of the finest level.
        levels: Levels of the two hierarchies.
        alpha: Coefficient of the curl-curl (grad-div) term.
        tau: Coefficient of the mass term.
        essential: The member's essential condition: the potential's cycle
            holds it (``H1_0``); the vector cycle never does (natural
            conditions, its slip frames select the space).
        h1_smoother: Smoother of the cycles (:func:`h1_chebyshev_smoother`).
        nu: Pre- and post-sweeps.

    Returns:
        ``(sequences coarse first, scalar MG on tau K0, vector MG on
        alpha K0 + tau M0)``.
    """
    from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    scalar_form, vector_form = auxiliary_forms(alpha, tau, 0.0 if essential else 1e-3)
    h1_smoother = h1_chebyshev_smoother() if h1_smoother is None else h1_smoother
    counts = [int(n_fine) // 2 ** (levels - 1 - k) for k in range(levels)]
    sequences = {n: SplineDeRham(layout(n), degree) for n in counts}

    def cycle(form, held):
        hierarchy = build_hierarchy_structured(
            lambda n: sequences[int(n[0])].container("h1", form, essential=held),
            (n_fine, n_fine),
            levels,
            coarse_blocks=COARSE_BLOCKS,
        )
        mg = MG(hierarchy, h1_smoother, nu_pre=nu, nu_post=nu)
        # set up: the containers' per-quadrature tables go, the levels stay
        # as sparse matrices (one hierarchy's tables alive at a time)
        del hierarchy
        # the finest level only: the Galerkin coarse levels hold no tables
        return mg.with_matrix_levels(finest_only=True)

    return (
        [sequences[n] for n in counts],
        cycle(scalar_form, essential),
        cycle(vector_form, False),
    )


def spline_auxiliary_space(
    layout: Callable,
    degree: int,
    kind: str,
    n_fine: int,
    levels: int,
    container: Any,
    alpha: float = 1.0,
    tau: float = 1.0,
    smoother: str = "scaled-mass",
    combine: str = "multiplicative",
    chebyshev_degree: int = 3,
    h1_smoother: Any = None,
    nu: int = 2,
    essential: bool = True,
    slip: bool = True,
    cycles: tuple | None = None,
    matvec: Callable | None = None,
    diagonal: Any = None,
) -> SplineAuxiliarySpace:
    """The auxiliary space preconditioner of a spline layout, with its H1 cycles.

    Args:
        layout: ``n -> block mesh`` (``n`` cells per patch direction, the
            layout's own reading), nested in ``n``.
        degree: H1 degree ``p``.
        kind: ``"hcurl"`` or ``"hdiv"``.
        n_fine: Cells of the finest level.
        levels: Levels of the two H1 hierarchies.
        container: The finest ``V1`` container (``seq.container(kind, form)``):
            its operator and diagonal.
        alpha: Coefficient of the curl-curl (grad-div) term of the operator.
        tau: Coefficient of its mass term.
        smoother: See :class:`SplineAuxiliarySpace`.
        combine: See :class:`SplineAuxiliarySpace`.
        chebyshev_degree: ``degree`` of :class:`SplineAuxiliarySpace`.
        h1_smoother: Smoother of the H1 cycles (:func:`h1_chebyshev_smoother`
            by default).
        nu: Pre- and post-sweeps of the H1 cycles.
        essential: See :class:`SplineAuxiliarySpace` (it must match the
            container's).
        slip: The vector auxiliary space keeps the free component on the
            boundary (:func:`slip_frames`); ``False``: ``(H1_0)^2`` (grows
            at the domain corners, kept for comparison).
        cycles: What :func:`auxiliary_cycles` returned for these arguments,
            to share the two H1 hierarchies between members or set-ups.
        matvec: The operator, when it is not the container's (a pencil
            ``K + tau M`` of ``solvers/shifted.py``); ``container`` may then
            be ``None``.
        diagonal: Its diagonal, flat (with ``matvec``; read off the
            container otherwise).

    Returns:
        The set-up preconditioner.
    """
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        coloured_jacobi,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    if cycles is None:
        cycles = auxiliary_cycles(
            layout, degree, n_fine, levels, alpha, tau, essential, h1_smoother, nu
        )
    sequences, scalar_mg, vector_mg = cycles
    vector = SlipVectorCycle(vector_mg, vector_frames(sequences, kind, essential, slip))
    if matvec is None:
        matvec = level_from_scheme(container).matvec
    if diagonal is None:
        diagonal = 1.0 / coloured_jacobi(container, matvec=matvec).inverse
    return SplineAuxiliarySpace(
        sequences[-1],
        kind,
        matvec,
        scalar_mg,
        vector,
        diagonal=diagonal,
        smoother=smoother,
        combine=combine,
        degree=chebyshev_degree,
        essential=essential,
    )
