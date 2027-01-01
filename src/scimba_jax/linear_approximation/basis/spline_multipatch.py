"""The spline de Rham sequence on a multipatch domain (plan phase P3).

``C^0`` across patches, ``C^{p-1}`` inside (broken FEEC with conforming
extractions, as in Psydac and Struphy), 2D. A patch is a map and one break
vector per axis (``BlockStructuredMesh(breaks=...)``); interfaces are edge
SEGMENTS (``MacroMesh.from_segments``). Everything here is host numpy built
once from integers (the structure); the values (masses, operators) are the
schemes' business.

* :func:`spline_derham_space` builds one member (H1, H(curl), H(div), L2,
  D-spline normalisation) on one patch mesh.
* :func:`spline_derham_extraction` builds the conforming extraction ``E_k``
  of a member COMBINATORIALLY from the segments: with matching knots on every
  segment (refused otherwise, plan decision D5) the trace coefficients of the
  two sides are the same numbers up to a sign, so ``E_k`` is a signed
  permutation. H1 shares the trace (values), H(curl) the tangential
  component, H(div) the normal component, L2 nothing. Vertices of any
  valence (O-grid corners, a valence-5 star, a T-junction, the X-point) need
  no special case: the H1 vertex DOF is the class of all the trace DOFs a
  chain of segments identifies (signed union-find), and the vector members
  have no vertex DOF in 2D.
* :class:`SplineDeRham` bundles the spaces, the extractions, the global
  derivatives ``D_k = R_{k+1} D_k^pw E_k`` (``D_{k+1} D_k = 0`` exactly), the
  conforming projections ``P_k = E_k diag(1/m) E_k^T`` and the commuting
  projections ``Pi_k = P_k Pi_k^pw``.

Signs (orientation-preserving or not): a 1-form's tangential D-spline
coefficient is the same number on both sides when the two tangential
parameters run the same way, else its opposite (``reversed``); a 2-form's
normal flux density ``|det J| J^-1 B`` along a side normal to axis ``a``
equals ``sigma_a sign(det J) (B x dF/dt)`` with ``sigma = (+1, -1)``, so its
sign across a segment is ``sigma_a sigma_b s_a s_b (-1)^reversed``. On a patch
with ``det J < 0`` the patch derivatives into H(div) and L2 carry
``sign(det J)`` (basis/derham.py, the L2 member has the sign of ``det J``).
"""

from __future__ import annotations

import copy
import functools
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp

import scimba
from scimba_jax import splines
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.spline_patch import (
    axis_breaks_or_uniform,
    axis_knots,
)
from scimba_jax.mapping.macro_mesh import EDGE_NORMAL, EDGE_TANGENT_AXIS

KINDS = ("h1", "hcurl", "hdiv", "l2")
#: The derivative of each member, 2D: grad into H(curl) and rot into H(div).
PAIRS = (("h1", "hcurl"), ("h1", "hdiv"), ("hcurl", "l2"), ("hdiv", "l2"))
#: sigma_a of the normal flux density along a side normal to axis a (2D).
_SIGMA = (1, -1)


# -- one member on one patch ------------------------------------------------------


def spline_derham_space(
    mesh: Any,
    kind: str,
    degree: int,
    regularity: int | None = None,
    out_dim: int = 1,
):
    """One member of the spline de Rham sequence on a patch mesh (D-splines).

    Args:
        mesh: A structured patch mesh (possibly with breaks and caps).
        kind: ``"h1"``, ``"hcurl"``, ``"hdiv"`` or ``"l2"``.
        degree: The H1 degree ``p >= 1``.
        regularity: The H1 regularity inside the patch, ``p - 1`` by default.
        out_dim: Components of an H1 unknown (a vector H1 field, elasticity:
            ``out_dim = dim``, the same scalar splines per component, a
            ``"field"`` basis); 1 for every other member.

    Returns:
        A ``VariablesFE`` (H1, L2) or ``VariablesVectorElement`` (H(curl),
        H(div)).

    Raises:
        ValueError: On an unknown kind.
    """
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        bspline_derham_nb_basis,
    )
    from scimba_jax.linear_approximation.basis.dof_map import (
        BSplineDerhamDofMap,
        BSplineDofMap,
    )
    from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
    from scimba_jax.linear_approximation.variables.variables_vector_element import (
        VariablesVectorElement,
    )

    p = int(degree)
    r = p - 1 if regularity is None else int(regularity)
    dim = int(mesh.dim)
    out_dim = int(out_dim)
    if out_dim > 1 and kind != "h1":
        raise ValueError(f"out_dim > 1 is for the H1 member, got {kind!r}.")
    local, by_logical = _local_basis(kind, p, r, dim, out_dim)
    if kind == "h1":
        basis = AnalyticBasis(
            nb_basis=(p + 1) ** dim,
            out_dim=out_dim,
            mesh=mesh,
            basis_type="scalar" if out_dim == 1 else "field",
            local_basis=local,
            local_basis_by_logical=by_logical,
            spline_regularity=r,
        )
        return VariablesFE(basis=basis, nb_variables=out_dim, dof_map=BSplineDofMap)
    if kind == "l2":
        basis = AnalyticBasis(
            nb_basis=p**dim,
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
            local_basis=local,
            local_basis_by_logical=by_logical,
            spline_regularity=r - 1,
            spline_kind="l2",
            spline_normalisation="d",
        )
        return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)
    if kind not in ("hcurl", "hdiv"):
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}.")
    basis = AnalyticBasis(
        nb_basis=bspline_derham_nb_basis(p, r, dim, kind),
        out_dim=dim,
        mesh=mesh,
        basis_type="field",
        local_basis=local,
        local_basis_by_logical=by_logical,
        spline_order=p,
        spline_regularity=r,
        spline_kind=kind,
        spline_normalisation="d",
    )
    return VariablesVectorElement(
        basis=basis, nb_variables=dim, dof_map=BSplineDerhamDofMap
    )


@functools.lru_cache(maxsize=64)
def _local_basis(kind: str, p: int, r: int, dim: int, out_dim: int = 1) -> tuple:
    """``(physical, by_logical)`` local bases per (kind, p, r, dim, out_dim), shared."""
    from scimba_jax.linear_approximation.basis import analytic_bases as ab

    if kind == "h1":
        functions, kwargs = (
            (ab.local_bspline_basis, ab.local_bspline_basis_by_logical),
            dict(order=p, regularity=r, out_dim=out_dim),
        )
    elif kind == "l2":
        functions, kwargs = (
            (ab.local_bspline_l2_basis, ab.local_bspline_l2_basis_by_logical),
            dict(order=p, regularity=r, out_dim=1, normalisation="d"),
        )
    else:
        functions, kwargs = (
            (ab.local_bspline_derham_basis, ab.local_bspline_derham_basis_by_logical),
            dict(order=p, regularity=r, out_dim=dim, kind=kind, normalisation="d"),
        )
    return tuple(ab.LocalBasis(f, **kwargs) for f in functions)


def member_factors(mesh: Any, kind: str, degree: int, regularity: int) -> list:
    """Per component, per axis ``(knots, degree, reduced)`` of a member on a patch.

    Args:
        mesh: The patch mesh.
        kind: The member.
        degree: H1 degree ``p``.
        regularity: H1 regularity ``r``.

    Returns:
        One list per component of ``dim`` triples; the component's coefficients
        are numbered in C order over the axes (``BSplineDerhamDofMap``).
    """
    from scimba_jax.linear_approximation.transfer.spline_derham import (
        member_components,
    )

    dim = int(mesh.dim)
    out = []
    for orders, regs, reduced in member_components(
        kind, (int(degree),) * dim, (int(regularity),) * dim, dim
    ):
        out.append(
            [
                (
                    axis_knots(mesh, d, orders[d], regs[d], reduced[d]),
                    orders[d],
                    reduced[d],
                )
                for d in range(dim)
            ]
        )
    return out


def _component_layout(factors: list) -> tuple[list, list]:
    """Counts per axis of each component, and the component offsets."""
    counts = [tuple(splines.n_functions(k, q) for k, q, _ in comp) for comp in factors]
    offsets = np.concatenate([[0], np.cumsum([int(np.prod(c)) for c in counts])])
    return counts, [int(o) for o in offsets]


def _trace_functions(
    knots: np.ndarray, degree: int, lo: float, hi: float
) -> np.ndarray:
    """Indices of the 1D functions whose support meets ``(lo, hi)``."""
    n = splines.n_functions(knots, degree)
    j = np.arange(n)
    return j[(knots[j] < hi) & (knots[j + degree + 1] > lo)]


def side_trace_dofs(
    mesh: Any,
    kind: str,
    degree: int,
    regularity: int,
    side: int,
    cells: tuple[int, int],
) -> list[np.ndarray]:
    """The local DOFs of a member that carry its trace on cells of one side.

    The glued component only (H1: the scalar; H(curl): the tangential one;
    H(div): the normal one; L2: none), ordered by increasing tangential
    coordinate.

    Args:
        mesh: The patch mesh.
        kind: The member.
        degree: H1 degree.
        regularity: H1 regularity.
        side: Macro edge (0 south, 1 east, 2 north, 3 west).
        cells: ``(c0, c1)``, the cells ``c0 .. c1 - 1`` along the side.

    Returns:
        ``[dofs]`` (one array; empty list for L2).
    """
    if kind == "l2":
        return []
    t = EDGE_TANGENT_AXIS[side]
    a, value = EDGE_NORMAL[side]
    factors = member_factors(mesh, kind, degree, regularity)
    counts, offsets = _component_layout(factors)
    component = {"h1": 0, "hcurl": t, "hdiv": a}[kind]
    knots, q, _ = factors[component][t]
    breaks = axis_breaks_or_uniform(mesh, t)
    along = _trace_functions(knots, q, breaks[cells[0]], breaks[cells[1]])
    idx = [None, None]
    idx[t] = along
    idx[a] = np.full(along.shape, counts[component][a] - 1 if value == 1.0 else 0)
    flat = np.ravel_multi_index((idx[0], idx[1]), counts[component])
    return [offsets[component] + flat]


def side_trace_knots(
    mesh: Any,
    kind: str,
    degree: int,
    regularity: int,
    side: int,
    cells: tuple[int, int],
) -> tuple:
    """The trace's 1D factor on cells of one side, on the segment's ``[0, 1]``.

    The knots of the glued component's tangential factor, restricted to the
    cells and normalised (the caps make the segment ends knots of full
    multiplicity, so the restriction is a clamped vector); B- and D-spline
    coefficients are invariant under this affine change of parameter.

    Args:
        mesh: The patch mesh.
        kind: ``"h1"``, ``"hcurl"`` or ``"hdiv"``.
        degree: H1 degree.
        regularity: H1 regularity.
        side: Macro edge.
        cells: ``(c0, c1)``.

    Returns:
        ``(knots, degree, reduced)`` of the trace on ``[0, 1]``.
    """
    t = EDGE_TANGENT_AXIS[side]
    a, _ = EDGE_NORMAL[side]
    factors = member_factors(mesh, kind, degree, regularity)
    component = {"h1": 0, "hcurl": t, "hdiv": a}[kind]
    knots, q, reduced = factors[component][t]
    breaks = axis_breaks_or_uniform(mesh, t)
    lo, hi = breaks[cells[0]], breaks[cells[1]]
    along = _trace_functions(knots, q, lo, hi)
    local = np.clip(knots[along[0] : along[-1] + q + 2], lo, hi)
    return (local - lo) / (hi - lo), q, bool(reduced)


def _trace_insertion(coarse: tuple, fine: tuple) -> np.ndarray:
    """``T``: the fine trace coefficients of a coarse trace (dense, exact)."""
    (kc, q, reduced), (kf, _, _) = coarse, fine
    # snap the fine knots onto the coarse values they repeat (round-off)
    for value in np.unique(kc):
        kf = np.where(np.abs(kf - value) < 1e-10, value, kf)
    if reduced:  # D-splines: through their H1 parents
        kc, kf = np.r_[kc[0], kc, kc[-1]], np.r_[kf[0], kf, kf[-1]]
        return splines.knot_insertion_matrix(kc, kf, q + 1, "d").toarray()
    return splines.knot_insertion_matrix(kc, kf, q, "b").toarray()


# -- orientation of the patch maps ------------------------------------------------


@scimba.jit
def _jacobian_at(mapping: Any, y: Any) -> Any:
    return scimba.vmap(scimba.jacfwd(lambda z: mapping.local_mapping(z[None, :])[0]))(y)


def orientation_signs(block_mesh: Any) -> np.ndarray:
    """``sign(det J)`` of each patch map (its value at the patch centre).

    Args:
        block_mesh: The block mesh.

    Returns:
        ``(n_patches,)`` ints ``+-1``.
    """
    from scimba_jax.mapping.field_mapping import padded_fields

    out = []
    centre = scimba.xp.asarray(np.array([[0.5, 0.5]]))
    for patch in range(block_mesh.macro.n_cells):
        # padded B-spline fields: one program for patches of unequal sizes
        mapping = padded_fields(block_mesh.macro.cell_mapping(patch).as_mapping())
        with scimba.ensure_compile_time_eval():
            jac = np.asarray(_jacobian_at(mapping, centre))[0]
        out.append(1 if np.linalg.det(jac[:2, :2]) > 0 else -1)
    return np.asarray(out, dtype=np.int64)


# -- the conforming extraction ----------------------------------------------------


def _segments(block_mesh: Any) -> list:
    """Per segment ``(pa, sa, (ca0, ca1), pb, sb, (cb0, cb1), reversed)`` in cells."""
    if getattr(block_mesh, "segment_faces", None) is None:
        raise ValueError(
            "the spline de Rham extraction reads a segment block mesh: build the "
            "macro-mesh with `MacroMesh.from_segments` (or "
            "`MacroMesh.as_segments()` for a corner-node mesh)."
        )
    out = []
    for row, (faces_a, faces_b) in zip(
        block_mesh.macro.segments, block_mesh.segment_faces
    ):
        pa, sa, pb, sb, rev = (int(row[i]) for i in (0, 1, 4, 5, 8))
        cb = np.sort(faces_b)
        out.append(
            (
                pa,
                sa,
                (int(faces_a.min()), int(faces_a.max()) + 1),
                pb,
                sb,
                (int(cb[0]), int(cb[-1]) + 1),
                bool(rev),
            )
        )
    return out


def _signed_classes(n: int, pairs: list) -> tuple[np.ndarray, np.ndarray]:
    """Signed union-find: ``x_a = s x_b`` per pair; class root and sign per item."""
    parent = np.arange(n)
    sign = np.ones(n, dtype=np.int64)  # x_i = sign[i] * x_parent[i]

    def find(i):
        s = 1
        path = []
        while parent[i] != i:
            path.append(i)
            s *= sign[i]
            i = parent[i]
        root = i
        # compress: x_j = (product to root) x_root
        acc = s
        for j in path:
            old_sign = sign[j]
            sign[j] = acc
            parent[j] = root
            acc *= old_sign
        return root, s

    for a, b, s_ab in pairs:
        ra, sa = find(int(a))
        rb, sb = find(int(b))
        if ra == rb:
            if sa != s_ab * sb:
                raise ValueError(
                    "the segments identify a DOF with its own opposite: the "
                    "orientations of the interfaces are inconsistent."
                )
            continue
        # x_a = sa x_ra, x_b = sb x_rb, x_a = s_ab x_b -> x_ra = sa s_ab sb x_rb
        lo, hi = (ra, rb) if ra < rb else (rb, ra)
        parent[hi] = lo
        sign[hi] = sa * s_ab * sb
    roots, signs = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    for i in range(n):
        roots[i], signs[i] = find(i)
    return roots, signs


def spline_derham_extraction(
    block_mesh: Any, kind: str, degree: int, regularity: int | None = None
) -> ExtractionOperator:
    """The conforming extraction of one member, from the segments.

    A signed permutation on matching segments; on a nested segment (S1 of
    notes/spline_segments_nested_c1_plan.md) the fine trace DOFs are weighted
    rows, the coarse trace with its knots inserted (the coarse side is master).

    Args:
        block_mesh: A segment block mesh (``BlockStructuredMesh`` of a
            ``MacroMesh.from_segments``), with or without breaks.
        kind: ``"h1"``, ``"hcurl"``, ``"hdiv"`` or ``"l2"``.
        degree: H1 degree ``p``.
        regularity: H1 regularity inside the patches (``p - 1`` by default).

    Returns:
        The :class:`ExtractionOperator` (masters = the first local DOF of each
        class in the patches' concatenation, global DOFs numbered in that
        order).

    Raises:
        ValueError: If the fine trace of a nested segment does not contain the
            coarse one, or the orientations contradict each other.
    """
    p = int(degree)
    r = p - 1 if regularity is None else int(regularity)
    meshes = block_mesh.meshes
    sizes = []
    for mesh in meshes:
        counts, offsets = _component_layout(member_factors(mesh, kind, p, r))
        sizes.append(offsets[-1])
    start = np.concatenate([[0], np.cumsum(sizes)])
    n_total = int(start[-1])
    pairs, weighted = [], {}
    if kind != "l2":
        orient = orientation_signs(block_mesh) if kind == "hdiv" else None
        for pa, sa, ca, pb, sb, cb, rev in _segments(block_mesh):
            (dofs_a,) = side_trace_dofs(meshes[pa], kind, p, r, sa, ca)
            (dofs_b,) = side_trace_dofs(meshes[pb], kind, p, r, sb, cb)
            if rev:
                dofs_b = dofs_b[::-1]
            if kind == "h1":
                s = 1
            elif kind == "hcurl":
                s = -1 if rev else 1
            else:
                axis_a, axis_b = EDGE_NORMAL[sa][0], EDGE_NORMAL[sb][0]
                s = _SIGMA[axis_a] * _SIGMA[axis_b] * orient[pa] * orient[pb]
                s *= -1 if rev else 1
            if len(dofs_a) == len(dofs_b):
                pairs.extend(
                    (start[pa] + i, start[pb] + j, s) for i, j in zip(dofs_a, dofs_b)
                )
                continue
            # nested breaks: the fine trace is the coarse one, knots inserted
            trace_a = side_trace_knots(meshes[pa], kind, p, r, sa, ca)
            trace_b = side_trace_knots(meshes[pb], kind, p, r, sb, cb)
            if rev:
                trace_b = (1.0 - trace_b[0][::-1],) + trace_b[1:]
            a_coarse = len(dofs_a) < len(dofs_b)
            (pc, dc, tc), (pf, df, tf) = (
                ((pa, dofs_a, trace_a), (pb, dofs_b, trace_b))
                if a_coarse
                else ((pb, dofs_b, trace_b), (pa, dofs_a, trace_a))
            )
            try:
                insertion = _trace_insertion(tc, tf)
            except ValueError as error:
                raise ValueError(
                    f"segment between patch {pa} (side {sa}) and patch {pb} (side "
                    f"{sb}): the fine trace does not contain the coarse one "
                    f"({error})."
                ) from None
            for i, row in zip(df, insertion):
                nonzero = np.flatnonzero(np.abs(row) > 1e-14)
                fine = start[pf] + int(i)
                if nonzero.size == 1 and abs(row[nonzero[0]] - 1.0) < 1e-12:
                    pairs.append((fine, start[pc] + int(dc[nonzero[0]]), s))
                else:
                    weighted[fine] = [
                        (start[pc] + int(dc[j]), s * float(row[j])) for j in nonzero
                    ]
    roots, signs = _signed_classes(n_total, pairs)
    return _extraction_from_classes(
        meshes, kind, start, roots, signs, weighted, n_total
    )


def _extraction_from_classes(
    meshes: list,
    kind: str,
    start: np.ndarray,
    roots: np.ndarray,
    signs: np.ndarray,
    weighted: dict,
    n_total: int,
) -> ExtractionOperator:
    """The extraction of signed classes, weighted rows for the nested traces."""
    dependent = {int(roots[i]) for i in weighted}
    masters = np.array(
        [m for m in np.unique(roots) if int(m) not in dependent], dtype=np.int64
    )
    order = np.full(n_total, -1, dtype=np.int64)
    order[masters] = np.arange(masters.size)
    # a dependent class in its masters: x_root = sign_i x_i = sign_i sum w x_c
    expansion = {}
    for i, terms in weighted.items():
        root = int(roots[i])
        row = {}
        for c, w in terms:
            if int(roots[c]) in dependent:
                raise ValueError(
                    "a nested trace reads another nested trace (a chain of "
                    "refinements through one vertex): not supported."
                )
            g = int(order[roots[c]])
            row[g] = row.get(g, 0.0) + signs[i] * w * signs[c]
        if root in expansion and not all(
            abs(expansion[root].get(g, 0.0) - v) < 1e-12 for g, v in row.items()
        ):
            raise ValueError("two nested traces give one DOF different values.")
        expansion[root] = row
    if not dependent:
        glob = order[roots]
        index = [glob[start[q] : start[q + 1]] for q in range(len(meshes))]
        sign_tables = (
            None
            if kind in ("h1", "l2")
            else [
                signs[start[q] : start[q + 1]].astype(np.int8)
                for q in range(len(meshes))
            ]
        )
        return ExtractionOperator(
            index=index,
            n_global=int(masters.size),
            masters=masters,
            signs=sign_tables,
        )
    index, sign_tables, rows, cols, weights = [], [], [], [], []
    width = max(len(v) for v in expansion.values())
    for q in range(len(meshes)):
        local = np.arange(start[q], start[q + 1])
        root = roots[local]
        is_dep = np.array([int(x) in dependent for x in root], dtype=bool)
        idx = np.where(is_dep, 0, order[root])
        sgn = np.where(is_dep, 0, signs[local]).astype(np.int8)
        r_q = np.flatnonzero(is_dep)
        c_q = np.zeros((r_q.size, width), dtype=np.int64)
        w_q = np.zeros((r_q.size, width))
        for k, row in enumerate(r_q):
            items = sorted(expansion[int(root[row])].items())
            c_q[k, : len(items)] = [g for g, _ in items]
            w_q[k, : len(items)] = [signs[local[row]] * v for _, v in items]
        index.append(idx)
        sign_tables.append(sgn)
        rows.append(r_q)
        cols.append(c_q)
        weights.append(w_q)
    return ExtractionOperator(
        index=index,
        n_global=int(masters.size),
        masters=masters,
        signs=sign_tables,
        rows=rows,
        cols=cols,
        weights=weights,
    )


# -- C^1 across the segments (scalar H1, plan S4) ---------------------------------


def _singular_vertices(macro: Any) -> np.ndarray:
    """The vertices where a C^1 gluing is not attempted (valence other than 4).

    An interior vertex is regular when four patch corners meet there, a
    boundary vertex when at most two do (plan S4: the segments touching any
    other vertex stay C^0, "one cell long and C^0" of the generalised-blocks
    plan, 2.2).
    """
    counts = np.bincount(np.asarray(macro.cells).reshape(-1), minlength=macro.n_nodes)
    on_boundary = np.zeros(macro.n_nodes, dtype=bool)
    for patch, side in np.asarray(macro.boundary_faces).reshape(-1, 2):
        on_boundary[_side_corners(macro, int(patch), int(side))] = True
    regular = np.where(on_boundary, counts <= 2, counts == 4)
    return np.flatnonzero(~regular)


def _side_corners(macro: Any, patch: int, side: int) -> np.ndarray:
    """The two corner nodes of a whole side (``macro.cells`` is in (u, v) order)."""
    t = EDGE_TANGENT_AXIS[side]
    a, value = EDGE_NORMAL[side]
    out = []
    for k in (0, 1):
        idx = [0, 0]
        idx[t], idx[a] = k, int(value)
        out.append(macro.cells[patch][2 * idx[0] + idx[1]])
    return np.asarray(out, dtype=np.int64)


def spline_patch_spaces(block_mesh: Any, degree: int, regularity: int) -> list:
    """The H1 spline space of every patch as a builder patch, on the parameter ``u``.

    A :class:`~...continuity.FieldPatchSpace` of the patch's knots (caps
    included, :func:`member_factors`) under its MACRO map: the local
    coefficients in the order of the H1 member's (C order), and the segments'
    changes of parameter affine (:func:`~...continuity.segment_interfaces`),
    where the patch mesh's logical coordinate is piecewise affine in ``u``.

    Args:
        block_mesh: The segment block mesh.
        degree: H1 degree.
        regularity: H1 regularity.

    Returns:
        One patch space per patch.
    """
    from scimba_jax.linear_approximation.basis.continuity import FieldPatchSpace
    from scimba_jax.mapping.field_mapping import FieldSpace

    out = []
    for patch, mesh in enumerate(block_mesh.meshes):
        (factors,) = member_factors(mesh, "h1", degree, regularity)
        space = FieldSpace(
            "bspline", [q for _, q, _ in factors], [k for k, _, _ in factors]
        )
        out.append(FieldPatchSpace(space, block_mesh.macro.cell_mapping(patch)))
    return out


def spline_c1_extraction(
    block_mesh: Any,
    degree: int,
    regularity: int | None = None,
    c0: ExtractionOperator | None = None,
    n_check: int = 7,
    tol: float = 1e-10,
) -> tuple:
    """``E_c1 = E_c0 N``: the scalar H1 splines glued C^1 across the segments.

    Plan S4 (notes/spline_segments_nested_c1_plan.md, 2.4). The C^0
    extraction of the segments first (:func:`spline_derham_extraction`,
    matching or nested), then the order-1 jet rows of
    :mod:`~...basis.continuity` on every segment (G^1 data classified,
    sampled on the union of both sides' breaks) restricted to its global
    DOFs: on a C^0 field the value and tangential rows vanish, the gradient
    jump is the normal one, so each point keeps one row, the gradient row of
    largest size. ``N`` is their null space by the cluster dissection
    (:func:`~...continuity.extraction_from_constraints`, boundary DOFs
    preferred as masters, as ``dirichlet_priority``).

    Segments touching a singular vertex (interior valence other than 4,
    boundary valence above 2) stay C^0. Refused (main path only): partial
    segments and the C^0 lines they cap inside a patch (T-junctions, plan
    decision 3 of 2026-11-08 not attempted), regularity below 1, 3D.

    Args:
        block_mesh: A 2D segment block mesh (whole-edge segments, equal or
            nested breaks).
        degree: H1 degree ``p >= 2``.
        regularity: H1 regularity inside the patches (``p - 1`` by default).
        c0: The C^0 extraction when built already.
        n_check: Random points per segment of the a posteriori check.
        tol: Rank tolerance, and the threshold of the check (``1e3 tol``).

    Returns:
        ``(ExtractionOperator, ContinuityReport)``; the report's ``gluing``
        and ``flagged`` are per C^1 segment, ``c1_segments`` lists the
        segment indices glued C^1.

    Raises:
        NotImplementedError: Outside the main path (see above).
        ValueError: If the gluing data of a C^1 segment would lock, or the
            check fails.
        RuntimeError: If the C^0 extraction leaves a value jump.
    """
    from scimba_jax.linear_approximation.basis.continuity import (
        _checked,
        continuity_constraints,
        extraction_from_constraints,
        interface_gluings,
        segment_interfaces,
    )

    p = int(degree)
    r = p - 1 if regularity is None else int(regularity)
    macro = block_mesh.macro
    if int(macro.dim) != 2:
        raise NotImplementedError("the C^1 segment gluing is 2D.")
    if r < 1:
        raise NotImplementedError(
            f"a C^1 space across segments needs C^1 patches (regularity {r})."
        )
    if macro.has_partial_segments or block_mesh.caps is not None:
        raise NotImplementedError(
            "C^1 across segments on a T-junction (a partial segment, a C^0 cap "
            "line inside a patch) is not written (plan S4: main path, whole-edge "
            "segments, equal or nested breaks)."
        )
    if c0 is None:
        c0 = spline_derham_extraction(block_mesh, "h1", p, r)
    spaces = spline_patch_spaces(block_mesh, p, r)
    singular = set(_singular_vertices(macro).tolist())
    specs, kept = [], []
    for index, spec in enumerate(segment_interfaces(block_mesh, order=1)):
        sa = int(macro.segments[index][1])
        ends = _side_corners(macro, spec.patch_a, sa)
        if singular.isdisjoint(ends.tolist()):
            specs.append(spec)
            kept.append(index)
    e0 = extraction_matrix(c0)
    n_local, n_c0 = e0.shape
    if not specs:
        report = _c1_report(c0, n_local)
        report.c1_segments = []
        return c0, report
    data = interface_gluings(spaces, specs)
    flagged = [g.index for g in data if not g.suitable]
    if flagged:
        g = data[flagged[0]]
        raise ValueError(
            f"segment {kept[g.index]} cannot be glued C^1 without locking: its "
            f"gluing data are {g.kind!r} (ratio variation {g.ratio:.1e}, "
            f"reparametrisation {g.reparametrisation:.1e}), the C^{r} splines "
            f"need {g.required!r}. Refit the geometry "
            "(mapping.bspline_gluing.glue_g1)."
        )
    rows, (labels, places) = continuity_constraints(
        spaces, specs, return_layout=True, gluing=data
    )
    on_c0 = (rows @ e0).tocsr()
    # per point: [value, d_x, d_y] (2D jets of order 1)
    size = abs(on_c0).max(axis=1).toarray().reshape(-1, 3)
    if size[:, 0].max() > 1e-9:
        raise RuntimeError(
            f"the C^0 extraction leaves a value jump of {size[:, 0].max():.1e} at "
            "the sample points: the patch spaces and the H1 member disagree (bug)."
        )
    pick = 3 * np.arange(size.shape[0]) + 1 + np.argmax(size[:, 1:], axis=1)
    gradient = on_c0[pick].tocsr()
    big = np.repeat(
        abs(gradient).max(axis=1).toarray().ravel(), np.diff(gradient.indptr)
    )
    gradient.data[np.abs(gradient.data) <= 1e-14 * big] = 0.0
    gradient.eliminate_zeros()
    priority = np.ones(n_c0)
    priority[boundary_dofs(block_mesh, c0, "h1", p, r)] = 0.0
    null, report = extraction_from_constraints(
        gradient,
        [n_c0],
        priority,
        tol=tol,
        layout=(labels[pick], places[pick]),
    )
    e1 = (e0 @ null.matrix()).tocsr()
    sizes = [int(t.array.shape[0]) for t in c0.index]
    cut = np.concatenate([[0], np.cumsum(sizes)])
    masters = np.asarray(c0.masters.array)[np.asarray(null.masters.array)]
    operator = ExtractionOperator.from_matrices(
        [e1[cut[q] : cut[q + 1]] for q in range(len(sizes))], masters, tol=0.0
    )
    report.n_local = n_local
    fresh = continuity_constraints(
        spaces, specs, rng=np.random.default_rng(0), n_random=n_check, gluing=data
    )
    operator, report = _checked((operator, report), data, [], fresh, "raise", tol)
    report.c1_segments = kept
    return operator, report


def _c1_report(c0: ExtractionOperator, n_local: int) -> Any:
    """The report of a C^1 gluing with nothing to glue (every segment C^0)."""
    from scimba_jax.linear_approximation.basis.continuity import ContinuityReport

    return ContinuityReport(
        n_local=n_local,
        n_global=int(c0.n_global),
        rank=n_local - int(c0.n_global),
        n_clusters=0,
        smallest_kept=1.0,
        largest_dropped=0.0,
        snapped=0.0,
    )


def boundary_dofs(
    block_mesh: Any,
    extraction: ExtractionOperator,
    kind: str,
    degree: int,
    regularity: int,
) -> np.ndarray:
    """The global DOFs of a member held by an essential condition on the boundary.

    H1: the trace; H(curl): the tangential component; H(div): the normal one;
    L2: none. Boundary pieces are read per segment of side
    (``BlockStructuredMesh.boundary_face_ranges``), so a side shared by an
    interface and the boundary is cut where it should.

    Args:
        block_mesh: The segment block mesh.
        extraction: The member's extraction.
        kind: The member.
        degree: H1 degree.
        regularity: H1 regularity.

    Returns:
        Sorted global DOF indices.
    """
    if kind == "l2":
        return np.zeros(0, dtype=np.int64)
    out = []
    for patch, mesh in enumerate(block_mesh.meshes):
        index = extraction.index[patch].array
        for side, cells in block_mesh.boundary_face_ranges(patch):
            (local,) = side_trace_dofs(mesh, kind, degree, regularity, side, cells)
            out.append(index[local])
    if not out:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(out))


def extraction_matrix(extraction: ExtractionOperator) -> sp.csr_matrix:
    """``E`` as a scipy matrix ``(n_local_total, n_global)`` (signed permutation rows).

    Args:
        extraction: A signed permutation.

    Returns:
        The CSR matrix.
    """
    rows, cols, vals, offset = [], [], [], 0
    for q in range(extraction.n_patches):
        index = extraction.index[q].array
        n = index.shape[0]
        sign = (
            np.ones(n) if extraction.signs is None else extraction.signs[q].array
        ).astype(float)
        keep = sign != 0.0
        rows.append(offset + np.arange(n)[keep])
        cols.append(index[keep])
        vals.append(sign[keep])
        if extraction.rows is not None:  # nested traces: weighted rows
            m = extraction.n_weighted[q]
            w_rows = np.asarray(extraction.rows[q].array)[:m]
            w_cols = np.asarray(extraction.cols[q].array)[:m]
            w_vals = np.asarray(extraction.weights[q])[:m]
            real = w_vals != 0.0
            rows.append(offset + np.repeat(w_rows, w_cols.shape[1])[real.reshape(-1)])
            cols.append(w_cols[real])
            vals.append(w_vals[real])
        offset += n
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(offset, extraction.n_global),
    )


def master_restriction(extraction: ExtractionOperator) -> sp.csr_matrix:
    """``R`` with ``R E = I``: each global DOF read off its master (signed).

    Args:
        extraction: A signed permutation with masters.

    Returns:
        ``(n_global, n_local_total)`` CSR matrix.
    """
    matrix = extraction_matrix(extraction)
    masters = extraction.masters.array
    signs = np.asarray(matrix[masters, :].sum(axis=1)).reshape(-1)  # +-1 on the master
    n_local = matrix.shape[0]
    return sp.csr_matrix(
        (signs, (np.arange(extraction.n_global), masters)),
        shape=(extraction.n_global, n_local),
    )


def averaging_matrix(extraction: ExtractionOperator) -> sp.csr_matrix:
    """``R_avg = diag(1/m) E^T``: the averaging left inverse of a signed permutation.

    Args:
        extraction: A signed permutation.

    Returns:
        ``(n_global, n_local_total)`` CSR matrix (``R_avg E = I``).
    """
    matrix = extraction_matrix(extraction)
    # the copies of weight +-1 only (a nested trace's weighted rows are not copies)
    unit = (np.diff(matrix.indptr) == 1) & (
        np.abs(np.abs(matrix.multiply(matrix != 0).sum(axis=1).A1) - 1.0) < 1e-12
    )
    copies = sp.diags(unit.astype(float)) @ matrix
    multiplicity = np.asarray(abs(copies).sum(axis=0)).reshape(-1)
    return (sp.diags(1.0 / multiplicity) @ copies.T).tocsr()


# -- the sequence ---------------------------------------------------------------


@scimba.jit
def _map_jets(mapping: Any, y: Any) -> tuple:
    """``(x, J)`` of a patch map at points of the spline parameter ``u``."""

    def one(z):
        return mapping.local_mapping(z[None, :])[0]

    return scimba.vmap(one)(y), scimba.vmap(scimba.jacfwd(one))(y)


class SplineDeRham:
    """The 2D spline de Rham sequence of a multipatch domain, with its operators.

    Built once on the host from a segment block mesh: the spaces of every
    patch (D-spline normalisation), the conforming extractions ``E_k``
    (:func:`spline_derham_extraction`), the patch derivatives ``D_k^pw``
    (block diagonal of the analytic incidences), the global derivatives
    ``D_k = R_{k+1} D_k^pw E_k`` (any left inverse ``R``: the derivative of a
    conforming field is conforming), the conforming projections
    ``P_k = E_k R_avg,k`` and the commuting projections ``Pi_k = P_k Pi_k^pw``.

    Exactness: ``D_{k+1} D_k = 0`` exactly (integer matrices). ``Pi^pw``
    commutes with ``D^pw`` patch by patch exactly; for a continuous input
    ``Pi^pw f`` is conforming already (matching knots: the same Greville
    points and intervals from both sides), so ``P`` only removes round-off
    and ``D Pi_k f = Pi_{k+1} d f`` to round-off. ``P`` itself does NOT
    commute with ``D^pw`` for a broken field at a vertex shared by more than
    two patches: the conforming derivative is ``D^pw P`` (CONGA), never
    ``P D^pw``.

    Args:
        block_mesh: A segment block mesh (2D).
        degree: H1 degree ``p``.
        regularity: H1 regularity inside the patches (``p - 1`` by default).
        n_gauss: Gauss points per piece of the histopolation integrals
            (``p + 2`` by default); the commuting diagram holds up to their
            quadrature error.

    Attributes:
        spaces: ``{kind: [variables per patch]}``.
        extraction: ``{kind: ExtractionOperator}``.
        E: ``{kind: scipy (n_local, n_global)}``.
        derivative: ``{(source, target): scipy global D}``.
        patch_derivative: ``{(source, target): scipy block-diagonal D^pw}``.
        orientation: ``sign(det J)`` per patch.

    Raises:
        NotImplementedError: If the block mesh is not 2D.
    """

    def __init__(
        self,
        block_mesh: Any,
        degree: int,
        regularity: int | None = None,
        n_gauss: int | None = None,
    ):
        if int(block_mesh.macro.dim) != 2:
            raise NotImplementedError("the multipatch spline sequence is 2D (P7: 3D).")
        self.block_mesh = block_mesh
        self.degree = int(degree)
        self.regularity = self.degree - 1 if regularity is None else int(regularity)
        self.n_gauss = n_gauss
        self.orientation = orientation_signs(block_mesh)
        self._spaces: dict = {}
        self._c1: tuple | None = None
        self.extraction = {
            kind: spline_derham_extraction(
                block_mesh, kind, self.degree, self.regularity
            )
            for kind in KINDS
        }
        self.E = {kind: extraction_matrix(e) for kind, e in self.extraction.items()}
        self.R = {kind: master_restriction(e) for kind, e in self.extraction.items()}
        self.R_avg = {kind: averaging_matrix(e) for kind, e in self.extraction.items()}
        self.patch_derivative = {pair: self._patch_d(*pair) for pair in PAIRS}
        self.derivative = {
            (s, t): (self.R[t] @ d @ self.E[s]).tocsr()
            for (s, t), d in self.patch_derivative.items()
        }

    # -- levels by break removal --

    def coarsened(self) -> SplineDeRham:
        """The same sequence with every other break removed (:func:`removed_breaks`).

        A coarse level of a multigrid whose breaks did not come from a
        uniform refinement (graded, flux-aligned): its spaces are nested in
        this sequence's (knot removal), the transfer is knot insertion.

        Returns:
            The coarse sequence, same degree and regularity.

        Raises:
            ValueError: If a nested segment would no longer be nested.
        """
        from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
            BlockStructuredMesh,
        )

        mesh = self.block_mesh
        try:
            coarse = BlockStructuredMesh(
                mesh.macro,
                None,
                mesh.meshes[0].ref_quad,
                storage=mesh.storage,
                inverse_expansion_order=mesh.inverse_expansion_order,
                breaks=removed_breaks(mesh),
            )
        except ValueError as error:
            if "nested breaks are required" not in str(error):
                raise
            raise ValueError(
                "break removal does not keep a nested segment nested: a break the "
                "coarse side keeps sits at an odd rank of the fine side's piece, "
                f"which drops it ({error})"
            ) from None
        return SplineDeRham(coarse, self.degree, self.regularity, self.n_gauss)

    def hierarchy(
        self,
        kind: str,
        weak_form: Any,
        n_levels: int,
        coarse_blocks: str = "galerkin",
        **container_kwargs: Any,
    ) -> Any:
        """A multigrid hierarchy of :meth:`container`, the levels by break removal.

        Args:
            kind: The member.
            weak_form: The weak form.
            n_levels: Number of levels, this sequence the finest.
            coarse_blocks: As ``build_hierarchy_structured``.
            **container_kwargs: Passed to :meth:`container` on every level.

        Returns:
            A ``Hierarchy``, coarse first.
        """
        from scimba_jax.linear_approximation.transfer.hierarchy import (
            build_hierarchy_levels,
        )

        sequences = [self]
        for _ in range(n_levels - 1):
            sequences.insert(0, sequences[0].coarsened())
        return build_hierarchy_levels(
            lambda seq: seq.container(kind, weak_form, **container_kwargs),
            sequences,
            coarse_blocks,
        )

    # -- spaces --

    def c1_extraction(self) -> ExtractionOperator:
        """The scalar H1 space glued C^1 (:func:`spline_c1_extraction`).

        Built on first use, with its report in :attr:`c1_report`.

        Returns:
            The extraction (local H1 coefficients of every patch).
        """
        if self._c1 is None:
            self._c1 = spline_c1_extraction(
                self.block_mesh, self.degree, self.regularity, self.extraction["h1"]
            )
        return self._c1[0]

    @property
    def c1_report(self) -> Any:
        """The :class:`~...continuity.ContinuityReport` of :meth:`c1_extraction`."""
        self.c1_extraction()
        return self._c1[1]

    def spaces(self, kind: str, out_dim: int = 1) -> list:
        """The per-patch variables of a member, built on first use.

        Args:
            kind: The member.
            out_dim: Components of an H1 unknown (a velocity: 2), 1 otherwise.

        Returns:
            One variables object per patch.
        """
        key = (kind, int(out_dim))
        if key not in self._spaces:
            self._spaces[key] = [
                spline_derham_space(
                    mesh, kind, self.degree, self.regularity, out_dim=int(out_dim)
                )
                for mesh in self.block_mesh.meshes
            ]
        return self._spaces[key]

    def h1_counts(self, patch: int) -> tuple[int, int]:
        """H1 functions per axis of a patch.

        Args:
            patch: Patch index.

        Returns:
            ``(n_0, n_1)``.
        """
        factors = member_factors(
            self.block_mesh.meshes[patch], "h1", self.degree, self.regularity
        )
        return tuple(splines.n_functions(k, q) for k, q, _ in factors[0])

    def n_global(self, kind: str) -> int:
        """Global dimension of a member.

        Args:
            kind: The member.

        Returns:
            ``dim V_k``.
        """
        return int(self.extraction[kind].n_global)

    def euler_characteristic(self) -> int:
        """``dim V0 - dim V1 + dim V2`` (the same with H(curl) or H(div))."""
        return self.n_global("h1") - self.n_global("hcurl") + self.n_global("l2")

    def betti_numbers(self, which: str = "hcurl", dense_limit: int = 4000) -> tuple:
        """``(b0, b1, b2)`` from the ranks of the global derivatives (dense, small).

        Args:
            which: The middle space, ``"hcurl"`` or ``"hdiv"``.
            dense_limit: Refuse above this many DOFs.

        Returns:
            The Betti numbers of the discrete complex.

        Raises:
            ValueError: If the spaces are too large for dense ranks.
        """
        d0 = self.derivative[("h1", which)].toarray()
        d1 = self.derivative[(which, "l2")].toarray()
        if max(d0.shape + d1.shape) > dense_limit:
            raise ValueError("betti_numbers is a dense check for small meshes.")
        r0, r1 = np.linalg.matrix_rank(d0), np.linalg.matrix_rank(d1)
        n0, n1, n2 = d0.shape[1], d0.shape[0], d1.shape[0]
        return (n0 - r0, n1 - r1 - r0, n2 - r1)

    def boundary_dofs(self, kind: str) -> np.ndarray:
        """Global DOFs of a member on the physical boundary (essential condition).

        Args:
            kind: The member.

        Returns:
            Sorted global indices.
        """
        return boundary_dofs(
            self.block_mesh, self.extraction[kind], kind, self.degree, self.regularity
        )

    def boundary_lifting(self, kind: str, f: Callable) -> Any:
        """Inhomogeneous essential data of a member, as a lifting.

        The values of the boundary DOFs are those of the commuting projection
        ``Pi_k f``: on the boundary they depend on the trace of ``f`` alone
        (H1 value, H(curl) tangential component, H(div) normal component),
        interpolated or histopolated on the boundary edges. Solve with the
        member's container built with natural conditions
        (``essential=False``) and :func:`~...solvers.shifted.pencil`.

        Args:
            kind: The member (not ``"l2"``).
            f: The field whose trace is imposed (see :meth:`broken_projection`).

        Returns:
            A :class:`~...solvers.shifted.Lifting` on the global DOFs.
        """
        from scimba_jax.linear_approximation.solvers.shifted import Lifting

        held = self.boundary_dofs(kind)
        values = self.projection(kind, f)[held]
        return Lifting(self.n_global(kind), held, values)

    # -- derivatives and projections --

    def _patch_d(self, source: str, target: str) -> sp.csr_matrix:
        from scimba_jax.linear_approximation.basis.derham import (
            spline_derham_incidence,
        )

        blocks = []
        for patch in range(self.block_mesh.macro.n_cells):
            d, _ = spline_derham_incidence(source, target, self.h1_counts(patch))
            if target in ("hdiv", "l2") and source in ("h1", "hcurl"):
                d = d * int(self.orientation[patch])
            blocks.append(d)
        return sp.block_diag(blocks, format="csr")

    def conforming_projection(self, kind: str) -> sp.csr_matrix:
        """``P_k = E_k diag(1/m) E_k^T``, on the patches' concatenated coefficients.

        Idempotent, the identity on conforming fields, the average of the
        copies of an interface coefficient otherwise.

        Args:
            kind: The member.

        Returns:
            ``(n_local, n_local)`` CSR matrix.
        """
        return (self.E[kind] @ self.R_avg[kind]).tocsr()

    def patch_projections(self, patch: int) -> Any:
        """The tensor projections ``Pi_k^pw`` of one patch (knots with caps).

        Args:
            patch: Patch index.

        Returns:
            A :class:`~...spline_patch.SplineDerhamProjections`.
        """
        from scimba_jax.linear_approximation.basis.spline_patch import (
            SplineDerhamProjections,
        )

        factors = member_factors(
            self.block_mesh.meshes[patch], "h1", self.degree, self.regularity
        )
        return SplineDerhamProjections(
            [k for k, _, _ in factors[0]], self.degree, self.n_gauss
        )

    def _pulled_back(self, patch: int, f: Callable, kind: str) -> Callable:
        """The logical form of a physical field on a patch, a function of ``u``."""
        from scimba_jax.mapping.field_mapping import padded_fields

        mapping = padded_fields(self.block_mesh.macro.cell_mapping(patch).as_mapping())

        def pulled(u):
            with scimba.ensure_compile_time_eval():
                x, jac = _map_jets(mapping, scimba.xp.asarray(u))
            x, jac = np.asarray(x)[:, :2], np.asarray(jac)[:, :2, :2]
            values = np.asarray(f(x), dtype=float)
            det = np.linalg.det(jac)
            if kind == "h1":
                return values.reshape(-1)
            if kind == "l2":
                return np.abs(det) * values.reshape(-1)
            if kind == "hcurl":  # covariant: E . dF/du_c
                return np.einsum("nd,ndc->nc", values, jac)
            inverse = np.linalg.inv(jac)  # contravariant: |det J| J^-1 B
            return np.abs(det)[:, None] * np.einsum("ncd,nd->nc", inverse, values)

        return pulled

    def broken_projection(self, kind: str, f: Callable) -> np.ndarray:
        """``Pi_k^pw f``: every patch's tensor projection, concatenated.

        Args:
            kind: The member.
            f: The physical field, vectorised ``(N, 2) -> (N,)`` (H1, L2) or
                ``(N, 2)`` (H(curl), H(div)).

        Returns:
            The patches' coefficients end to end.
        """
        out = []
        for patch in range(self.block_mesh.macro.n_cells):
            proj = self.patch_projections(patch)
            pulled = self._pulled_back(patch, f, kind)
            if kind == "h1":
                out.append(proj.pi0(pulled))
            elif kind == "l2":
                out.append(proj.pi_top(pulled))
            else:
                out.append(proj.pi_vector(pulled, kind))
        return np.concatenate(out)

    def projection(self, kind: str, f: Callable) -> np.ndarray:
        """``Pi_k f = R_avg Pi_k^pw f``: the commuting projection, global coefficients.

        Args:
            kind: The member.
            f: The physical field (see :meth:`broken_projection`).

        Returns:
            ``(n_global,)`` coefficients.
        """
        return self.R_avg[kind] @ self.broken_projection(kind, f)

    def local(self, kind: str, coefficients: np.ndarray) -> list[np.ndarray]:
        """Global coefficients split into the patches' local ones (``E g``).

        Args:
            kind: The member.
            coefficients: ``(n_global,)``.

        Returns:
            One array per patch.
        """
        flat = self.E[kind] @ np.asarray(coefficients)
        sizes = [e.array.shape[0] for e in self.extraction[kind].index]
        return np.split(flat, np.cumsum(sizes)[:-1])

    # -- schemes --

    def container(
        self,
        kind: str,
        weak_form: Any,
        essential: bool = True,
        extraction: Any = None,
        out_dim: int = 1,
        sigma: float | None = None,
        continuity: int = 0,
        **scheme_kwargs: Any,
    ) -> Any:
        """A conforming container of one member: per-patch schemes glued by ``E_k``.

        Args:
            kind: The member.
            weak_form: The weak form (one object, shared by every patch).
            essential: Homogeneous essential condition on the physical
                boundary (H1 value, H(curl) tangential, H(div) normal
                component); L2 has none.
            extraction: Another gluing of the same patch spaces (the broken
                identity of ``solvers/spline_hodge.broken_extraction``);
                ``None``: the conforming ``E_k``.
            out_dim: Components of an H1 unknown (a vector field: 2; the
                velocity block of Stokes), 1 otherwise.
            sigma: H(div) with a viscous vector-element form (the velocity
                block of :func:`saddle_container` with ``kinds=("hdiv",
                "l2")``): the penalty of its tangential terms,
                ``TangentialSIPGFlux`` across the interfaces and
                ``TangentialNitsche`` of zero on the boundary.
            continuity: 1: the scalar H1 space glued C^1 across the segments
                (:meth:`c1_extraction`, plan S4), outside the de Rham
                complex; 0: the member's ``E_k``.
            **scheme_kwargs: Passed to every patch's ``EllipticFEscheme``.

        Returns:
            A ``ConformingBlockStructuredFEscheme`` with ``extraction = E_k``.

        Raises:
            ValueError: If ``continuity`` is not 0 or 1, or 1 with another
                member, another extraction or a vector unknown.
        """
        from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (  # noqa: E501
            ConformingBlockStructuredFEscheme,
        )
        from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
            EllipticFEscheme,
        )
        from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (  # noqa: E501
            stand_in,
        )
        from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
            physical_boundary_sides,
        )

        if continuity not in (0, 1):
            raise ValueError(f"continuity must be 0 or 1, got {continuity!r}.")
        if continuity == 1:
            if kind != "h1" or extraction is not None or int(out_dim) != 1:
                raise ValueError(
                    "continuity=1 is the scalar H1 space glued C^1 (no other "
                    "member, extraction or out_dim)."
                )
            extraction = self.c1_extraction()
        macro = self.block_mesh.macro
        sides = [physical_boundary_sides(macro, q) for q in range(macro.n_cells)]
        every = (
            tuple(sorted({s for per in sides for s in per}))
            if essential and kind != "l2"
            else ()
        )
        traced = any(
            scimba.is_tracing(leaf)
            for leaf in scimba.tree_util.tree_leaves(weak_form)
            if isinstance(leaf, scimba.Array)
        )
        if traced:
            # inside a trace (solve_pure_batch, grad): the plans are prepared on
            # a concrete stand-in of the same structure, then the copy reads
            # the traced model, as the container time loop does
            with scimba.ensure_compile_time_eval():
                template = self.container(
                    kind,
                    stand_in(weak_form),
                    essential,
                    extraction,
                    out_dim,
                    sigma,
                    **scheme_kwargs,
                )
            container = copy.copy(template)
            container.pde = _model(
                weak_form, kind, every, cache=False, out_dim=out_dim, sigma=sigma
            )
            container.flux = _tangential_flux(weak_form, sigma)
            return container
        model = _model(weak_form, kind, every, out_dim=out_dim, sigma=sigma)
        schemes = [
            EllipticFEscheme(
                model,
                space,
                boundary_scale=[1.0 if s in sides[q] else 0.0 for s in every]
                * (1 if sigma is None else 2)
                or None,
                **scheme_kwargs,
            )
            for q, space in enumerate(self.spaces(kind, out_dim))
        ]
        return ConformingBlockStructuredFEscheme(
            self.block_mesh,
            schemes,
            extraction=self.extraction[kind] if extraction is None else extraction,
            flux=_tangential_flux(weak_form, sigma),
        )


def removed_breaks(block_mesh: Any) -> list:
    """Per patch and axis, the breaks with every other one removed.

    Inside each piece between two macro breaks (the segment ends, the
    T-points), the breaks of even rank from the piece's start are kept: the
    two sides of a segment carry the same breaks, so they keep the same ones
    (a piece of an even count of cells reads the same from either end). On a
    nested segment both sides are halved alike: the coarse side's kept
    breaks stay among the fine side's when each break the coarse side keeps
    sits at an even rank of the fine piece (a uniform split of the coarse
    cells, the case of ``[(g_n, g_2n), (g_2n, g_2n), (g_n, g_n)]`` at every
    level); otherwise :meth:`SplineDeRham.coarsened` refuses the coarse mesh.

    Args:
        block_mesh: A segment block mesh.

    Returns:
        ``breaks`` for a ``BlockStructuredMesh`` of the same macro-mesh.

    Raises:
        ValueError: If a piece has an odd number of cells (no break set reads
            the same from both ends of its segment).
    """
    macro = block_mesh.macro
    out = []
    for patch, per_axis in enumerate(block_mesh.breaks):
        axes = []
        for axis, breaks in enumerate(per_axis):
            ends = np.asarray(macro.macro_breaks[patch][axis])
            at = np.flatnonzero(np.min(np.abs(breaks[:, None] - ends), axis=1) < 1e-12)
            if np.any(np.diff(at) % 2):
                raise ValueError(
                    f"patch {patch}, axis {axis}: a piece between macro breaks "
                    f"has an odd number of cells ({np.diff(at)}): break removal "
                    "halves even pieces only."
                )
            keep = np.concatenate([np.arange(a, b, 2) for a, b in zip(at[:-1], at[1:])])
            axes.append(breaks[np.r_[keep, at[-1]]])
        out.append(tuple(axes))
    return out


def _zero_scalar(x: Any, mu: Any = None) -> Any:
    return scimba.xp.zeros_like(x[..., 0:1])


def _zero_field(x: Any, mu: Any = None) -> Any:
    return scimba.xp.zeros(2)


_MODELS: dict = {}


def _model(
    weak_form: Any,
    kind: str,
    sides: tuple,
    cache: bool = True,
    out_dim: int = 1,
    sigma: float | None = None,
) -> Any:
    """One physical model per (weak form, member, sides), shared by every patch."""
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import (
        Dirichlet,
        TangentialNitsche,
    )

    key = (id(weak_form), kind, sides, int(out_dim), sigma)
    held = _MODELS.get(key) if cache else None
    if held is None or held[0] is not weak_form:
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", weak_form)
        scalar = kind in ("h1", "l2") and int(out_dim) == 1
        zero = _zero_scalar if scalar else _zero_field
        for side in sides:
            model.add_boundary_condition(side, Dirichlet(zero))
        for side in sides if sigma is not None else ():
            model.add_boundary_condition(
                f"boundary {side}",
                TangentialNitsche(_zero_field, sigma, weak_form.viscosity, dim=2),
            )
        held = (weak_form, model)
        if cache:
            _MODELS[key] = held
    return held[1]


def _saddle_model(
    weak_form: Any,
    sides: tuple,
    dirichlet: Any,
    cache: bool = True,
    sigma: float | None = None,
) -> Any:
    """One Stokes model per (weak form, datum, sides), the velocity held there."""
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import (
        Dirichlet,
        TangentialNitsche,
    )

    datum = _zero_field if dirichlet is None else dirichlet
    key = ("saddle", id(weak_form), id(datum), sides, sigma)
    held = _MODELS.get(key) if cache else None
    if held is None or held[0] is not weak_form or held[1] is not datum:
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", weak_form)
        held_datum = datum if sigma is None else _zero_field  # u.n = 0
        for side in sides:
            model.add_boundary_condition(f"0/{side}", Dirichlet(held_datum))
        for side in sides if sigma is not None else ():
            model.add_boundary_condition(
                f"0/boundary {side}",
                TangentialNitsche(datum, sigma, weak_form.viscosity, dim=2),
            )
        held = (weak_form, datum, model)
        if cache:
            _MODELS[key] = held
    return held[2]


def _tangential_flux(weak_form: Any, sigma: float | None) -> Any:
    """The interface terms of an H(div) velocity (``None``: an H1 one)."""
    from scimba_jax.linear_approximation.galerkin.dg.flux import TangentialSIPGFlux

    if sigma is None:
        return None
    return TangentialSIPGFlux(sigma, viscosity=weak_form.viscosity)


def _saddle_flux(weak_form: Any, sigma: float | None) -> Any:
    """The interface terms of an H(div) velocity (``None``: an H1 one)."""
    from scimba_jax.linear_approximation.galerkin.dg.flux import PerSpaceFlux

    if sigma is None:
        return None
    return PerSpaceFlux([_tangential_flux(weak_form, sigma), None])


def saddle_container(
    velocity: SplineDeRham,
    pressure: SplineDeRham,
    weak_form: Any,
    dirichlet: Callable | None = None,
    kinds: tuple = ("h1", "h1"),
    sigma: float | None = None,
    **scheme_kwargs: Any,
) -> Any:
    """Stokes on a spline pair, glued: Taylor-Hood or the divergence-conforming pair.

    ``kinds = ("h1", "h1")``: the isogeometric Taylor-Hood pair
    ``(S^{p+1,r})^2 x S^{p,r}`` is ``velocity = SplineDeRham(mesh, p + 1, r)``,
    ``pressure = SplineDeRham(mesh, p, r)`` (Bressan-Sangalli;
    test_spline_interface_check.py for the inf-sup constant), the velocity
    held on the physical boundary. ``kinds = ("hdiv", "l2")``: the de Rham
    pair of one sequence (Evans-Hughes; ``velocity is pressure``, ``r >= 1``,
    ``StokesWeakForm(vector_element=True)``): ``div u_h = 0`` pointwise, the
    normal trace held, the tangential one by Nitsche and glued across the
    interfaces by ``TangentialSIPGFlux``. Each patch is an
    ``EllipticSaddleScheme``, a per-patch ``boundary_scale`` releasing the
    interface sides; the pressure is free (determined up to a constant).

    Args:
        velocity: The velocity's sequence.
        pressure: The pressure's sequence, on the same block mesh.
        weak_form: The two-space form (``StokesWeakForm``), shared by every patch.
        dirichlet: The velocity datum ``x -> (2,)`` (a module-level function:
            it is part of the treedef); ``None``: zero. H(div): the normal
            trace is held at zero (homogeneous only), the datum's tangential
            part is read.
        kinds: The members of the velocity and of the pressure.
        sigma: H(div): the penalty constant, ``10 (p + 1)^2`` by default.
        **scheme_kwargs: Passed to every patch's ``EllipticSaddleScheme``.

    Returns:
        A :class:`~...galerkin.fem.conforming_multi_space_scheme.
        ConformingMultiSpaceFEscheme`.

    Raises:
        ValueError: If the two sequences are on different block meshes, a
            Taylor-Hood pair is not ``(S^{p+1,r})^2 x S^{p,r}``, or an H(div)
            velocity is given a form of one row per component.
    """
    from scimba_jax.linear_approximation.galerkin.fem.conforming_multi_space_scheme import (  # noqa: E501
        ConformingMultiSpaceFEscheme,
    )
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
        EllipticSaddleScheme,
    )
    from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (  # noqa: E501
        stand_in,
    )
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        physical_boundary_sides,
    )

    if velocity.block_mesh is not pressure.block_mesh:
        raise ValueError("the velocity and pressure sequences must share a block mesh.")
    if tuple(kinds) == ("h1", "h1") and (
        velocity.degree != pressure.degree + 1
        or velocity.regularity != pressure.regularity
    ):
        p, r = pressure.degree, pressure.regularity
        raise ValueError(
            f"spline Taylor-Hood pair (S^{{{velocity.degree},{velocity.regularity}}})^2"
            f" x S^{{{p},{r}}} refused: only (S^{{p+1,r}})^2 x S^{{p,r}} (one "
            "degree more, the SAME regularity) is inf-sup stable "
            "(Bressan-Sangalli). The maximal-smoothness pair (S^{p,p-1})^2 x "
            "S^{p-1,p-2} has a corner pressure mode, beta^2 0.14 / 0.07 / 0.03 at "
            f"4 / 8 / 16 cells. Use velocity = SplineDeRham(mesh, {p + 1}, {r})."
        )
    hdiv = kinds[0] == "hdiv"
    if hdiv != bool(getattr(weak_form, "vector_element", False)):
        raise ValueError(
            "an H(div) velocity has one momentum row: StokesWeakForm("
            "vector_element=True), and only it."
        )
    if hdiv and sigma is None:
        sigma = 10.0 * (velocity.degree + 1) ** 2
    macro = velocity.block_mesh.macro
    sides = [physical_boundary_sides(macro, q) for q in range(macro.n_cells)]
    every = tuple(sorted({s for per in sides for s in per}))
    traced = any(
        scimba.is_tracing(leaf)
        for leaf in scimba.tree_util.tree_leaves(weak_form)
        if isinstance(leaf, scimba.Array)
    )
    if traced:
        # inside a trace (solve_pure_batch): the plans and the spaces' topology
        # on a concrete stand-in, then the copy reads the traced model
        with scimba.ensure_compile_time_eval():
            template = saddle_container(
                velocity,
                pressure,
                stand_in(weak_form),
                dirichlet,
                kinds,
                sigma,
                **scheme_kwargs,
            )
        container = copy.copy(template)
        container.pde = _saddle_model(weak_form, every, dirichlet, False, sigma)
        container.flux = _saddle_flux(weak_form, sigma)
        return container
    model = _saddle_model(weak_form, every, dirichlet, sigma=sigma)
    schemes = [
        EllipticSaddleScheme(
            model,
            [u, p],
            boundary_scale=[1.0 if s in sides[q] else 0.0 for s in every]
            * (2 if hdiv else 1),
            **scheme_kwargs,
        )
        for q, (u, p) in enumerate(
            zip(
                velocity.spaces(kinds[0], out_dim=1 if hdiv else 2),
                pressure.spaces(kinds[1]),
            )
        )
    ]
    return ConformingMultiSpaceFEscheme(
        velocity.block_mesh,
        schemes,
        extractions=[velocity.extraction[kinds[0]], pressure.extraction[kinds[1]]],
        flux=_saddle_flux(weak_form, sigma),
    )


# -- 3D: the poloidal sequence times a periodic toroidal complex (plan P7) ------------

#: Each 3D member as ``(poloidal member, toroidal factor)`` blocks, ``"s"`` the
#: periodic B-splines (0-forms in phi) and ``"d"`` the D-splines (1-forms):
#: ``V^k = sum_{i + j = k} V^i_pol x V^j_tor``. Named by the 3D member.
MEMBERS_3D = {
    "h1": (("h1", "s"),),
    "hcurl": (("hcurl", "s"), ("h1", "d")),
    "hdiv": (("hdiv", "d"), ("l2", "s")),
    "l2": (("l2", "d"),),
}
PAIRS_3D = (("h1", "hcurl"), ("hcurl", "hdiv"), ("hdiv", "l2"))


@functools.cache
def _reciprocal(radius: Callable) -> Callable:
    """``x -> 1 / R(x)``, one function per ``R`` (a stable weight)."""

    def weight(x: Any) -> Any:
        return 1.0 / radius(x)

    return weight


class ToroidalSplineDeRham:
    """The 3D sequence: a poloidal :class:`SplineDeRham` times a periodic complex.

    ``V^k = sum_{i+j=k} V^i_pol x V^j_tor`` (:data:`MEMBERS_3D`) on the
    product of the poloidal patches with ``n`` equal cells of the toroidal
    period ``[0, L)`` (``splines.PeriodicSplineComplex1D``, same degree).
    Global DOFs block by block, each ``g_pol * n + j``; local DOFs patch by
    patch, each patch's 3D tensor numbering. ``E_k`` and the left inverses
    are ``kron(E_pol, I)`` per block, ``D_k^pw`` the 3D incidence of each
    patch (toroidal axis periodic), ``D_k = R_{k+1} D_k^pw E_k``, ``Pi_k`` the
    3D tensor projections of each patch averaged by ``R_avg``. The masses are
    Kronecker products of weighted poloidal masses and 1D masses
    (``radius``: the torus ``(R, Z, phi)``, its metric ``diag(1, 1, R^2)``).

    Args:
        poloidal: The 2D sequence.
        n_toroidal: Toroidal cells (``>= p + 1``).
        length: The toroidal period ``L`` (``2 pi / N`` for a section).
        radius: ``x -> (1,)``, the major radius ``R`` at a poloidal point
            (a module-level function: a weight of the masses); ``None``: a
            straight product (``R = 1``, Cartesian ``(x, y, z = phi)``).
        n_gauss: Gauss points per piece of the toroidal histopolation.

    Attributes:
        E: ``{kind: (n_local, n_global)}`` scipy.
        derivative: ``{(source, target): global D}`` scipy.
    """

    def __init__(
        self,
        poloidal: SplineDeRham,
        n_toroidal: int,
        length: float = 2.0 * np.pi,
        radius: Callable | None = None,
        n_gauss: int | None = None,
    ):
        self.poloidal = poloidal
        self.toroidal = splines.PeriodicSplineComplex1D(
            n_toroidal, poloidal.degree, length, n_gauss
        )
        self.radius = radius
        self.n_gauss = n_gauss
        self._masses: dict = {}
        eye = sp.identity(self.toroidal.n, format="csr")
        self.E, self.R, self.R_avg = {}, {}, {}
        for kind, blocks in MEMBERS_3D.items():
            perm = self._patch_major(blocks)

            def kron(table, blocks=blocks):
                return sp.block_diag([sp.kron(table[a], eye) for a, _ in blocks])

            self.E[kind] = kron(poloidal.E).tocsr()[perm]
            self.R[kind] = kron(poloidal.R).tocsc()[:, perm].tocsr()
            self.R_avg[kind] = kron(poloidal.R_avg).tocsc()[:, perm].tocsr()
        self.patch_derivative = {pair: self._patch_d(*pair) for pair in PAIRS_3D}
        self.derivative = {
            (s, t): (self.R[t] @ d @ self.E[s]).tocsr()
            for (s, t), d in self.patch_derivative.items()
        }

    def _patch_major(self, blocks: tuple) -> np.ndarray:
        """Block-by-block local rows of the patch-by-patch local numbering."""
        n, out, offset = self.toroidal.n, [], 0
        starts = []
        for a, _ in blocks:
            sizes = [t.array.shape[0] for t in self.poloidal.extraction[a].index]
            starts.append(offset + n * np.r_[0, np.cumsum(sizes)])
            offset += n * sum(sizes)
        for q in range(self.poloidal.block_mesh.macro.n_cells):
            out += [np.arange(s[q], s[q + 1]) for s in starts]
        return np.concatenate(out)

    def _patch_d(self, source: str, target: str) -> sp.csr_matrix:
        from scimba_jax.linear_approximation.basis.derham import (
            spline_derham_incidence,
        )

        blocks, periodic = [], {2: self.toroidal.incidence}
        for q in range(self.poloidal.block_mesh.macro.n_cells):
            counts = (*self.poloidal.h1_counts(q), self.toroidal.n)
            d, _ = spline_derham_incidence(source, target, counts, periodic)
            if target in ("hdiv", "l2") and source in ("h1", "hcurl"):
                d = d * int(self.poloidal.orientation[q])
            blocks.append(d)
        return sp.block_diag(blocks, format="csr")

    def n_global(self, kind: str) -> int:
        """``dim V^k = sum_blocks dim V^i_pol * n``."""
        return int(self.E[kind].shape[1])

    def betti_numbers(self) -> tuple:
        """``(b0, b1, b2, b3)`` from the ranks of the derivatives (dense, small)."""
        ranks = [np.linalg.matrix_rank(self.derivative[p].toarray()) for p in PAIRS_3D]
        dims = [self.n_global(k) for k in MEMBERS_3D]
        r = [0, *ranks, 0]
        return tuple(dims[k] - r[k] - r[k + 1] for k in range(4))

    def boundary_dofs(self, kind: str) -> np.ndarray:
        """Global DOFs held by an essential condition on the poloidal boundary."""
        n, out, offset = self.toroidal.n, [], 0
        for a, _ in MEMBERS_3D[kind]:
            held = self.poloidal.boundary_dofs(a)
            out.append(offset + (held[:, None] * n + np.arange(n)).reshape(-1))
            offset += self.poloidal.n_global(a) * n
        return np.concatenate(out)

    # -- projections --

    def _pulled_back(self, patch: int, f: Callable, kind: str) -> Callable:
        """The logical form of ``f`` on a patch (torus metric), of ``(u, phi)``."""
        from scimba_jax.mapping.field_mapping import padded_fields

        macro = self.poloidal.block_mesh.macro
        mapping = padded_fields(macro.cell_mapping(patch).as_mapping())

        def pulled(y):
            with scimba.ensure_compile_time_eval():
                x, jac = _map_jets(mapping, scimba.xp.asarray(y[:, :2]))
                big_r = (
                    np.ones(len(y))
                    if self.radius is None
                    else np.asarray(scimba.vmap(self.radius)(x[:, :2]))[:, 0]
                )
            x, jac = np.asarray(x)[:, :2], np.asarray(jac)[:, :2, :2]
            values = np.asarray(f(np.c_[x, y[:, 2]]), dtype=float)
            det = np.abs(np.linalg.det(jac))
            if kind == "h1":
                return values.reshape(-1)
            if kind == "l2":
                return big_r * det * values.reshape(-1)
            if kind == "hcurl":  # (J^T E_pol, R E_phi)
                pol = np.einsum("nd,ndc->nc", values[:, :2], jac)
                return np.c_[pol, big_r * values[:, 2]]
            pol = np.einsum("ncd,nd->nc", np.linalg.inv(jac), values[:, :2])
            return np.c_[(det * big_r)[:, None] * pol, det * values[:, 2]]

        return pulled

    def broken_projection(self, kind: str, f: Callable) -> np.ndarray:
        """``Pi_k^pw f``: each patch's 3D tensor projection, concatenated.

        Args:
            kind: The 3D member.
            f: ``(N, 3) -> (N,)`` or ``(N, 3)``: physical ``(x, y, phi)``, the
                vector components on ``(e_x, e_y, e_phi)`` (orthonormal).

        Returns:
            The local coefficients.
        """
        from scimba_jax.linear_approximation.basis.spline_patch import (
            SplineDerhamProjections,
        )

        out = []
        for q in range(self.poloidal.block_mesh.macro.n_cells):
            axes = self.poloidal.patch_projections(q).axes + [self.toroidal]
            proj = SplineDerhamProjections(axes, self.poloidal.degree)
            pulled = self._pulled_back(q, f, kind)
            if kind in ("h1", "l2"):
                out.append(proj.pi0(pulled) if kind == "h1" else proj.pi_top(pulled))
            else:
                out.append(proj.pi_vector(pulled, kind))
        return np.concatenate(out)

    def projection(self, kind: str, f: Callable) -> np.ndarray:
        """``Pi_k f = R_avg Pi_k^pw f`` (global coefficients)."""
        return self.R_avg[kind] @ self.broken_projection(kind, f)

    # -- masses and Hodge-Laplacians --

    def mass(self, kind: str) -> sp.csr_matrix:
        """``M_k``: per block ``M_pol[w] x M_tor`` (``w = R`` on S, ``1/R`` on D)."""
        from scimba_jax.linear_approximation.solvers.spline_hodge import spline_mass

        if kind not in self._masses:
            blocks = []
            for a, factor in MEMBERS_3D[kind]:
                weight = self.radius
                if weight is not None and factor == "d":
                    weight = _reciprocal(weight)
                m = _sparse(spline_mass(self.poloidal, a, weight))
                t = self.toroidal.mass0 if factor == "s" else self.toroidal.mass1
                blocks.append(sp.kron(m, sp.csr_matrix(t)))
            self._masses[kind] = sp.block_diag(blocks, format="csr")
        return self._masses[kind]

    def hodge_laplacian(self, kind: str, alpha: float = 1.0, tau: float = 0.0) -> Any:
        """``alpha D_k^T M_{k+1} D_k + tau M_k`` (scipy).

        Args:
            kind: ``"h1"``, ``"hcurl"`` or ``"hdiv"``.
            alpha: Coefficient of the derivative term.
            tau: Coefficient of the mass term.

        Returns:
            The sparse matrix.
        """
        target = dict(PAIRS_3D)[kind]
        d = self.derivative[(kind, target)]
        return (alpha * (d.T @ self.mass(target) @ d) + tau * self.mass(kind)).tocsr()


def _sparse(container: Any) -> sp.csr_matrix:
    """The assembled operator of a linear container (its element blocks)."""
    n = int(container.n_dofs)
    blocks = type(container).element_matrices(container, scimba.xp.zeros(n))
    v, r, c = type(container).coo_from_blocks(container, blocks)
    return sp.csr_matrix((np.asarray(v), (np.asarray(r), np.asarray(c))), (n, n))
