"""Analysis-suitable G^1 multi-patch geometry (2D, ``numpy`` set-up code).

A planar multi-patch geometry is analysis-suitable G^1 (Collin, Sangalli and
Takacs, 2016) when, along every interface between patches ``a`` and ``b``
parametrised by ``t`` in ``[0, 1]``, there are linear functions ``alpha_a``,
``alpha_b``, ``beta_a``, ``beta_b`` such that the transversal vector

    d(t) = (d_n F_a - beta_a d_t F) / alpha_a = (d_n F_b - beta_b d_t F) / alpha_b

is the same from both sides (``d_n`` a side's reference normal derivative,
``d_t F`` the common tangent). On such a geometry the ``C^1`` isogeometric
spaces of regularity ``r <= p - 2`` have their full approximation power;
elsewhere they lock (the classes of
:func:`~scimba_jax.linear_approximation.basis.continuity.interface_gluing`).
The constant-ratio gluing of :func:`~scimba_jax.mapping.bspline_gluing.glue_g1`
cannot exist at an extraordinary vertex (valence other than 4).

:func:`make_analysis_suitable` moves the control points of the patches
around extraordinary vertices (the patches at each vertex and ``ring``
layers of their neighbours) to the closest analysis-suitable geometry: the
gluing data and the coefficients are the unknowns of a Gauss-Newton SQP,
the distance an ``L^2`` norm of the displacement (plus a small bending
term), the constraints the identity above at enough points per span to be
exact, ``C^0`` across the moved interfaces, the boundary traces fixed and
the sides next to the patches that do not move frozen to first order (their
interfaces keep their gluing data). Kapl, Sangalli and Takacs (CAD 2018)
solve the same kind of problem with the gluing data fixed beforehand.

:func:`polynomial_image` is the exact alternative when the geometry can be
written ``P o G`` with ``G`` analysis-suitable (bilinear patches) and ``P``
a polynomial map: the gluing data of ``G`` serve ``P o G`` unchanged.
:func:`field_patches` turns the patches of a macro-mesh into B-spline
fields (the input the construction needs), :func:`analysis_suitable_defect`
and :func:`scaled_jacobian` measure a geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace
from scimba_jax.splines import gauss_on_breaks

__all__ = [
    "AnalysisSuitableReport",
    "analysis_suitable_defect",
    "field_patches",
    "make_analysis_suitable",
    "polynomial_image",
    "scaled_jacobian",
]


# ── Small helpers ─────────────────────────────────────────────────────────


@scimba.jit
def _images(mapping: Any, y: Any) -> Any:
    """``mapping.forward`` on a batch of reference points, compiled."""
    return scimba.vmap(mapping.forward)(y)


def _side_points(side: tuple, s: np.ndarray) -> np.ndarray:
    """Reference points ``(m, 2)`` of a side ``(axis, is_max)`` at parameters ``s``."""
    axis, is_max = side
    y = np.zeros((s.size, 2))
    y[:, axis] = float(is_max)
    y[:, 1 - axis] = s
    return y


def _unit(axis: int) -> tuple:
    return (1, 0) if axis == 0 else (0, 1)


def _faces(macro: Any) -> tuple:
    """``(interfaces, boundary)`` as ``(p, side_p, q, side_q)`` / ``(p, side)``."""
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        macro_face_side,
    )

    interfaces = [
        (int(p), macro_face_side(2, int(e)), int(q), macro_face_side(2, int(f)))
        for p, e, q, f in np.asarray(macro.interface_faces)
    ]
    boundary = [
        (int(p), macro_face_side(2, int(e)))
        for p, e in np.asarray(macro.boundary_faces)
    ]
    return interfaces, boundary


def _corner_nodes(macro: Any, patch: int) -> set:
    order = int(macro.order)
    cell = np.asarray(macro.cells)[patch]
    corners = [0, order, order * (order + 1), (order + 1) ** 2 - 1]
    return {int(cell[c]) for c in corners}


# ── Conversion and the polynomial-image construction ──────────────────────


def _bezier_space(degree: int) -> FieldSpace:
    knots = np.concatenate([np.zeros(degree + 1), np.ones(degree + 1)])
    return FieldSpace("bspline", (degree, degree), (knots, knots))


def field_patches(
    macro: Any,
    degree: int = 3,
    transform: Callable | None = None,
    patches: Iterable[int] | None = None,
    tol: float = 1e-11,
) -> Any:
    """The macro-mesh with patches made single Bezier B-spline fields.

    Each patch map (composed with ``transform`` if given) is interpolated at
    the Greville points of a degree-``degree`` Bezier patch, and the
    interpolant is checked at other points: the conversion is exact or
    refused.

    Args:
        macro: A 2D ``MacroMesh``.
        degree: The degree of the fields in both directions.
        transform: A map ``(m, 2) -> (m, 2)`` (numpy) applied after the patch
            maps, or None.
        patches: The patches converted (all by default); the others are
            kept as they are, which needs ``transform`` None.
        tol: Largest misfit at the check points, relative to the domain size.

    Returns:
        The new ``MacroMesh`` (nodes mapped by ``transform``).

    Raises:
        ValueError: If a patch is not representable to ``tol``, or if a
            ``transform`` is given with patches left unconverted.
    """
    from scimba_jax.mapping.macro_mesh import MacroMesh

    chosen = range(macro.n_cells) if patches is None else sorted(set(patches))
    if transform is not None and len(chosen) != macro.n_cells:
        raise ValueError("a transform applies to every patch.")
    space = _bezier_space(degree)
    y = space.interpolation_points()
    basis = space.basis_matrix(y)
    rng = np.random.default_rng(0)
    check = np.vstack([rng.random((40, 2)), [[0.5, 0.5], [0.13, 0.91]]])
    b_check = space.basis_matrix(check)
    size = float(np.ptp(np.asarray(macro.nodes), axis=0).max()) or 1.0
    maps = list(macro.mappings)
    kinds = list(macro.cell_types)
    for p in chosen:
        both = np.asarray(_images(maps[p], scimba.xp.asarray(np.vstack([y, check]))))
        if transform is not None:
            both = np.asarray(transform(both), dtype=float)
        values, target = both[: y.shape[0]], both[y.shape[0] :]
        coefficients = np.linalg.solve(basis, values)
        misfit = float(np.abs(b_check @ coefficients - target).max())
        if misfit > tol * size:
            raise ValueError(
                f"patch {p} is not a degree-{degree} polynomial map: misfit "
                f"{misfit:.2e} at the check points."
            )
        maps[p] = FieldPatchMapping(space, coefficients)
        kinds[p] = "bspline"
    nodes = np.asarray(macro.nodes, dtype=float)
    if transform is not None:
        nodes = np.asarray(transform(nodes), dtype=float)
    return MacroMesh(nodes, np.asarray(macro.cells), macro.order, maps, kinds)


def polynomial_image(macro: Any, transform: Callable, degree: int = 3) -> Any:
    """``P o G``: the image of a multi-patch geometry by a polynomial map ``P``.

    Exact analysis-suitable construction: if ``G`` is analysis-suitable
    (bilinear patches, for instance) its gluing data serve ``P o G``
    unchanged (``d_n (P o G) = DP d_n G``, the same linear identity times
    ``DP``). With bilinear patches and ``P`` of total degree at most
    ``degree``, the patches are exactly of degree ``degree``.

    Args:
        macro: The macro-mesh of ``G``.
        transform: ``P``, a numpy map ``(m, 2) -> (m, 2)``.
        degree: The degree of the patches of ``P o G``.

    Returns:
        The new ``MacroMesh`` (single Bezier B-spline patches);
        :func:`field_patches` raises ``ValueError`` if ``P o G`` is not of
        degree ``degree`` on some patch.
    """
    return field_patches(macro, degree, transform)


# ── Measures ──────────────────────────────────────────────────────────────


def _patch_space(mapping: Any, patch: int) -> tuple:
    if not isinstance(mapping, FieldPatchMapping) or mapping.space.dim != 2:
        raise ValueError(
            f"patch {patch} is not a 2D FieldPatchMapping: convert it first "
            "(field_patches)."
        )
    return mapping.space, np.asarray(mapping.coefficients).reshape(-1, 2)


def scaled_jacobian(
    macro: Any, patches: Iterable[int] | None = None, n: int = 4
) -> float:
    """Smallest scaled Jacobian ``det J / (|J_0| |J_1|)`` over the patches.

    Sampled at ``n`` Gauss points per span and direction and at the span
    corners.

    Args:
        macro: A macro-mesh of 2D field patches.
        patches: The patches measured (all by default).
        n: Gauss points per span.

    Returns:
        The minimum (1 for a rectangle, below 0 for a fold).
    """
    chosen = range(macro.n_cells) if patches is None else patches
    out = np.inf
    for p in chosen:
        space, c = _patch_space(macro.mappings[p], p)
        per_dir = []
        for axis in range(2):
            b = space.breaks(axis)
            s, _ = gauss_on_breaks(b, n)
            per_dir.append(np.concatenate([s, b]))
        grid = np.meshgrid(*per_dir, indexing="ij")
        y = np.stack([g.reshape(-1) for g in grid], 1)
        j0 = space.basis_matrix(y, (1, 0)) @ c
        j1 = space.basis_matrix(y, (0, 1)) @ c
        det = j0[:, 0] * j1[:, 1] - j0[:, 1] * j1[:, 0]
        norm = np.linalg.norm(j0, axis=1) * np.linalg.norm(j1, axis=1)
        out = min(out, float(np.min(det / np.maximum(norm, 1e-300))))
    return out


# ── The interface model ───────────────────────────────────────────────────


@dataclass
class _Interface:
    """One interface between two field patches, sampled exactly."""

    a: int
    side_a: tuple
    b: int
    side_b: tuple
    t: np.ndarray  # samples of a's tangential parameter
    y_a: np.ndarray
    y_b: np.ndarray
    # Basis matrices at the samples: values, normal and tangential derivatives.
    v_a: np.ndarray
    n_a: np.ndarray
    tan: np.ndarray
    v_b: np.ndarray
    n_b: np.ndarray


def _interface(macro: Any, a: int, side_a: tuple, b: int, side_b: tuple) -> _Interface:
    space_a, c_a = _patch_space(macro.mappings[a], a)
    space_b, c_b = _patch_space(macro.mappings[b], b)
    ta, tb = 1 - side_a[0], 1 - side_b[0]
    ends = np.array([0.0, 1.0])
    pa = space_a.basis_matrix(_side_points(side_a, ends)) @ c_a
    pb = space_b.basis_matrix(_side_points(side_b, ends)) @ c_b
    scale = float(np.abs(pa[1] - pa[0]).max()) or 1.0
    reversed_ = np.abs(pa - pb).max() > np.abs(pa - pb[::-1]).max()
    if np.abs(pa - (pb[::-1] if reversed_ else pb)).max() > 1e-8 * scale:
        raise ValueError(f"the sides of patches {a} and {b} do not share their ends.")
    breaks_b = space_b.breaks(tb)
    breaks = np.unique(
        np.concatenate([space_a.breaks(ta), 1.0 - breaks_b if reversed_ else breaks_b])
    )
    # The identity is of degree p_t + 1 per span: p_t + 2 points make it exact.
    degree = max(space_a.polynomial_degree(ta), space_b.polynomial_degree(tb))
    t, _ = gauss_on_breaks(breaks, degree + 2)
    y_a = _side_points(side_a, t)
    y_b = _side_points(side_b, 1.0 - t if reversed_ else t)
    return _Interface(
        a,
        side_a,
        b,
        side_b,
        t,
        y_a,
        y_b,
        space_a.basis_matrix(y_a),
        space_a.basis_matrix(y_a, _unit(side_a[0])),
        space_a.basis_matrix(y_a, _unit(ta)),
        space_b.basis_matrix(y_b),
        space_b.basis_matrix(y_b, _unit(side_b[0])),
    )


# Gluing data per interface, g = (d, p0, p1, b0, b1, b2, f, q0, q1) with
# s = t - 1/2: alpha_a = 1 + d s, alpha_b = p0 + p1 s, beta = b0 + b1 s +
# b2 s^2, and the identity alpha_a N_b - alpha_b N_a - beta T = 0 (N the
# sides' normal derivatives, T the tangent), bilinear in (coefficients, g).
# beta must be alpha_a beta_b - alpha_b beta_a with beta_a = f s, beta_b =
# q0 + q1 s linear (Collin, Sangalli and Takacs): three more equations,
# bilinear in g. Without them a near-trivial interface (alpha_b nearly
# proportional to alpha_a) took a quadratic beta that is not of that form:
# measured, constraints at 1e-13 and the definition's defect at 4e-7.
# alpha_a's mean and beta_a's mean fix the two gauge freedoms.
_N_GLUING = 9
_N_IDENTITY = 6  # the unknowns that enter the identity


def _factors(t: np.ndarray) -> list:
    """Per unknown of ``g``: which derivative it multiplies and the factor."""
    s = t - 0.5
    return [
        ("n_b", s),
        ("n_a", -np.ones_like(s)),
        ("n_a", -s),
        ("tan", -np.ones_like(s)),
        ("tan", -s),
        ("tan", -s * s),
    ]


def _face_blocks(face: _Interface, layout: Any) -> tuple:
    """``C_0``, ``[C_j]``: ``r = (C_0 + sum_j g_j C_j) x``, rows coordinate-major."""
    patch = {"n_a": face.a, "tan": face.a, "n_b": face.b}
    basis = {"n_a": face.n_a, "tan": face.tan, "n_b": face.n_b}
    c0 = layout.rows(face.b, face.n_b)
    blocks = [
        layout.rows(patch[key], basis[key] * factor[:, None])
        for key, factor in _factors(face.t)
    ]
    return c0, blocks


def _local_blocks(face: _Interface) -> tuple:
    """The blocks of :func:`_face_blocks` on the two patches alone."""
    layout = _Layout({0: face.n_a.shape[1], 1: face.n_b.shape[1]})
    local = _Interface(
        0,
        face.side_a,
        1,
        face.side_b,
        face.t,
        face.y_a,
        face.y_b,
        face.v_a,
        face.n_a,
        face.tan,
        face.v_b,
        face.n_b,
    )
    return layout, _face_blocks(local, layout)


def _fit_gluing(c0: np.ndarray, blocks: list, x: np.ndarray) -> np.ndarray:
    """The ``g`` of least residual for given coefficients (linear least squares).

    The identity's unknowns first, then ``beta_a``, ``beta_b`` from ``beta``.
    """
    design = np.stack([b @ x for b in blocks], 1)
    d, p0, p1, b0, b1, b2 = np.linalg.lstsq(design, -c0 @ x, rcond=None)[0]
    q1, f = np.linalg.lstsq(
        np.array([[1.0, -p0], [d, -p1]]), np.array([b1 - d * b0, b2]), rcond=None
    )[0]
    return np.array([d, p0, p1, b0, b1, b2, f, b0, q1])


def _split_beta(g: np.ndarray) -> tuple:
    """Residual and Jacobian ``(3, 9)`` of the splitting of ``beta``."""
    d, p0, p1, b0, b1, b2, f, q0, q1 = g
    res = np.array([q0 - b0, q1 + d * q0 - p0 * f - b1, d * q1 - p1 * f - b2])
    jac = np.zeros((3, _N_GLUING))
    jac[0, [7, 3]] = 1.0, -1.0
    jac[1, [8, 0, 7, 1, 6, 4]] = 1.0, q0, d, -f, -p0, -1.0
    jac[2, [0, 8, 2, 6, 5]] = q1, d, -f, -p1, -1.0
    return res, jac


# Pairs (i, j, value) of the second derivatives of the three equations above.
_SPLIT_HESSIAN = (
    ((1, 0, 7, 1.0), (1, 1, 6, -1.0)),
    ((2, 0, 8, 1.0), (2, 2, 6, -1.0)),
)


def _determinant_start(
    face: _Interface, x_a: np.ndarray, x_b: np.ndarray
) -> np.ndarray:
    """Gluing data from the geometry: ``alpha`` interpolating ``det[N, T]``.

    Args:
        face: The interface.
        x_a: Side ``a``'s coefficients ``(n_a, 2)``.
        x_b: Side ``b``'s coefficients ``(n_b, 2)``.

    ``alpha_a``, ``alpha_b`` the linear interpolants of the two sides'
    ``det[N, T]`` at the interface's ends (scaled by ``alpha_a``'s mean,
    the classical choice of Kapl, Sangalli and Takacs: never zero on a
    regular geometry), then ``beta_a``, ``beta_b`` by linear least squares
    (the identity is linear in them for given ``alpha``).

    Returns:
        ``(6,)``: ``d, f, p0, p1, q0, q1`` (see :func:`_definition_fit`).
    """
    ends = np.array([0, -1])
    big_a, big_b, tan = face.n_a @ x_a, face.n_b @ x_b, face.tan @ x_a
    det_a = (big_a[:, 0] * tan[:, 1] - big_a[:, 1] * tan[:, 0])[ends]
    det_b = (big_b[:, 0] * tan[:, 1] - big_b[:, 1] * tan[:, 0])[ends]
    t0, t1 = face.t[ends]
    mean = 0.5 * (det_a[0] + det_a[1])
    slope_a = (det_a[1] - det_a[0]) / (t1 - t0) / mean
    slope_b = (det_b[1] - det_b[0]) / (t1 - t0) / mean
    s = face.t - 0.5
    al_a = 1.0 + slope_a * s
    al_b = (det_b[0] + (det_b[1] - det_b[0]) * (face.t - t0) / (t1 - t0)) / mean
    # r = al_a N_b - al_b N_a - (al_a (q0 + q1 s) - al_b f s) T
    rhs = (al_a[:, None] * big_b - al_b[:, None] * big_a).T.reshape(-1)
    cols = [al_b * s, -al_a, -al_a * s]
    design = np.stack([(c[:, None] * tan).T.reshape(-1) for c in cols], 1)
    f, q0, q1 = np.linalg.lstsq(design, -rhs, rcond=None)[0]
    p1 = slope_b
    p0 = float(np.mean(al_b - p1 * s))
    return np.array([slope_a, f, p0, p1, q0, q1])


def _to_unknowns(v: np.ndarray) -> np.ndarray:
    """``(d, f, p0, p1, q0, q1)`` to the nine unknowns of :data:`_N_GLUING`."""
    d, f, p0, p1, q0, q1 = v
    return np.array([d, p0, p1, q0, q1 + d * q0 - p0 * f, d * q1 - p1 * f, f, q0, q1])


def _definition_fit(face: _Interface, x_a: np.ndarray, x_b: np.ndarray) -> tuple:
    """The gluing data closest to analysis-suitable, on the definition itself.

    Args:
        face: The interface.
        x_a: Side ``a``'s coefficients ``(n_a, 2)``.
        x_b: Side ``b``'s coefficients ``(n_b, 2)``.

    ``min |alpha_a (N_b - beta_b T) - alpha_b (N_a - beta_a T)|`` over linear
    ``alpha_a = 1 + d s``, ``alpha_b = p0 + p1 s``, ``beta_a = f s``,
    ``beta_b = q0 + q1 s`` (nonlinear least squares), from two starts: the
    bilinear fit and the pointwise ``G^1`` ratios (``N_b = lam N_a + mu T``)
    made linear. The bilinear fit alone is ill-conditioned on a nearly
    trivial interface (``alpha_b`` nearly proportional to ``alpha_a``).

    Returns:
        ``(g, residual)``: ``g`` the nine unknowns of :data:`_N_GLUING`,
        ``residual`` the largest relative misfit.
    """
    from scipy.optimize import least_squares

    big_a, big_b, tan = face.n_a @ x_a, face.n_b @ x_b, face.tan @ x_a
    s = (face.t - 0.5)[:, None]

    def fun(v):
        d, f, p0, p1, q0, q1 = v
        r = (1 + d * s) * (big_b - (q0 + q1 * s) * tan) - (p0 + p1 * s) * (
            big_a - f * s * tan
        )
        return r.reshape(-1)

    layout, (c0, blocks) = _local_blocks(face)
    d, p0, p1, _, _, _, f, q0, q1 = _fit_gluing(
        c0, blocks, layout.pack({0: x_a, 1: x_b})
    )
    lam, mu = np.linalg.solve(np.stack([big_a, tan], 2), big_b[:, :, None])[:, :, 0].T
    l1, l0 = np.polyfit(s[:, 0], lam, 1)
    m1, m0 = np.polyfit(s[:, 0], mu, 1)
    best = None
    starts = (
        _determinant_start(face, x_a, x_b),
        np.array([d, f, p0, p1, q0, q1]),
        np.array([0, 0, l0, l1, m0, m1]),
    )
    for start in starts:
        if not np.all(np.isfinite(start)):
            continue
        fit = least_squares(fun, start, xtol=1e-15, ftol=1e-15, gtol=1e-15)
        cost = float(np.abs(fun(fit.x)).max())
        if best is None or cost < best[1]:
            best = (fit.x, cost)
    return _to_unknowns(best[0]), best[1] / float(np.abs(big_a).max())


def _defect_of(face: _Interface, x_a: np.ndarray, x_b: np.ndarray) -> float:
    """The analysis-suitable residual on its definition, relative to ``|N_a|``."""
    return _definition_fit(face, x_a, x_b)[1]


def analysis_suitable_defect(
    macro: Any, interfaces: Iterable[tuple] | None = None
) -> np.ndarray:
    """Per interface, the residual of the best analysis-suitable gluing data.

    ``max |alpha_a (N_b - beta_b T) - alpha_b (N_a - beta_a T)|`` over exact
    sample points (``N`` the sides' normal derivatives, ``T`` the tangent),
    relative to ``max |N_a|``, minimised over linear gluing data
    (``alpha_a`` of mean 1): about the rounding error on an
    analysis-suitable interface.

    Args:
        macro: A macro-mesh of 2D field patches.
        interfaces: ``(patch_a, side_a, patch_b, side_b)`` (all interfaces of
            the macro-mesh by default).

    Returns:
        ``(n_interfaces,)``.
    """
    faces = _faces(macro)[0] if interfaces is None else list(interfaces)
    out = []
    for a, sa, b, sb in faces:
        face = _interface(macro, a, sa, b, sb)
        x_a = np.asarray(macro.mappings[a].coefficients).reshape(-1, 2)
        x_b = np.asarray(macro.mappings[b].coefficients).reshape(-1, 2)
        out.append(_defect_of(face, x_a, x_b))
    return np.asarray(out)


# ── The construction ──────────────────────────────────────────────────────


@dataclass
class AnalysisSuitableReport:
    """What :func:`make_analysis_suitable` did and how good the result is.

    Attributes:
        status: ``"converged"``, ``"infeasible"`` (the linearised constraints
            have no solution: more freedom is needed, a larger ``ring`` or
            fewer fixed sides), ``"stalled"`` (analysis-suitable, no decrease
            of the distance along the SQP step), ``"feasible"``
            (analysis-suitable, the distance not settled within
            ``max_iter``) or ``"max_iter"`` (not analysis-suitable). When
            not analysis-suitable, the geometry returned is the input.
        iterations: Iterations of both phases.
        defect_before: Largest :func:`analysis_suitable_defect` of the
            interfaces among the moved patches, before.
        defect: The same after (rounding level when converged).
        deviation: Largest displacement of the moved patches (sampled),
            relative to the size of the region moved.
        deviation_rms: Its root mean square (``L^2`` norm over the reference
            squares).
        side_deviation: ``{(patch, side): largest displacement}`` of the
            soft sides, relative as ``deviation``.
        min_scaled_jacobian_before: Smallest :func:`scaled_jacobian` of the
            moved patches, before.
        min_scaled_jacobian: The same after.
        vertices: The macro nodes treated.
        patches: The patches moved.
        interfaces: ``(patch_a, side_a, patch_b, side_b)`` constrained.
        gluing: ``(n_interfaces, 3, 2)``: ``alpha_a``, ``alpha_b`` and
            ``beta = alpha_a beta_b - alpha_b beta_a`` at ``t = 0`` and
            ``t = 1`` (side ``a``'s tangential parameter, the scale of the
            scaled rows).
        n_unknowns: Coefficient and gluing unknowns.
        n_constraints: Constraint rows (with the redundant ones).
        constraint_residual: Largest scaled residual of the constraints.
        optimality: The reduced gradient of the objective relative to its
            gradient (first-order optimality of the closest geometry).
    """

    status: str
    iterations: int
    defect_before: float
    defect: float
    deviation: float
    deviation_rms: float
    side_deviation: dict = field(default_factory=dict)
    min_scaled_jacobian_before: float = np.nan
    min_scaled_jacobian: float = np.nan
    vertices: tuple = ()
    patches: tuple = ()
    interfaces: tuple = ()
    gluing: np.ndarray | None = field(default=None, repr=False)
    n_unknowns: int = 0
    n_constraints: int = 0
    constraint_residual: float = np.inf
    optimality: float = np.nan


def _moved_patches(macro: Any, vertices: Sequence[int], ring: int) -> list:
    corner_sets = [_corner_nodes(macro, p) for p in range(macro.n_cells)]
    free = {p for p, c in enumerate(corner_sets) if c & set(vertices)}
    for _ in range(int(ring)):
        nodes = set().union(*(corner_sets[p] for p in free))
        free |= {p for p, c in enumerate(corner_sets) if c & nodes}
    return sorted(free)


def _patch_metric(space: FieldSpace, bending: float, n: int) -> np.ndarray:
    """``int |u|^2 + bending int |D^2 u|^2`` on the reference square, ``(n_c, n_c)``."""
    per_dir = [gauss_on_breaks(space.breaks(axis), n) for axis in range(2)]
    grid = np.meshgrid(per_dir[0][0], per_dir[1][0], indexing="ij")
    weights = np.outer(per_dir[0][1], per_dir[1][1]).reshape(-1)
    y = np.stack([g.reshape(-1) for g in grid], 1)
    out = 0.0
    for alpha, w in (
        ((0, 0), 1.0),
        ((2, 0), bending),
        ((1, 1), 2 * bending),
        ((0, 2), bending),
    ):
        if w == 0.0:
            continue
        b = space.basis_matrix(y, alpha)
        out = out + w * (b.T * weights) @ b
    return out


def _side_metric(space: FieldSpace, side: tuple, n: int) -> np.ndarray:
    s, w = gauss_on_breaks(space.breaks(1 - side[0]), n)
    b = space.basis_matrix(_side_points(side, s))
    return (b.T * w) @ b


class _Layout:
    """Flat unknowns: patch ``p``'s coordinate ``k`` at ``offset[p] + k n_p``."""

    def __init__(self, sizes: dict):
        self.patches = sorted(sizes)
        self.size = dict(sizes)
        self.offset, total = {}, 0
        for p in self.patches:
            self.offset[p] = total
            total += 2 * sizes[p]
        self.n = total

    def rows(self, patch: int, basis: np.ndarray, sign: float = 1.0) -> np.ndarray:
        """``(2 m, n)``: the rows of ``basis @ x_patch`` (coordinate-major)."""
        m, n_c = basis.shape
        out = np.zeros((2 * m, self.n))
        o = self.offset[patch]
        out[:m, o : o + n_c] = sign * basis
        out[m:, o + n_c : o + 2 * n_c] = sign * basis
        return out

    def split(self, x: np.ndarray, patch: int) -> np.ndarray:
        o, n_c = self.offset[patch], self.size[patch]
        return np.stack([x[o : o + n_c], x[o + n_c : o + 2 * n_c]], 1)

    def pack(self, coefficients: dict) -> np.ndarray:
        x = np.zeros(self.n)
        for p in self.patches:
            o, n_c = self.offset[p], self.size[p]
            x[o : o + n_c] = coefficients[p][:, 0]
            x[o + n_c : o + 2 * n_c] = coefficients[p][:, 1]
        return x


def make_analysis_suitable(
    macro: Any,
    vertices: Sequence[int] | None = None,
    ring: int = 1,
    fixed_sides: Iterable[tuple] = (),
    soft_sides: Iterable[tuple] = (),
    soft_weight: float = 1e4,
    free_boundary: bool = False,
    bending: float = 1e-2,
    split_weight: Any = (1e-8, 1e-2),
    tol: float = 1e-12,
    max_iter: int = 60,
    verbose: bool = False,
) -> tuple:
    """The closest analysis-suitable G^1 geometry around extraordinary vertices.

    Moves the coefficients of the patches at each vertex and of ``ring``
    layers of neighbours (patches sharing a corner). Unknowns: those
    coefficients and linear gluing data per interface between two moved
    patches. Constraints, all exact: the analysis-suitable identity on those
    interfaces, ``C^0`` across them, the physical boundary traces fixed
    (unless ``free_boundary``), and on a side shared with a patch that does
    not move, the trace and the normal derivative fixed (that interface keeps
    its gluing data). Objective: ``sum_p int |dF|^2 + bending int |D^2 dF|^2``
    over the reference squares (``dF`` the displacement), plus
    ``soft_weight int |dF|^2`` on each soft side (curves to keep as far as
    possible, flux surfaces for instance; their displacement is reported).

    Solved in two phases: Gauss-Newton on the constraints from the input
    (each step of least metric norm, backtracking on ``|c|^2``) to a nearby
    feasible geometry, then SQP with the exact Hessian of the Lagrangian
    (the constraints are bilinear) to the closest one. Null-space steps with
    a rank-revealing SVD (the sampled rows are redundant on purpose).

    Args:
        macro: A 2D ``MacroMesh`` whose moved patches are
            :class:`~scimba_jax.mapping.field_mapping.FieldPatchMapping` s
            (:func:`field_patches` converts).
        vertices: Macro nodes to treat (the extraordinary interior vertices
            by default).
        ring: Layers of neighbouring patches moved too.
        fixed_sides: ``(patch, (axis, is_max))`` sides whose trace is kept
            exactly (curves to preserve: flux surfaces), besides the
            physical boundary.
        soft_sides: Sides kept by a penalty instead.
        soft_weight: The penalty's weight, relative to the patch norm.
        free_boundary: Let the physical boundary traces move (penalised as
            soft sides) instead of fixing them.
        bending: Weight of the bending term (reference units).
        split_weight: Weight(s) of the steps of ``beta_a``, ``beta_b`` in the
            restoration's metric, relative to the coefficients' mean weight;
            with several, the problem is solved for each and the closest
            geometry kept.
        tol: Target of the scaled constraint residual.
        max_iter: Iterations at most, per phase.
        verbose: Print the residuals at each iteration.

    Returns:
        ``(macro_mesh, report)``: the new ``MacroMesh`` (same topology, the
        moved patches replaced, nodes updated) and an
        :class:`AnalysisSuitableReport`.

    Raises:
        ValueError: If there is no vertex to treat, or a moved patch is not a
            2D field patch.
    """
    from scimba_jax.linear_approximation.basis.singular_points import (
        block_singular_points,
    )

    if vertices is None:
        vertices = [node for node, _ in block_singular_points(macro).vertices]
    vertices = [int(v) for v in vertices]
    if not vertices:
        raise ValueError("no vertex to treat.")
    moved = _moved_patches(macro, vertices, ring)
    spaces, x0_parts = {}, {}
    for p in moved:
        spaces[p], x0_parts[p] = _patch_space(macro.mappings[p], p)
    layout = _Layout({p: spaces[p].n_coefficients for p in moved})
    x0 = layout.pack(x0_parts)
    interfaces, boundary = _faces(macro)
    soft = {(int(p), (int(s[0]), bool(s[1]))) for p, s in soft_sides}
    moved_set = set(moved)

    # Linear constraint rows (L x = L x0) and the faces with gluing unknowns.
    linear, faces = [], []
    for a, sa, b, sb in interfaces:
        if a in moved_set and b in moved_set:
            face = _interface(macro, a, sa, b, sb)
            faces.append(face)
            linear.append(layout.rows(a, face.v_a) + layout.rows(b, face.v_b, -1.0))
            continue
        for p, side in ((a, sa), (b, sb)):
            if p in moved_set:
                # The other patch stays: fix this side's trace and normal derivative.
                y = _exact_side_points(spaces[p], side)
                linear.append(layout.rows(p, spaces[p].basis_matrix(y)))
                linear.append(layout.rows(p, spaces[p].basis_matrix(y, _unit(side[0]))))
    fixed = {(int(p), (int(s[0]), bool(s[1]))) for p, s in fixed_sides}
    for p, side in [(p, s) for p, s in boundary if (p, s) not in fixed] + sorted(fixed):
        if p not in moved_set:
            continue
        if free_boundary and (p, side) not in fixed:
            soft.add((p, side))
            continue
        y = _exact_side_points(spaces[p], side)
        linear.append(layout.rows(p, spaces[p].basis_matrix(y)))
    # The linear constraints are eliminated once: x = x0 + Z w, Z a basis of
    # their null space (the rows are redundant on purpose, the SVD sorts it).
    if linear:
        from scipy.linalg import null_space as _null

        z_basis = _null(np.vstack(linear), rcond=1e-10)
    else:
        z_basis = np.eye(layout.n)
    n_w = z_basis.shape[1]

    # Objective metric.
    h = np.zeros((layout.n, layout.n))
    for p in moved:
        space = spaces[p]
        n_q = max(space.polynomial_degree(0), space.polynomial_degree(1)) + 1
        block = _patch_metric(space, bending, n_q)
        for side in [s for q, s in soft if q == p]:
            block = block + soft_weight * _side_metric(space, side, n_q)
        o, n_c = layout.offset[p], layout.size[p]
        for k in range(2):
            sl = slice(o + k * n_c, o + (k + 1) * n_c)
            h[sl, sl] = block
    h_w = z_basis.T @ h @ z_basis
    size = max(float(np.ptp(x0_parts[p], axis=0).max()) for p in moved)

    # The bilinear constraint blocks on w, scaled per face: r = (c0 + sum_j
    # g_j c_j) x0 + (c0 Z + sum_j g_j c_j Z) w.
    blocks = []
    g_parts = []
    for face in faces:
        scale = float(np.abs(face.n_a @ layout.split(x0, face.a)).max())
        c0, cj = _face_blocks(face, layout)
        x_a, x_b = layout.split(x0, face.a), layout.split(x0, face.b)
        # An interface that is already analysis-suitable keeps its data;
        # otherwise the determinant start (the definition's fit can put a
        # root of alpha_a inside the interface on a geometry far from it).
        fit, residual = _definition_fit(face, x_a, x_b)
        g_parts.append(
            fit if residual <= tol else _to_unknowns(_determinant_start(face, x_a, x_b))
        )
        c0, cj = c0 / scale, [c / scale for c in cj]
        blocks.append(
            (c0 @ x0, c0 @ z_basis, [c @ x0 for c in cj], [c @ z_basis for c in cj])
        )
    g = np.concatenate(g_parts) if faces else np.zeros(0)
    n_g = g.size
    n = n_w + n_g

    def system(w, g):
        """Constraint Jacobian ``A`` (in ``w``, ``g``) and residual ``c``."""
        rows, res = [], []
        for k, (r0, j0, rj, jj) in enumerate(blocks):
            gk = g[_N_GLUING * k : _N_GLUING * (k + 1)]
            cols = slice(_N_GLUING * k, _N_GLUING * k + _N_IDENTITY)
            j_w = j0 + sum(a * b for a, b in zip(gk, jj))
            j_g = np.zeros((r0.size, n_g))
            j_g[:, cols] = np.stack([a + b @ w for a, b in zip(rj, jj)], 1)
            rows.append(np.hstack([j_w, j_g]))
            res.append(r0 + sum(a * b for a, b in zip(gk, rj)) + j_w @ w)
            e, j_e = _split_beta(gk)
            j_full = np.zeros((3, n))
            j_full[:, n_w + _N_GLUING * k : n_w + _N_GLUING * (k + 1)] = j_e
            rows.append(j_full)
            res.append(e)
        if not rows:
            return np.zeros((0, n)), np.zeros(0)
        return np.vstack(rows), np.concatenate(res)

    def lagrangian_hessian(lam):
        """The distance plus the multipliers times the constraints' Hessians.

        The gluing data get a 1e-10 diagonal (not the restoration's metric:
        a proximal weight on them made the SQP converge linearly, slowly).
        """
        out = np.zeros((n, n))
        out[:n_w, :n_w] = h_w
        out[n_w:, n_w:] = 1e-10 * np.eye(n_g)
        offset = 0
        for k, (r0, _, _, jj) in enumerate(blocks):
            lk = lam[offset : offset + r0.size]
            offset += r0.size
            cross = np.stack([b.T @ lk for b in jj], 1)  # (n_w, 6)
            base = n_w + _N_GLUING * k
            cols = slice(base, base + _N_IDENTITY)
            out[:n_w, cols] += cross
            out[cols, :n_w] += cross.T
            for pairs in _SPLIT_HESSIAN:
                for row, i, j, value in pairs:
                    out[base + i, base + j] += lam[offset + row] * value
                    out[base + j, base + i] += lam[offset + row] * value
            offset += 3
        return out

    def null_space(a_mat):
        if a_mat.shape[0] == 0:
            return (np.zeros((0, 0)), np.zeros(0), np.zeros((n, 0)), np.eye(n))
        full = a_mat.shape[0] < a_mat.shape[1]
        u, sv, vt = np.linalg.svd(a_mat, full_matrices=full)
        rank = int(np.sum(sv > 1e-10 * sv[0]))
        return u[:, :rank], sv[:rank], vt[:rank].T, vt[rank:].T

    defect_before = _defect(faces, layout, x0)
    sj_before = scaled_jacobian(macro, moved)

    def objective(w):
        return 0.5 * float(w @ h_w @ w)

    def solve(split, g):
        """Both phases for one weight of the splitting unknowns."""
        metric = np.zeros((n, n))
        metric[:n_w, :n_w] = h_w
        # The gluing data's steps are nearly free (they are not part of the
        # distance), except for the splitting of beta (f, q0, q1), weighted like
        # the coefficients: it is ill-conditioned on a nearly trivial interface
        # (alpha_b nearly proportional to alpha_a), where nearly free steps sent
        # it far and stalled the restoration (measured: 1e-5 after 60 steps).
        weights = np.full(_N_GLUING, 1e-10)
        weights[_N_IDENTITY:] = split * (float(np.mean(np.diag(h_w))) if n_w else 1.0)
        metric[n_w:, n_w:] = np.diag(np.tile(weights, len(faces)))

        def step_map(a_mat):
            """``K``: the step of least metric norm is ``K c`` (None if infeasible)."""
            u, sv, v_r, null = null_space(a_mat)
            k = -v_r @ (u.T / sv[:, None])  # the least-norm solution of A d = -c
            if null.shape[1]:
                reduced = null.T @ metric @ null
                k = k - null @ np.linalg.solve(reduced, null.T @ (metric @ k))
            return k

        def restore(w, g, label, k=None):
            """Gauss-Newton on the constraints, steps of least metric norm.

            With ``k`` (a step map of a nearby point), chord iterations
            first, a fresh map as soon as the residual stops halving.
            """
            a_mat, c = system(w, g)
            residual, stalled = float(np.abs(c).max(initial=0.0)), 0
            for it in range(1, max_iter + 1):
                if verbose:
                    print(f"  {label} {it}: residual {residual:.3e}")
                if residual <= tol or (stalled >= 3 and residual <= 1e3 * tol):
                    return w, g, a_mat, c, residual, "feasible", it
                chord = k is not None
                if not chord:
                    k = step_map(a_mat)
                step = k @ c
                if (
                    not chord
                    and float(np.abs(a_mat @ step + c).max()) > 1e-3 * residual
                ):
                    return w, g, a_mat, c, residual, "infeasible", it
                merit, length = float(c @ c), 1.0
                while True:
                    w_new, g_new = w + length * step[:n_w], g + length * step[n_w:]
                    a_new, c_new = system(w_new, g_new)
                    if chord or float(c_new @ c_new) <= (1 - 1e-4 * length) * merit:
                        break
                    if length < 1e-3:
                        break
                    length *= 0.5
                new = float(np.abs(c_new).max())
                if chord and not new <= 0.5 * residual:
                    k = None  # back to Newton from the current point
                    continue
                if not chord:
                    k = None
                stalled = stalled + 1 if new > 0.5 * residual else 0
                w, g, a_mat, c, residual = w_new, g_new, a_new, c_new, new
            state = "feasible" if residual <= 1e3 * tol else "max_iter"
            return w, g, a_mat, c, residual, state, max_iter

        # Phase 1: a feasible geometry near the input.
        w, g, a_mat, c, residual, status, iterations = restore(
            np.zeros(n_w), g, "restoration"
        )

        # Phase 2: SQP with the exact Hessian of the Lagrangian; every trial point
        # is projected back on the constraints (phase 1 again) and accepted if the
        # objective decreases, else the step is halved.
        optimality = np.nan
        g_scale = float(np.mean(np.diag(h_w))) if n_w else 1.0
        tau = 1e-6
        if status == "feasible":
            f_w = objective(w)
            for it in range(1, max_iter + 1):
                iterations += 1
                u, sv, v_r, null = null_space(a_mat)
                grad = np.concatenate([h_w @ w, np.zeros(n_g)])
                # Multipliers of least squares: A^T lam = -grad.
                lam = -u @ ((v_r.T @ grad) / sv)
                optimality = float(np.abs(null.T @ grad).max(initial=0.0)) / max(
                    float(np.abs(grad).max()), 1e-300
                )
                if verbose:
                    print(
                        f"  SQP {it}: objective {f_w:.6e}, optimality {optimality:.3e}"
                    )
                # A reduced gradient 1e-6 of the gradient: first-order optimal
                # to 6 digits. Beyond it the distance can still creep down a
                # nearly flat curved valley (measured: 1e-5 of the distance
                # over 40 more steps at optimality 2e-7).
                if optimality <= 1e-6 or f_w == 0.0:
                    status = "converged"
                    break
                reduced = null.T @ lagrangian_hessian(lam) @ null
                # A Levenberg weight on the gluing data's steps, adapted: the
                # reduced Hessian is nearly flat along some of them, and
                # undamped steps left the constraints far (residual 1 after a
                # step, then many projections).
                damping = null[n_w:].T @ null[n_w:] * g_scale
                k = step_map(a_mat)
                accepted = False
                for _ in range(12):
                    shift = 0.0
                    while True:
                        try:
                            chol = np.linalg.cholesky(
                                reduced
                                + tau * damping
                                + shift * np.eye(reduced.shape[0])
                            )
                            break
                        except np.linalg.LinAlgError:
                            shift = max(
                                4 * shift, 1e-8 * float(np.abs(np.diag(reduced)).max())
                            )
                    y = -np.linalg.solve(chol.T, np.linalg.solve(chol, null.T @ grad))
                    step = null @ y
                    trial = restore(w + step[:n_w], g + step[n_w:], "  projection", k)
                    if trial[5] == "feasible" and objective(trial[0]) < f_w:
                        accepted = True
                        tau = max(tau / 10, 1e-12)
                        break
                    tau *= 10
                if not accepted:
                    status = "converged" if optimality <= 1e-6 else "stalled"
                    break
                w, g, a_mat, c, residual = trial[:5]
                f_new = objective(w)
                # A relative gain below 1e-6: the distance is settled to 6 digits
                # (measured, the tail can be sublinear along a nearly flat
                # direction of the gluing data, 1e-5 of the distance in 50 steps).
                if f_w - f_new <= 1e-6 * f_w:
                    f_w = f_new
                    status = "converged"
                    break
                f_w = f_new
        return w, g, a_mat, residual, status, iterations, optimality

    # The problem is not convex (bilinear constraints): the restoration's
    # metric picks the basin. Each weight is tried, the closest result kept
    # (measured on stars of valence 3 to 6: the distances of the weights
    # 1e-8 and 1e-2 differ by up to a factor 2.5, either way).
    best, start = None, g
    for split in np.atleast_1d(split_weight):
        result = solve(float(split), start.copy())
        ok = result[4] in ("converged", "feasible", "stalled")
        key = (not ok, objective(result[0]))
        if best is None or key < best[0]:
            best = (key, result)
    w, g, a_mat, residual, status, iterations, optimality = best[1]
    if status in ("infeasible", "max_iter"):
        # Not analysis-suitable: the input comes back unchanged, with the
        # residual reached in the report.
        w = np.zeros(n_w)
    x = x0 + z_basis @ w

    new_maps = list(macro.mappings)
    for p in moved:
        shape = spaces[p].n_per_dir + (2,)
        new_maps[p] = FieldPatchMapping(spaces[p], layout.split(x, p).reshape(shape))
    out = _rebuilt(macro, new_maps, moved)
    disp, rms = _displacement(spaces, layout, x - x0, moved)
    side_dev = {}
    for p, side in sorted(soft):
        if p in moved_set:
            b = spaces[p].basis_matrix(_side_points(side, np.linspace(0, 1, 101)))
            side_dev[(p, side)] = (
                float(np.abs(b @ layout.split(x - x0, p)).max()) / size
            )
    gluing = []
    for k, face in enumerate(faces):
        d, p0, p1, b0, b1, b2 = g[_N_GLUING * k : _N_GLUING * k + _N_IDENTITY]
        ends = np.array([-0.5, 0.5])
        gluing.append(
            np.stack([1 + d * ends, p0 + p1 * ends, b0 + b1 * ends + b2 * ends**2])
        )
    return out, AnalysisSuitableReport(
        status=status,
        iterations=iterations,
        defect_before=defect_before,
        defect=_defect(faces, layout, x),
        deviation=disp / size,
        deviation_rms=rms / size,
        side_deviation=side_dev,
        min_scaled_jacobian_before=sj_before,
        min_scaled_jacobian=scaled_jacobian(out, moved),
        vertices=tuple(vertices),
        patches=tuple(moved),
        interfaces=tuple((f.a, f.side_a, f.b, f.side_b) for f in faces),
        gluing=np.asarray(gluing) if gluing else None,
        n_unknowns=n,
        n_constraints=a_mat.shape[0],
        constraint_residual=residual,
        optimality=optimality,
    )


def _exact_side_points(space: FieldSpace, side: tuple) -> np.ndarray:
    """Points that determine a trace of the space on a side (Gauss, p + 1 per span)."""
    tangential = 1 - side[0]
    s, _ = gauss_on_breaks(
        space.breaks(tangential), space.polynomial_degree(tangential) + 1
    )
    return _side_points(side, s)


def _defect(faces, layout, x) -> float:
    out = 0.0
    for face in faces:
        out = max(
            out, _defect_of(face, layout.split(x, face.a), layout.split(x, face.b))
        )
    return out


def _displacement(spaces, layout, dx, moved) -> tuple:
    big, total = 0.0, 0.0
    s = np.linspace(0, 1, 21)
    y = np.stack([a.reshape(-1) for a in np.meshgrid(s, s, indexing="ij")], 1)
    for p in moved:
        space = spaces[p]
        d = layout.split(dx, p)
        big = max(big, float(np.abs(space.basis_matrix(y) @ d).max()))
        n_q = max(space.polynomial_degree(0), space.polynomial_degree(1)) + 1
        total += float(np.sum(d * (_patch_metric(space, 0.0, n_q) @ d)))
    return big, float(np.sqrt(total / len(moved)))


def _rebuilt(macro: Any, maps: list, moved: Sequence[int]) -> Any:
    """A ``MacroMesh`` with new maps on ``moved``, nodes re-read from them."""
    from scimba_jax.mapping.macro_mesh import MacroMesh

    order = int(macro.order)
    nodes = np.asarray(macro.nodes, dtype=float).copy()
    cells = np.asarray(macro.cells)
    y = lagrange.lattice(order, 2)  # tensor order
    for p in moved:
        values = maps[p].space.basis_matrix(y) @ np.asarray(
            maps[p].coefficients
        ).reshape(-1, 2)
        nodes[cells[p]] = values
    return MacroMesh(nodes, cells, order, maps, list(macro.cell_types))
