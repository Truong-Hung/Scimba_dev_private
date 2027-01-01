"""Least-squares B-spline curves and surfaces through data (``numpy``, set-up time).

Curves: minimise ``sum_k w_k |C(t_k) - V_k|^2 + mu J(C)`` over the control
points, with ``J`` the bending energy ``int |C''|^2`` and exact constraints on
the value or a derivative of ``C`` at chosen parameters (an end point, an end
tangent). Surfaces: the same with the thin-plate energy
``int |S_uu|^2 + 2 |S_uv|^2 + |S_vv|^2``, a sparse system.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from scimba_jax.mapping.bsplines import (
    BSplineCurve,
    BSplineSurface,
    basis_entries,
    basis_matrix,
)
from scimba_jax.splines.projections import gram_matrix


def parametrize(points: Any, kind: str = "centripetal", closed: bool = False):
    """Parameters in ``[0, 1]`` for ordered data points.

    Args:
        points: ``(m, d)``, in order along the curve.
        kind: ``"uniform"``, ``"chordal"`` (arc length of the polygon) or
            ``"centripetal"`` (square roots of the chord lengths).
        closed: The polygon closes back to the first point; the parameters
            then lie in ``[0, 1)``, 1 being the first point again.

    Returns:
        ``(m,)``, increasing, the first one 0.

    Raises:
        ValueError: If ``kind`` is unknown or two consecutive points coincide.
    """
    x = np.asarray(points, dtype=float)
    ring = np.concatenate([x, x[:1]]) if closed else x
    chords = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    if kind == "uniform":
        steps = np.ones_like(chords)
    elif kind == "chordal":
        steps = chords
    elif kind == "centripetal":
        steps = np.sqrt(chords)
    else:
        raise ValueError(f"unknown parametrization {kind!r}")
    if np.any(steps <= 0.0):
        raise ValueError("two consecutive points coincide")
    t = np.concatenate([[0.0], np.cumsum(steps)]) / np.sum(steps)
    return t[:-1] if closed else t


def angle_parametrize(points: Any, center: Any) -> np.ndarray:
    """Parameters of a closed curve around ``center``: its polar angle over 2 pi.

    The first point gets 0; the angle is unwrapped, so the points must turn
    once around ``center`` in a monotone way (a curve star-shaped about it).

    Args:
        points: ``(m, 2)``, in order along the curve.
        center: ``(2,)``.

    Returns:
        ``(m,)`` in ``[0, 1)``, increasing.

    Raises:
        ValueError: If the angle is not monotone or does not make one turn.
    """
    x = np.asarray(points, dtype=float) - np.asarray(center, dtype=float)
    theta = np.unwrap(np.arctan2(x[:, 1], x[:, 0]))
    theta = (theta - theta[0]) * np.sign(theta[-1] - theta[0])
    if np.any(np.diff(theta) <= 0.0) or theta[-1] >= 2.0 * np.pi:
        raise ValueError("the points do not turn once, monotonically, around center")
    return theta / (2.0 * np.pi)


class PointConstraint(NamedTuple):
    """``d^order C / dt^order (t) = value``, imposed exactly.

    Args:
        t: The parameter.
        value: ``(d,)``.
        order: 0 for the point, 1 for the tangent, ...
    """

    t: float
    value: Any
    order: int = 0


class JoinConstraint(NamedTuple):
    """``d^order C / dt^order`` at the knot ``t``: right limit = ``ratio`` x left.

    For a curve in a space with a multiple knot at ``t`` (where other curves
    of the same space have a corner) that must itself stay smooth there:
    ``ratio = 1`` is ``C^order``; another ratio keeps the direction (``G^1``
    for ``order = 1``) and lets the parametric speed change across the knot,
    when the two sides cover very different lengths per unit of ``t``.

    Args:
        t: The knot.
        order: The derivative constrained.
        ratio: Right limit over left limit.
    """

    t: float
    order: int = 1
    ratio: float = 1.0


class DirectionConstraint(NamedTuple):
    """``normal . d^order C / dt^order (t) = 0``: a derivative along a direction.

    Imposes the direction of a tangent (with ``normal`` orthogonal to it) and
    leaves its length free: what ``G^1`` between two curves asks, without
    guessing the parametric speed. It couples the coordinates, so the fit
    then solves for all of them at once.

    Args:
        t: The parameter.
        normal: ``(d,)`` the derivative is orthogonal to it.
        order: The derivative constrained.
    """

    t: float
    normal: Any
    order: int = 1


def fit_curve(
    points: Any,
    params: Any,
    knots: Any,
    degree: int = 3,
    periodic: bool = False,
    fairing: float = 0.0,
    constraints: Any = (),
    weights: Any = None,
) -> BSplineCurve:
    """The B-spline curve of a given space closest to data points.

    ``fairing`` is relative: the bending energy is weighted by
    ``fairing * trace(D^T W D) / trace(E)``, so that it does not depend on the
    units nor on the number of points.

    Args:
        points: ``(m, d)`` data.
        params: ``(m,)`` their parameters in ``[0, 1]``.
        knots: The knot vector (:func:`open_knots`, :func:`periodic_knots`).
        degree: Polynomial degree ``p``.
        periodic: A closed curve of period 1.
        fairing: Relative weight of the bending energy (0: plain least
            squares).
        constraints: :class:`PointConstraint` s, :class:`JoinConstraint` s and
            :class:`DirectionConstraint` s, imposed exactly.
        weights: ``(m,)`` data weights (None: ones).

    Returns:
        The curve.

    Raises:
        ValueError: If the system is singular (too few data for the space,
            or contradictory constraints).
    """
    v = np.asarray(points, dtype=float)
    t = np.asarray(params, dtype=float)
    kn = np.asarray(knots, dtype=float)
    p = int(degree)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)
    d_mat = basis_matrix(kn, p, t, 0, periodic)[0]
    normal = d_mat.T @ (w[:, None] * d_mat)
    rhs = d_mat.T @ (w[:, None] * v)
    if fairing > 0.0:
        bending = gram_matrix(kn, p, periodic, 2)
        normal = normal + fairing * np.trace(normal) / np.trace(bending) * bending
    directions = [c for c in constraints if isinstance(c, DirectionConstraint)]
    constraints = [c for c in constraints if not isinstance(c, DirectionConstraint)]
    rows, values = [], []
    for c in constraints:
        right = basis_matrix(kn, p, [c.t], c.order, periodic)[c.order][0]
        if isinstance(c, JoinConstraint):
            left = basis_matrix(kn, p, [c.t], c.order, periodic, left=True)[c.order][0]
            rows.append(c.ratio * left - right)
            values.append(np.zeros(v.shape[1]))
        else:
            rows.append(right)
            values.append(np.asarray(c.value, dtype=float))
    n = normal.shape[0]
    if directions:
        return _fit_coupled(normal, rhs, rows, values, directions, kn, p, periodic)
    if rows:
        scale = 1.0 / np.linalg.norm(np.asarray(rows), axis=1)  # unit rows
        c_mat = np.asarray(rows) * scale[:, None]
        system = np.block([[normal, c_mat.T], [c_mat, np.zeros((len(rows),) * 2)]])
        rhs = np.concatenate([rhs, np.asarray(values) * scale[:, None]])
    else:
        system = normal
    if np.linalg.cond(system) > 1e14:
        raise ValueError(
            "singular fit: too few data points for the space, or constraints "
            "that contradict each other"
        )
    control = np.linalg.solve(system, rhs)[:n]
    return BSplineCurve(control, kn, p, periodic)


def _fit_coupled(normal, rhs, rows, values, directions, knots, degree, periodic):
    """The constrained fit with all coordinates as one unknown (``i * d + k``)."""
    n, d = rhs.shape
    eye = np.eye(d)
    blocks = [np.kron(np.asarray(r)[None], eye) for r in rows]  # d rows each
    targets = [np.asarray(v, dtype=float) for v in values]
    for c in directions:
        row = basis_matrix(knots, degree, [c.t], c.order, periodic)[c.order][0]
        blocks.append(np.kron(row[None], np.asarray(c.normal, dtype=float)[None]))
        targets.append(np.zeros(1))
    c_mat = np.concatenate(blocks)
    target = np.concatenate(targets)
    # unit rows: a derivative row is ~3 / (knot step), 1e4 in refined cells,
    # and the conditioning test would read that scale as a singularity
    scale = 1.0 / np.linalg.norm(c_mat, axis=1)
    c_mat, target = c_mat * scale[:, None], target * scale
    m = c_mat.shape[0]
    system = np.block([[np.kron(normal, eye), c_mat.T], [c_mat, np.zeros((m, m))]])
    if np.linalg.cond(system) > 1e14:
        raise ValueError(
            "singular fit: too few data points for the space, or constraints "
            "that contradict each other"
        )
    solution = np.linalg.solve(system, np.concatenate([rhs.ravel(), target]))
    return BSplineCurve(solution[: n * d].reshape(n, d), knots, degree, periodic)


def interpolate_curve(
    points: Any, params: Any, knots: Any, degree: int = 3, periodic: bool = False
) -> BSplineCurve:
    """The curve of the space through the points (as many as control points).

    Args:
        points: ``(n, d)``.
        params: ``(n,)``.
        knots: The knot vector.
        degree: Polynomial degree ``p``.
        periodic: A closed curve of period 1.

    Returns:
        The curve.

    Raises:
        ValueError: If the number of points is not the number of control
            points, or the collocation matrix is singular (Schoenberg-Whitney
            fails).
    """
    v = np.asarray(points, dtype=float)
    kn = np.asarray(knots, dtype=float)
    collocation = basis_matrix(kn, degree, params, 0, periodic)[0]
    if collocation.shape[0] != collocation.shape[1]:
        raise ValueError(
            f"{collocation.shape[0]} points for {collocation.shape[1]} control points"
        )
    if np.linalg.cond(collocation) > 1e14:
        raise ValueError("singular collocation: the parameters do not fit the knots")
    return BSplineCurve(np.linalg.solve(collocation, v), kn, degree, periodic)


def fit_surface(
    params: Any,
    values: Any,
    knots_u: Any,
    knots_v: Any,
    degrees: Any = 3,
    periodic: tuple[bool, bool] = (False, False),
    fairing: float = 0.0,
    lengths: tuple[float, float] = (1.0, 1.0),
    weights: Any = None,
) -> BSplineSurface:
    """The tensor-product B-spline surface of a given space closest to data.

    A sparse least-squares fit with the thin-plate energy (Tokamesh, eq. 21
    and 26-29). With ``fairing > 0`` the system is regular even where no data
    falls: the energy fills those cells smoothly. ``lengths`` are the physical
    sizes of the two directions, so that the energy is the one of the physical
    second derivatives. ``fairing`` is relative, as in :func:`fit_curve`.

    Args:
        params: ``(m, 2)`` parameters ``(u, v)`` in ``[0, 1]^2``.
        values: ``(m,)`` or ``(m, d)`` data.
        knots_u: The knots in ``u``.
        knots_v: The knots in ``v``.
        degrees: ``(p_u, p_v)``, or one degree for both.
        periodic: ``(periodic_u, periodic_v)``.
        fairing: Relative weight of the thin-plate energy.
        lengths: Physical lengths of the ``u`` and ``v`` directions.
        weights: ``(m,)`` data weights (None: ones).

    Returns:
        The surface, ``(n_u, n_v, d)`` control points (``d = 1`` for scalar
        data).

    Raises:
        ValueError: If the system is singular (cells without data and no
            fairing).
    """
    from scipy import sparse
    from scipy.sparse.linalg import splu

    if isinstance(degrees, (int, np.integer)):
        degrees = (degrees, degrees)
    pu, pv = int(degrees[0]), int(degrees[1])
    uv = np.asarray(params, dtype=float)
    data = np.asarray(values, dtype=float)
    data = data[:, None] if data.ndim == 1 else data
    ku, kv = np.asarray(knots_u, dtype=float), np.asarray(knots_v, dtype=float)
    w = np.ones(len(uv)) if weights is None else np.asarray(weights, dtype=float)

    cu, bu, nu = basis_entries(ku, pu, uv[:, 0], 0, periodic[0])
    cv, bv, nv = basis_entries(kv, pv, uv[:, 1], 0, periodic[1])
    m = len(uv)
    columns = (cu[:, :, None] * nv + cv[:, None, :]).reshape(m, -1)
    entries = (bu[0][:, :, None] * bv[0][:, None, :]).reshape(m, -1)
    rows = np.broadcast_to(np.arange(m)[:, None], columns.shape)
    d_mat = sparse.csr_matrix(
        (entries.ravel(), (rows.ravel(), columns.ravel())), shape=(m, nu * nv)
    )
    normal = (d_mat.T @ sparse.diags(w) @ d_mat).tocsc()
    rhs = d_mat.T @ (w[:, None] * data)
    if fairing > 0.0:
        lu, lv = float(lengths[0]), float(lengths[1])
        gu = [sparse.csr_matrix(gram_matrix(ku, pu, periodic[0], k)) for k in range(3)]
        gv = [sparse.csr_matrix(gram_matrix(kv, pv, periodic[1], k)) for k in range(3)]
        # physical second derivatives: d/dx = (1/l_u) d/du, dx dy = l_u l_v du dv
        energy = (
            sparse.kron(gu[2], gv[0]) * (lv / lu**3)
            + 2.0 * sparse.kron(gu[1], gv[1]) / (lu * lv)
            + sparse.kron(gu[0], gv[2]) * (lu / lv**3)
        )
        scale = normal.diagonal().sum() / energy.diagonal().sum()
        normal = (normal + fairing * scale * energy).tocsc()
    try:
        control = splu(normal).solve(np.asarray(rhs))
    except RuntimeError as error:
        raise ValueError(
            "singular surface fit: cells without data need fairing > 0"
        ) from error
    return BSplineSurface(
        control.reshape(nu, nv, -1), ku, kv, (pu, pv), periodic=periodic
    )


def fit_surface_on_grid(
    u: Any,
    v: Any,
    values: Any,
    knots_u: Any,
    knots_v: Any,
    degrees: Any = 3,
    periodic: tuple[bool, bool] = (False, False),
    fairing: float = 1e-8,
) -> BSplineSurface:
    """The surface closest to data on a tensor grid, by two 1D solves.

    ``C = (Bu^T Bu + mu_u Eu)^-1 Bu^T V Bv (Bv^T Bv + mu_v Ev)^-1``: the
    least-squares fit of gridded data separates, and each direction's
    bending energy keeps its system regular when the grid has fewer points
    than the space has functions (a cubic spline on the grid's own cells has
    two more). ``fairing`` is relative, as in :func:`fit_curve`.

    Args:
        u: ``(n_u,)`` grid parameters in ``[0, 1]``.
        v: ``(n_v,)`` grid parameters in ``[0, 1]``.
        values: ``(n_u, n_v)`` or ``(n_u, n_v, d)`` data.
        knots_u: The knots in ``u``.
        knots_v: The knots in ``v``.
        degrees: ``(p_u, p_v)``, or one degree for both.
        periodic: ``(periodic_u, periodic_v)``.
        fairing: Relative weight of the bending energy in each direction.

    Returns:
        The surface, ``(m_u, m_v, d)`` control points.

    Raises:
        ValueError: If a direction's system is singular.
    """
    if isinstance(degrees, (int, np.integer)):
        degrees = (degrees, degrees)
    data = np.asarray(values, dtype=float)
    data = data[..., None] if data.ndim == 2 else data
    knots = (np.asarray(knots_u, dtype=float), np.asarray(knots_v, dtype=float))
    solves = []
    for axis, t in enumerate((u, v)):
        p = int(degrees[axis])
        b = basis_matrix(knots[axis], p, t, 0, periodic[axis])[0]
        normal = b.T @ b
        if fairing > 0.0:
            bending = gram_matrix(knots[axis], p, periodic[axis], 2)
            normal = normal + fairing * np.trace(normal) / np.trace(bending) * bending
        if np.linalg.cond(normal) > 1e14:
            raise ValueError(f"direction {axis}: singular grid fit, raise fairing")
        solves.append(np.linalg.solve(normal, b.T))  # (m, n)
    left = np.einsum("ai,ijd->ajd", solves[0], data)  # two products, not one
    control = np.einsum("ajd,bj->abd", left, solves[1])  # four-index loop
    return BSplineSurface(control, knots[0], knots[1], tuple(degrees), periodic)


def loft_surface(
    curves: Any,
    params: Any,
    knots_s: Any,
    degree_s: int = 3,
    start_derivative: Any = None,
    end_derivative: Any = None,
) -> BSplineSurface:
    """The surface through given curves, its cross derivatives imposed at the ends.

    ``S(s_k, t) = C_k(t)`` exactly for each curve, and, if given,
    ``dS/ds (0, t) = D_0(t)`` and ``dS/ds (1, t) = D_1(t)``. All the curves
    and derivative fields live in one space in ``t`` (same knots, same
    degree, same periodicity), so the conditions hold control point by
    control point: one small square system in ``s`` (Tokamesh, eq. 58-65,
    for any number of elements in ``s``).

    Args:
        curves: :class:`BSplineCurve` s ``C_k``, one space in ``t``.
        params: ``(m,)`` their parameters ``s_k`` in ``[0, 1]``.
        knots_s: The open knot vector in ``s``.
        degree_s: The degree in ``s``.
        start_derivative: :class:`BSplineCurve` ``D_0``, in the same ``t``
            space, or None.
        end_derivative: :class:`BSplineCurve` ``D_1``, or None.

    Returns:
        The surface, ``(n_s, n_t, d)`` control points.

    Raises:
        ValueError: If the curves are not in one space, if the number of
            conditions differs from the dimension in ``s``, or if the system
            is singular.
    """
    curves = list(curves)
    first = curves[0]
    fields = [c for c in (start_derivative, end_derivative) if c is not None]
    for c in curves + fields:
        same = (
            c.degree == first.degree
            and c.periodic == first.periodic
            and c.knots.shape == first.knots.shape
            and np.allclose(np.asarray(c.knots), np.asarray(first.knots))
        )
        if not same:
            raise ValueError("the curves and derivative fields must share one t space")
    ks = np.asarray(knots_s, dtype=float)
    n_s = len(ks) - int(degree_s) - 1
    s = np.asarray(params, dtype=float)
    rows = [basis_matrix(ks, degree_s, s, 0)[0]]
    rhs = [np.stack([np.asarray(c.control_points) for c in curves])]
    for at, field in ((0.0, start_derivative), (1.0, end_derivative)):
        if field is not None:
            rows.append(basis_matrix(ks, degree_s, [at], 1)[1])
            rhs.append(np.asarray(field.control_points)[None])
    matrix, rhs = np.concatenate(rows), np.concatenate(rhs)  # (n_s, n_s), (n_s, n_t, d)
    if matrix.shape[0] != n_s:
        raise ValueError(
            f"{matrix.shape[0]} conditions for {n_s} control rows in s: give "
            "as many curves and end derivatives as the s space has functions"
        )
    if np.linalg.cond(matrix) > 1e12:
        raise ValueError("singular loft: the parameters s_k do not fit the knots")
    control = np.einsum("ik,ktd->itd", np.linalg.inv(matrix), rhs)
    return BSplineSurface(
        control,
        ks,
        np.asarray(first.knots),
        (int(degree_s), first.degree),
        (False, first.periodic),
    )
