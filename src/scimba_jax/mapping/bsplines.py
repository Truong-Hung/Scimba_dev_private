"""B-spline curves and tensor-product surfaces, open or periodic, any knots.

The geometry side of splines: curves ``C(t) = sum_i N_i(t) P_i`` and
surfaces ``S(u, v) = sum_ij N_i(u) M_j(v) P_ij``, clamping, joining,
splitting. The 1D tools (knot vectors, basis evaluation, knot insertion)
live in :mod:`scimba_jax.splines`; the ones the geometry code has always
imported from here are re-exported (``open_knots``, ``periodic_knots``,
``greville``, ``basis_entries``, ``basis_matrix``, ``insert_knot``,
``join_knots``).

A periodic direction keeps its ``n`` distinct control points; its knot vector
is the extended one (``n + 2p + 1`` knots, period 1 on ``[0, 1]``) and the
evaluation reads the control points cyclically.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.splines.evaluation import (
    basis_entries,
    basis_matrix,
    local_basis,
    local_basis_kernel,
)
from scimba_jax.splines.insertion import insert_knot
from scimba_jax.splines.knots import (
    greville,
    join_knots,
    multiplicity,
    open_knots,
    periodic_knots,
)
from scimba_jax.utils.padded_batch import bucket, cut_axis, is_concrete, pad_axis
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def _wrapped(control_points: NDARRAY_TYPE, degree: int, axis: int) -> NDARRAY_TYPE:
    """Control points read cyclically: the first ``p`` appended along ``axis``."""
    head = scimba.xp.take(control_points, scimba.xp.arange(degree), axis=axis)
    return scimba.xp.concatenate([control_points, head], axis=axis)


def _parameter(t: NDARRAY_TYPE, periodic: bool) -> NDARRAY_TYPE:
    """``t`` as floats, brought back to ``[0, 1)`` in a periodic direction."""
    t = scimba.xp.asarray(t, dtype=float)
    return t - scimba.xp.floor(t) if periodic else t


@functools.partial(scimba.jit, static_argnames=("degree", "n_deriv", "periodic"))
def _curve_kernel(points, knots, n_basis, t, degree, n_deriv, periodic):
    """The work of :meth:`BSplineCurve.derivatives` in one compiled call.

    The control points are already wrapped, possibly padded beyond ``n_basis``.
    """
    t = _parameter(t, periodic)
    index, ders = local_basis_kernel(knots, n_basis, t, degree, n_deriv, False)
    return scimba.xp.einsum("kmj,mjd->kmd", ders, points[index])


@functools.partial(scimba.jit, static_argnames=("degrees", "n_deriv", "periodic"))
def _surface_kernel(points, knots_u, knots_v, n_u, n_v, uv, degrees, n_deriv, periodic):
    """The work of :meth:`BSplineSurface.derivatives` in one compiled call.

    The control points are already wrapped, possibly padded beyond ``(n_u, n_v)``.
    """
    u = _parameter(uv[:, 0], periodic[0])
    v = _parameter(uv[:, 1], periodic[1])
    iu, du = local_basis_kernel(knots_u, n_u, u, degrees[0], n_deriv, False)
    iv, dv = local_basis_kernel(knots_v, n_v, v, degrees[1], n_deriv, False)
    local = points[iu[:, :, None], iv[:, None, :]]
    return scimba.xp.einsum("ami,bmj,mijd->abmd", du, dv, local)


class BSplineCurve(ScimbaPytree):
    """A B-spline curve ``C(t) = sum_i N_i(t) P_i`` on ``[0, 1]``.

    Args:
        control_points: ``(n, d)``.
        knots: ``n + p + 1`` knots (open), or ``n + 2p + 1`` (periodic,
            :func:`periodic_knots`).
        degree: Polynomial degree ``p``.
        periodic: A closed curve of period 1, its control points read
            cyclically.

    Raises:
        ValueError: If the number of knots does not match.
    """

    def __init__(
        self, control_points: Any, knots: Any, degree: int, periodic: bool = False
    ):
        self.degree = int(degree)
        self.periodic = bool(periodic)
        self.control_points = scimba.xp.asarray(control_points, dtype=float)
        self.knots = scimba.xp.asarray(knots, dtype=float)
        n, p = self.control_points.shape[0], self.degree
        expected = n + 2 * p + 1 if self.periodic else n + p + 1
        if self.knots.shape[0] != expected:
            raise ValueError(
                f"{self.knots.shape[0]} knots for {n} control points of degree "
                f"{p}: expected {expected}"
            )

    def derivatives(self, t: NDARRAY_TYPE, n_deriv: int = 1) -> NDARRAY_TYPE:
        """The curve and its derivatives in ``t``.

        Args:
            t: ``(m,)`` parameters.
            n_deriv: Highest derivative.

        Returns:
            ``(n_deriv + 1, m, d)``.
        """
        p = self.degree
        points = self.control_points
        m = t.shape[0] if hasattr(t, "shape") and len(t.shape) else 0
        if m and is_concrete(points, self.knots, t):
            # one program per padded size (utils/padded_batch.py)
            points = scimba.to_numpy(points)
            if self.periodic:
                points = np.concatenate([points, points[:p]], axis=0)
            n = points.shape[0]
            out = _curve_kernel(
                pad_axis(points, bucket(n)),
                pad_axis(self.knots, bucket(self.knots.shape[0])),
                n,
                pad_axis(scimba.to_numpy(t), bucket(m)),
                p,
                n_deriv,
                self.periodic,
            )
            return cut_axis(out, m, axis=1)
        if self.periodic:
            points = _wrapped(points, p, 0)
        t = _parameter(t, self.periodic)
        index, ders = local_basis(self.knots, p, points.shape[0], t, n_deriv)
        return scimba.xp.einsum("kmj,mjd->kmd", ders, points[index])

    def __call__(self, t: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The curve at ``t``.

        Args:
            t: ``(m,)`` parameters.

        Returns:
            ``(m, d)``.
        """
        return self.derivatives(t, 0)[0]


class BSplineSurface(ScimbaPytree):
    """A tensor-product B-spline surface on ``[0, 1]^2``.

    ``S(u, v) = sum_ij N_i(u) M_j(v) P_ij``.

    Usable as a patch mapping: :meth:`forward` maps one reference point.

    Args:
        control_points: ``(n_u, n_v, d)``.
        knots_u: The knots in ``u`` (extended if periodic).
        knots_v: The knots in ``v`` (extended if periodic).
        degrees: ``(p_u, p_v)``, or one degree for both.
        periodic: ``(periodic_u, periodic_v)``.

    Raises:
        ValueError: If a number of knots does not match.
    """

    def __init__(
        self,
        control_points: Any,
        knots_u: Any,
        knots_v: Any,
        degrees: Any = 3,
        periodic: tuple[bool, bool] = (False, False),
    ):
        if isinstance(degrees, (int, np.integer)):
            degrees = (degrees, degrees)
        self.degrees = (int(degrees[0]), int(degrees[1]))
        self.periodic = (bool(periodic[0]), bool(periodic[1]))
        self.control_points = scimba.xp.asarray(control_points, dtype=float)
        self.knots_u = scimba.xp.asarray(knots_u, dtype=float)
        self.knots_v = scimba.xp.asarray(knots_v, dtype=float)
        for axis, knots in enumerate((self.knots_u, self.knots_v)):
            n, p = self.control_points.shape[axis], self.degrees[axis]
            expected = n + 2 * p + 1 if self.periodic[axis] else n + p + 1
            if knots.shape[0] != expected:
                raise ValueError(
                    f"direction {axis}: {knots.shape[0]} knots for {n} control "
                    f"points of degree {p}: expected {expected}"
                )

    def derivatives(self, uv: NDARRAY_TYPE, n_deriv: int = 1) -> NDARRAY_TYPE:
        """The surface and its partial derivatives.

        Args:
            uv: ``(m, 2)`` reference points.
            n_deriv: Highest derivative in each direction.

        Returns:
            ``(n_deriv + 1, n_deriv + 1, m, d)``: ``[a, b]`` is
            ``d^(a+b) S / du^a dv^b``.
        """
        (pu, pv), points = self.degrees, self.control_points
        m = uv.shape[0] if hasattr(uv, "shape") and len(uv.shape) == 2 else 0
        if m and is_concrete(points, self.knots_u, self.knots_v, uv):
            # one program per padded size (utils/padded_batch.py)
            points = scimba.to_numpy(points)
            if self.periodic[0]:
                points = np.concatenate([points, points[:pu]], axis=0)
            if self.periodic[1]:
                points = np.concatenate([points, points[:, :pv]], axis=1)
            nu, nv = points.shape[:2]
            out = _surface_kernel(
                pad_axis(pad_axis(points, bucket(nu), 0), bucket(nv), 1),
                pad_axis(self.knots_u, bucket(self.knots_u.shape[0])),
                pad_axis(self.knots_v, bucket(self.knots_v.shape[0])),
                nu,
                nv,
                pad_axis(scimba.to_numpy(uv), bucket(m)),
                self.degrees,
                n_deriv,
                self.periodic,
            )
            return cut_axis(out, m, axis=2)
        if self.periodic[0]:
            points = _wrapped(points, pu, 0)
        if self.periodic[1]:
            points = _wrapped(points, pv, 1)
        u = _parameter(uv[:, 0], self.periodic[0])
        v = _parameter(uv[:, 1], self.periodic[1])
        iu, du = local_basis(self.knots_u, pu, points.shape[0], u, n_deriv)
        iv, dv = local_basis(self.knots_v, pv, points.shape[1], v, n_deriv)
        local = points[iu[:, :, None], iv[:, None, :]]  # (m, pu+1, pv+1, d)
        return scimba.xp.einsum("ami,bmj,mijd->abmd", du, dv, local)

    def __call__(self, uv: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The surface at reference points.

        Args:
            uv: ``(m, 2)``.

        Returns:
            ``(m, d)``.
        """
        return self.derivatives(uv, 0)[0, 0]

    def jacobian(self, uv: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``dS / d(u, v)`` at reference points.

        Args:
            uv: ``(m, 2)``.

        Returns:
            ``(m, d, 2)``.
        """
        ders = self.derivatives(uv, 1)
        return scimba.xp.stack([ders[1, 0], ders[0, 1]], axis=-1)

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Image of one reference point, the interface of a patch mapping.

        Args:
            p: ``(2,)``.

        Returns:
            ``(d,)``.
        """
        return self(p[None, :])[0]


def clamped(curve: BSplineCurve) -> BSplineCurve:
    """A periodic curve as an open one on ``[0, 1]``, the same curve.

    The ends get multiplicity ``p`` by knot insertion; then the curve
    interpolates its first and last control points (the same point).

    Args:
        curve: A curve, periodic or not (an open one is returned as is).

    Returns:
        An open :class:`BSplineCurve`.
    """
    if not curve.periodic:
        return curve
    p = curve.degree
    t = np.asarray(curve.knots)
    q = np.asarray(_wrapped(curve.control_points, p, 0))
    for end in (0.0, 1.0):
        s = multiplicity(t, end)
        if s < p:
            t, q = insert_knot(t, q, p, end, p - s)
    first0 = int(np.flatnonzero(np.isclose(t, 0.0, rtol=0.0, atol=1e-14))[0])
    first1 = int(np.flatnonzero(np.isclose(t, 1.0, rtol=0.0, atol=1e-14))[0])
    knots = np.concatenate([[0.0], t[first0 : first1 + p], [1.0]])
    return BSplineCurve(q[first0 - 1 : first1], knots, p)


def join_curves(curves: Any, breaks: Any, tol: float = 1e-9) -> BSplineCurve:
    """Clamped curves laid end to end, one curve on ``[0, 1]`` (``numpy``).

    The same geometry, piece ``k`` on ``[breaks[k], breaks[k + 1]]``; the
    joints are ``C^0`` (multiplicity ``p``), which is what a curve with
    corners needs (a separatrix through its X-point).

    Args:
        curves: Open (clamped) :class:`BSplineCurve` s of one degree, each
            starting where the previous one ends.
        breaks: ``(k + 1,)`` increasing, from 0 to 1.
        tol: Largest gap allowed between consecutive pieces.

    Returns:
        The joined curve.

    Raises:
        ValueError: If a piece is periodic or does not start where the
            previous one ends.
    """
    curves = list(curves)
    p = curves[0].degree
    points = [np.asarray(curves[0].control_points)]
    for previous, curve in zip(curves, curves[1:]):
        if curve.periodic or previous.periodic:
            raise ValueError("join clamped curves only (see `clamped`)")
        start = np.asarray(curve.control_points[0])
        gap = np.linalg.norm(start - np.asarray(previous.control_points[-1]))
        if gap > tol:
            raise ValueError(f"the pieces do not meet: a gap of {gap:.3g}")
        points.append(np.asarray(curve.control_points)[1:])
    knots = join_knots([np.asarray(c.knots) for c in curves], p, breaks)
    return BSplineCurve(np.concatenate(points), knots, p)


def reverse_curve(curve: BSplineCurve) -> BSplineCurve:
    """The same curve run backwards: ``C_rev(t) = C(1 - t)``.

    Args:
        curve: A curve.

    Returns:
        The reversed curve (knots ``1 - t`` reversed, control points
        reversed).
    """
    p = curve.degree
    knots = 1.0 - np.asarray(curve.knots)[::-1]
    points = np.asarray(curve.control_points)[::-1]
    if curve.periodic:  # the extended vector reversed is shifted by p
        points = np.roll(points, p, axis=0)
    return BSplineCurve(points, knots, p, curve.periodic)


def split_curve(curve: BSplineCurve, u: float) -> tuple[BSplineCurve, BSplineCurve]:
    """An open curve cut at ``u`` into two, each reparametrised on ``[0, 1]``.

    Exact: the knot ``u`` is inserted up to multiplicity ``p``, where the
    curve passes through a control point, and each side keeps its knots
    (rescaled).

    Args:
        curve: An open (clamped) curve.
        u: The cut, in ``(0, 1)``.

    Returns:
        ``(left, right)``: ``left(t) = curve(u t)``, ``right(t) =
        curve(u + (1 - u) t)``.

    Raises:
        ValueError: If the curve is periodic or ``u`` is not inside.
    """
    if curve.periodic:
        raise ValueError("split an open curve (see `clamped`)")
    if not 0.0 < u < 1.0:
        raise ValueError(f"the cut {u} is not inside (0, 1)")
    p = curve.degree
    t = np.asarray(curve.knots)
    q = np.asarray(curve.control_points)
    s = multiplicity(t, u)
    if s < p:
        t, q = insert_knot(t, q, p, u, p - s)
    first = int(np.flatnonzero(np.isclose(t, u, rtol=0.0, atol=1e-14))[0])
    # basis functions 0 .. first - 1 live left of u, first - 1 .. right of it
    left_knots = np.concatenate([t[: first + p], [u]]) / u
    right_knots = (np.concatenate([[u], t[first:]]) - u) / (1.0 - u)
    left = BSplineCurve(q[:first], np.clip(left_knots, 0.0, 1.0), p)
    right = BSplineCurve(q[first - 1 :], np.clip(right_knots, 0.0, 1.0), p)
    return left, right


__all__ = [
    "BSplineCurve",
    "BSplineSurface",
    "basis_entries",
    "basis_matrix",
    "clamped",
    "greville",
    "insert_knot",
    "join_curves",
    "join_knots",
    "open_knots",
    "periodic_knots",
    "reverse_curve",
    "split_curve",
]
