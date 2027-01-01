"""Spline spaces of ONE non-uniform patch: per-axis knots, rows, Greville points.

The glue between the 1D layer (:mod:`scimba_jax.splines`) and the patch: a
patch whose map is reparametrised (``mapping/reparametrised.py``) has a
uniform logical grid ``y`` and per-direction breaks ``b`` in the spline
parameter ``u = phi(y)``.
Everything here is host numpy on one axis; the callers (basis, DOF maps,
transfers, projections) ask for the same three things per axis and per
component: the knot vector of the component's factor, its per-span rows, and
whether the axis is a reduced one (a density: degree ``p - 1``).

Rows of a reduced factor carry ``phi'`` (``n_cells * h_k`` on span ``k``) so
that the function is the right density in ``y``; with the Piola map of the
mesh map ``F o phi`` the physical field is then the spline field in ``u``
mapped by ``F`` alone (NOTES). An axis whose breaks are exactly uniform keeps
the cached rows of ``splines.uniform_bezier_rows`` (bit-identical to a patch
without breaks).
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

from scimba_jax import splines
from scimba_jax.mapping.reparametrised import mesh_breaks, mesh_caps, uniform_breaks


def axis_caps(mesh: Any, axis: int) -> np.ndarray | None:
    """The continuity caps of one axis (``(n - 1,)`` ints), or ``None``.

    Args:
        mesh: A structured mesh.
        axis: Axis index.

    Returns:
        The caps of the interior breaks, or ``None`` when nothing is lowered.
    """
    caps = mesh_caps(mesh)
    return None if caps is None else caps[axis]


def axis_breaks(mesh: Any, axis: int) -> np.ndarray | None:
    """The breaks of one axis of a mesh, or ``None`` when that axis is uniform.

    An axis with uniform breaks but continuity caps returns its breaks: its
    rows are not the cached uniform ones.

    Args:
        mesh: A structured mesh.
        axis: Axis index.

    Returns:
        ``(n + 1,)`` breaks, or ``None`` for the uniform grid.
    """
    breaks = mesh_breaks(mesh)
    if breaks is None:
        return None
    if uniform_breaks(breaks[axis]) and axis_caps(mesh, axis) is None:
        return None
    return breaks[axis]


def axis_breaks_or_uniform(mesh: Any, axis: int) -> np.ndarray:
    """The breaks of one axis of a mesh, the uniform grid of ``[0, 1]`` included.

    Args:
        mesh: A structured mesh.
        axis: Axis index.

    Returns:
        ``(n + 1,)`` breaks.
    """
    breaks = axis_breaks(mesh, axis)
    if breaks is None:
        n = int(np.atleast_1d(mesh.n_cells)[axis])
        return np.linspace(0.0, 1.0, n + 1)
    return breaks


def effective_regularity(
    mesh: Any, axis: int, regularity: int, reduced: bool = False
) -> Any:
    """The regularity of a factor along one axis, with the mesh's caps applied.

    Args:
        mesh: A structured mesh.
        axis: Axis index.
        regularity: The factor's regularity (``r - 1`` on a reduced axis).
        reduced: Whether the factor is a reduced (degree ``p - 1``) one.

    Returns:
        ``regularity`` (an int) when the axis has no cap, else one int per
        interior break, ``min(regularity, cap - reduced)``.
    """
    caps = axis_caps(mesh, axis)
    if caps is None:
        return int(regularity)
    return np.minimum(int(regularity), caps - int(bool(reduced)))


def axis_knots(
    mesh: Any, axis: int, degree: int, regularity: int, reduced: bool = False
) -> np.ndarray:
    """The knot vector of a factor along one axis (breaks and caps applied).

    Args:
        mesh: A structured mesh.
        axis: Axis index.
        degree: The factor's degree.
        regularity: The factor's regularity (before the caps).
        reduced: Whether the factor is a reduced one.

    Returns:
        The open knot vector in the spline parameter ``u``.
    """
    breaks = axis_breaks(mesh, axis)
    if breaks is None:
        n_cells = int(np.atleast_1d(mesh.n_cells)[axis])
        return splines.uniform_knots(n_cells, degree, regularity, True)
    reg = effective_regularity(mesh, axis, regularity, reduced)
    return splines.knots_from_breaks(breaks, degree, reg)


def axis_count_first(
    mesh: Any, axis: int, degree: int, regularity: int, reduced: bool = False
) -> tuple[int, np.ndarray]:
    """Number of functions of a factor and the first one of each cell.

    Args:
        mesh: A structured mesh.
        axis: Axis index.
        degree: The factor's degree.
        regularity: The factor's regularity (before the caps).
        reduced: Whether the factor is a reduced one.

    Returns:
        ``(n_functions, first (n_cells,))``: on an axis without caps exactly
        ``splines.uniform_n_functions`` and ``splines.uniform_first_index``.
    """
    n_cells = int(np.atleast_1d(mesh.n_cells)[axis])
    if axis_caps(mesh, axis) is None:
        return (
            splines.uniform_n_functions(n_cells, degree, regularity, True),
            splines.uniform_first_index(n_cells, degree, regularity, True),
        )
    # the counts are the knot PATTERN's: read on integer breaks, so they need
    # no break value (a traced patch of reparametrised breaks has none)
    reg = effective_regularity(mesh, axis, regularity, reduced)
    knots = splines.knots_from_breaks(np.arange(n_cells + 1.0), degree, reg)
    return splines.n_functions(knots, degree), splines.first_index(knots, degree)


@functools.lru_cache(maxsize=256)
def _rows(key: bytes, degree: int, regularity: Any, reduced: bool, d_norm: bool):
    regularity = np.asarray(regularity) if isinstance(regularity, tuple) else regularity
    breaks = np.frombuffer(key, dtype=float)
    width = np.diff(breaks)
    if reduced and d_norm:
        knots = splines.knots_from_breaks(breaks, degree + 1, regularity + 1)
        rows = splines.dspline_rows(knots, degree + 1, density_in_y=True)
    else:
        knots = splines.knots_from_breaks(breaks, degree, regularity)
        rows = splines.bezier_rows(knots, degree, uniform_shortcut=False)
        if reduced:
            rows = rows * (len(width) * width)[:, None, None]
    rows.setflags(write=False)
    return rows


def axis_rows(
    breaks: np.ndarray, degree: int, regularity: int, reduced: bool, d_norm: bool
) -> np.ndarray:
    """Per-span Bernstein-to-spline rows of one axis of a component.

    Args:
        breaks: The axis breaks (non-uniform), ``(n + 1,)``.
        degree: The factor's degree (``p - 1`` on a reduced axis).
        regularity: The factor's regularity (``r - 1`` on a reduced axis): an
            int, or one per interior break (caps applied).
        reduced: Whether the axis is a density (degree one below the H1 one).
        d_norm: D-spline normalisation of the reduced factor.

    Returns:
        ``(n, degree + 1, degree + 1)`` rows, read-only and cached.
    """
    key = np.ascontiguousarray(breaks, dtype=float).tobytes()
    reg = (
        int(regularity)
        if np.ndim(regularity) == 0
        else tuple(int(v) for v in np.asarray(regularity))
    )
    return _rows(key, int(degree), reg, bool(reduced), bool(d_norm))


def mesh_axis_rows(
    mesh: Any,
    axis: int,
    degree: int,
    regularity: int,
    reduced: bool,
    d_norm: bool,
) -> np.ndarray | None:
    """:func:`axis_rows` of a mesh axis, or ``None`` for a uniform uncapped axis.

    Args:
        mesh: A structured mesh.
        axis: Axis index.
        degree: The factor's degree.
        regularity: The factor's regularity (before the caps).
        reduced: Whether the axis is a density.
        d_norm: D-spline normalisation of the reduced factor.

    Returns:
        The rows, or ``None`` (the caller keeps the cached uniform rows).
    """
    breaks = axis_breaks(mesh, axis)
    if breaks is None:
        return None
    reg = effective_regularity(mesh, axis, regularity, reduced)
    return axis_rows(breaks, degree, reg, reduced, d_norm)


def factor_knots(
    breaks: np.ndarray, degree: int, regularity: int, reduced: bool, d_norm: bool
) -> tuple[np.ndarray, int]:
    """Knot vector and degree whose insertion matrices transfer this factor.

    The B family of a full axis uses its own knots; a reduced axis transfers by
    the D family of the H1 knots one degree up (``d_norm``), or by the B family
    of its own knots.

    Args:
        breaks: The axis breaks, ``(n + 1,)``.
        degree: The factor's degree.
        regularity: The factor's regularity.
        reduced: Whether the axis is a density.
        d_norm: D-spline normalisation.

    Returns:
        ``(knots, degree)`` of the knot-insertion call and the family it takes
        is ``"d"`` when ``reduced and d_norm``, else ``"b"``.
    """
    if reduced and d_norm:
        return splines.knots_from_breaks(
            breaks, degree + 1, np.asarray(regularity) + 1
        ), (degree + 1)
    return splines.knots_from_breaks(breaks, degree, regularity), degree


def greville_logical(
    mesh: Any, axis: int, degree: int, regularity: int, reduced: bool = False
) -> np.ndarray:
    """Greville abscissae of one factor of a mesh axis, in the LOGICAL coordinate ``y``.

    Degree 0 has no interior knot: the midpoint of each span. On a patch with
    non-uniform breaks the abscissae are those of the knots in ``u``, sent back
    through ``phi^-1`` (the mesh map takes ``y``); otherwise they are the
    uniform ones of ``splines.uniform_knots``, as before.

    Args:
        mesh: The structured mesh.
        axis: Axis index.
        degree: Degree of the factor.
        regularity: Regularity of the factor (``-1`` allowed).
        reduced: Whether the factor is a reduced one (its caps one lower).

    Returns:
        ``(N,)`` abscissae.
    """
    breaks = axis_breaks(mesh, axis)
    knots = axis_knots(mesh, axis, degree, regularity, reduced)
    if degree > 0:
        u = splines.greville(knots, degree)
    else:
        u = 0.5 * (knots[:-1] + knots[1:])
    if breaks is None:
        return u
    return np.interp(u, breaks, np.linspace(0.0, 1.0, len(breaks)))


class SplineDerhamProjections:
    """Commuting projections ``Pi_k`` of one patch: tensor products of the 1D ones.

    On the logical forms (the spline parameter ``u``) and the D-spline
    normalisation: ``Pi_0`` interpolates at the Greville points, a 1-form
    component histopolates along its reduced axis and interpolates along the
    others, a top form histopolates along every axis
    (:class:`~scimba_jax.splines.SplineProjections1D`
    per axis, banded, factorised once and cached by the knot bytes). They
    commute with the incidence ``D`` of the complex exactly, patch by patch.

    Args:
        knots: One knot vector per axis, of the H1 space, or the 1D
            projections of an axis (``splines.PeriodicSplineComplex1D``).
        degree: The H1 degree ``p`` (or one per axis).
        n_gauss: Gauss points per piece of a Greville interval (``p + 2`` by
            default): the commutation is exact up to the quadrature error of
            the data's integrals.
    """

    def __init__(self, knots: Any, degree: Any, n_gauss: int | None = None):
        self.dim = len(knots)
        degrees = (int(degree),) * self.dim if np.ndim(degree) == 0 else tuple(degree)
        self.degrees = degrees
        self.axes = [  # an axis given as projections (a periodic one) is kept
            k if hasattr(k, "integrate") else splines.projections_1d(k, p, n_gauss)
            for k, p in zip(knots, degrees)
        ]

    @classmethod
    def from_breaks(cls, breaks: Any, degree: int, regularity: int):
        """The projections of a patch given its break vectors (uniform: ``linspace``).

        Args:
            breaks: One break vector per axis, or an int per axis (cells of a
                uniform axis).
            degree: ``p``.
            regularity: ``r``.

        Returns:
            The projections.
        """
        knots = []
        for b in breaks:
            if np.ndim(b) == 0:
                b = np.linspace(0.0, 1.0, int(b) + 1)
            knots.append(splines.knots_from_breaks(b, degree, regularity))
        return cls(knots, degree)

    def counts(self, reduced: tuple[bool, ...]) -> tuple[int, ...]:
        """Coefficients per axis of a factor family (``n - 1`` on reduced axes)."""
        return tuple(a.n - int(r) for a, r in zip(self.axes, reduced))

    def project(self, f: Any, reduced: tuple[bool, ...]) -> np.ndarray:
        """Coefficients of the projection of a scalar function, flat in C order.

        Args:
            f: Vectorised callable ``(N, dim) -> (N,)`` of the spline
                parameter (the logical component of the form).
            reduced: Per axis, histopolation (True) or interpolation (False).

        Returns:
            The coefficients ``(prod(counts),)``.
        """
        grids = [a.points if r else a.greville for a, r in zip(self.axes, reduced)]
        mesh = np.meshgrid(*grids, indexing="ij")
        values = np.asarray(
            f(np.stack([m.reshape(-1) for m in mesh], axis=-1)), dtype=float
        ).reshape(*[len(g) for g in grids])
        for d, (a, r) in enumerate(zip(self.axes, reduced)):
            values = np.moveaxis(values, d, 0)
            shape = values.shape
            values = values.reshape(shape[0], -1)
            if r:
                values = a.histopolate_integrals(a.integrate @ values)
            else:
                values = a.interpolate_values(values)
            values = np.moveaxis(values.reshape((-1,) + shape[1:]), 0, d)
        return values.reshape(-1)

    def pi0(self, f: Any) -> np.ndarray:
        """``Pi_0`` of a scalar function (H1 coefficients)."""
        return self.project(f, (False,) * self.dim)

    def pi_vector(self, f: Any, kind: str) -> np.ndarray:
        """``Pi_1`` of a field ``f: (N, dim) -> (N, dim)`` of logical components.

        Args:
            f: Logical components: the covariant ones for ``"hcurl"``, the
                flux densities for ``"hdiv"``.
            kind: ``"hcurl"`` or ``"hdiv"``.

        Returns:
            The coefficients, components end to end.
        """
        out = []
        for c in range(self.dim):
            if kind == "hcurl":
                reduced = tuple(d == c for d in range(self.dim))
            else:
                reduced = tuple(d != c for d in range(self.dim))
            out.append(self.project(lambda x, c=c: f(x)[:, c], reduced))
        return np.concatenate(out)

    def pi_top(self, f: Any) -> np.ndarray:
        """``Pi_2`` (2D) or ``Pi_3`` of a top-form density (L2 coefficients)."""
        return self.project(f, (True,) * self.dim)


def traced_collocation(
    mesh: Any, axis: int, degree: int, regularity: int, reduced: bool, which: Any
) -> Any:
    """Every function of a factor at the Greville abscissae ``which``, traced.

    The traced twin of ``design_rows(knots, p, greville(knots, p)[which])`` on
    a reparametrised patch whose break leaves may be tracers: the knots are
    ``breaks[index]`` (the integer pattern on the host), the Greville points
    their sliding means, the span of each point a ``searchsorted`` on the
    traced knots and its values Cox-de Boor (``splines.cox_de_boor_rows``).

    Args:
        mesh: A reparametrised mesh.
        axis: Axis index.
        degree: The factor's degree ``p >= 1``.
        regularity: The factor's regularity (before the caps).
        reduced: Whether the factor is a reduced one.
        which: ``(m,)`` host indices of the functions whose Greville points
            are wanted.

    Returns:
        ``(m, n_functions)`` backend array.
    """
    import scimba
    from scimba_jax.mapping.reparametrised import mesh_break_leaves

    xp = scimba.xp
    breaks = mesh_break_leaves(mesh)[axis]
    n_cells = int(np.atleast_1d(mesh.n_cells)[axis])
    reg = effective_regularity(mesh, axis, regularity, reduced)
    key = int(reg) if np.ndim(reg) == 0 else tuple(int(v) for v in np.asarray(reg))
    index, _ = splines.knot_pattern(n_cells, degree, key)
    knots = breaks[xp.asarray(index)]
    n = len(index) - degree - 1
    which = np.asarray(which, dtype=np.int64)
    window = which[:, None] + 1 + np.arange(degree)[None, :]
    u = xp.mean(knots[xp.asarray(window)], axis=1)  # (m,) Greville points
    span = splines.find_span(knots, degree, n, u)
    values = splines.cox_de_boor_rows(knots, span, u, degree)  # (p + 1, m)
    rows = xp.arange(len(which))[:, None]
    cols = span[:, None] - degree + xp.arange(degree + 1)[None, :]
    out = xp.zeros((len(which), n), dtype=values.dtype)
    return scimba.at(out)[rows, cols].set(values.T)
