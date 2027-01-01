"""Knot vectors: building them, reading them, locating a parameter in them.

A knot vector ``t`` of degree ``p`` carries ``n = len(t) - p - 1`` B-splines.
An *open* (clamped) vector repeats each end ``p + 1`` times; an interior break
repeated ``p - r`` times leaves the splines ``C^r`` there (``r = -1``: a jump).
A *periodic* vector is the extended one of a ``C^(p-1)`` spline of period 1
(``n + 2p + 1`` knots for ``n`` distinct control points).

Everything here is host ``numpy`` (structure, computed once) except
:func:`find_span`, which runs on ``scimba.xp`` inside traces.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import scimba

KNOT_TOL = 1e-14
"""Distance below which two knots are the same one (parameters in ``[0, 1]``)."""


def breakpoints(breaks: Any) -> np.ndarray:
    """``breaks`` as an increasing array from 0 to 1 (an int: that many cells).

    Args:
        breaks: Increasing values from 0 to 1, or a number of equal cells.

    Returns:
        ``(n_cells + 1,)`` floats.

    Raises:
        ValueError: If the values do not increase or do not run from 0 to 1.
    """
    if isinstance(breaks, (int, np.integer)):
        return np.linspace(0.0, 1.0, int(breaks) + 1)
    b = np.asarray(breaks, dtype=float)
    if b.ndim != 1 or len(b) < 2 or np.any(np.diff(b) <= 0.0):
        raise ValueError("breakpoints must be a strictly increasing 1D sequence")
    if b[0] != 0.0 or b[-1] != 1.0:
        raise ValueError("breakpoints must start at 0 and end at 1")
    return b


def knots_from_breaks(breaks: Any, degree: int, regularity: Any) -> np.ndarray:
    """Open knot vector with the interior breaks repeated ``p - r`` times.

    The general builder: any interval, ``r = -1`` allowed, one regularity per
    interior break (continuity caps). On ``linspace(0, 1, n + 1)`` and one
    ``r`` it is :func:`uniform_knots` (same operations, same bits).

    Args:
        breaks: Increasing break points ``(n_cells + 1,)``.
        degree: Degree ``p``.
        regularity: Continuity ``r`` at the interior breaks, ``-1 <= r <= p - 1``:
            one int, or one per interior break.

    Returns:
        The knot vector, ``p + 1`` copies of each end.

    Raises:
        ValueError: If the breaks do not increase or a regularity is out of range.
    """
    breaks = np.asarray(breaks, dtype=float)
    if breaks.ndim != 1 or breaks.size < 2 or np.any(np.diff(breaks) <= 0):
        raise ValueError(
            "breaks must be a strictly increasing 1D array of >= 2 points."
        )
    interior = breaks[1:-1]
    r = np.broadcast_to(np.asarray(regularity), interior.shape)
    if np.any(r < -1) or np.any(r > degree - 1):
        raise ValueError(
            f"regularity {np.unique(r)} out of range for degree {degree}: "
            f"expected -1 <= r <= {degree - 1}."
        )
    multiplicity = degree - r.astype(int)
    return np.concatenate(
        [
            np.full(degree + 1, breaks[0]),
            np.repeat(interior, multiplicity),
            np.full(degree + 1, breaks[-1]),
        ]
    )


def open_knots(breaks: Any, degree: int, regularity: int | None = None) -> np.ndarray:
    """Clamped knot vector on ``[0, 1]`` (the geometry convention).

    Args:
        breaks: The breakpoints (increasing, from 0 to 1), or a number of
            equal cells.
        degree: Polynomial degree ``p``.
        regularity: Continuity ``r`` at the interior breakpoints (each repeated
            ``p - r`` times); None: ``p - 1``, the maximal one.

    Returns:
        The knots, ``n + p + 1`` of them for ``n`` control points.

    Raises:
        ValueError: If the regularity is out of ``[0, p - 1]``.
    """
    p = int(degree)
    r = p - 1 if regularity is None else int(regularity)
    if not 0 <= r <= p - 1:
        raise ValueError(f"regularity {r} out of [0, {p - 1}] for degree {p}")
    return knots_from_breaks(breakpoints(breaks), p, r)


def periodic_knots(breaks: Any, degree: int) -> np.ndarray:
    """Extended knot vector of a periodic ``C^(p-1)`` spline of period 1.

    Args:
        breaks: The breakpoints (increasing, from 0 to 1), or a number of
            equal cells. Their number of cells is the number of control
            points.
        degree: Polynomial degree ``p``.

    Returns:
        ``n + 2p + 1`` knots, ``t_p = 0`` and ``t_(n+p) = 1``.

    Raises:
        ValueError: If there are fewer cells than ``p + 1``.
    """
    p = int(degree)
    b = breakpoints(breaks)
    n = len(b) - 1
    if n < p + 1:
        raise ValueError(f"a periodic spline of degree {p} needs {p + 1} cells")
    k = np.arange(-p, n + p + 1)
    return b[np.mod(k, n)] + np.floor_divide(k, n)


@functools.lru_cache(maxsize=128)
def uniform_knots(
    n_cells: int, degree: int, regularity: int, allow_discontinuous: bool = False
) -> np.ndarray:
    """Open knot vector of ``n_cells`` equal spans of ``[0, 1]`` (cached).

    Interior knots repeated ``p - r`` times (``r = 0``: C^0, the Q_p space).
    ``r = -1`` only with ``allow_discontinuous`` (de Rham factors).

    Args:
        n_cells: Number of knot spans.
        degree: Polynomial degree p.
        regularity: Continuity r at interior knots, ``0 <= r <= p - 1``, or
            ``-1`` with ``allow_discontinuous``.
        allow_discontinuous: Permit ``r = -1`` (de Rham factors).

    Returns:
        The knot vector, shape ``((n_cells - 1) * (p - r) + 2 (p + 1),)``
        (``p + 1`` copies of each end; 8 for one cell of degree 3).

    Raises:
        ValueError: If the regularity is out of range for that degree.
    """
    lowest = -1 if allow_discontinuous else 0
    if not lowest <= regularity <= degree - 1:
        raise ValueError(
            f"regularity {regularity} out of range for degree {degree}: "
            f"expected {lowest} <= r <= {degree - 1}. A negative regularity is "
            "the fully discontinuous space, which the DG path already serves "
            "(DiscontinuousDofMap); on a continuous formulation it has every "
            "cell's constant as a null mode and returns 1e32 or NaN. Pass "
            "allow_discontinuous=True if this is one factor of a de Rham "
            "component, where a jump is the point."
        )
    interior = np.repeat(np.linspace(0.0, 1.0, n_cells + 1)[1:-1], degree - regularity)
    return np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])


@functools.lru_cache(maxsize=128)
def uniform_n_functions(
    n_cells: int, degree: int, regularity: int, allow_discontinuous: bool = False
) -> int:
    """Number of B-splines of :func:`uniform_knots`.

    Args:
        n_cells: Number of knot spans.
        degree: Polynomial degree p.
        regularity: Continuity r at interior knots.
        allow_discontinuous: Permit ``r = -1``.

    Returns:
        ``n_cells (p - r) + r + 1``.
    """
    knots = uniform_knots(n_cells, degree, regularity, allow_discontinuous)
    return len(knots) - degree - 1


@functools.lru_cache(maxsize=128)
def uniform_first_index(
    n_cells: int, degree: int, regularity: int, allow_discontinuous: bool = False
) -> np.ndarray:
    """First non-zero B-spline of each span of :func:`uniform_knots`, ``(n_cells,)``.

    ``p + 1`` consecutive functions per span; the window advances by ``p - r``.

    Args:
        n_cells: Number of knot spans.
        degree: Polynomial degree p.
        regularity: Continuity r at interior knots.
        allow_discontinuous: Permit ``r = -1`` (unused: the formula holds).

    Returns:
        ``arange(n_cells) * (p - r)``.
    """
    return np.arange(n_cells) * (degree - regularity)


def n_functions(knots: np.ndarray, degree: int) -> int:
    """Number of B-splines of degree ``degree`` on ``knots``."""
    return len(knots) - degree - 1


def breaks_of(knots: np.ndarray) -> np.ndarray:
    """The distinct knots (the cell boundaries), increasing."""
    return np.unique(knots)


def first_index(knots: np.ndarray, degree: int) -> np.ndarray:
    """Index of the first non-zero B-spline on each span, ``(n_cells,)``.

    Equal to :func:`uniform_first_index` on uniform knots, and valid for any
    multiplicity pattern (the window start is read from the knots).
    """
    starts = breaks_of(knots)[:-1]
    return np.searchsorted(knots, starts, side="right") - 1 - degree


def reduced_knots(knots: np.ndarray) -> np.ndarray:
    """Knots of the derivative space: the first and the last knot removed."""
    return knots[1:-1]


def greville(knots: Any, degree: int) -> np.ndarray:
    """Greville abscissae ``(t_(i+1) + ... + t_(i+p)) / p``, one per B-spline.

    Args:
        knots: A knot vector (open or extended).
        degree: Polynomial degree ``p >= 1``.

    Returns:
        ``(n,)``.
    """
    t = np.asarray(knots, dtype=float)
    return np.lib.stride_tricks.sliding_window_view(t[1:-1], int(degree)).mean(axis=1)


def multiplicity(knots: Any, u: float, tol: float = KNOT_TOL) -> int:
    """How many knots lie within ``tol`` of ``u``.

    Args:
        knots: A knot vector.
        u: A parameter.
        tol: Absolute tolerance.

    Returns:
        The multiplicity of ``u`` (0 if it is not a knot).
    """
    return int(np.sum(np.isclose(knots, u, rtol=0.0, atol=tol)))


def join_knots(knot_vectors: Any, degree: int, breaks: Any) -> np.ndarray:
    """The knot vector of clamped pieces laid end to end on ``[0, 1]``.

    Piece ``k`` (clamped on ``[0, 1]``) is mapped affinely onto
    ``[breaks[k], breaks[k + 1]]``; each joint gets multiplicity ``p``, where
    the joined curve passes through the pieces' common end point (``C^0``).

    Args:
        knot_vectors: The pieces' clamped knot vectors.
        degree: Their degree ``p``.
        breaks: ``(k + 1,)`` increasing, from 0 to 1.

    Returns:
        The joined clamped knot vector.
    """
    p = int(degree)
    b = breakpoints(breaks)
    out = [np.zeros(p + 1)]
    for k, knots in enumerate(knot_vectors):
        interior = np.asarray(knots, dtype=float)[p + 1 : -(p + 1)]
        out.append(b[k] + (b[k + 1] - b[k]) * interior)
        out.append(np.full(p if k < len(knot_vectors) - 1 else p + 1, b[k + 1]))
    return np.concatenate(out)


def find_span(knots: Any, degree: int, n_basis: Any, t: Any, left: bool = False):
    """Index ``k`` of the span ``[t_k, t_(k+1))`` holding each ``t`` (``scimba.xp``).

    Traceable. With ``left``, the span ``(t_k, t_(k+1)]``: the limit from the
    left at a knot.

    Args:
        knots: The knot vector.
        degree: Polynomial degree ``p``.
        n_basis: Number of B-splines (may be traced).
        t: ``(m,)`` parameters.
        left: Limits from the left at the knots.

    Returns:
        ``(m,)`` span indices, clipped to ``[p, n_basis - 1]``.
    """
    side = "left" if left else "right"
    span = scimba.xp.searchsorted(knots, t, side=side) - 1
    return scimba.xp.clip(span, degree, n_basis - 1)


class PiecewiseAffine:
    """The reparametrisation ``u = phi(y)`` with ``phi(k / n) = b_k``.

    A uniform logical grid ``y`` in ``[0, 1]`` of ``n`` cells is sent onto the
    breaks of a knot vector; each cell is affine, so the per-span rows in the
    local coordinate ``s`` are the same in ``y`` and in ``u``. Composed into
    the patch map (``F o phi``) it leaves the mesh uniform; only the
    forward/inverse/derivative live here, in numpy.

    Args:
        breaks: Increasing break points ``(n_cells + 1,)``.
    """

    def __init__(self, breaks: Any):
        self.breaks = np.asarray(breaks, dtype=float)
        self.n_cells = len(self.breaks) - 1
        self.nodes = np.linspace(0.0, 1.0, self.n_cells + 1)

    def forward(self, y: Any) -> np.ndarray:
        """``u = phi(y)``."""
        return np.interp(y, self.nodes, self.breaks)

    def inverse(self, u: Any) -> np.ndarray:
        """``y = phi^-1(u)``."""
        return np.interp(u, self.breaks, self.nodes)

    def derivative(self, y: Any) -> np.ndarray:
        """``phi'(y) = n h_k`` on the cell of ``y``."""
        cell = np.clip(
            np.floor(np.asarray(y) * self.n_cells).astype(int), 0, self.n_cells - 1
        )
        return self.n_cells * np.diff(self.breaks)[cell]
