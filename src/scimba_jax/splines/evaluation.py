"""B-spline values and derivatives at parameters, on the host or in a trace.

Three evaluators, one per use:

- :func:`local_basis` (``scimba.xp``, one compiled kernel): the ``p + 1``
  B-splines non-zero at each parameter and their derivatives, by algorithm
  A2.3 of *The NURBS Book* (Cox-de Boor with derivatives). Geometry
  (curves, surfaces, field mappings) and the host helpers
  :func:`basis_entries` / :func:`basis_matrix` use it.
- :func:`design_rows` (host, ``scipy``): dense rows of all the B-splines
  at points, for set-up code that wants a matrix (cell maps, collocation).
- :func:`cox_de_boor_rows` (``scimba.xp``, traced knots): the ``p + 1``
  values on one span from knots that are themselves traced, so that patches
  with different breaks can share one compiled program
  (:func:`knot_pattern` keeps the integer structure on the host).
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

import scimba
from scimba_jax.splines.knots import find_span, first_index, knots_from_breaks
from scimba_jax.utils.padded_batch import bucket, cut_axis, is_concrete, pad_axis


def basis_derivatives(knots: Any, degree: int, span: Any, t: Any, n_deriv: int) -> Any:
    """The ``p + 1`` basis functions non-zero at ``t`` and their derivatives.

    Algorithm A2.3 of Piegl and Tiller, *The NURBS Book*, vectorised over
    ``t`` (``scimba.xp``).

    Args:
        knots: The knot vector.
        degree: Polynomial degree ``p``.
        span: ``(m,)`` span of each parameter (:func:`~.knots.find_span`).
        t: ``(m,)`` parameters.
        n_deriv: Highest derivative.

    Returns:
        ``(n_deriv + 1, m, p + 1)``: ``[k, :, j]`` is the ``k``-th derivative of
        ``N_(span - p + j)``.
    """
    p = degree
    xp = scimba.xp
    one = xp.ones_like(t)
    zero = xp.zeros_like(t)
    left = [zero] + [t - knots[span + 1 - j] for j in range(1, p + 1)]
    right = [zero] + [knots[span + j] - t for j in range(1, p + 1)]
    # ndu[j][r]: upper triangle the basis functions, lower the knot differences.
    ndu = [[zero] * (p + 1) for _ in range(p + 1)]
    ndu[0][0] = one
    for j in range(1, p + 1):
        saved = zero
        for r in range(j):
            ndu[j][r] = right[r + 1] + left[j - r]
            temp = ndu[r][j - 1] / ndu[j][r]
            ndu[r][j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j][j] = saved

    n_top = min(n_deriv, p)
    ders = [[ndu[j][p] for j in range(p + 1)]]
    ders += [[zero] * (p + 1) for _ in range(n_top)]
    for r in range(p + 1):
        a = [[one] + [zero] * p, [zero] * (p + 1)]
        s1, s2 = 0, 1
        for k in range(1, n_top + 1):
            d = zero
            rk, pk = r - k, p - k
            if r >= k:
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk]
                d = a[s2][0] * ndu[rk][pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if r - 1 <= pk else p - r
            for j in range(j1, j2 + 1):
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j]
                d = d + a[s2][j] * ndu[rk + j][pk]
            if r <= pk:
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r]
                d = d + a[s2][k] * ndu[r][pk]
            ders[k][r] = d
            s1, s2 = s2, s1
    for k in range(1, n_top + 1):
        factor = math.factorial(p) / math.factorial(p - k)
        ders[k] = [factor * v for v in ders[k]]
    ders += [[zero] * (p + 1) for _ in range(n_deriv - n_top)]
    return xp.stack([xp.stack(row, axis=-1) for row in ders])


@functools.partial(scimba.jit, static_argnames=("degree", "n_deriv", "left"))
def local_basis_kernel(knots, n_basis, t, degree, n_deriv, left):
    """The work of :func:`local_basis` in one compiled call (``n_basis`` traced)."""
    span = find_span(knots, degree, n_basis, t, left)
    ders = basis_derivatives(knots, degree, span, t, n_deriv)
    index = span[:, None] - degree + scimba.xp.arange(degree + 1)[None, :]
    return index, ders


def local_basis(
    knots: Any, degree: int, n_basis: Any, t: Any, n_deriv: int, left: bool = False
) -> tuple:
    """Span indices ``(m, p + 1)`` and derivatives ``(n_deriv + 1, m, p + 1)``.

    Concrete inputs are padded (knots and parameters, by their last entry) to
    a few lengths (:mod:`~scimba_jax.utils.padded_batch`): the spans only read
    knots below ``n_basis + p``, so the padded knots change nothing.

    Args:
        knots: The knot vector.
        degree: Polynomial degree ``p``.
        n_basis: Number of B-splines (extended count if periodic).
        t: ``(m,)`` parameters.
        n_deriv: Highest derivative.
        left: Limits from the left at the knots.

    Returns:
        ``(index, ders)``.
    """
    m = t.shape[0]
    if m == 0 or not is_concrete(knots, t):
        return local_basis_kernel(knots, n_basis, t, degree, n_deriv, left)
    index, ders = local_basis_kernel(
        pad_axis(knots, bucket(knots.shape[0])),
        int(n_basis),
        pad_axis(t, bucket(m)),
        degree,
        n_deriv,
        left,
    )
    return cut_axis(index, m), cut_axis(ders, m, axis=1)


def basis_entries(
    knots: Any,
    degree: int,
    t: Any,
    n_deriv: int = 0,
    periodic: bool = False,
    left: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """The non-zero basis values at ``t``: column indices and values (``numpy``).

    Args:
        knots: The knot vector (extended if periodic).
        degree: Polynomial degree ``p``.
        t: ``(m,)`` parameters.
        n_deriv: Highest derivative.
        periodic: Columns folded onto the ``n`` distinct control points.
        left: Limits from the left at the knots (one side of a joint).

    Returns:
        ``(columns, values, n)``: ``(m, p + 1)`` column indices,
        ``(n_deriv + 1, m, p + 1)`` values, and the number of columns.
    """
    knots_x = np.asarray(knots, dtype=float)
    p = int(degree)
    n_ext = len(knots) - p - 1
    t_x = np.atleast_1d(np.asarray(t, dtype=float))
    if periodic:
        t_x = t_x - np.floor(t_x)
    index, ders = local_basis(knots_x, p, n_ext, t_x, n_deriv, left)
    n = n_ext - p if periodic else n_ext
    return np.mod(np.asarray(index), n), np.asarray(ders), n


def basis_matrix(
    knots: Any,
    degree: int,
    t: Any,
    n_deriv: int = 0,
    periodic: bool = False,
    left: bool = False,
) -> np.ndarray:
    """The basis functions and derivatives at ``t``, as dense matrices.

    For assembling small least-squares or interpolation systems (``numpy``).

    Args:
        knots: The knot vector (extended if periodic).
        degree: Polynomial degree ``p``.
        t: ``(m,)`` parameters.
        n_deriv: Highest derivative.
        periodic: Columns folded onto the ``n`` distinct control points.
        left: Limits from the left at the knots (one side of a joint).

    Returns:
        ``(n_deriv + 1, m, n)``.
    """
    columns, values, n = basis_entries(knots, degree, t, n_deriv, periodic, left)
    out = np.zeros((n_deriv + 1, len(columns), n))
    rows = np.broadcast_to(np.arange(len(columns))[:, None], columns.shape)
    for k in range(n_deriv + 1):
        np.add.at(out[k], (rows, columns), values[k])
    return out


def design_rows(knots: Any, degree: int, x: Any, nu: int = 0) -> np.ndarray:
    """``(len(x), n)`` dense B-spline rows (``nu``-th derivative), ``scipy``.

    The points are clipped to ``[t_p, t_n]`` (open knots).

    Args:
        knots: An open knot vector.
        degree: Degree ``p``.
        x: Points.
        nu: Derivative order (needs the knots to allow it).

    Returns:
        The rows.
    """
    from scipy.interpolate import BSpline

    knots = np.asarray(knots, dtype=float)
    n = knots.size - degree - 1
    x = np.clip(np.asarray(x, dtype=float), knots[degree], knots[n])
    if nu == 0:
        return BSpline.design_matrix(x, knots, degree).toarray()
    return BSpline(knots, np.eye(n), degree).derivative(nu)(x)


def evaluate_spline(
    knots: np.ndarray, coefficients: np.ndarray, degree: int, x: Any
) -> np.ndarray:
    """Value of ``sum_i c_i B_i`` at ``x`` (``scipy``, for checks).

    Args:
        knots: Knot vector.
        coefficients: B-spline coefficients.
        degree: Degree.
        x: Points.

    Returns:
        The values (NaN outside the knots).
    """
    from scipy.interpolate import BSpline

    return BSpline(knots, coefficients, degree, extrapolate=False)(x)


# ── Traced knots: one program for patches with different breaks ─────────────


@functools.lru_cache(maxsize=256)
def knot_pattern(n_cells: int, degree: int, regularity: Any) -> tuple:
    """Integer structure of an open knot vector: break index per knot, span per cell.

    The knots of a patch are ``breaks[index]``; the B-splines non-zero on
    cell ``c`` are ``span[c] - p .. span[c]``. Only these integers depend on
    ``(n_cells, p, r)``; the break values can then be traced
    (:func:`cox_de_boor_rows`).

    Args:
        n_cells: Number of cells.
        degree: Degree ``p``.
        regularity: One int, or a tuple with one per interior break.

    Returns:
        ``(index (n_knots,), span (n_cells,))`` int arrays, read-only.
    """
    reg = np.asarray(regularity) if isinstance(regularity, tuple) else regularity
    index = knots_from_breaks(np.arange(n_cells + 1.0), degree, reg).astype(np.int64)
    span = first_index(index.astype(float), degree) + degree
    index.setflags(write=False)
    span.setflags(write=False)
    return index, span


def cox_de_boor_rows(knots: Any, span: Any, u: Any, degree: int) -> Any:
    """The ``p + 1`` B-splines ``N_(span-p) .. N_span`` at ``u`` (``scimba.xp``).

    Cox-de Boor triangle (algorithm A2.2 of *The NURBS Book*) on knots that
    may be traced: no host value of the knots is read, so one compiled
    program serves every patch of one :func:`knot_pattern`.

    Args:
        knots: The knot vector, possibly traced.
        span: The span index ``i`` with ``t_i <= u < t_(i+1)`` (may be traced).
        u: The parameter (scalar or batch).
        degree: Degree ``p``.

    Returns:
        ``(p + 1,) + u.shape``.
    """
    xp = scimba.xp
    p = degree
    values = [xp.ones_like(u)]
    left, right = [None] * (p + 1), [None] * (p + 1)
    for j in range(1, p + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = xp.zeros_like(u)
        new = []
        for r in range(j):
            temp = values[r] / (right[r + 1] + left[j - r])
            new.append(saved + right[r + 1] * temp)
            saved = left[j - r] * temp
        new.append(saved)
        values = new
    return xp.stack(values)


def cell_rows(
    breaks: Any,
    cell: Any,
    s: Any,
    degree: int,
    regularity: Any,
    reduced: bool = False,
    d_norm: bool = False,
) -> Any:
    """The B-splines (or D-splines) of a factor on one cell, at local ``s`` (traced).

    The traced twin of the host rows of ``basis/spline_patch.py``
    (``axis_rows(...)[cell] @ bernstein(s)``, equal to 3e-14 with continuity
    caps): ``breaks`` may be a tracer, the integer pattern is host.

    Args:
        breaks: ``(n_cells + 1,)`` break values (possibly traced).
        cell: Cell index (may be traced).
        s: Local coordinate in ``[0, 1]``.
        degree: The factor's degree (``p - 1`` on a reduced axis).
        regularity: The factor's regularity: an int or a tuple per interior break.
        reduced: A density axis: the values carry ``phi' = n h_cell``.
        d_norm: D-spline normalisation of a reduced factor.

    Returns:
        ``(degree + 1,) + s.shape``.
    """
    xp = scimba.xp
    n = breaks.shape[0] - 1
    as_key = regularity if np.ndim(regularity) == 0 else tuple(np.asarray(regularity))
    if reduced and d_norm:
        up = (
            int(regularity) + 1
            if np.ndim(regularity) == 0
            else tuple(int(v) + 1 for v in np.asarray(regularity))
        )
        index = knot_pattern(n, degree + 1, up)[0][1:-1]
        span = knot_pattern(n, degree, as_key)[1]
    else:
        index, span = knot_pattern(n, degree, as_key)
    t = breaks[index]
    i = xp.asarray(span)[cell]
    lo, hi = breaks[cell], breaks[cell + 1]
    values = cox_de_boor_rows(t, i, lo + s * (hi - lo), degree)
    if reduced:
        if d_norm:
            q = degree + 1
            js = i - degree + xp.arange(degree + 1)
            factor = q / (t[js + q] - t[js])
            values = values * factor.reshape((-1,) + (1,) * (values.ndim - 1))
        values = values * n * (hi - lo)
    return values
