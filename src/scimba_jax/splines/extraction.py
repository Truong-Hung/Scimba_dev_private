"""Bezier extraction: each span's B-splines (or D-splines) in the Bernstein basis.

Row ``[k, a, :]`` of the extraction rows holds the Bernstein coefficients, in
the span's local coordinate ``s`` in ``[0, 1]``, of the ``a``-th B-spline
non-zero on span ``k``: ``N_(first[k] + a)(s) = rows[k, a] @ bernstein(s, p)``.
A cell of a spline space is then a Bernstein evaluation and a small matrix
product, the same for every cell of every patch.

The D-splines are the Curry-Schoenberg normalisation of the derivative
space: ``D_j = p / (t_(j+p+1) - t_(j+1)) B_j^(p-1)`` on the reduced knots
``t[1:-1]``, so that ``(sum_i c_i B_i)' = sum_j (c_(j+1) - c_j) D_j``.
"""

from __future__ import annotations

import functools

import numpy as np

import scimba
from scimba_jax.splines.bernstein import bernstein_inverse
from scimba_jax.splines.knots import (
    breaks_of,
    first_index,
    reduced_knots,
    uniform_first_index,
    uniform_knots,
    uniform_n_functions,
)


@functools.lru_cache(maxsize=128)
@scimba.constant_function
def uniform_bezier_rows(
    n_cells: int, degree: int, regularity: int, allow_discontinuous: bool = False
) -> np.ndarray:
    """Extraction rows of :func:`~.knots.uniform_knots`, ``(n_cells, p+1, p+1)``.

    Cached and a constant for ``torch.compile``; the rows of every uniform
    (block-structured) spline space.

    Args:
        n_cells: Number of knot spans.
        degree: Degree ``p``.
        regularity: Continuity ``r``.
        allow_discontinuous: Permit ``r = -1``.

    Returns:
        The rows.
    """
    from scipy.interpolate import BSpline

    order = degree
    knots = uniform_knots(n_cells, order, regularity, allow_discontinuous)
    first = uniform_first_index(n_cells, order, regularity, allow_discontinuous)
    n_total = uniform_n_functions(n_cells, order, regularity, allow_discontinuous)
    edges = np.linspace(0.0, 1.0, n_cells + 1)
    samples, inverse = bernstein_inverse(order)

    extraction = np.zeros((n_cells, order + 1, order + 1))
    for span in range(n_cells):
        x = edges[span] + samples * (edges[span + 1] - edges[span])
        values = np.zeros((order + 1, order + 1))
        for local in range(order + 1):
            coeffs = np.zeros(n_total)
            coeffs[first[span] + local] = 1.0
            values[local] = BSpline(knots, coeffs, order)(x)
        extraction[span] = values @ inverse
    return extraction


def dspline_scale(reduced: np.ndarray, reduced_degree: int) -> np.ndarray:
    """Curry-Schoenberg factors ``p / (t_(j+p+1) - t_(j+1))`` of the D-splines.

    Args:
        reduced: The reduced knots ``t[1:-1]``.
        reduced_degree: ``p - 1``.

    Returns:
        ``(n - 1,)``: the factor of each D-spline.
    """
    q = reduced_degree + 1
    return q / (reduced[q:] - reduced[:-q])


@functools.lru_cache(maxsize=128)
@scimba.constant_function
def uniform_dspline_rows(
    n_cells: int, degree: int, regularity: int, allow_discontinuous: bool = True
) -> np.ndarray:
    """Rows of the D-splines of degree ``degree`` on uniform knots.

    ``D_j = (q + 1) / (K_(j+q+1) - K_j) B_j`` on the knots ``K`` of the reduced
    factor (``q = degree``), i.e. the Curry-Schoenberg factors of the H1 space
    of degree ``degree + 1``.

    Args:
        n_cells: Number of knot spans.
        degree: Degree ``q`` of the reduced factor.
        regularity: Its continuity.
        allow_discontinuous: Permit ``r = -1`` (default: a reduced factor may
            be discontinuous).

    Returns:
        ``(n_cells, q + 1, q + 1)``.
    """
    knots = uniform_knots(n_cells, degree, regularity, allow_discontinuous)
    rows = np.asarray(uniform_bezier_rows(n_cells, degree, regularity, True))
    first = uniform_first_index(n_cells, degree, regularity, True)
    scale = dspline_scale(knots, degree)
    window = first[:, None] + np.arange(degree + 1)[None, :]
    return rows * scale[window][:, :, None]


def _uniform_signature(knots: np.ndarray, degree: int) -> tuple[int, int] | None:
    """``(n_cells, r)`` when ``knots`` is a :func:`uniform_knots` vector, else None."""
    breaks = breaks_of(knots)
    n_cells = len(breaks) - 1
    if not np.array_equal(breaks, np.linspace(0.0, 1.0, n_cells + 1)):
        return None
    if n_cells == 1:
        regularity = degree - 1
    else:
        regularity = degree - int(np.count_nonzero(knots == breaks[1]))
    if not -1 <= regularity <= degree - 1:
        return None
    if np.array_equal(uniform_knots(n_cells, degree, regularity, True), knots):
        return n_cells, regularity
    return None


def bezier_rows(knots: np.ndarray, degree: int, uniform_shortcut: bool = True):
    """Extraction rows of any open knot vector, ``(n_cells, p+1, p+1)``.

    One ``scipy`` design matrix for all the spans, no per-span loop;
    multiplicities are free. On a :func:`~.knots.uniform_knots` vector the
    cached :func:`uniform_bezier_rows` array itself is returned
    (bit-identical); ``uniform_shortcut=False`` forces the general path
    (equal to 1e-13).

    Args:
        knots: Knot vector of the degree-``degree`` space.
        degree: Degree ``p``.
        uniform_shortcut: Return the cached uniform rows when they apply.

    Returns:
        The rows.
    """
    from scipy.interpolate import BSpline

    if uniform_shortcut:
        signature = _uniform_signature(knots, degree)
        if signature is not None:
            n_cells, regularity = signature
            return np.asarray(uniform_bezier_rows(n_cells, degree, regularity, True))
    breaks = breaks_of(knots)
    n_cells = len(breaks) - 1
    samples, inverse = bernstein_inverse(degree)
    width = np.diff(breaks)
    x = (breaks[:-1, None] + width[:, None] * samples[None, :]).reshape(-1)
    design = BSpline.design_matrix(x, knots, degree)
    # p + 1 stored entries per point, on the columns first .. first + p
    values = design.data.reshape(n_cells, degree + 1, degree + 1)  # span, sample, fn
    return np.einsum("kso,sb->kob", values, inverse)


def dspline_rows(
    knots: np.ndarray, degree: int, density_in_y: bool = False
) -> np.ndarray:
    """Extraction rows of the D-splines of the degree-``degree`` space on ``knots``.

    The D-splines have degree ``p - 1`` on ``t[1:-1]``; the rows are those of
    the B-splines of that degree, each row scaled by its Curry-Schoenberg
    factor, in the parameter ``u`` of the knots. With ``density_in_y`` the
    rows are multiplied by ``n_cells * h_k`` (``phi'`` of the piecewise-affine
    reparametrisation ``u = phi(y)`` of the breaks), so that the function is
    the right density in the uniform coordinate ``y``: then the derivative of
    an H1 spline stays the ``+-1`` incidence whatever the breaks.

    Args:
        knots: Knot vector ``t`` of the H1 space of degree ``degree``.
        degree: Degree ``p >= 1`` of the H1 space.
        density_in_y: Express the density in the uniform coordinate.

    Returns:
        ``(n_cells, p, p)`` rows (degree ``p - 1``, so ``p`` functions per span).
    """
    reduced = reduced_knots(knots)
    q = degree - 1
    rows = bezier_rows(reduced, q)
    first = first_index(reduced, q)
    scale = dspline_scale(reduced, q)
    window = first[:, None] + np.arange(q + 1)[None, :]
    rows = rows * scale[window][:, :, None]
    if density_in_y:
        width = np.diff(breaks_of(knots))
        rows = rows * (len(width) * width)[:, None, None]
    return rows
