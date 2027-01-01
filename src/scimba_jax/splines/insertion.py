"""Knot insertion: the same spline on more knots.

- :func:`insert_knot` (Boehm, *The NURBS Book* A5.1): one knot into a
  curve's control points, for geometry (clamping, splitting, conforming
  patches, :func:`restrict`).
- :func:`knot_insertion_matrix` (Oslo, Lyche-Morken): the sparse
  prolongation of a whole refinement, for the B-splines and for the
  D-splines (it commutes with the 1D derivative), for multigrid transfers.
- :func:`bspline_prolong_1d`: the dense uniform-refinement prolongation of
  the block-structured ``SplineTransfer`` (``scipy`` insertion of knots
  rounded to 12 digits: within 1e-12 of the exact Oslo matrix; kept as is so
  that the existing transfers do not move).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from scimba_jax.splines.extraction import dspline_scale
from scimba_jax.splines.knots import (
    KNOT_TOL,
    multiplicity,
    uniform_knots,
    uniform_n_functions,
)


def insert_knot(
    knots: Any, control_points: Any, degree: int, u: float, times: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Boehm's knot insertion (``numpy``): same curve, one more knot.

    Algorithm A5.1 of *The NURBS Book*. Works on open and on extended
    (periodic, with the control points wrapped) knot vectors alike. A ``u``
    within ``1e-14`` (times the parameter length, at least 1) of an existing
    knot is that knot, whose multiplicity is raised: the result is then exact
    for any ``u``, round-off ones included.

    Args:
        knots: ``(n + p + 1,)``.
        control_points: ``(n, ...)``; the trailing axes are carried along.
        degree: Polynomial degree ``p``.
        u: The knot to insert.
        times: How many times.

    Returns:
        ``(knots, control_points)`` with ``times`` more entries.

    Raises:
        ValueError: If ``u`` is outside the span of the knots or its
            multiplicity would exceed ``p``.
    """
    t = np.asarray(knots, dtype=float)
    q = np.asarray(control_points, dtype=float)
    p = int(degree)
    n = len(t) - p - 1
    # A knot within round-off of an existing one is that knot: the span search
    # and the multiplicity must agree on which interval ``u`` is in.
    tol = KNOT_TOL * max(float(t[n] - t[p]), 1.0)
    near = np.abs(t - u) <= tol
    s = int(np.sum(near))
    if s:
        u = float(t[near].max())
    k = int(np.searchsorted(t, u, side="right")) - 1  # t[k] <= u < t[k + 1]
    if u < t[p] or k > n:
        raise ValueError(f"knot {u} outside [{t[p]}, {t[n]}]")
    if s + times > p:
        raise ValueError(f"multiplicity {s + times} would exceed the degree {p}")
    for _ in range(times):
        new = np.empty((len(q) + 1,) + q.shape[1:])
        new[: k - p + 1] = q[: k - p + 1]
        new[k - s + 1 :] = q[k - s :]
        for i in range(k - p + 1, k - s + 1):
            alpha = (u - t[i]) / (t[i + p] - t[i])
            new[i] = alpha * q[i] + (1.0 - alpha) * q[i - 1]
        t = np.insert(t, k + 1, u)
        q = new
        k, s = k + 1, s + 1
    return t, q


def restrict(
    knots: Any, control_points: Any, degree: int, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray]:
    """An open B-spline direction restricted to ``[lo, hi]``, rescaled to ``[0, 1]``.

    The ends are inserted up to multiplicity ``p`` (the curve then passes
    through a control point there), as ``split_curve`` does; exact.

    Args:
        knots: An open knot vector on ``[0, 1]``.
        control_points: ``(n, ...)``.
        degree: Degree ``p``.
        lo: Start of the piece.
        hi: End of the piece.

    Returns:
        ``(knots, control_points)`` of the piece, clamped on ``[0, 1]``.
    """
    p = degree
    t, q = np.asarray(knots, dtype=float), np.asarray(control_points, dtype=float)
    for u in (lo, hi):
        if 0.0 < u < 1.0:
            s = multiplicity(t, u)
            if s < p:
                t, q = insert_knot(t, q, p, u, p - s)
    eps = KNOT_TOL
    interior = t[(t > lo + eps) & (t < hi - eps)]
    new = np.concatenate([np.full(p + 1, lo), interior, np.full(p + 1, hi)])
    n_new = len(new) - p - 1
    i0 = 0
    if lo > 0.0:
        i0 = int(np.flatnonzero(np.isclose(t, lo, rtol=0.0, atol=eps))[0]) - 1
    return (new - lo) / (hi - lo), q[i0 : i0 + n_new]


def _oslo(coarse: np.ndarray, fine: np.ndarray, degree: int) -> sp.csr_matrix:
    """Oslo coefficients: coarse B-spline ``i`` is ``sum_j alpha_ij`` fine ``j``.

    The Lyche-Morken recurrence on sparse COO triplets: banded all along,
    ``O((N + M) p)`` memory, no dense matrix and no insertion loop.
    """
    tau, t = coarse, fine
    nt, nf = len(tau), len(t)
    j = np.arange(nf - 1)
    i = np.searchsorted(tau, t[:-1], side="right") - 1
    keep = i <= nt - 2
    alpha = sp.coo_matrix(
        (np.ones(keep.sum()), (i[keep], j[keep])), shape=(nt - 1, nf - 1)
    ).tocsr()

    def ratio(num, den):
        return np.divide(num, den, out=np.zeros_like(num), where=den != 0)

    for k in range(2, degree + 2):
        old = alpha.tocoo()
        n_rows, n_cols = nt - k, nf - k
        shape = (n_rows, n_cols)
        # entry (i, j) of the old matrix feeds new (i, j) with a, new (i-1, j) with b
        ok = (old.row <= n_rows - 1) & (old.col <= n_cols - 1)
        r, c, v = old.row[ok], old.col[ok], old.data[ok]
        a = ratio(t[c + k - 1] - tau[r], tau[r + k - 1] - tau[r])
        first = sp.coo_matrix((a * v, (r, c)), shape=shape)
        ok = (old.row >= 1) & (old.col <= n_cols - 1)
        r, c, v = old.row[ok] - 1, old.col[ok], old.data[ok]
        b = ratio(tau[r + k] - t[c + k - 1], tau[r + k] - tau[r + 1])
        second = sp.coo_matrix((b * v, (r, c)), shape=shape)
        alpha = (first + second).tocsr()
    alpha.eliminate_zeros()
    return alpha


def knot_insertion_matrix(
    coarse: np.ndarray, fine: np.ndarray, degree: int, family: str = "b"
) -> sp.csr_matrix:
    """Prolongation matrix of a knot refinement, for the B or the D family.

    ``family="b"``: ``(N_f, N_c)``, coefficients of each coarse B-spline in the
    fine basis (exact embedding, non-uniform knots and multiplicities).
    ``family="d"``: the same for the D-splines of the derivative spaces,
    ``(N_f - 1, N_c - 1)``, built so that ``P_D G_c = G_f P_B`` EXACTLY
    (the insertion commutes with the 1D derivative).

    Args:
        coarse: Coarse knot vector of the degree-``degree`` H1 space.
        fine: Fine knot vector (contains ``coarse``, multiplicities included).
        degree: Degree ``p``.
        family: ``"b"`` or ``"d"``.

    Returns:
        The sparse prolongation.

    Raises:
        ValueError: If ``fine`` does not contain ``coarse`` or the family is unknown.
    """
    coarse = np.asarray(coarse, dtype=float)
    fine = np.asarray(fine, dtype=float)
    if family not in ("b", "d"):
        raise ValueError(f"family must be 'b' or 'd', got {family!r}.")
    values_c, count_c = np.unique(coarse, return_counts=True)
    count_f = np.array([np.count_nonzero(fine == x) for x in values_c])
    if np.any(count_f < count_c) or fine[0] != coarse[0] or fine[-1] != coarse[-1]:
        raise ValueError(
            "the fine knot vector must contain the coarse one, multiplicities "
            "included (a knot refinement, not a coarsening)."
        )
    if family == "b":
        return _oslo(coarse, fine, degree).T.tocsr()
    kc, kf, q = coarse[1:-1], fine[1:-1], degree - 1
    scale_c, scale_f = dspline_scale(kc, q), dspline_scale(kf, q)
    inner = _oslo(kc, kf, q).T.tocsr()
    return (sp.diags(1.0 / scale_f) @ inner @ sp.diags(scale_c)).tocsr()


def _inserted_knots(coarse: np.ndarray, fine: np.ndarray) -> list:
    """The knots of ``fine`` missing from ``coarse``, with multiplicity (12 digits)."""
    from collections import Counter

    missing = Counter(np.round(fine, 12)) - Counter(np.round(coarse, 12))
    return [x for x, count in sorted(missing.items()) for _ in range(count)]


def bspline_prolong_1d(
    n_coarse: int, degree: int, regularity: int, refine: int = 2
) -> np.ndarray:
    """``(N_fine, N_coarse)``: each coarse uniform B-spline in the fine basis.

    Dense, ``scipy`` insertion one column at a time (the uniform
    ``SplineTransfer``); :func:`knot_insertion_matrix` is the sparse, exact
    and general one.

    Args:
        n_coarse: Cells of the coarse level.
        degree: Polynomial degree, the same on both levels.
        regularity: Continuity at the interior knots, the same on both levels.
        refine: Cells added per coarse cell, per direction.

    Returns:
        The prolongation matrix.
    """
    from scipy.interpolate import insert

    order = degree
    knots_c = np.asarray(uniform_knots(n_coarse, order, regularity), dtype=float)
    knots_f = np.asarray(
        uniform_knots(n_coarse * refine, order, regularity), dtype=float
    )
    n_c = uniform_n_functions(n_coarse, order, regularity)
    n_f = uniform_n_functions(n_coarse * refine, order, regularity)
    new_knots = _inserted_knots(knots_c, knots_f)

    matrix = np.zeros((n_f, n_c))
    for i in range(n_c):
        coefficients = np.zeros(n_c)
        coefficients[i] = 1.0
        spline = (knots_c, coefficients, order)
        for knot in new_knots:
            spline = insert(knot, spline, 1)
        matrix[:, i] = spline[1][:n_f]
    return matrix
