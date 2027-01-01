"""1D projections onto splines: interpolation, histopolation, Gram matrices.

- :class:`SplineProjections1D`: the commuting pair of the spline de Rham
  sequence, Greville interpolation into the B-splines and histopolation on
  the Greville intervals into the D-splines (``G Pi_0 f = Pi_1 f'``).
- :func:`interpolation_1d`: data at points to coefficients of a uniform
  space, by a local quasi-interpolant or by collocation (also periodic).
- :func:`gram_matrix`: ``int N_i^(k) N_j^(k)`` (curve fitting).
- :func:`gauss_on_breaks`: Gauss-Legendre points and weights on every span.
- :func:`incidence_1d`: the ``+-1`` derivative from B- to D-splines.

Host ``numpy`` / ``scipy``, banded, factorised once.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import scipy.sparse as sp

from scimba_jax.splines.bernstein import chebyshev_points
from scimba_jax.splines.evaluation import basis_matrix
from scimba_jax.splines.extraction import dspline_scale
from scimba_jax.splines.knots import (
    breaks_of,
    greville,
    reduced_knots,
    uniform_knots,
)


def incidence_1d(n_functions_h1: int) -> sp.csr_matrix:
    """``(n - 1, n)`` matrix of ``c -> (c_(j+1) - c_j)``: the 1D derivative.

    Args:
        n_functions_h1: Number ``n`` of B-splines of the H1 space.

    Returns:
        The sparse incidence, entries ``-1`` and ``+1``.
    """
    m = n_functions_h1 - 1
    rows = np.repeat(np.arange(m), 2)
    cols = np.stack([np.arange(m), np.arange(m) + 1], axis=1).reshape(-1)
    data = np.tile([-1.0, 1.0], m)
    return sp.csr_matrix((data, (rows, cols)), shape=(m, n_functions_h1))


class SplineProjections1D:
    """Commuting projections of one knot vector: Greville interpolation, histopolation.

    ``Pi_0`` sends data ``f(g_i)`` at the Greville points to B-spline
    coefficients (collocation matrix ``A0``). ``Pi_1`` sends the integrals of
    ``f`` over the Greville intervals ``[g_i, g_(i+1)]`` to D-spline
    coefficients (square matrix ``H``). They commute with the derivative
    exactly: ``G Pi_0 f = Pi_1 f'`` (the integral of ``f'`` over an interval is
    the jump of ``f``). Both are banded and factorised once (sparse LU).

    The integrals use a Gauss rule on each piece of an interval between two
    breaks, ``n_gauss`` points per piece (default ``p + 2``): exact for the
    D-spline side, so the only quadrature error is on the data.

    Args:
        knots: Knot vector of the H1 space of degree ``degree``.
        degree: Degree ``p >= 1``.
        n_gauss: Gauss points per piece.
    """

    def __init__(self, knots: np.ndarray, degree: int, n_gauss: int | None = None):
        import scipy.sparse.linalg as spla
        from scipy.interpolate import BSpline

        self.knots = np.asarray(knots, dtype=float)
        self.order = int(degree)
        self.greville = greville(self.knots, self.order)
        n = len(self.greville)
        self.n = n
        self.incidence = incidence_1d(n)

        lo, hi = self.knots[0], self.knots[-1]
        self.collocation = BSpline.design_matrix(
            np.clip(self.greville, lo, hi), self.knots, self.order
        ).tocsr()

        n_gauss = self.order + 2 if n_gauss is None else int(n_gauss)
        cuts = np.union1d(self.greville, breaks_of(self.knots))
        starts, ends = cuts[:-1], cuts[1:]
        interval = np.searchsorted(self.greville, starts, side="right") - 1
        good = (ends > starts) & (interval >= 0) & (interval <= n - 2)
        starts, ends, interval = starts[good], ends[good], interval[good]
        nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
        half = 0.5 * (ends - starts)
        self.points = (starts[:, None] + half[:, None] * (nodes[None, :] + 1)).reshape(
            -1
        )
        wts = (half[:, None] * weights[None, :]).reshape(-1)
        rows = np.repeat(interval, n_gauss)
        # integrals of data: ``integrate @ f(points)``
        self.integrate = sp.csr_matrix(
            (wts, (rows, np.arange(self.points.size))),
            shape=(n - 1, self.points.size),
        )
        reduced = reduced_knots(self.knots)
        q = self.order - 1
        d_values = BSpline.design_matrix(self.points, reduced, q) @ sp.diags(
            dspline_scale(reduced, q)
        )
        self.histopolation = (self.integrate @ d_values).tocsr()
        self._lu0 = spla.splu(self.collocation.tocsc())
        self._lu1 = spla.splu(self.histopolation.tocsc()) if n > 1 else None

    def interpolate_values(self, values: np.ndarray) -> np.ndarray:
        """B-spline coefficients of the interpolant of the Greville values.

        Args:
            values: ``(n, ...)`` data at :attr:`greville`.

        Returns:
            ``(n, ...)`` coefficients.
        """
        return self._lu0.solve(np.asarray(values, dtype=float))

    def histopolate_integrals(self, integrals: np.ndarray) -> np.ndarray:
        """D-spline coefficients whose integrals match the data on every interval.

        Args:
            integrals: ``(n - 1, ...)`` integrals over the Greville intervals.

        Returns:
            ``(n - 1, ...)`` coefficients.
        """
        return self._lu1.solve(np.asarray(integrals, dtype=float))

    def interpolate(self, f: Any) -> np.ndarray:
        """``Pi_0 f`` for a vectorised callable ``f``."""
        return self.interpolate_values(f(self.greville))

    def histopolate(self, f: Any) -> np.ndarray:
        """``Pi_1 f`` for a vectorised callable ``f`` (integrals by the Gauss rule)."""
        return self.histopolate_integrals(self.integrate @ f(self.points))

    def condition_numbers(self) -> tuple[float, float]:
        """2-norm condition numbers of ``(A0, H)`` (dense: tests and reports only)."""
        return (
            float(np.linalg.cond(self.collocation.toarray())),
            float(np.linalg.cond(self.histopolation.toarray())),
        )


@functools.lru_cache(maxsize=64)
def _projections_cached(key: bytes, degree: int, n_gauss: int | None):
    return SplineProjections1D(np.frombuffer(key, dtype=float), degree, n_gauss)


def projections_1d(
    knots: np.ndarray, degree: int, n_gauss: int | None = None
) -> SplineProjections1D:
    """:class:`SplineProjections1D`, cached by the bytes of the knots.

    Args:
        knots: Knot vector.
        degree: Degree.
        n_gauss: Gauss points per piece.

    Returns:
        The (shared, read-only) projections.
    """
    return _projections_cached(
        np.ascontiguousarray(knots, dtype=float).tobytes(), int(degree), n_gauss
    )


def interpolation_1d(
    n_cells: int,
    degree: int,
    regularity: int,
    kind: str = "quasi_interpolant",
    periodic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Greville points of a 1D open B-spline space and the map values -> coefficients.

    ``"quasi_interpolant"``: for each ``B_j``, the polynomial through the
    values at the ``p + 1`` Greville points nearest to ``j`` is written in
    the B-spline basis on a knot span of ``supp B_j`` (``p + 1`` functions
    live there and span ``P_p``) and its ``j``-th coefficient is kept. Local
    (``p + 1`` entries per row), no global solve, exact on ``P_p``.
    ``"collocation"``: the inverse of the Greville collocation matrix (the
    interpolant itself, exact on the whole spline space).

    ``periodic=True`` (collocation, maximal smoothness ``r = p - 1``): the
    periodic splines of the open space, ``c = E a`` with ``E`` a basis of the
    null space of the end conditions ``d^j u(0) = d^j u(1)``, ``j <= r``
    (``n_cells`` functions), interpolated at the ``n_cells`` points
    ``(j + (p + 1) / 2) / n_cells mod 1`` (the periodic Greville points:
    the breakpoints for odd ``p``, the midpoints for even ``p``). Returned:
    those points and ``E (B(points) E)^{-1}``, ``(n, n_cells)``; the result
    does not depend on the choice of ``E``.

    Args:
        n_cells: Number of knot spans of ``[0, 1]``.
        degree: Degree ``p``.
        regularity: Continuity ``r`` at the interior knots.
        kind: ``"quasi_interpolant"`` or ``"collocation"``.
        periodic: The periodic interpolant (see above).

    Returns:
        ``(points, A)``: the data points and the dense matrix ``c = A
        f(points)``, ``(n, n)``, or ``(n, n_cells)`` when periodic.

    Raises:
        ValueError: For an unknown ``kind``, or a periodic interpolant that
            is not a collocation of maximal smoothness.
    """
    from scipy.interpolate import BSpline

    p = int(degree)
    knots = uniform_knots(int(n_cells), p, int(regularity))
    n = len(knots) - p - 1
    abscissae = greville(knots, p)
    if periodic:
        if kind != "collocation" or int(regularity) != p - 1:
            raise ValueError(
                "the periodic interpolant is a collocation of maximal smoothness "
                f"(r = p - 1), got kind={kind!r}, r={regularity}"
            )
        import scipy.linalg

        basis = BSpline(knots, np.eye(n), p)
        derivatives = [basis] + [basis.derivative(j) for j in range(1, p)]
        ends = np.stack([d(0.0) - d(1.0) for d in derivatives])
        e = scipy.linalg.null_space(ends)  # (n, n_cells)
        m = e.shape[1]
        points = np.sort(((np.arange(m) + (p + 1) / 2) / m) % 1.0)
        collocation = BSpline.design_matrix(points, knots, p).toarray() @ e
        return points, e @ np.linalg.inv(collocation)
    if kind == "collocation":
        return abscissae, np.linalg.inv(
            BSpline.design_matrix(abscissae, knots, p).toarray()
        )
    if kind != "quasi_interpolant":
        raise ValueError(
            f"kind must be 'quasi_interpolant' or 'collocation', got {kind!r}"
        )
    chebyshev = chebyshev_points(p + 1)
    matrix = np.zeros((n, n))
    for j in range(n):
        start = min(max(j - p // 2, 0), n - p - 1)
        nodes = abscissae[start : start + p + 1]
        spans = [i for i in range(j, j + p + 1) if knots[i + 1] > knots[i]]
        i = spans[len(spans) // 2]
        z = knots[i] + (knots[i + 1] - knots[i]) * chebyshev
        local = BSpline.design_matrix(z, knots, p).toarray()[:, i - p : i + 1]
        lagrange = np.ones((p + 1, p + 1))
        for b in range(p + 1):
            for c in range(p + 1):
                if c != b:
                    lagrange[:, b] *= (z - nodes[c]) / (nodes[b] - nodes[c])
        matrix[j, start : start + p + 1] = np.linalg.solve(local, lagrange)[j - (i - p)]
    return abscissae, matrix


def gauss_on_breaks(breaks: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre points and weights, ``n`` per span of ``breaks``.

    Args:
        breaks: ``(m + 1,)`` increasing breaks.
        n: Points per span.

    Returns:
        ``(points, weights)``, both ``(m * n,)``, span by span.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n)
    a, b = breaks[:-1, None], breaks[1:, None]
    points = (0.5 * (b - a) * nodes[None] + 0.5 * (a + b)).ravel()
    return points, (0.5 * (b - a) * weights[None]).ravel()


def gram_matrix(
    knots: np.ndarray, degree: int, periodic: bool, order: int
) -> np.ndarray:
    """``G_ij = int_0^1 N_i^(order) N_j^(order)`` (Gauss-Legendre, exact per span).

    Args:
        knots: The knot vector (extended if periodic).
        degree: Degree ``p``.
        periodic: Columns folded onto the distinct control points.
        order: Derivative order in the integrand.

    Returns:
        ``(n, n)``.
    """
    breaks = np.unique(knots[(knots >= 0.0) & (knots <= 1.0)])
    t, w = gauss_on_breaks(breaks, degree + 1)
    values = basis_matrix(knots, degree, t, order, periodic)[order]
    return values.T @ (w[:, None] * values)


class PeriodicSplineComplex1D:
    """The periodic 1D spline complex ``S -> D`` on ``n`` equal cells of ``[0, L)``.

    ``S`` the ``C^(p-1)`` periodic B-splines of degree ``p`` of ``phi / L``,
    ``D`` the D-splines of degree ``p - 1`` as 1-forms (``n B^(p-1) du``, so
    ``int D_i dphi = 1``), both ``n`` functions. The same attributes as
    :class:`SplineProjections1D` (``n``, ``greville``, ``points``,
    ``integrate``, ``interpolate_values``, ``histopolate_integrals``), in
    ``phi``, so a tensor projection takes it as a periodic axis; plus the
    circulant incidence ``G`` (``S_i' = sum_j G_ji D_j``) and the masses
    ``int S_i S_j dphi`` and ``int D_i D_j / dphi``.

    Args:
        n_cells: Cells ``n >= p + 1``.
        degree: Degree ``p >= 1``.
        length: The period ``L``.
        n_gauss: Gauss points per piece of a Greville interval (``p + 2``).
    """

    def __init__(
        self, n_cells: int, degree: int, length: float = 1.0, n_gauss: int | None = None
    ):
        import scipy.linalg

        from scimba_jax.splines.knots import periodic_knots

        n, p, scale = int(n_cells), int(degree), float(length)
        self.n, self.order, self.length = n, p, scale
        knots, reduced = periodic_knots(n, p), periodic_knots(n, p - 1)

        def s_rows(u, nu=0):
            return basis_matrix(knots, p, u, nu, periodic=True)[nu]

        def d_rows(u):
            return n * basis_matrix(reduced, p - 1, u, 0, periodic=True)[0]

        samples = (np.arange(n * (p + 1)) + 0.5) / (n * (p + 1))
        self.incidence = sp.csr_matrix(
            np.round(
                np.linalg.lstsq(d_rows(samples), s_rows(samples, 1), rcond=None)[0]
            )
        )
        start, end = self.incidence.indices.reshape(n, 2).T  # sorted columns
        sign = self.incidence.data.reshape(n, 2)[:, 1]
        # interval j runs from the Greville point of its -1 column to its +1 one
        frm, to = np.where(sign > 0, start, end), np.where(sign > 0, end, start)
        g = np.mod(greville(knots, p)[p : p + n], 1.0)
        n_gauss = p + 2 if n_gauss is None else int(n_gauss)
        nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
        a = g[frm]
        b = a + np.mod(g[to] - g[frm], 1.0)
        # each interval cut at the breaks it contains (zero-length pieces weigh 0)
        k = np.arange(1, int(np.ceil(np.max(b - a) * n)) + 1)
        edges = np.clip(np.floor(a * n)[:, None] / n + k / n, a[:, None], b[:, None])
        edges = np.concatenate([a[:, None], edges, b[:, None]], 1)
        edges.sort(axis=1)
        lo, hi = edges[:, :-1], edges[:, 1:]
        u = lo[..., None] + 0.5 * (hi - lo)[..., None] * (nodes + 1)  # (n, pieces, q)
        w = 0.5 * (hi - lo)[..., None] * weights
        self.greville = scale * g
        self.points = scale * u.reshape(-1)
        rows = np.repeat(np.arange(n), u[0].size)
        self.integrate = sp.csr_matrix(
            (scale * w.reshape(-1), (rows, np.arange(rows.size))), shape=(n, rows.size)
        )
        self.collocation = s_rows(g)
        self.histopolation = (
            self.integrate @ d_rows(np.mod(u.reshape(-1), 1.0))
        ) / scale
        self._lu0 = scipy.linalg.lu_factor(self.collocation)
        self._lu1 = scipy.linalg.lu_factor(self.histopolation)
        quad = (np.arange(n)[:, None] + 0.5 * (nodes + 1)) / n
        values, dw = (s_rows(quad.reshape(-1)), d_rows(quad.reshape(-1)))
        wq = np.tile(weights / (2 * n), n)
        self.mass0 = scale * values.T @ (wq[:, None] * values)
        self.mass1 = dw.T @ (wq[:, None] * dw) / scale

    def interpolate_values(self, values: np.ndarray) -> np.ndarray:
        """B-spline coefficients of the interpolant of the Greville values."""
        import scipy.linalg

        return scipy.linalg.lu_solve(self._lu0, np.asarray(values, dtype=float))

    def histopolate_integrals(self, integrals: np.ndarray) -> np.ndarray:
        """D-spline coefficients of given integrals over the Greville intervals."""
        import scipy.linalg

        return scipy.linalg.lu_solve(self._lu1, np.asarray(integrals, dtype=float))
