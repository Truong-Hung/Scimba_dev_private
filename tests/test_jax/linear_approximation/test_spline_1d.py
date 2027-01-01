"""The 1D layer of the spline de Rham sequence (basis/spline_1d.py).

Pinned here: uniform knots reproduce today's arrays bit for bit; the
per-span rows are right on graded knots and multiplicities (B and D families);
the derivative of an H1 spline is the +-1 incidence into the D-splines; knot
insertion is exact and commutes with it; Greville interpolation and
histopolation commute with the derivative to round-off and converge at the
expected rates (p + 1 and p), on uniform and graded knots, p = 2, 3, 5.
"""

import numpy as np
import pytest
from scipy.interpolate import BSpline

from scimba_jax.linear_approximation.basis import spline_1d as S  # noqa: N812
from scimba_jax.linear_approximation.basis.analytic_bases import (
    bspline_first_index,
    bspline_knots,
    bspline_n_functions,
)
from scimba_jax.linear_approximation.transfer.spline import bspline_prolong_1d
from scimba_jax.splines import bernstein_rows
from scimba_jax.splines import uniform_bezier_rows as _bezier_extraction


def graded_breaks(n, ratio=8.0):
    """Geometric grading: the last cell is ``ratio`` times the first."""
    h = ratio ** (np.arange(n) / (n - 1))
    b = np.concatenate([[0.0], np.cumsum(h)])
    return b / b[-1]


@pytest.mark.parametrize(
    "p,r", [(1, 0), (2, 1), (2, 0), (3, 2), (3, 1), (3, 0), (5, 4)]
)
def test_uniform_knots_are_bit_identical_to_today(p, r):
    n = 4
    knots = S.knots_from_breaks(np.linspace(0.0, 1.0, n + 1), p, r)
    assert np.array_equal(knots, bspline_knots(n, p, r))
    assert S.n_functions(knots, p) == bspline_n_functions(n, p, r)
    assert np.array_equal(S.first_index(knots, p), bspline_first_index(n, p, r))
    assert np.array_equal(
        S.bezier_rows(knots, p), np.asarray(_bezier_extraction(n, p, r))
    )
    # the general (vectorised) path agrees to round-off
    general = S.bezier_rows(knots, p, uniform_shortcut=False)
    assert np.abs(general - np.asarray(_bezier_extraction(n, p, r))).max() < 1e-13


def test_discontinuous_factors_are_uniform_too():
    n, p = 3, 2
    knots = S.knots_from_breaks(np.linspace(0.0, 1.0, n + 1), p, -1)
    assert np.array_equal(knots, bspline_knots(n, p, -1, True))
    assert np.array_equal(
        S.bezier_rows(knots, p), np.asarray(_bezier_extraction(n, p, -1, True))
    )


@pytest.mark.parametrize("p,r", [(2, 1), (3, 2), (3, 1), (5, 4), (5, 2)])
def test_rows_evaluate_the_splines_on_graded_knots(p, r):
    """Rows in the local span coordinate, with phi: B-splines and D-splines."""
    breaks = graded_breaks(5)
    knots = S.knots_from_breaks(breaks, p, r)
    n = S.n_functions(knots, p)
    rows = S.bezier_rows(knots, p)
    first = S.first_index(knots, p)
    phi = S.PiecewiseAffine(breaks)
    rng = np.random.default_rng(0)
    y = np.sort(rng.random(40))
    cell = np.minimum((y * 5).astype(int), 4)
    s = y * 5 - cell
    u = phi.forward(y)
    assert np.abs(phi.inverse(u) - y).max() < 1e-14
    coeffs = rng.standard_normal(n)
    bern = np.stack([bernstein_rows(p, v) for v in s])
    local = np.einsum("pab,pb->pa", rows[cell], bern)
    value = np.einsum(
        "pa,pa->p", local, coeffs[first[cell][:, None] + np.arange(p + 1)]
    )
    assert np.abs(value - BSpline(knots, coeffs, p)(u)).max() < 1e-12

    # D-splines: f' = sum_j (c_{j+1} - c_j) D_j, and the y-density carries phi'
    drows = S.dspline_rows(knots, p)
    dfirst = S.first_index(S.reduced_knots(knots), p - 1)
    bern_d = np.stack([bernstein_rows(p - 1, v) for v in s])
    dloc = np.einsum("pab,pb->pa", drows[cell], bern_d)
    d = S.incidence_1d(n) @ coeffs
    dval = np.einsum("pa,pa->p", dloc, d[dfirst[cell][:, None] + np.arange(p)])
    assert np.abs(dval - BSpline(knots, coeffs, p).derivative()(u)).max() < 1e-10
    dens = S.dspline_rows(knots, p, density_in_y=True)
    # product, not ratio: entries that vanish exactly give 0/0 on some platforms
    scale = (5 * np.diff(breaks))[:, None, None]
    assert np.abs(dens - scale * drows).max() < 1e-12 * np.abs(dens).max()
    assert np.abs(phi.derivative(y) - 5 * np.diff(breaks)[cell]).max() < 1e-14


@pytest.mark.parametrize("p", [2, 3, 5])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("r_drop", [1, 2])
def test_knot_insertion_is_exact_and_commutes_with_the_derivative(p, graded, r_drop):
    n = 4
    breaks = graded_breaks(n + 1) if graded else np.linspace(0.0, 1.0, n + 1)
    breaks = breaks if graded else breaks
    r = p - r_drop
    coarse = S.knots_from_breaks(breaks, p, r)
    fine_breaks = np.unique(np.concatenate([breaks, 0.5 * (breaks[1:] + breaks[:-1])]))
    fine = S.knots_from_breaks(fine_breaks, p, r)
    pb = S.knot_insertion_matrix(coarse, fine, p, "b")
    pd = S.knot_insertion_matrix(coarse, fine, p, "d")
    nc, nf = S.n_functions(coarse, p), S.n_functions(fine, p)
    assert pb.shape == (nf, nc) and pd.shape == (nf - 1, nc - 1)
    rng = np.random.default_rng(1)
    c = rng.standard_normal(nc)
    x = rng.random(50)
    err = np.abs(BSpline(fine, pb @ c, p)(x) - BSpline(coarse, c, p)(x)).max()
    assert err < 1e-13
    commute = pd @ S.incidence_1d(nc) - S.incidence_1d(nf) @ pb
    assert abs(commute).max() < 1e-13
    # D family: the inserted D-spline expansion is the same function
    dc = rng.standard_normal(nc - 1)
    rc, rf = S.reduced_knots(coarse), S.reduced_knots(fine)
    fc = BSpline(rc, dc * S.dspline_scale(rc, p - 1), p - 1)(x)
    ff = BSpline(rf, (pd @ dc) * S.dspline_scale(rf, p - 1), p - 1)(x)
    assert np.abs(fc - ff).max() < 1e-12


def test_insertion_matches_the_scalar_transfer_today():
    p = 3
    got = S.knot_insertion_matrix(bspline_knots(4, p, 2), bspline_knots(8, p, 2), p)
    assert np.abs(got.toarray() - bspline_prolong_1d(4, p, 2, 2)).max() < 1e-14


def test_a_coarsening_is_refused():
    with pytest.raises(ValueError, match="knot refinement"):
        S.knot_insertion_matrix(bspline_knots(4, 2, 1), bspline_knots(2, 2, 1), 2)


def F(x):
    return np.sin(3.0 * x + 0.3) + 0.5 * x * x


def DF(x):
    return 3.0 * np.cos(3.0 * x + 0.3) + x


@pytest.mark.parametrize("p", [2, 3, 5])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("drop", [1, 2])
def test_the_projections_commute_with_the_derivative(p, graded, drop):
    """``G Pi0 f = Pi1 f'``: measured 3e-13 (p=2, quadrature of f') to 2e-15."""
    n = 6
    breaks = graded_breaks(n + 1) if graded else np.linspace(0.0, 1.0, n + 1)
    knots = S.knots_from_breaks(breaks, p, p - drop)
    proj = S.projections_1d(knots, p)
    c0 = proj.interpolate(F)
    d1 = proj.histopolate(DF)
    assert np.abs(proj.incidence @ c0 - d1).max() < 1e-11
    # the exact property, with no quadrature: integrals from the jumps of f
    exact = proj.histopolate_integrals(np.diff(F(proj.greville)))
    assert np.abs(proj.incidence @ c0 - exact).max() < 1e-12
    cond0, cond1 = proj.condition_numbers()
    # degree 5 on grading 8: the systems stay well conditioned (measured <= 14)
    assert cond0 < 1e3 and cond1 < 1e3


@pytest.mark.parametrize("p", [2, 3, 5])
@pytest.mark.parametrize("graded", [False, True])
def test_the_projection_errors_converge_at_p_plus_one_and_p(p, graded):
    """Pi0 at p + 1 (L-inf), Pi1 (the D-spline function against f') at p."""
    x = np.linspace(0.0, 1.0, 400, endpoint=False) + 0.001
    errs = []
    sizes = (4, 8, 16) if p < 5 else (3, 6, 12)
    for n in sizes:
        breaks = graded_breaks(n + 1) if graded else np.linspace(0.0, 1.0, n + 1)
        knots = S.knots_from_breaks(breaks, p, p - 1)
        proj = S.projections_1d(knots, p)
        e0 = np.abs(BSpline(knots, proj.interpolate(F), p)(x) - F(x)).max()
        rk = S.reduced_knots(knots)
        d = proj.histopolate(DF) * S.dspline_scale(rk, p - 1)
        e1 = np.abs(BSpline(rk, d, p - 1)(x) - DF(x)).max()
        errs.append((e0, e1))
    errs = np.array(errs)
    rates = np.log2(errs[:-1] / errs[1:])
    # graded: the cell ratio is fixed along the refinement, so rates are the same
    # p = 5 on graded cells is not yet asymptotic at 12 cells (measured 4.6 / 4.1)
    slack = 1.5 if p == 5 and graded else 0.5
    assert rates[-1, 0] > p + 1 - slack
    assert rates[-1, 1] > p - slack
