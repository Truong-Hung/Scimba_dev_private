"""Tests of the core 1D spline / Bernstein package ``scimba_jax.splines``.

The moved functions keep their old tests (``test_spline_1d``, ``test_bsplines``,
``test_bspline_basis``...); here the pieces the package adds or now shares:
the Bernstein algebra (derivative, monomials, halving, degree elevation), the
traced Cox-de Boor rows against the host extraction rows, and the single
Greville / multiplicity helpers.
"""

import numpy as np
import pytest

import scimba
from scimba_jax import splines
from scimba_jax.linear_approximation.basis.spline_patch import axis_rows
from scimba_jax.mapping.reparametrised import graded_breaks

xp = scimba.xp
S = np.linspace(0.0, 1.0, 23)


@pytest.mark.parametrize("p", [3])
def test_bernstein_traced_host_and_monomial_agree(p):
    """``bernstein`` (xp), ``bernstein_rows`` (numpy) and the monomial table agree."""
    host = splines.bernstein_rows(p, S)
    traced = np.asarray(splines.bernstein(xp.asarray(S), p))
    mono = np.stack(
        [
            np.polynomial.polynomial.polyval(S, c)
            for c in splines.bernstein_to_monomial(p)
        ],
        -1,
    )
    assert np.abs(host - traced).max() < 1e-15
    assert np.abs(host - mono).max() < 1e-13
    assert np.abs(host.sum(-1) - 1.0).max() < 1e-15
    # derivative against the monomial derivative
    d_mono = np.stack(
        [
            np.polynomial.polynomial.polyval(S, np.polynomial.polynomial.polyder(c))
            for c in splines.bernstein_to_monomial(p)
        ],
        -1,
    )
    assert np.abs(splines.bernstein_rows(p, S, 1) - d_mono).max() < 1e-12


@pytest.mark.parametrize("p", [2])
def test_degree_elevation_and_halving_keep_the_polynomial(p):
    """``E c`` in degree ``p + 2`` and the de Casteljau halves: the same polynomial."""
    c = np.random.default_rng(p).normal(size=p + 1)
    f = splines.bernstein_rows(p, S) @ c
    e = splines.degree_elevation_matrix(p, 2)
    assert e.shape == (p + 3, p + 1)
    assert np.abs(splines.bernstein_rows(p + 2, S) @ (e @ c) - f).max() < 1e-14
    left, right = splines.de_casteljau_halves(c)
    half = S / 2
    assert (
        np.abs(
            splines.bernstein_rows(p, S) @ left - splines.bernstein_rows(p, half) @ c
        ).max()
        < 1e-14
    )
    assert (
        np.abs(
            splines.bernstein_rows(p, S) @ right
            - splines.bernstein_rows(p, 0.5 + half) @ c
        ).max()
        < 1e-14
    )


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("caps", [False, True])
def test_traced_cell_rows_equal_the_host_rows(p, caps):
    """``cell_rows`` on traced breaks = ``axis_rows[cell] @ bernstein`` (B, D, density).

    One compiled program serves two patches with different breaks.
    """
    n = 7
    breaks = graded_breaks(n, 8.0)
    other = graded_breaks(n, 3.0)
    reg = p - 1
    if caps:
        reg = tuple(
            int(v) for v in np.minimum([p - 1, 0, p - 1, p - 1, 0, p - 1], p - 1)
        )
    cases = [(False, False), (True, True), (True, False)]
    for reduced, d_norm in cases:
        deg = p - 1 if reduced else p
        r = (
            reg
            if not reduced
            else (reg - 1 if np.ndim(reg) == 0 else tuple(v - 1 for v in reg))
        )
        if deg < 0:
            continue
        rows = axis_rows(breaks, deg, r, reduced, d_norm)
        traced = scimba.jit(
            lambda b, c, s: splines.cell_rows(b, c, s, deg, r, reduced, d_norm)
        )
        err = 0.0
        for cell in range(n):
            for s in (0.1, 0.5, 0.93):
                host = rows[cell] @ splines.bernstein_rows(deg, s)
                dev = np.asarray(traced(xp.asarray(breaks), cell, s))
                err = max(err, np.abs(host - dev).max())
        assert err < 1e-13, (reduced, d_norm, err)
        # another patch of the same pattern: same program
        before = getattr(traced, "_cache_size", lambda: 0)()
        rows_o = axis_rows(other, deg, r, reduced, d_norm)
        dev_o = np.asarray(traced(xp.asarray(other), 3, 0.4))
        assert (
            np.abs(rows_o[3] @ splines.bernstein_rows(deg, 0.4) - dev_o).max() < 1e-13
        )
        assert getattr(traced, "_cache_size", lambda: 0)() == before


def test_knot_helpers():
    """Greville (one implementation), multiplicity, knot pattern, uniform knots."""
    breaks = graded_breaks(5, 4.0)
    for p in (1, 2, 3, 6):
        k = splines.knots_from_breaks(breaks, p, np.array([p - 1, 0, -1, p - 1]))
        loop = np.array([k[i + 1 : i + p + 1].mean() for i in range(len(k) - p - 1)])
        assert np.array_equal(splines.greville(k, p), loop)
        assert splines.multiplicity(k, breaks[2]) == p
        index, span = splines.knot_pattern(5, p, (p - 1, 0, -1, p - 1))
        assert np.array_equal(breaks[index], k)
        assert np.array_equal(span - p, splines.first_index(k, p))
    assert np.array_equal(
        splines.uniform_knots(4, 3, 1),
        splines.knots_from_breaks(np.linspace(0, 1, 5), 3, 1),
    )
    assert np.array_equal(splines.open_knots(4, 3, 1), splines.uniform_knots(4, 3, 1))


def test_restrict_is_exact():
    """``restrict`` = the curve on ``[lo, hi]``, rescaled."""
    rng = np.random.default_rng(0)
    knots = splines.open_knots(6, 3)
    q = rng.normal(size=(9, 2))
    t, c = splines.restrict(knots, q, 3, 0.21, 0.74)
    u = np.linspace(0.0, 1.0, 31)
    piece = splines.basis_matrix(t, 3, u)[0] @ c
    whole = splines.basis_matrix(knots, 3, 0.21 + 0.53 * u)[0] @ q
    assert np.abs(piece - whole).max() < 1e-13


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_cardinal_bspline_partition_of_unity(order):
    """Integer shifts of the centred cardinal B-spline sum to 1."""
    x = np.linspace(-0.49, 0.49, 41)
    total = sum(
        np.asarray(splines.cardinal_bspline(xp.asarray(x - k), order))
        for k in range(-3, 4)
    )
    assert np.abs(total - 1.0).max() < 1e-14
