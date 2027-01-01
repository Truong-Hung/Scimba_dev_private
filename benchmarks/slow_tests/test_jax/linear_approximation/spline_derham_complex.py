"""Slow runs moved from tests/test_jax/linear_approximation/test_spline_derham_complex.py (each over 10 s cold); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_spline_derham_complex import (
    PAIRS_2D,
    PAIRS_3D,
    _complex,
    _counts,
    _mesh,
)

from scimba_jax.linear_approximation.basis.derham import (
    discrete_derivative,
    spline_derham_incidence,
)


@pytest.mark.parametrize("p,r", [(2, 1), (2, 0)])
def bench_2d_oracle_equals_the_analytic_incidence_on_a_curved_map(p, r):
    """Measured oracle vs analytic: ~1e-14 (p=2, 2x3 cells, det J = 1 + 0.3 y);
    run on 1x2 cells (a bound on round-off, exact integers for exactness).
    """
    mesh = _mesh((1, 2), p)
    spaces = _complex(mesh, p, r, "d")
    counts = _counts(mesh, p, r)
    mats = {}
    for source, target, name in PAIRS_2D:
        dense, operator = discrete_derivative(spaces[source], spaces[target])
        assert operator == name
        analytic, op2 = spline_derham_incidence(source, target, counts)
        assert op2 == name
        assert dense.shape == analytic.shape
        assert np.abs(dense - analytic.toarray()).max() < 1e-9
        assert set(np.unique(analytic.data)) <= {-1.0, 1.0}
        mats[(source, target)] = analytic
    # exactness, exactly (integers)
    assert abs(mats[("hcurl", "l2")] @ mats[("h1", "hcurl")]).max() == 0
    assert abs(mats[("hdiv", "l2")] @ mats[("h1", "hdiv")]).max() == 0


def bench_3d_oracle_equals_the_analytic_incidence_on_a_curved_map():
    p, r = 2, 1
    mesh = _mesh((1, 2, 1), p)
    spaces = _complex(mesh, p, r, "d")
    counts = _counts(mesh, p, r)
    mats = {}
    for source, target, name in PAIRS_3D:
        dense, operator = discrete_derivative(spaces[source], spaces[target])
        assert operator == name
        analytic, _ = spline_derham_incidence(source, target, counts)
        assert np.abs(dense - analytic.toarray()).max() < 1e-9
        mats[(source, target)] = analytic
    assert abs(mats[("hcurl", "hdiv")] @ mats[("h1", "hcurl")]).max() == 0
    assert abs(mats[("hdiv", "l2")] @ mats[("hcurl", "hdiv")]).max() == 0


def bench_the_default_b_normalisation_is_accepted_and_exact():
    """The default (B-splines) keeps working: the oracle fits, ``d d = 0``."""
    p, r = 2, 1
    mesh = _mesh((2, 2), p)
    spaces = _complex(mesh, p, r, "b")
    d0, _ = discrete_derivative(spaces["h1"], spaces["hcurl"])
    d1, op = discrete_derivative(spaces["hcurl"], spaces["l2"])
    assert op == "curl"
    assert np.abs(d1 @ d0).max() < 1e-9 * np.abs(d1).max() * np.abs(d0).max()
    # same sparsity as the incidence, only the reduced-direction scaling differs
    inc, _ = spline_derham_incidence("h1", "hcurl", _counts(mesh, p, r))
    assert ((np.abs(d0) > 1e-9) == (inc.toarray() != 0)).all()
