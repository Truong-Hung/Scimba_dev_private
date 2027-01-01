"""NIPG and SIPG share the interior penalty n^T {A} n sigma / h."""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.galerkin.dg.flux import NIPGFlux, SIPGFlux

xp = scimba.xp


def _traces(seed=0, dim=2):
    keys = scimba.random.split(scimba.random.key(seed), 6)
    rand = lambda k, shape: scimba.random.normal(k, shape)  # noqa: E731
    n = xp.asarray([0.6, 0.8])
    # strongly anisotropic, different on the two sides
    a_l = xp.asarray([[5.0, 1.0], [1.0, 0.2]])
    a_r = xp.asarray([[3.0, -0.5], [-0.5, 0.1]])
    side = lambda a, k, normal: (  # noqa: E731
        rand(k, ()),
        rand(k, ()) + 1.0,
        rand(k, (dim,)),
        rand(k, (dim,)),
        normal,
        {"A": a, "h_face": 0.25},
    )
    return side(a_l, keys[0], n), side(a_r, keys[1], -n), (side(a_l, keys[2], n))


def test_nipg_differs_from_sipg_by_the_symmetry_term_only():
    """For anisotropic A the two penalties used to differ (n^T {A} n missing)."""
    var_l, var_r, _ = _traces()
    sigma = 4.0
    s_l, s_r = SIPGFlux(sigma)(var_l, var_r)
    n_l, n_r = NIPGFlux(sigma)(var_l, var_r)
    uL, _, _, _, nL, fL = var_l
    uR, _, _, _, nR, fR = var_r
    jump = uL - uR
    gradvL, gradvR = var_l[3], var_r[3]
    # SIPG has -1/2 {A grad v}.n [u], NIPG +1/2: the difference is the full term
    assert np.allclose(s_l - n_l, -(fL["A"] @ gradvL @ nL) * jump, atol=1e-12)
    assert np.allclose(s_r - n_r, (fR["A"] @ gradvR @ nR) * jump, atol=1e-12)

    # on a boundary face too, the penalty is scaled by the normal weight
    u, v, gu, gv, n, fields = var_l
    inner = (u, v, gu, gv, fields)
    g = 0.3
    sipg = SIPGFlux(4.0).boundary_call(inner, n, g)
    nipg = NIPGFlux(4.0).boundary_call(inner, n, g)
    a = fields["A"]
    assert np.allclose(sipg - nipg, -2.0 * (a @ gv @ n) * (u - g), atol=1e-12)


def test_a_missing_flux_field_names_what_to_provide():
    var_l, var_r, _ = _traces()
    no_h = (*var_l[:5], {"A": var_l[5]["A"]})
    no_h_r = (*var_r[:5], {"A": var_r[5]["A"]})
    with pytest.raises(KeyError, match="'h_face'.*face size"):
        SIPGFlux(4.0)(no_h, no_h_r)
    no_a = (*var_l[:5], {"h_face": 0.25})
    with pytest.raises(KeyError, match="'A'.*diffusion tensor.*present are"):
        NIPGFlux(4.0)(no_a, no_a)
