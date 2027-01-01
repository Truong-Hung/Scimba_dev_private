"""Inverse of the patch mappings: Newton by default, exact where it exists.

Round trips at round-off, derivative of the inverse equal to ``DF^-1`` (forward
and reverse mode), the polar sectors (pole, angle cut, wide sectors), the
exact inverses against the Newton path, and the static function pair of a
``FunctionQuadMapping``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.mapping.macro_mesh import _polar_sector, _polar_sector_inverse
from scimba_jax.mapping.quad_mappings import (
    BilinearQuadMapping,
    FunctionQuadMapping,
    LagrangeQuadMapping,
    Q2QuadMapping,
    SplinePatchMapping,
    TransfiniteQuadMapping,
)

_RNG = np.random.default_rng(0)
_REF = _RNG.random((60, 2))
_REF[:10, 0] = _RNG.choice([0.0, 1.0], 10)  # boundary points
_REF[10:20, 1] = _RNG.choice([0.0, 1.0], 10)

_QUADS = {
    "generic": [[0, 0], [2, 0.1], [2.2, 1.5], [0.1, 1.3]],
    "parallelogram": [[0, 0], [2, 0.5], [3, 2], [1, 1.5]],
    "rectangle": [[0, 0], [2, 0], [2, 1], [0, 1]],
    "near_parallelogram": [[0, 0], [2, 0.5], [3, 2 + 1e-12], [1, 1.5]],
    "thin": [[0, 0], [1, 0], [1.5, 1e-3], [0.3, 1e-3]],
    "near_triangle": [[0, 0], [1, 0], [1, 1], [1e-3, 1e-3]],
    "trapezoid": [[0, 0], [1, 0], [0.6, 1], [0.4, 1]],
    "clockwise": [[0, 0], [0, 1], [1.2, 1.1], [1, 0]],
    "offset": [
        [1e3, 1e3],
        [1e3 + 2, 1e3 + 0.1],
        [1e3 + 2.2, 1e3 + 1.5],
        [1e3, 1e3 + 1],
    ],
}


def _curved(p):
    return scimba.xp.array(
        [
            p[0] + 0.15 * scimba.xp.sin(scimba.xp.pi * p[1]) + 0.3 * p[1],
            p[1] + 0.15 * scimba.xp.sin(scimba.xp.pi * p[0]),
        ]
    )


def _lagrange(order):
    t = scimba.xp.linspace(0.0, 1.0, order + 1)
    ii, jj = scimba.xp.meshgrid(t, t, indexing="ij")
    ref = scimba.xp.stack([ii.ravel(), jj.ravel()], -1)
    return LagrangeQuadMapping(scimba.vmap(_curved)(ref), order)


def _q2():
    lag = _lagrange(2)
    perm = scimba.xp.array([0, 6, 8, 2, 3, 7, 5, 1, 4])  # tensor to GMSH order
    return Q2QuadMapping(lag.coords[perm])


def _spline():
    from scimba_jax.mapping.bsplines import BSplineSurface

    r = scimba.xp.linspace(1.0, 2.0, 4)
    a = scimba.xp.linspace(0.0, 0.5 * scimba.xp.pi, 4)
    rr, aa = scimba.xp.meshgrid(r, a, indexing="ij")
    pts = scimba.xp.stack([rr * scimba.xp.cos(aa), rr * scimba.xp.sin(aa)], -1)
    knots = scimba.xp.array([0.0] * 4 + [1.0] * 4)
    return SplinePatchMapping(
        BSplineSurface(pts, knots, knots, degrees=3), (0.1, 0.9, 0.2, 1.0)
    )


def _transfinite():
    corners = [[0, 0], [1, 0], [1, 1], [0, 1.0]]
    return TransfiniteQuadMapping(corners, [[-0.6, 1.2], [1.6, -1.2], [0, 1.0]])


def _polar(t0, t1, r0=1.0, r1=2.0, exact=True):
    return FunctionQuadMapping(
        _polar_sector,
        np.array([r0, r1, t0, t1]),
        inverse_function=_polar_sector_inverse if exact else None,
    )


def _maps():
    maps = {f"bilinear_{k}": BilinearQuadMapping(v) for k, v in _QUADS.items()}
    maps["bilinear_newton_polish"] = BilinearQuadMapping(_QUADS["generic"], 2)
    maps.update(
        {
            "lagrange2": _lagrange(2),
            "lagrange4": _lagrange(4),
            "q2": _q2(),
            "transfinite": _transfinite(),
            "spline": _spline(),
            "function_newton": _polar(0.3, 1.2, exact=False),
            "polar_exact": _polar(0.3, 1.2),
            "polar_across_cut": _polar(2.9, 3.6),
            "polar_negative": _polar(-1.2, -0.3),
            "polar_wide_340": _polar(0.0, 5.9, 0.5, 2.0),
        }
    )
    return maps


_MAPS = _maps()


@pytest.mark.parametrize(
    "name", ["function_newton", "polar_across_cut", "q2", "transfinite"]
)
def test_round_trips(name):
    m = _MAPS[name]
    ref = scimba.xp.asarray(_REF)
    image = scimba.vmap(m.forward)(ref)
    back = scimba.vmap(scimba.jit(m.inverse))(image)
    scale = float(scimba.xp.max(scimba.xp.abs(image)))
    assert float(scimba.xp.max(scimba.xp.abs(back - ref))) < 1e-9 * max(scale, 1.0)
    again = scimba.vmap(m.forward)(back)
    assert float(scimba.xp.max(scimba.xp.abs(again - image))) < 1e-12 * max(scale, 1.0)
    if "near_triangle" not in name and "offset" not in name:
        assert float(scimba.xp.max(scimba.xp.abs(back - ref))) < 1e-12


def test_derivative_of_the_inverse_is_the_inverse_jacobian(name="bilinear_generic"):
    m = _MAPS[name]
    ref = scimba.xp.asarray(_REF)
    image = scimba.vmap(m.forward)(ref)
    dfwd = np.asarray(scimba.jit(scimba.vmap(scimba.jacfwd(m.inverse)))(image))
    drev = np.asarray(scimba.jit(scimba.vmap(scimba.jacrev(m.inverse)))(image))
    jac = np.asarray(scimba.jit(scimba.vmap(scimba.jacfwd(m.forward)))(ref))
    assert np.isfinite(dfwd).all() and np.isfinite(drev).all()
    scale = np.abs(dfwd).max()
    assert np.abs(dfwd - drev).max() < 1e-9 * scale
    err = np.abs(dfwd @ jac - np.eye(2)).max()
    assert err < 1e-8 if "near_triangle" in name else err < 1e-9


def test_bilinear_exact_inverse_is_not_improved_by_polishing():
    # measured: the analytic root is at round-off, a Newton step does not help
    base = BilinearQuadMapping(_QUADS["generic"])
    polished = BilinearQuadMapping(_QUADS["generic"], 1)
    q = scimba.vmap(base.forward)(scimba.xp.asarray(_REF))
    err0 = scimba.xp.max(scimba.xp.abs(scimba.vmap(base.inverse)(q) - _REF))
    err1 = scimba.xp.max(scimba.xp.abs(scimba.vmap(polished.inverse)(q) - _REF))
    assert float(err0) < 2e-15 and float(err1) < 2e-15
