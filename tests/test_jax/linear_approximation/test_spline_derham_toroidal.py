"""The 3D spline de Rham sequence, poloidal multipatch x periodic toroidal (plan P7).

``V^k = sum_{i+j=k} V^i_pol x V^j_tor`` (``ToroidalSplineDeRham``) on the
annulus of four polar sectors and on the O-grid disk of the multipatch tests:
the periodic 1D complex, the dimensions, ``d d = 0`` exactly, the Betti
numbers of the product domains, the commuting diagram, the torus masses, a
Poisson and a curl-curl solve on a torus section (rates and iterations of the
toroidal frequency cycles), a batch over a coefficient and the compile count.
"""

import logging

import jax
import numpy as np
import pytest
from test_jax.linear_approximation import test_spline_derham_multipatch as mp

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import (
    PAIRS_3D,
    SplineDeRham,
    ToroidalSplineDeRham,
)
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.transfer.spline_toroidal import (
    ToroidalHodgePreconditioner,
    held_operators,
)
from scimba_jax.splines import PeriodicSplineComplex1D

xp = scimba.xp
R0, L = 3.0, 2.0 * np.pi / 8  # a section of an eighth of the torus
K = 2.0 * np.pi / L


def radius(x):
    return (x[0] + R0)[None]


def _sequence(name, n, n_tor, torus=True, n_gauss=None):
    seq = SplineDeRham(mp._layout(name, n, 1.0), 2, n_gauss=n_gauss)
    return ToroidalSplineDeRham(seq, n_tor, L, radius if torus else None, n_gauss)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_the_periodic_complex_commutes_and_integrates(p):
    """``G`` circulant of ``+-1`` rows; ``G Pi_0 f = Pi_1 f'`` (measured 1e-15);
    the masses integrate ``1`` and ``(sum D_i)^2 = (n / L)^2``."""
    c = PeriodicSplineComplex1D(5, p, L, n_gauss=12)
    g = c.incidence.toarray()
    assert np.array_equal(np.sort(g, 1)[:, [0, -1]], np.tile([-1.0, 1.0], (5, 1)))
    assert np.abs(g.sum(1)).max() == 0

    def f(x):
        return np.sin(K * x) + 0.3 * np.cos(2 * K * x)

    def df(x):
        return K * np.cos(K * x) - 0.6 * K * np.sin(2 * K * x)

    lhs = g @ c.interpolate_values(f(c.greville))
    assert (
        np.abs(lhs - c.histopolate_integrals(c.integrate @ df(c.points))).max() < 1e-13
    )
    assert abs(c.mass0.sum() - L) < 1e-14 and abs(c.mass1.sum() - 25 / L) < 1e-12


@pytest.mark.parametrize(
    "name,betti", [("annulus", (1, 2, 1, 0)), ("ogrid", (1, 1, 0, 0))]
)
def test_dimensions_exactness_and_betti_numbers(name, betti):
    """Annulus x circle and disk x circle: the continuous Betti numbers;
    ``dim V^k = sum dim V^i_pol * n``; ``D_{k+1} D_k = 0`` exactly."""
    seq3 = _sequence(name, 2, 3, torus=False)
    pol, n = seq3.poloidal, 3
    dims = {k: pol.n_global(k) for k in ("h1", "hcurl", "hdiv", "l2")}
    expected = (
        dims["h1"] * n,
        (dims["hcurl"] + dims["h1"]) * n,
        (dims["hdiv"] + dims["l2"]) * n,
        dims["l2"] * n,
    )
    assert tuple(seq3.n_global(k) for k in dims) == expected
    d0, d1, d2 = (seq3.derivative[p] for p in PAIRS_3D)
    assert abs(d1 @ d0).max() == 0 and abs(d2 @ d1).max() == 0
    assert seq3.betti_numbers() == betti


def _u(x):
    return np.sin(x[:, 0] + 0.3) * np.cos(x[:, 1]) * np.sin(K * x[:, 2])


def _grad_u(x):
    s, c = np.sin(K * x[:, 2]), np.cos(K * x[:, 2])
    a, b = np.sin(x[:, 0] + 0.3), np.cos(x[:, 1])
    return np.c_[np.cos(x[:, 0] + 0.3) * b * s, -a * np.sin(x[:, 1]) * s, K * a * b * c]


def _e(x):
    s, c = np.sin(K * x[:, 2]), np.cos(K * x[:, 2])
    return np.c_[np.sin(x[:, 1]) * c, x[:, 0] * s, np.cos(x[:, 0]) * x[:, 1]]


def _curl_e(x):
    s, c = np.sin(K * x[:, 2]), np.cos(K * x[:, 2])
    return np.c_[
        np.cos(x[:, 0]) - K * x[:, 0] * c,
        -K * np.sin(x[:, 1]) * s + np.sin(x[:, 0]) * x[:, 1],
        s - np.cos(x[:, 1]) * c,
    ]


def _b(x):
    return np.c_[x[:, 0] ** 2 * np.cos(K * x[:, 2]), x[:, 0] * x[:, 1], _e(x)[:, 0]]


def _div_b(x):
    return (
        2 * x[:, 0] * np.cos(K * x[:, 2])
        + x[:, 0]
        - K * np.sin(x[:, 1]) * np.sin(K * x[:, 2])
    )


def test_the_commuting_diagram():
    """``D Pi_k f = Pi_{k+1} d f`` on the O-grid x circle (curved patches,
    12 Gauss points per piece): measured 1.3e-15 / 1.7e-15 / 1.6e-16."""
    seq3 = _sequence("ogrid", 2, 4, torus=False, n_gauss=12)
    for (s, t), f, df in zip(PAIRS_3D, (_u, _e, _b), (_grad_u, _curl_e, _div_b)):
        gap = seq3.derivative[(s, t)] @ seq3.projection(s, f) - seq3.projection(t, df)
        assert np.abs(gap).max() < 1e-13, (s, np.abs(gap).max())


def test_the_torus_masses_integrate_the_metric():
    """Fields of the spaces on the exact polar sectors: ``1`` in V0 and the
    toroidal flux ``B = e_phi`` (logical ``det J``) integrate the volume
    ``R0 * area * L``; ``E = e_phi / R`` (logical 1) gives
    ``L int dA / R = 2 pi L (sqrt(R0^2 - 1/4) - sqrt(R0^2 - 1))``."""
    seq3 = _sequence("annulus", 2, 3)
    volume = R0 * np.pi * 0.75 * L  # int (R0 + x) over the annulus is R0 * area
    one = seq3.projection("h1", lambda x: np.ones(len(x)))
    flux = seq3.projection("hdiv", lambda x: np.tile([0.0, 0.0, 1.0], (len(x), 1)))
    e_phi = seq3.projection("hcurl", lambda x: np.c_[0 * x[:, :2], 1 / (x[:, 0] + R0)])
    inverse = 2 * np.pi * L * (np.sqrt(R0**2 - 0.25) - np.sqrt(R0**2 - 1))
    for kind, c, value in (
        ("h1", one, volume),
        ("hdiv", flux, volume),
        ("hcurl", e_phi, inverse),
    ):
        assert abs(c @ seq3.mass(kind) @ c - value) < 1e-10 * value, kind


# -- solves on a torus section ------------------------------------------------------


def _psi(y):
    r2 = y[0] ** 2 + y[1] ** 2
    return (r2 - 0.25) * (1.0 - r2)  # zero on both circles of the annulus


def _scalar(y):
    return _psi(y) * jax.numpy.cos(K * y[2]) * jax.numpy.exp(0.3 * y[0])


def _field(y):
    jnp = jax.numpy
    return _psi(y) * jnp.array([jnp.cos(K * y[2]), y[0] * jnp.sin(K * y[2]), 1 + y[1]])


def _laplacian(y):  # (1/R) d_R (R d_R u) + d_ZZ u + d_phiphi u / R^2
    g, h = scimba.grad(_scalar)(y), scimba.hessian(_scalar)(y)
    return h[0, 0] + g[0] / (y[0] + R0) + h[1, 1] + h[2, 2] / (y[0] + R0) ** 2


def _curl(fun):
    """The curl on the orthonormal frame of ``(R, Z, phi)``, scales ``(1, 1, R)``."""

    def curl(y):
        h = jax.numpy.array([1.0, 1.0, y[0] + R0])
        ja = scimba.jacfwd(lambda z: fun(z) * jax.numpy.array([1.0, 1.0, z[0] + R0]))(y)
        c = jax.numpy.array(
            [ja[2, 1] - ja[1, 2], ja[0, 2] - ja[2, 0], ja[1, 0] - ja[0, 1]]
        )
        return c * h / h.prod()

    return curl


_PROBLEMS = {
    "h1": (0.0, _scalar, lambda y: -_laplacian(y)),
    "hcurl": (1.0, _field, lambda y: _curl(_curl(_field))(y) + _field(y)),
}


def _solve(kind, n):
    tau, exact, source = _PROBLEMS[kind]
    seq3 = _sequence("annulus", n, n)
    s, m, mask = held_operators(seq3, kind)
    pc = ToroidalHodgePreconditioner(seq3, kind, 2, 1.0, tau)
    mass = seq3.mass(kind)
    b = mask * (
        mass @ seq3.projection(kind, lambda x: np.asarray(scimba.vmap(source)(x)))
    )
    b = xp.asarray(b)
    x, n_iter, _ = cg_lax(
        lambda v: s @ v + tau * (m @ v), b, 1e-10 * float(xp.linalg.norm(b)), pc
    )
    ref = seq3.projection(kind, lambda x: np.asarray(scimba.vmap(exact)(x)))
    e = np.asarray(x) - ref
    return np.sqrt(e @ mass @ e / (ref @ mass @ ref)), int(n_iter)


def test_a_batch_over_the_mass_coefficient_equals_the_loop():
    """``S + tau M``, ``tau`` in a ``vmap``: the frequency cycles refreshed per
    member (``with_weights``), the solves equal to the loop's."""
    seq3 = _sequence("annulus", 4, 4)
    s, m, mask = held_operators(seq3, "h1")
    pc = ToroidalHodgePreconditioner(seq3, "h1", 2)
    b = xp.asarray(mask * np.random.default_rng(0).normal(size=mask.size))

    def solve(tau):
        member = pc.with_weights(1.0, tau)
        return cg_lax(lambda v: s @ v + tau * (m @ v), b, 1e-10, member)[0]

    taus = xp.asarray([0.5, 20.0])
    batch = scimba.vmap(solve)(taus)
    loop = [solve(t) for t in taus]
    assert np.abs(np.asarray(batch) - np.stack(loop)).max() < 1e-8


def _n_compiled(run):
    seen = []

    class _Count(logging.Handler):
        def emit(self, record):
            if "Compiling" in record.getMessage():
                seen.append(record.getMessage())

    handler, logger = _Count(), logging.getLogger("jax")
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(handler)
    try:
        run()
    finally:
        logger.removeHandler(handler)
        jax.config.update("jax_log_compiles", previous)
    return len(seen)


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def test_the_compile_count_does_not_depend_on_the_toroidal_cells():
    """Rule 1: set-up + PCG on 11 then 13 toroidal cells (the poloidal
    programs warm) compile the same number of programs (measured 7 / 7)."""

    def run(n_tor):
        seq3 = _sequence("annulus", 2, n_tor)
        s, m, mask = held_operators(seq3, "h1")
        pc = ToroidalHodgePreconditioner(seq3, "h1", 2)
        b = xp.asarray(mask)
        cg_lax(lambda v: s @ v, b, 1e-8, pc)

    run(4)
    assert _n_compiled(lambda: run(11)) == _n_compiled(lambda: run(13))
