"""Slow runs moved from tests/test_jax/linear_approximation/test_spline_derham_toroidal.py (each over 5 s); run by hand, not by pytest."""

import jax
import numpy as np
import pytest
from test_jax.linear_approximation.test_spline_derham_toroidal import (  # noqa: F401
    ToroidalHodgePreconditioner,
    _field,
    _sequence,
    _solve,
    cg_lax,
    held_operators,
    xp,
)


@pytest.mark.parametrize("kind", ["h1", "hcurl"])
def bench_poisson_and_curl_curl_on_a_torus_section(kind):
    """Manufactured, held on the poloidal boundary, ``n`` = 4 then 8 cells per
    patch and toroidally (p = 2), error ``|u_h - Pi u|_M``. Measured: Poisson
    1.9e-3 -> 8.6e-5 (rate 4.5; 4.9e-6 at 16, 4.1), PCG to 1e-10 5 / 5 (5 at
    16); curl-curl + mass 1.7e-2 -> 8.1e-4 (rate 4.4), PCG 9 / 10 (rule 9)."""
    (e4, i4), (e8, i8) = _solve(kind, 4), _solve(kind, 8)
    assert np.log2(e4 / e8) > 3.5, (e4, e8)
    assert max(i4, i8) <= {"h1": 6, "hcurl": 12}[kind] and i8 <= i4 + 1, (i4, i8)


def bench_grad_div_on_a_torus_section_is_robust_in_tau():
    """``D_2^T M_3 D_2 + tau M_2`` on the 3D H(div) member, held on the poloidal
    boundary, a discrete right-hand side of a known solution, ``n = 4``, one
    set-up refreshed by ``with_weights``. Measured PCG (1e-10) 13 / 15 / 16 at
    ``tau`` = 0.01 / 1 / 100 and the same +-1 at ``n = 8`` (without
    preconditioner 1715 / 580 / 216 at 4, 2631 / 1082 / 210 at 8)."""
    seq3 = _sequence("annulus", 4, 4)
    s, m, mask = held_operators(seq3, "hdiv")
    pc = ToroidalHodgePreconditioner(seq3, "hdiv", 2, 1.0, 1.0)
    ref = mask * seq3.projection("hdiv", lambda x: np.asarray(jax.vmap(_field)(x)))
    mass = seq3.mass("hdiv")
    for tau in (0.01, 1.0, 100.0):

        def matvec(v, tau=tau):
            return s @ v + tau * (m @ v)

        b = matvec(xp.asarray(ref))
        x, n_iter, _ = cg_lax(
            matvec, b, 1e-10 * float(xp.linalg.norm(b)), pc.with_weights(1.0, tau)
        )
        e = np.asarray(x) - ref
        assert np.sqrt(e @ mass @ e / (ref @ mass @ ref)) < 1e-7, tau
        assert int(n_iter) <= 18, (tau, int(n_iter))
