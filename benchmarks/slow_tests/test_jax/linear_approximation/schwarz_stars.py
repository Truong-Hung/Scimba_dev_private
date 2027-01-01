"""Slow runs moved from tests/test_jax/linear_approximation/test_schwarz_stars.py (each over 10 s cold); run by hand, not by pytest."""

import jax
import numpy as np
from test_jax.linear_approximation.test_schwarz_stars import (
    _disk_container,
    _iterations,
)

import scimba
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains


def bench_the_star_lowers_the_iterations_on_a_polar_disk():
    """MG-CG with Chebyshev over the stack Schwarz, 36 sectors, Q2, 4 cells
    per sector side. The pole's cells have aspect ratio ``~ 36 n / 2 pi``:
    without the star the count is 16 (measured at 4 cells; 19 at 8, 23 at 16),
    with it 14 (13, 13). Threshold with a margin of one. The flatness over the
    refinement is a study kept out of the tests.
    """
    with_stars, without = _iterations(4, True), _iterations(4, False)
    assert with_stars <= 15, with_stars
    assert with_stars < without, (with_stars, without)


def bench_the_set_up_under_jit_uses_the_dense_star_and_agrees():
    """Inside a trace the blocks are traced and the star falls back on the
    dense inverse (the banded order is a host computation): the same
    application as the eager set-up, whose probed blocks give the dense star
    too.
    """
    scheme = _disk_container(2)
    dofs = scheme._initial_dofs().reshape(-1)
    jvp_base = type(scheme)._make_jvp_base_fn()

    def jvp(d, v):
        return jvp_base(scheme, d, v)

    schwarz = Schwarz(
        patches=Subdomains(overlap=1), combine="additive", scaling="multiplicity"
    )
    r = scimba.xp.asarray(np.random.default_rng(0).normal(size=dofs.size))
    eager = np.asarray(schwarz.build(scheme, dofs, None, jvp, None)(r))
    traced = jax.jit(lambda d, v: schwarz.build(scheme, d, None, jvp, None)(v))
    np.testing.assert_allclose(np.asarray(traced(dofs, r)), eager, atol=1e-11)
    assert (
        schwarz.setup(scheme, dofs, None, scimba.jit(lambda v: jvp(dofs, v))).sizes[2]
        == "inverse"
    )
