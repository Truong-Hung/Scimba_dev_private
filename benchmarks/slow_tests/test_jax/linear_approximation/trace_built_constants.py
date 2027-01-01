"""Slow runs moved from tests/test_jax/linear_approximation/test_trace_built_constants.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_trace_built_constants import _heat_solve

import scimba


def bench_dg_time_scheme_eager_after_a_batched_trace():
    # Earlier tests may have traced the mesh storage on an equal mesh, which
    # would hide the leak: start from empty compilation caches.
    scimba.clear_caches()
    cs = scimba.xp.asarray([1.0, 2.0])
    batched = scimba.jit(scimba.vmap(_heat_solve))(cs)
    for k in range(2):
        eager = _heat_solve(float(cs[k]))
        assert np.allclose(np.asarray(batched[k]), np.asarray(eager), atol=1e-12)
