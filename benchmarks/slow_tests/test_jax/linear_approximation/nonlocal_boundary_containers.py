"""Slow runs moved from tests/test_jax/linear_approximation/test_nonlocal_boundary_containers.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_nonlocal_boundary_containers import (
    _patches,
    _single,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)


def bench_the_container_reproduces_one_mesh():
    single = EllipticFEscheme.solve(_single())
    container = _patches(ConformingBlockStructuredFEscheme).solve(tol=1e-13)
    points = scimba.xp.asarray(np.random.default_rng(0).uniform(0.02, 0.98, (40, 2)))
    expected = np.asarray(single.variables.evaluate(points))
    got = np.asarray(container.variables.evaluate(points))
    assert np.max(np.abs(got - expected)) < 1e-10 * np.max(np.abs(expected))
