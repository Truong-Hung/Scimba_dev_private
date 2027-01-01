"""All three container kinds of the hook tests (the pipeline runs one), at order 1; run by hand."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_pre_computation_containers import (
    KINDS,
    _container,
    _Differentiated,
    _dofs,
    _Frozen,
    exact_solution,
)


@pytest.mark.parametrize("kind", KINDS)
def bench_differentiated_hook_makes_newton_exact(kind):
    container, report = _container(kind, _Differentiated, "jvp").solve(
        tol=1e-12, max_iter_linear=400, return_report=True
    )
    assert int(report.n_iter) == 1
    assert np.max(np.abs(_dofs(container) - exact_solution(kind))) < 1e-10


@pytest.mark.parametrize("kind", KINDS)
def bench_frozen_hook_sees_every_patch(kind):
    container, report = _container(kind, _Frozen).solve(tol=1e-12, return_report=True)
    assert bool(report.converged) and int(report.n_iter) > 2
    assert np.max(np.abs(_dofs(container) - exact_solution(kind))) < 1e-10
