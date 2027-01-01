"""Slow runs moved from tests/test_jax/linear_approximation/test_pre_computation.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_pre_computation import (
    _FrozenMean,
    _scheme,
    _solver,
)

import scimba


@pytest.mark.parametrize("kind", ["fe", "dg"])
def bench_the_field_answers_the_shared_methods(kind):
    """``scheme.field(dofs)``: what the hook sees, with the shared methods."""
    solved = _solver(kind).solve(_scheme(_FrozenMean(), kind=kind))
    field = solved.field([v.dofsl for v in solved.variables_list])
    centre = scimba.xp.asarray([0.5, 0.5])
    assert field.local_evaluate(centre).shape == (1,)
    assert field.evaluate(centre[None]).shape == (1, 1)
    crit = field.critical_points()
    # The solution's maximum is the square's centre (symmetry).
    x = np.asarray(crit.x)[np.asarray(crit.found)]
    assert np.min(np.linalg.norm(x - 0.5, axis=1)) < 1e-6
