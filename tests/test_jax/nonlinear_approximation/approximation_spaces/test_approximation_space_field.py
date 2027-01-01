"""An approximation space answers the field methods a Galerkin field answers.

``local_evaluate``, ``evaluate`` and ``critical_points`` (grid seeds, then
Newton) on a space whose output is a known saddle plus a small network term:
the post-processing ``(x0 - a)^2 - (x1 - b)^2 + eps * net`` keeps one saddle
near ``(a, b)``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP

SADDLE = (0.3, -0.2)


def _saddle(out, x):
    return (x[..., 0:1] - SADDLE[0]) ** 2 - (x[..., 1:2] - SADDLE[1]) ** 2 + 1e-6 * out


@pytest.fixture(scope="module")
def space():
    net = MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    return ApproximationSpace(
        {"x": 2}, [(net, "scalar", None)], model_type="x", post_processing=_saddle
    )


def test_local_evaluate_and_evaluate_are_create_variables(space):
    points = scimba.xp.asarray([[0.1, 0.2], [-0.5, 0.4]])
    expected = space.create_variables()[0].vmap_on_physical_variables()(space, points)
    batch = space.evaluate(points)
    assert batch.shape == (2, 1)
    assert np.allclose(batch, np.asarray(expected).reshape(2, 1), atol=1e-14)
    assert np.allclose(space.local_evaluate(points[0]), batch[0], atol=1e-14)


def test_critical_points_needs_a_box(space):
    with pytest.raises(ValueError, match="box"):
        space.critical_points()
