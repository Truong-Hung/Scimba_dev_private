import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    default_combine,
    default_partition,
)


@pytest.fixture
def approx_space():
    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
    )
    return space


def test_default_partition(approx_space):
    default_partition(approx_space)


def test_default_combine(approx_space):
    default_combine(approx_space, None)


def test_default_partition_combine(approx_space):
    active, frozen = default_partition(approx_space)
    nspace = default_combine(active, frozen)
    assert nspace is approx_space
