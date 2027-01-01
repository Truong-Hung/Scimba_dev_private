"""Slow runs moved from tests/test_jax/neural_operator/test_gino.py (each over 5 s); run by hand, not by pytest."""

from test_jax.neural_operator.test_gino import N_CLOUD, RADIUS, SMALL, cloud, grid, sdf

import scimba
from scimba_jax.neural_operator.discrete_no.pointcloud_based.gino import GINO


def bench_the_shapes_are_the_geometry_s(grid):
    """In on the grid, out on the cloud: that is the whole contract."""
    operator = GINO(cloud(), grid, RADIUS, key=scimba.random.key(1), **SMALL)
    assert operator(grid_input=sdf(grid)).shape == (N_CLOUD, 1)

    two_fields = GINO(
        cloud(), grid, RADIUS, key=scimba.random.key(1), out_channels=3, **SMALL
    )
    assert two_fields(grid_input=sdf(grid)).shape == (N_CLOUD, 3)
