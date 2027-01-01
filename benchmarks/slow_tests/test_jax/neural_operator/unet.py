"""Slow runs moved from tests/test_jax/neural_operator/test_unet.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.neural_operator.test_unet import KEY, _grid

import scimba
from scimba_jax.neural_operator.discrete_no.grid_based.unet import UNet


@pytest.mark.parametrize("dim, n", [(1, 32), (2, 16), (3, 8)])
def bench_shapes_in_every_dimension(dim, n):
    """The output lives on the same grid as the input."""
    grid = _grid(dim, n)
    net = UNet(grid, 3, 2, KEY, levels=1, base_channels=4)
    assert net(scimba.xp.ones((*[n] * dim, 3))).shape == (*[n] * dim, 2)


def bench_levels_deepen_the_network():
    """More levels, more parameters, same output shape."""
    grid = _grid(2, 16)
    shallow = UNet(grid, 1, 1, KEY, levels=1, base_channels=4)
    deep = UNet(grid, 1, 1, KEY, levels=3, base_channels=4)
    assert deep.ndof() > shallow.ndof()
    u = scimba.xp.ones((16, 16, 1))
    assert shallow(u).shape == deep(u).shape == (16, 16, 1)
