"""Tests of the U-Net on a grid."""

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.unet import (
    UNet,
    UNetModulated,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)


def _grid(dim, n):
    return GridData(dim, HypercubeND([(0.0, 1.0)] * dim), (n,) * dim)


def test_skip_connections_are_optional_and_cost_parameters():
    """Without skips, the decoder receives fewer channels, so fewer weights."""
    grid = _grid(2, 8)
    with_skip = UNet(grid, 1, 1, KEY, levels=2, base_channels=4, skip=True)
    without = UNet(grid, 1, 1, KEY, levels=2, base_channels=4, skip=False)
    assert with_skip.ndof() > without.ndof()


def test_mean_pooling_is_an_option():
    """Both poolings work and give different outputs."""
    grid = _grid(2, 16)
    u = scimba.random.normal(KEY, (16, 16, 1))
    with_max = UNet(grid, 1, 1, KEY, levels=2, base_channels=4, pooling="max")
    with_mean = UNet(grid, 1, 1, KEY, levels=2, base_channels=4, pooling="mean")
    assert not scimba.xp.allclose(with_max(u), with_mean(u))


def test_coordinates_can_be_added_as_channels():
    """The grid provides the coordinates, concatenated to the input channels."""
    grid = _grid(2, 16)
    plain = UNet(grid, 1, 1, KEY, levels=1, base_channels=4)
    with_coords = UNet(grid, 1, 1, KEY, levels=1, base_channels=4, use_coordinates=True)
    # 2 extra coordinate channels at the first convolution
    assert with_coords.ndof() > plain.ndof()
    assert with_coords(scimba.xp.ones((16, 16, 1))).shape == (16, 16, 1)


def test_a_grid_that_does_not_halve_is_refused_at_construction():
    """The error is raised at construction, before any concatenation."""
    grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (12, 12))
    with pytest.raises(ValueError, match="divisible by 8"):
        UNet(grid, 1, 1, KEY, levels=3)


def test_an_input_on_another_grid_is_refused():
    """The operator knows which grid it lives on."""
    net = UNet(_grid(2, 16), 1, 1, KEY, levels=1, base_channels=4)
    with pytest.raises(ValueError, match="the declared grid is"):
        net(scimba.xp.ones((32, 32, 1)))


def test_unknown_pooling_is_refused():
    """A typo must not pass silently."""
    with pytest.raises(ValueError, match="unknown pooling"):
        UNet(_grid(2, 16), 1, 1, KEY, pooling="avg")


def test_modulated_unet_depends_on_mu():
    """Every kernel changes with the parameter."""
    grid = _grid(2, 16)
    net = UNetModulated(
        grid, 1, 1, KEY, levels=1, base_channels=4, param_size=2, latent_size=3
    )
    u = scimba.random.normal(KEY, (16, 16, 1))
    first = net(u, scimba.xp.array([0.5, -0.5]))
    second = net(u, scimba.xp.array([1.5, 2.0]))
    assert first.shape == (16, 16, 1)
    assert not scimba.xp.allclose(first, second)


def test_modulated_unet_batches_one_mu_per_sample():
    """vmap(net)(batch_u, batch_mu): in_axes=(0, 0)."""
    grid = _grid(2, 16)
    net = UNetModulated(
        grid, 1, 1, KEY, levels=1, base_channels=4, param_size=2, latent_size=3
    )
    batch_u = scimba.xp.ones((4, 16, 16, 1))
    batch_mu = scimba.random.normal(KEY, (4, 2))
    out = scimba.vmap(net)(batch_u, batch_mu)
    assert out.shape == (4, 16, 16, 1)
    assert not scimba.xp.allclose(out[0], out[1])
