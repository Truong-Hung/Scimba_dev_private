"""Tests of the FNO on a grid: lifting, blocks, projection."""

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.fno import (
    FNO,
    FNOModulated,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)


def _grid(dim, n):
    return GridData(dim, HypercubeND([(0.0, 1.0)] * dim), (n,) * dim)


@pytest.mark.parametrize("dim, n", [(1, 32), (3, 8)])
def test_shapes_in_every_dimension(dim, n):
    """The output lives on the same grid as the input."""
    net = FNO(_grid(dim, n), 3, 2, KEY, n_modes=2, hidden_channels=4, n_blocks=1)
    assert net(scimba.xp.ones((*[n] * dim, 3))).shape == (*[n] * dim, 2)


def test_the_number_of_functions_is_what_the_user_declares():
    """A single field by default, and the MLPs carry the count."""
    grid = _grid(2, 16)
    one = FNO(grid, key=KEY, n_modes=3, hidden_channels=4, n_blocks=1)
    assert one.in_channels == one.out_channels == 1
    assert one(scimba.xp.ones((16, 16, 1))).shape == (16, 16, 1)

    many = FNO(grid, 4, 3, KEY, n_modes=3, hidden_channels=4, n_blocks=1)
    assert many(scimba.xp.ones((16, 16, 4))).shape == (16, 16, 3)
    # Only the two MLPs grow: the blocks live at hidden_channels.
    assert many.ndof() > one.ndof()


def test_a_wrong_number_of_channels_is_refused():
    """A wrong number of functions raises at once."""
    net = FNO(_grid(1, 32), 2, 1, KEY, n_modes=4, hidden_channels=4, n_blocks=1)
    with pytest.raises(ValueError, match="channels"):
        net(scimba.xp.ones((32, 3)))


def test_the_same_weights_work_at_another_resolution():
    """The central property: the weights are indexed by MODE.

    Without the coordinates, an FNO evaluates at 128 points what it learned
    at 64, and on a constant input it returns the same value: the function is
    the same, only its sampling changes.
    """
    net = FNO(
        _grid(1, 32),
        key=KEY,
        n_modes=4,
        hidden_channels=4,
        n_blocks=1,
        use_coordinates=False,
    )
    coarse = net(scimba.xp.ones((32, 1)))
    fine = net(scimba.xp.ones((64, 1)))
    assert fine.shape == (64, 1)
    assert scimba.xp.allclose(coarse.mean(), fine.mean(), atol=1e-10)


def test_coordinates_are_evaluated_on_the_incoming_grid():
    """The coordinates are channels, hence FUNCTIONS evaluated on the grid.
    use_coordinates=True must therefore follow the requested resolution,
    exactly as use_coordinates=False already does.
    """
    net = FNO(
        _grid(1, 32),
        key=KEY,
        n_modes=4,
        hidden_channels=4,
        n_blocks=1,
        use_coordinates=True,
    )
    for n in (32, 64, 128):
        assert net(scimba.xp.ones((n, 1))).shape == (n, 1)

    # At the declared resolution, the recomputed coordinates ARE grid_data.grid.
    assert scimba.xp.allclose(net._coordinates((32,)), net.grid_data.grid)

    # And the returned function is the SAME whatever the resolution:
    # subsampling the fine output must give back the coarse output.
    coarse = net(scimba.xp.ones((32, 1)))
    fine = net(scimba.xp.ones((64, 1)))
    assert scimba.xp.max(scimba.xp.abs(fine[::2] - coarse)) < 1e-3


def test_batching_and_jit():
    """A layer acts on ONE sample; the batch is added by vmap."""
    net = FNO(_grid(2, 16), key=KEY, n_modes=2, hidden_channels=4, n_blocks=1)
    batch = scimba.xp.ones((3, 16, 16, 1))
    assert scimba.vmap(net)(batch).shape == (3, 16, 16, 1)
    assert scimba.jit(scimba.vmap(net))(batch).shape == (3, 16, 16, 1)


def test_at_least_one_block():
    """An FNO without a block is only a local MLP, so it raises."""
    with pytest.raises(ValueError, match="n_blocks"):
        FNO(_grid(1, 16), key=KEY, n_blocks=0)


def test_nyquist_is_checked_at_construction():
    """Too many modes for the declared grid raises at once."""
    with pytest.raises(ValueError, match="Nyquist"):
        FNO(_grid(1, 16), key=KEY, n_modes=12)


# ── modulated version ─────────────────────────────────────────────────────────


def test_modulation_reaches_every_piece():
    """Lifting, blocks AND projection depend on mu.

    This is checked through where ``phi`` appears: one ``phi`` per local MLP
    and, in each block, one for the spectral path and one per layer of the
    channel mixing.
    """
    net = FNOModulated(
        _grid(1, 16),
        key=KEY,
        n_modes=2,
        hidden_channels=4,
        n_blocks=2,
        param_size=1,
    )
    assert hasattr(net.lifting.layers[0], "phi")
    assert hasattr(net.projection.layers[0], "phi")
    for block in net.blocks:
        assert hasattr(block.convolution.linear, "phi")
        assert hasattr(block.channel_mlp.layers[0], "phi")


def test_modulated_batches_one_mu_per_sample():
    """A batch is a stack of (u, mu) pairs, one mu per simulation."""
    net = FNOModulated(
        _grid(1, 16),
        key=KEY,
        n_modes=2,
        hidden_channels=4,
        n_blocks=1,
        param_size=1,
        latent_size=4,
    )
    batch_u = scimba.random.normal(KEY, (4, 16, 1))
    batch_mu = scimba.xp.linspace(-2.0, 0.0, 4)[:, None]
    out = scimba.jit(scimba.vmap(net))(batch_u, batch_mu)
    assert out.shape == (4, 16, 1)
    # Two different parameters on the same input give two outputs.
    same_u = scimba.xp.repeat(batch_u[:1], 2, axis=0)
    two = scimba.vmap(net)(same_u, scimba.xp.array([[-2.0], [0.0]]))
    assert not scimba.xp.allclose(two[0], two[1])


def test_modulated_is_differentiable_through_mu():
    """The gradient flows through phi: this is what allows learning the mixing."""
    net = FNOModulated(
        _grid(1, 16),
        key=KEY,
        n_modes=2,
        hidden_channels=4,
        n_blocks=1,
        param_size=1,
        latent_size=4,
    )
    u = scimba.random.normal(KEY, (16, 1))
    grad = scimba.grad(lambda mu: scimba.xp.sum(net(u, mu) ** 2))(
        scimba.xp.array([0.5])
    )
    assert scimba.xp.all(scimba.xp.isfinite(grad))
    assert not scimba.xp.allclose(grad, 0.0)
