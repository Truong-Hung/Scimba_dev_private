"""Slow runs moved from tests/test_jax/neural_operator/layers/test_fno_block.py (each over 5 s); run by hand, not by pytest."""

from test_jax.neural_operator.layers.test_fno_block import CHANNELS, KEY, MODES, SHAPE

import scimba
from scimba_jax.neural_operator.layers.grid_based.fno_block import FNOBlock


def bench_shapes_and_batching():
    """A block preserves the shape, and is batched by vmap."""
    block = FNOBlock(2, SHAPE, CHANNELS, MODES, KEY)
    u = scimba.random.normal(KEY, (*SHAPE, CHANNELS))
    assert block(u).shape == (*SHAPE, CHANNELS)
    assert scimba.vmap(block)(scimba.xp.ones((4, *SHAPE, CHANNELS))).shape == (
        4,
        *SHAPE,
        CHANNELS,
    )
