"""scimba.random on JAX: eager normal/uniform drawn by size bucket, same bits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import monitoring

from scimba._backends import _jax

jax.config.update("jax_enable_x64", True)

SHAPES = [(), (1,), (3,), (7, 5), (2, 3, 4), (33, 17)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [None, jnp.float32])
def test_bucketed_draws_are_the_jax_bits(shape, dtype):
    key = jax.random.key(11)
    for ours, ref in (
        (_jax.random.normal(key, shape, dtype), jax.random.normal(key, shape, dtype)),
        (
            _jax.random.uniform(key, shape, dtype, -0.3, 0.7),
            jax.random.uniform(key, shape, dtype, -0.3, 0.7),
        ),
    ):
        assert ours.dtype == ref.dtype and ours.shape == ref.shape
        np.testing.assert_array_equal(np.asarray(ours), np.asarray(ref))


def test_array_bounds_and_traces_take_the_plain_call():
    key = jax.random.key(3)
    lo, hi = jnp.array([0.0, 1.0]), jnp.array([1.0, 3.0])
    np.testing.assert_array_equal(
        _jax.random.uniform(key, (4, 2), minval=lo, maxval=hi),
        jax.random.uniform(key, (4, 2), minval=lo, maxval=hi),
    )
    traced = jax.jit(lambda k: _jax.random.normal(k, (5,)))(key)
    np.testing.assert_array_equal(traced, jax.random.normal(key, (5,)))


def test_a_new_shape_of_the_same_bucket_compiles_nothing():
    key = jax.random.key(0)
    _jax.random.normal(key, (9, 7))  # bucket 64
    count = [0]

    def listener(event, duration, **_):
        if event == "/jax/core/compile/backend_compile_duration":
            count[0] += 1

    monitoring.register_event_duration_secs_listener(listener)
    try:
        _jax.random.normal(key, (6, 10))
        _jax.random.normal(key, (50,))
    finally:
        monitoring.unregister_event_duration_listener(listener)
    assert count[0] == 0
