import pytest

import scimba
import scimba_jax
from scimba_jax.nonlinear_approximation.integration.monte_carlo_box import (
    BoxSampler,
    NumpyUniform,
)


def test_box_sampler_raise():
    with pytest.raises(ValueError):
        BoxSampler([tuple()])

    with pytest.raises(ValueError):
        BoxSampler(scimba.xp.array([tuple()]))

    with pytest.raises(ValueError):
        BoxSampler([(1.0, 2.0, 3.0)])

    with pytest.raises(ValueError):
        BoxSampler(scimba.xp.array([(1.0, 2.0, 3.0)]))


@pytest.mark.parametrize("bounds", [[], [(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]])
def test_box_sampler_init(bounds):
    sampler = BoxSampler(bounds)

    assert isinstance(sampler.bounds, scimba.xp.ndarray)
    assert sampler.dim == len(bounds)

    sampler = BoxSampler(scimba.xp.array(bounds))

    assert isinstance(sampler.bounds, scimba.xp.ndarray)
    assert sampler.dim == len(bounds)


def test__check_n_argument():
    sampler = BoxSampler([])

    with pytest.raises(TypeError):
        sampler._check_n_argument(1.0)

    with pytest.raises(ValueError):
        sampler._check_n_argument(-1)


def test_box_sampler_sample_raise():
    key = scimba.random.key(0)

    sampler = BoxSampler([])

    with pytest.raises(TypeError):
        sampler.sample(key, 1.0)

    with pytest.raises(ValueError):
        sampler.sample(key, -1)


N_COLLOCS = [0, 1, 2, 11]


@pytest.mark.parametrize("bounds", [[], [(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]])
@pytest.mark.parametrize("dtype", [scimba.xp.float32, scimba.xp.float64])
def test_box_sampler_sample(bounds, dtype):
    save_dtype = scimba_jax.get_default_dtype()
    scimba_jax.set_default_dtype(dtype)

    key = scimba.random.key(0)

    sampler = BoxSampler(bounds)

    for n_colloc in N_COLLOCS:
        nkey, x = sampler.sample(key, n_colloc)

        assert bool(scimba.xp.all(nkey == key)) == (len(bounds) == 0)
        assert x.shape == (n_colloc, len(bounds))
        assert x.dtype is scimba.xp.dtype(dtype)
        assert all(
            scimba.xp.all(x[:, i] >= bounds[i][0])
            and scimba.xp.all(x[:, i] <= bounds[i][1])
            for i in range(len(bounds))
        )

    scimba_jax.set_default_dtype(save_dtype)


# Tests for NumpyUniform class


def test_numpy_uniform_raise():
    """Test that NumpyUniform raises ValueError for invalid bounds."""
    with pytest.raises(ValueError):
        NumpyUniform([(1.0, 2.0, 3.0)])

    with pytest.raises(ValueError):
        NumpyUniform(scimba.xp.array([(1.0, 2.0, 3.0)]))


@pytest.mark.parametrize("bounds", [[(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]])
def test_numpy_uniform_init(bounds):
    """Test NumpyUniform initialization."""
    sampler = NumpyUniform(bounds)

    assert isinstance(sampler.bounds, scimba.xp.ndarray)
    assert sampler.dim == len(bounds)
    assert hasattr(sampler, "lower")
    assert hasattr(sampler, "upper")
    assert scimba.xp.all(sampler.lower == scimba.xp.array([b[0] for b in bounds]))
    assert scimba.xp.all(sampler.upper == scimba.xp.array([b[1] for b in bounds]))

    sampler = NumpyUniform(scimba.xp.array(bounds))

    assert isinstance(sampler.bounds, scimba.xp.ndarray)
    assert sampler.dim == len(bounds)
    assert hasattr(sampler, "lower")
    assert hasattr(sampler, "upper")
    assert scimba.xp.all(sampler.lower == scimba.xp.array([b[0] for b in bounds]))
    assert scimba.xp.all(sampler.upper == scimba.xp.array([b[1] for b in bounds]))


@pytest.mark.parametrize("bounds", [[(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]])
@pytest.mark.parametrize("dtype", [scimba.xp.float32, scimba.xp.float64])
def test_numpy_uniform_sample(bounds, dtype):
    """Test NumpyUniform.sample() method."""
    save_dtype = scimba_jax.get_default_dtype()
    scimba_jax.set_default_dtype(dtype)

    key = scimba.random.key(0)

    sampler = NumpyUniform(bounds)

    for n_colloc in N_COLLOCS:
        nkey, x = sampler.sample(key, n_colloc)

        # For NumpyUniform, the key should always be returned unchanged
        assert nkey is key
        assert x.shape == (n_colloc, len(bounds))
        assert x.dtype is scimba.xp.dtype(dtype)
        assert all(
            scimba.xp.all(x[:, i] >= bounds[i][0])
            and scimba.xp.all(x[:, i] <= bounds[i][1])
            for i in range(len(bounds))
        )

    scimba_jax.set_default_dtype(save_dtype)


@pytest.mark.parametrize("bounds", [[(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]])
@pytest.mark.parametrize("dtype", [scimba.xp.float32, scimba.xp.float64])
def test_numpy_uniform_build_sample_func(bounds, dtype):
    """Test NumpyUniform.build_sample_func() method."""
    save_dtype = scimba_jax.get_default_dtype()
    scimba_jax.set_default_dtype(dtype)

    key = scimba.random.key(0)

    sampler = NumpyUniform(bounds)

    for n_colloc in N_COLLOCS:
        sample_func = sampler.build_sample_func(n_colloc)

        nkey, x = sample_func(key)

        # For NumpyUniform, the key should always be returned unchanged
        assert nkey is key
        assert x.shape == (n_colloc, len(bounds))
        assert x.dtype is scimba.xp.dtype(dtype)
        assert all(
            scimba.xp.all(x[:, i] >= bounds[i][0])
            and scimba.xp.all(x[:, i] <= bounds[i][1])
            for i in range(len(bounds))
        )

    scimba_jax.set_default_dtype(save_dtype)


def test_build_sample_func_raise():
    sampler = BoxSampler([])

    with pytest.raises(TypeError):
        sampler.build_sample_func(1.0)

    with pytest.raises(ValueError):
        sampler.build_sample_func(-1)


@pytest.mark.parametrize("bounds", [[], [(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]])
@pytest.mark.parametrize("dtype", [scimba.xp.float32, scimba.xp.float64])
def test_build_sample_func(bounds, dtype):
    save_dtype = scimba_jax.get_default_dtype()
    scimba_jax.set_default_dtype(dtype)

    key = scimba.random.key(0)

    sampler = BoxSampler(bounds)

    for n_colloc in N_COLLOCS:
        sample_func = sampler.build_sample_func(n_colloc)
        jitted_sample_func = scimba.jit(sample_func)

        nkey, x = sample_func(key)

        assert (nkey is key) == (len(bounds) == 0)
        assert x.shape == (n_colloc, len(bounds))
        assert x.dtype is scimba.xp.dtype(dtype)
        assert all(
            scimba.xp.all(x[:, i] >= bounds[i][0])
            and scimba.xp.all(x[:, i] <= bounds[i][1])
            for i in range(len(bounds))
        )

        nkey, x = jitted_sample_func(key)

        if len(bounds) > 0:
            assert not scimba.xp.all(nkey == key)
        else:
            assert scimba.xp.all(nkey == key)

        assert x.shape == (n_colloc, len(bounds))
        assert x.dtype is scimba.xp.dtype(dtype)
        assert all(
            scimba.xp.all(x[:, i] >= bounds[i][0])
            and scimba.xp.all(x[:, i] <= bounds[i][1])
            for i in range(len(bounds))
        )

    scimba_jax.set_default_dtype(save_dtype)
