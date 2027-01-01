import pytest

import scimba
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
    _is_time_type,
)


def test_is_TIME_TYPE():
    assert _is_time_type(1)
    assert _is_time_type(1.0)
    assert not _is_time_type([1.0])
    assert not _is_time_type(None)


def test_UniformTimeSampler_error():
    with pytest.raises(TypeError):
        UniformTimeSampler(None)

    with pytest.raises(TypeError):
        UniformTimeSampler(0.0)

    with pytest.raises(TypeError):
        UniformTimeSampler((1, 1, 1))

    with pytest.raises(ValueError):
        UniformTimeSampler((1.0, 0.0))


time_intervals = [(0.0, 1.0), [0.0, 1.0], (0, 1.0), (1.0, 1.0)]


@pytest.mark.parametrize("time_interval", time_intervals)
def test_UniformTimeSampler(time_interval):
    key = scimba.random.key(0)

    sampler = UniformTimeSampler(time_interval)

    with pytest.raises(TypeError):
        sampler.sample(key, 1.0)

    with pytest.raises(ValueError):
        sampler.sample(key, -1)

    nbsamples = [0, 1, 2, 11]
    datas = [sampler.sample(key, n) for n in nbsamples]
    assert all(
        all(isinstance(dat, scimba.xp.ndarray) for dat in data) for data in datas
    )
    assert all(len(data) == 2 for data in datas)
    assert all(data[1].shape == (n, 1) for data, n in zip(datas, nbsamples))
    assert all(
        (
            scimba.xp.all(data[1][:, 0] >= time_interval[0])
            and scimba.xp.all(data[1][:, 0] <= time_interval[1])
        )
        for data in datas
    )

    key = scimba.random.key(0)

    for nb_sample in nbsamples:
        sample_func = sampler.build_sample_func(nb_sample)
        jitted_sample_func = scimba.jit(sample_func)

        nkey, data = sample_func(key)
        assert isinstance(key, scimba.xp.ndarray) and isinstance(
            data, scimba.xp.ndarray
        )
        assert not scimba.xp.all(nkey == key)
        assert data.shape == (nb_sample, 1)
        assert scimba.xp.all(data[:, 0] >= time_interval[0]) and scimba.xp.all(
            data[:, 0] <= time_interval[1]
        )

        nkey, data = jitted_sample_func(key)
        assert isinstance(key, scimba.xp.ndarray) and isinstance(
            data, scimba.xp.ndarray
        )
        assert not scimba.xp.all(nkey == key)
        assert data.shape == (nb_sample, 1)
        assert scimba.xp.all(data[:, 0] >= time_interval[0]) and scimba.xp.all(
            data[:, 0] <= time_interval[1]
        )
