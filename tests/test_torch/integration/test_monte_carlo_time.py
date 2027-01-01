import pytest
import torch

from scimba_torch.integration.monte_carlo_time import UniformTimeSampler, _is_time_type
from scimba_torch.utils.scimba_tensors import LabelTensor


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
    sampler = UniformTimeSampler(time_interval)

    with pytest.raises(TypeError):
        sampler.sample(1.0)

    with pytest.raises(ValueError):
        sampler.sample(-1)

    nbsamples = [0, 1, 2, 11]
    datas = [sampler.sample(n) for n in nbsamples]
    assert all(isinstance(data, LabelTensor) for data in datas)
    assert all(data.shape == (n, 1) for data, n in zip(datas, nbsamples))
    assert all(torch.all(data.labels == 0) for data in datas)
    assert all(
        torch.all(data.x >= sampler.bound[0]) and torch.all(data.x <= sampler.bound[1])
        for data in datas
    )
