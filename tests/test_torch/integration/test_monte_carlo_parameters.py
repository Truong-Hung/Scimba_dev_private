from typing import Any, List, Tuple

import pytest
import torch

from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Square2D
from scimba_torch.integration.monte_carlo_parameters import (
    SobolParametricSampler,
    UniformParametricSampler,
    UniformVelocitySampler,
    UniformVelocitySamplerOnCuboid,
    _check_and_cast_argument,
    _is_param_domain_type,
    _is_param_type,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

parameter_samplers = [SobolParametricSampler, UniformParametricSampler]


def test_is_PARAM_TYPE():
    assert _is_param_type(1)
    assert _is_param_type(1.0)
    assert not _is_param_type([1.0])
    assert not _is_param_type(None)


def test_is_PARAM_DOMAIN_TYPE():
    assert _is_param_domain_type([])
    assert _is_param_domain_type(tuple())
    assert _is_param_domain_type([(1, 2)])
    assert _is_param_domain_type(((1, 2),))
    assert _is_param_domain_type([(1, 2), (0.0, 1.0)])

    assert not _is_param_domain_type((1, 2))
    assert not _is_param_domain_type([(1, 2, 3)])


def _is_List_Tuple_float_float(arg: Any) -> bool:
    return isinstance(arg, List) and all(
        isinstance(a, Tuple)
        and (len(a) == 2)
        and isinstance(a[0], float)
        and isinstance(a[1], float)
        for a in arg
    )


def test_check_and_cast_argument():
    resb, rest = _check_and_cast_argument([])
    assert resb and _is_List_Tuple_float_float(rest)
    assert len(rest) == 0

    resb, rest = _check_and_cast_argument([(1.0, 2.0)])
    assert resb and _is_List_Tuple_float_float(rest)
    assert (len(rest) == 1) and (rest[0][0] == 1.0) and (rest[0][1] == 2.0)

    resb, rest = _check_and_cast_argument([(1, 2)])
    assert resb and _is_List_Tuple_float_float(rest)
    assert (len(rest) == 1) and (rest[0][0] == 1.0) and (rest[0][1] == 2.0)

    resb, rest = _check_and_cast_argument([(1, 2), (3.0, 4.0)])
    assert resb and _is_List_Tuple_float_float(rest)
    assert (
        (len(rest) == 2)
        and (rest[0][0] == 1.0)
        and (rest[0][1] == 2.0)
        and (rest[1][0] == 3.0)
        and (rest[1][1] == 4.0)
    )

    resb, rest = _check_and_cast_argument([(1, 2, 3)])
    assert (not resb) and _is_List_Tuple_float_float(rest) and len(rest) == 0


@pytest.mark.parametrize("parametric_sampler", parameter_samplers)
def test_ParametricSampler_errors(parametric_sampler):
    with pytest.raises(TypeError):
        parametric_sampler(None)

    with pytest.raises(TypeError):
        parametric_sampler(0.0)

    with pytest.raises(TypeError):
        parametric_sampler([(1, 1, 1)])

    with pytest.raises(ValueError):
        parametric_sampler([(1.0, 0.0)])


param_domains = [[], [(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]]


@pytest.mark.parametrize("param_domain", param_domains)
@pytest.mark.parametrize("parametric_sampler", parameter_samplers)
@pytest.mark.parametrize("pre_sampling", [True, False])
def test_ParametricSampler(param_domain, parametric_sampler, pre_sampling):
    sampler = parametric_sampler(param_domain, pre_sampling=pre_sampling)
    d = len(param_domain)
    assert sampler.dim == d

    with pytest.raises(TypeError):
        sampler.sample(1.0)

    with pytest.raises(ValueError):
        sampler.sample(-1)

    nbsamples = [0, 1, 2, 11]
    datas = [sampler.sample(n) for n in nbsamples]
    assert all(isinstance(data, LabelTensor) for data in datas)
    assert all(data.shape == (n, d) for data, n in zip(datas, nbsamples))
    assert all(torch.all(data.labels == 0) for data in datas)
    assert all(
        (
            torch.all(data.x[:, i] >= sampler.bound[0])
            and torch.all(data.x[:, i] <= sampler.bound[1])
            for i in range(0, d)
        )
        for data in datas
    )


def test_UniformVelocitySampler_error():
    with pytest.raises(TypeError):
        UniformVelocitySampler(None)

    with pytest.raises(TypeError):
        UniformVelocitySampler(1)


velocity_domains = [
    Circle2D(torch.tensor([0, 0]), 1.0),
    Circle2D(torch.tensor([0, 0]), 5.0),
]


@pytest.mark.parametrize("velocity_domain", velocity_domains)
def test_UniformVelocitySampler(velocity_domain):
    sampler = UniformVelocitySampler(velocity_domain)
    d = 2
    r = velocity_domain.radius
    assert sampler.dim == d

    with pytest.raises(TypeError):
        sampler.sample(1.0)

    with pytest.raises(ValueError):
        sampler.sample(-1)

    nbsamples = [0, 1, 2, 11]
    datas = [sampler.sample(n) for n in nbsamples]
    assert all(isinstance(data, LabelTensor) for data in datas)
    assert all(data.shape == (n, d) for data, n in zip(datas, nbsamples))
    assert all(torch.all(data.labels == 0) for data in datas)
    assert all(
        torch.allclose(
            torch.linalg.norm(data.x, dim=1), r * torch.ones((data.x.shape[0], 1))
        )
        for data in datas
    )


def test_UniformVelocitySamplerOnCuboid_Errors():
    domain = Circle2D([1.0, 1.0], 1.0)
    with pytest.raises(TypeError):
        UniformVelocitySamplerOnCuboid(domain)

    domain = Square2D([(0.0, 1.0), (0.0, 1.0)])
    sampler = UniformVelocitySamplerOnCuboid(domain)
    with pytest.raises(TypeError):
        sampler.sample(0.1)
    with pytest.raises(ValueError):
        sampler.sample(-1)
