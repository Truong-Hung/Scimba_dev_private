from typing import Any

import pytest

import scimba
import scimba_jax
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Circle2D, Square2D
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
    UniformVelocitySamplerOnCuboid,
    _check_and_cast_argument,
    _is_param_domain_type,
    _is_param_type,
)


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


def _is_list_tuple_float_float(arg: Any) -> bool:
    return isinstance(arg, list) and all(
        isinstance(a, tuple)
        and (len(a) == 2)
        and isinstance(a[0], float)
        and isinstance(a[1], float)
        for a in arg
    )


def test_check_and_cast_argument():
    resb, rest = _check_and_cast_argument([])
    assert resb and _is_list_tuple_float_float(rest)
    assert len(rest) == 0

    resb, rest = _check_and_cast_argument([(1.0, 2.0)])
    assert resb and _is_list_tuple_float_float(rest)
    assert (len(rest) == 1) and (rest[0][0] == 1.0) and (rest[0][1] == 2.0)

    resb, rest = _check_and_cast_argument([(1, 2)])
    assert resb and _is_list_tuple_float_float(rest)
    assert (len(rest) == 1) and (rest[0][0] == 1.0) and (rest[0][1] == 2.0)

    resb, rest = _check_and_cast_argument([(1, 2), (3.0, 4.0)])
    assert resb and _is_list_tuple_float_float(rest)
    assert (
        (len(rest) == 2)
        and (rest[0][0] == 1.0)
        and (rest[0][1] == 2.0)
        and (rest[1][0] == 3.0)
        and (rest[1][1] == 4.0)
    )

    resb, rest = _check_and_cast_argument([(1, 2, 3)])
    assert (not resb) and _is_list_tuple_float_float(rest) and len(rest) == 0


def test_UniformParametricSampler_error():
    with pytest.raises(TypeError):
        UniformParametricSampler(None)

    with pytest.raises(TypeError):
        UniformParametricSampler(0.0)

    with pytest.raises(TypeError):
        UniformParametricSampler([(1, 1, 1)])

    with pytest.raises(ValueError):
        UniformParametricSampler([(1.0, 0.0)])


param_domains = [[], [(0.0, 1.0)], [(0.0, 1.0), (2.0, 3.0)]]


@pytest.mark.parametrize("param_domain", param_domains)
def test_UniformParametricSampler(param_domain):
    key = scimba.random.key(0)

    sampler = UniformParametricSampler(param_domain)
    d = len(param_domain)

    with pytest.raises(TypeError):
        sampler.sample(key, 1.0)

    with pytest.raises(ValueError):
        sampler.sample(key, -1)

    nbsamples = [0, 11]
    datas = [sampler.sample(key, n) for n in nbsamples]
    assert all(
        all(isinstance(dat, scimba.xp.ndarray) for dat in data) for data in datas
    )
    assert all(len(data) == 2 for data in datas)
    assert all(data[1].shape == (n, d) for data, n in zip(datas, nbsamples))
    assert all(
        (
            scimba.xp.all(data[1][:, i] >= param_domain[i][0])
            and scimba.xp.all(data[1][:, i] <= param_domain[i][1])
            for i in range(0, d)
        )
        for data in datas
    )

    for nb_sample in nbsamples:
        sample_func = sampler.build_sample_func(nb_sample)
        jitted_sample_func = scimba.jit(sample_func)

        nkey, data = sample_func(key)
        assert isinstance(key, scimba.xp.ndarray) and isinstance(
            data, scimba.xp.ndarray
        )
        if d > 0:
            assert not scimba.xp.all(nkey == key)
        else:
            assert scimba.xp.all(nkey == key)
        assert data.shape == (nb_sample, d)
        assert all(
            scimba.xp.all(data[:, i] >= param_domain[i][0])
            and scimba.xp.all(data[:, i] <= param_domain[i][1])
            for i in range(0, d)
        )

        nkey, data = jitted_sample_func(key)
        assert isinstance(key, scimba.xp.ndarray) and isinstance(
            data, scimba.xp.ndarray
        )
        if d > 0:
            assert not scimba.xp.all(nkey == key)
        else:
            assert scimba.xp.all(nkey == key)
        assert data.shape == (nb_sample, d)
        assert all(
            scimba.xp.all(data[:, i] >= param_domain[i][0])
            and scimba.xp.all(data[:, i] <= param_domain[i][1])
            for i in range(0, d)
        )

    if len(param_domain) > 0:
        sampler = UniformParametricSampler(param_domain, numpy=True)
        d = len(param_domain)
        datas = [sampler.sample(key, n) for n in nbsamples]
        assert all(
            all(isinstance(dat, scimba.xp.ndarray) for dat in data) for data in datas
        )
        assert all(len(data) == 2 for data in datas)
        assert all(data[1].shape == (n, d) for data, n in zip(datas, nbsamples))


def test_UniformVelocitySampler_error():
    with pytest.raises(TypeError):
        UniformVelocitySampler(None)

    with pytest.raises(TypeError):
        UniformVelocitySampler(1)


velocity_domains = [
    Circle2D(scimba.xp.array([0.0, 0.0], dtype=scimba_jax.get_default_dtype()), 1.0),
    Circle2D(scimba.xp.array([0.0, 0.0], dtype=scimba_jax.get_default_dtype()), 5.0),
]


@pytest.mark.parametrize("velocity_domain", velocity_domains)
def test_UniformVelocitySampler(velocity_domain):
    key = scimba.random.key(0)

    sampler = UniformVelocitySampler(velocity_domain)
    d = 2
    r = velocity_domain.radius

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
    # print(datas[3][1].shape)
    assert all(data[1].shape == (n, d) for data, n in zip(datas, nbsamples))
    assert all(
        scimba.xp.allclose(
            scimba.xp.linalg.norm(data[1], axis=1),
            r * scimba.xp.ones((data[1].shape[0], 1)),
        )
        for data in datas
    )

    for nb_sample in nbsamples:
        sample_func = sampler.build_sample_func(nb_sample)
        jitted_sample_func = scimba.jit(sample_func)

        nkey, data = sample_func(key)
        assert isinstance(key, scimba.xp.ndarray) and isinstance(
            data, scimba.xp.ndarray
        )
        if d > 0:
            assert not scimba.xp.all(nkey == key)
        else:
            assert scimba.xp.all(nkey == key)
        assert data.shape == (nb_sample, d)
        assert scimba.xp.allclose(
            scimba.xp.linalg.norm(data, axis=1), r * scimba.xp.ones((data.shape[0], 1))
        )

        nkey, data = jitted_sample_func(key)
        assert isinstance(key, scimba.xp.ndarray) and isinstance(
            data, scimba.xp.ndarray
        )
        if d > 0:
            assert not scimba.xp.all(nkey == key)
        else:
            assert scimba.xp.all(nkey == key)
        assert data.shape == (nb_sample, d)
        assert scimba.xp.allclose(
            scimba.xp.linalg.norm(data, axis=1), r * scimba.xp.ones((data.shape[0], 1))
        )


velocity_domains = [
    Segment1D((0.0, 1.0)),
    Square2D([(0.0, 1.0), (0.0, 1.0)]),
]


def test_UniformVelocitySamplerOnCuboid_Errors():
    key = scimba.random.key(0)

    domain = Circle2D([1.0, 1.0], 1.0)
    with pytest.raises(TypeError):
        UniformVelocitySamplerOnCuboid(domain)

    domain = Square2D([(0.0, 1.0), (0.0, 1.0)])
    sampler = UniformVelocitySamplerOnCuboid(domain)
    with pytest.raises(TypeError):
        sampler.sample(key, 0.1)
    with pytest.raises(ValueError):
        sampler.sample(key, -1)


@pytest.mark.parametrize("velocity_domain", velocity_domains)
def test_UniformVelocitySamplerOnCuboid(velocity_domain):
    key = scimba.random.key(0)

    sampler = UniformVelocitySamplerOnCuboid(velocity_domain)
    d = 1 if isinstance(velocity_domain, Segment1D) else 2
    nbsamples = [0, 1, 2, 11]
    sample_funcs = [sampler.build_sample_func(n) for n in nbsamples]
    datas = [sampler.sample(key, n) for n in nbsamples]

    assert all(
        all(isinstance(dat, scimba.xp.ndarray) for dat in data) for data in datas
    )
    assert all(len(data) == 2 for data in datas)
    assert all(data[1].shape == (n, d) for data, n in zip(datas, nbsamples))
    assert all(
        scimba.xp.all(
            velocity_domain.is_inside(data[1]) | velocity_domain.is_on_boundary(data[1])
        )
        for data in datas
    )

    datas = [sample_func(key) for sample_func in sample_funcs]
    assert all(
        all(isinstance(dat, scimba.xp.ndarray) for dat in data) for data in datas
    )
    assert all(len(data) == 2 for data in datas)
    assert all(data[1].shape == (n, d) for data, n in zip(datas, nbsamples))
    assert all(
        scimba.xp.all(
            velocity_domain.is_inside(data[1]) | velocity_domain.is_on_boundary(data[1])
        )
        for data in datas
    )
