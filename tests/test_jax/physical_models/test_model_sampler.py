"""Unitary tests for the abstract class in abstract_physical_model.py."""

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    PhysicalResidual,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.physical_models.model_sampler import ModelSampler
from scimba_jax.utils.functional_fields import make_functional_field_class

KEY_TYPE = scimba.xp.ndarray
NDARRAY_TYPE = scimba.xp.ndarray

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


class IdResidual(PhysicalResidual):
    def __init__(self, domain, size, model_type, f_rhs):
        super().__init__(domain, size, model_type, f_rhs)

    def construct_residual(self, *rho):
        return rho[0]


class Projection(AbstractPhysicalModel):
    def __init__(self, main_domain, f_rhs, data, batchable_args):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            "interior": IdResidual(
                domain=main_domain,
                size=1,
                model_type="x",
                f_rhs=f_rhs,
            ),
        }
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x", data=data, batchable_args=batchable_args
        )


def construct_models(B=10, N_DATA=10, batchable_args=False):
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    fClass = make_functional_field_class("f")
    key = scimba.random.key(0)
    keys = scimba.random.split(key, B + 1)

    keys, key = keys[:-1], keys[-1]
    funcs = [lambda x, i=i: scimba.xp.sin((i + 1) * scimba.xp.pi * x) for i in range(B)]
    x_data = [
        scimba.random.uniform(keys[i], shape=(N_DATA, 1), minval=-2.0, maxval=2.0)
        for i in range(B)
    ]
    y_data = [scimba.vmap(funcs[i])(x_data[i]) for i in range(B)]

    models = [
        Projection(
            main_domain=domain_x,
            f_rhs=fClass(funcs[i]),
            data=(x_data[i], y_data[i]),
            batchable_args=batchable_args,
        )
        for i in range(B)
    ]
    return models


def test_model_sampler_initialization():
    """Test initialization of ModelSampler."""
    B = 10
    N_DATA = 10
    models = construct_models(B, N_DATA)
    sampler = ModelSampler(models)
    assert sampler.nb_models == B
    assert isinstance(sampler.batched_models, Projection)

    with pytest.raises(ValueError):
        ModelSampler([])

    batched_models = Projection.create_batch(models)

    with pytest.raises(ValueError):
        ModelSampler(batched_models)

    sampler = ModelSampler(batched_models, B)
    assert sampler.nb_models == B
    assert sampler.batched_models == batched_models

    with pytest.raises(TypeError):
        ModelSampler(True)


def test_model_sampler_sample():
    """Test sampling of ModelSampler."""
    B = 10
    N_DATA = 10
    models = construct_models(B, N_DATA, False)
    sampler = ModelSampler(models)

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key, 2)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)

    with pytest.raises(ValueError):
        sampler.sample(key, N_COLLOC + 1)

    with pytest.raises(ValueError):
        sampler.sample(key, -1)

    N_MODELS = N_COLLOC - 1
    key, batched_models, idx = sampler.sample(key, N_MODELS)

    assert isinstance(key, KEY_TYPE)
    assert isinstance(batched_models, AbstractPhysicalModel)
    assert isinstance(idx, NDARRAY_TYPE)
    assert scimba.xp.size(idx, 0) == N_MODELS

    assert len(batched_models.data_residuals["data"].data_args) == 1
    assert len(batched_models.data_residuals["data"].data_args_dyn) == 0
    assert len(batched_models.data_residuals["data"].data_vals) == 1
    assert batched_models.data_residuals["data"].data_args[0].shape == (
        N_DATA,
        1,
    )
    assert batched_models.data_residuals["data"].data_vals[0].shape == (
        N_MODELS,
        N_DATA,
        1,
    )

    def evaluate_f_rhs(model: AbstractPhysicalModel, x):
        return model.physical_residuals["interior"].f_rhs(x)

    batched_evaluate_f_rhs = scimba.vmap(evaluate_f_rhs, in_axes=(None, 0))
    batched_evaluate = scimba.vmap(batched_evaluate_f_rhs, in_axes=(0, None))
    values = batched_evaluate(batched_models, x)
    assert isinstance(values, scimba.xp.ndarray)
    assert values.shape == (N_MODELS, N_COLLOC, 1)

    idxvals = scimba.xp.stack([evaluate_f_rhs(models[id], x) for id in idx], axis=0)
    assert scimba.xp.allclose(values, idxvals)

    N_MODELS = 0
    key, batched_models, _ = sampler.sample(key, N_MODELS)

    values = batched_evaluate(batched_models, x)
    assert isinstance(values, scimba.xp.ndarray)
    assert values.shape == (N_MODELS, N_COLLOC, 1)

    N_MODELS = N_COLLOC - 1
    models = construct_models(B, N_DATA, True)
    sampler = ModelSampler(models)
    key, batched_models, idx = sampler.sample(key, N_MODELS)

    assert len(batched_models.data_residuals["data"].data_args) == 0
    assert len(batched_models.data_residuals["data"].data_args_dyn) == 1
    assert batched_models.data_residuals["data"].data_args_dyn[0].shape == (
        N_MODELS,
        N_DATA,
        1,
    )


def test_model_sampler_build_sample_func():
    """Test sampling of ModelSampler."""
    B = 10
    N_DATA = 10
    models = construct_models(B, N_DATA)
    sampler = ModelSampler(models)

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key, 2)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)

    with pytest.raises(ValueError):
        sampler.build_sample_func(N_COLLOC + 1)

    with pytest.raises(ValueError):
        sampler.build_sample_func(-1)

    N_MODELS = N_COLLOC - 1
    sample_func = sampler.build_sample_func(N_MODELS)
    key, batched_models, idx = sample_func(key)

    assert isinstance(key, KEY_TYPE)
    assert isinstance(batched_models, AbstractPhysicalModel)
    assert isinstance(idx, NDARRAY_TYPE)
    assert scimba.xp.size(idx, 0) == N_MODELS

    assert len(batched_models.data_residuals["data"].data_args) == 1
    assert len(batched_models.data_residuals["data"].data_args_dyn) == 0
    assert len(batched_models.data_residuals["data"].data_vals) == 1
    assert batched_models.data_residuals["data"].data_args[0].shape == (
        N_DATA,
        1,
    )
    assert batched_models.data_residuals["data"].data_vals[0].shape == (
        N_MODELS,
        N_DATA,
        1,
    )

    def evaluate_f_rhs(model: AbstractPhysicalModel, x):
        return model.physical_residuals["interior"].f_rhs(x)

    batched_evaluate_f_rhs = scimba.vmap(evaluate_f_rhs, in_axes=(None, 0))
    batched_evaluate = scimba.vmap(batched_evaluate_f_rhs, in_axes=(0, None))
    values = batched_evaluate(batched_models, x)
    assert isinstance(values, scimba.xp.ndarray)
    assert values.shape == (N_MODELS, N_COLLOC, 1)

    idxvals = scimba.xp.stack([evaluate_f_rhs(models[id], x) for id in idx], axis=0)
    assert scimba.xp.allclose(values, idxvals)

    N_MODELS = 0
    sample_func = sampler.build_sample_func(N_MODELS)
    key, batched_models, _ = sample_func(key)

    values = batched_evaluate(batched_models, x)
    assert isinstance(values, scimba.xp.ndarray)
    assert values.shape == (N_MODELS, N_COLLOC, 1)

    N_MODELS = N_COLLOC - 1
    models = construct_models(B, N_DATA, True)
    sampler = ModelSampler(models)
    sample_func = sampler.build_sample_func(N_MODELS)
    key, batched_models, _ = sample_func(key)

    assert len(batched_models.data_residuals["data"].data_args) == 0
    assert len(batched_models.data_residuals["data"].data_args_dyn) == 1
    assert batched_models.data_residuals["data"].data_args_dyn[0].shape == (
        N_MODELS,
        N_DATA,
        1,
    )
