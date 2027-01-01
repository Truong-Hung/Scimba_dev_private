import warnings

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.integration.data_sampler import (
    BatchedDataSampler,
    DataSampler,
)
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    PhysicalResidual,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.physical_models.model_sampler import ModelSampler
from scimba_jax.utils.functional_fields import make_functional_field_class


def exact_sol(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    x, y = xy[:, 0:1], xy[:, 1:2]
    return scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


def get_2d_x_mu_data(n_samples_per_dim: int = 10):
    domain_x = [(0.0, 1.0), (0.0, 1.0)]
    domain_mu = []

    ### generate data for data loss
    box = domain_x + domain_mu
    dim_x, dim_mu = len(domain_x), len(domain_mu)
    dim = dim_x + dim_mu
    linspaces = [scimba.xp.linspace(b[0], b[1], n_samples_per_dim) for b in box]
    meshgrid = scimba.xp.meshgrid(*linspaces)
    mesh = scimba.xp.array(
        scimba.xp.stack(meshgrid, axis=-1).reshape((n_samples_per_dim**dim, dim))
    )
    x_data = mesh[:, :dim_x]
    mu_data = mesh[:, dim_x:dim]
    y_data = exact_sol(x_data, mu_data)

    return x_data, mu_data, y_data


def test_data_sampler_init_errors_from_residual():
    """Test initialization errors when using a DataResidual."""
    warnings.filterwarnings("ignore", category=Warning)
    empty = CollocDataResidual(data=tuple())
    warnings.resetwarnings()

    with pytest.raises(ValueError):
        DataSampler(empty)

    error = CollocDataResidual(data=(scimba.xp.ones((10, 1)), scimba.xp.ones((11, 1))))
    with pytest.raises(ValueError):
        DataSampler(error)


def test_data_sampler_init_errors_from_tuple():
    """Test initialization errors when using a raw tuple (deprecated)."""
    empty = tuple()
    with pytest.raises(ValueError):
        DataSampler(empty)

    with pytest.raises(ValueError):
        DataSampler((scimba.xp.ones((10, 1)), scimba.xp.ones((11, 1))))


def test_data_sampler_init_from_residual():
    x, mu, y = get_2d_x_mu_data()
    residual = CollocDataResidual(data=(x, mu, y))
    data_sampler = DataSampler(residual)

    assert isinstance(data_sampler.data, tuple)
    assert len(data_sampler.data) == 3
    # ⚠ Egalite et non identite : le residu range `data_args` en numpy (une
    # seule copie partagee par tout un lot de modeles, au lieu de B copies en
    # children), et le sampler les repasse en `scimba.xp` au moment ou elles entrent
    # dans du code trace. Les valeurs sont les memes, l'objet non.
    assert scimba.xp.array_equal(data_sampler.data[0], x)
    assert scimba.xp.array_equal(data_sampler.data[1], mu)
    assert data_sampler.data[2] is y


def test_data_sampler_init_from_tuple():
    x, mu, y = get_2d_x_mu_data()
    data_sampler = DataSampler((x, mu, y))

    assert isinstance(data_sampler.data, tuple)
    assert len(data_sampler.data) == 3
    assert data_sampler.data[0] is x
    assert data_sampler.data[1] is mu
    assert data_sampler.data[2] is y


def test_data_sampler_check_n_argument():
    x, mu, y = get_2d_x_mu_data()
    residual = CollocDataResidual(data=(x, mu, y))
    data_sampler = DataSampler(residual)

    with pytest.raises(TypeError):
        data_sampler._check_n_argument(1.0)

    with pytest.raises(ValueError):
        data_sampler._check_n_argument(-1)


def test_data_sampler_sample():
    x, mu, y = get_2d_x_mu_data(10)
    residual = CollocDataResidual(data=(x, mu, y))
    data_sampler = DataSampler(residual)

    key = scimba.random.key(0)

    n = 10
    nkey, sample = data_sampler.sample(key, n)

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 3
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n for sam in sample)
    assert scimba.xp.allclose(exact_sol(sample[0], sample[1]), sample[-1])

    n = 101
    nkey, sample = data_sampler.sample(key, n)

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 3
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n for sam in sample)
    assert scimba.xp.allclose(exact_sol(sample[0], sample[1]), sample[-1])


def test_data_sampler_build_sample_func():
    m = 10
    x, mu, y = get_2d_x_mu_data(m)
    residual = CollocDataResidual(data=(x, mu, y))
    data_sampler = DataSampler(residual)

    n = m
    sample_func_10 = data_sampler.build_sample_func(n)
    assert callable(sample_func_10)

    key = scimba.random.key(0)

    nkey, sample = sample_func_10(key)

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 3
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n for sam in sample)
    assert scimba.xp.allclose(exact_sol(sample[0], sample[1]), sample[-1])

    n = m * m + 2
    sample_func_102 = data_sampler.build_sample_func(n)
    assert callable(sample_func_102)

    key = scimba.random.key(0)

    nkey, sample = sample_func_102(key)

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 3
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n for sam in sample)
    assert scimba.xp.allclose(exact_sol(sample[0], sample[1]), sample[-1])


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
    if batchable_args:
        y_data = [scimba.vmap(funcs[i])(x_data[i]) for i in range(B)]
    else:
        y_data = [scimba.vmap(funcs[i])(x_data[0]) for i in range(B)]

    models = [
        Projection(
            main_domain=domain_x,
            f_rhs=fClass(funcs[i]),
            data=(x_data[i], y_data[i]),
            batchable_args=batchable_args,
        )
        for i in range(B)
    ]
    return Projection.create_batch(models), models


def construct_models_no_data(B=10, N_DATA=10):
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    fClass = make_functional_field_class("f")
    funcs = [lambda x, i=i: scimba.xp.sin((i + 1) * scimba.xp.pi * x) for i in range(B)]
    models = [
        Projection(
            main_domain=domain_x,
            f_rhs=fClass(funcs[i]),
            data=tuple(),
            batchable_args=False,
        )
        for i in range(B)
    ]
    return Projection.create_batch(models)


def construct_one_model(N_DATA=10, batchable_args=False):
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    fClass = make_functional_field_class("f")
    f_rhs = fClass(lambda x: scimba.xp.sin(3 * scimba.xp.pi * x))
    key = scimba.random.key(0)
    x_data = scimba.random.uniform(key, shape=(N_DATA, 1), minval=-2.0, maxval=2.0)
    y_data = scimba.vmap(f_rhs)(x_data)

    model = Projection(
        main_domain=domain_x,
        f_rhs=f_rhs,
        data=(x_data, y_data),
        batchable_args=batchable_args,
    )
    return model


def construct_models_incorrect_sizes(B=10, N_DATA=10, batchable_args=False):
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
    mu_data = [
        scimba.random.uniform(keys[i], shape=(N_DATA + 1, 1), minval=-2.0, maxval=2.0)
        for i in range(B)
    ]
    y_data = [scimba.vmap(funcs[i])(x_data[i]) for i in range(B)]

    models = [
        Projection(
            main_domain=domain_x,
            f_rhs=fClass(funcs[i]),
            data=(x_data[i], mu_data[i], y_data[i]),
            batchable_args=batchable_args,
        )
        for i in range(B)
    ]
    return Projection.create_batch(models)


def test_batched_data_sampler_init():
    """Test initialization."""
    B = 10
    N_DATA = 11
    batched_models, _ = construct_models(B, N_DATA, batchable_args=False)
    sampler = BatchedDataSampler(batched_models.data_residuals["data"])
    assert sampler.nb_d == N_DATA
    assert not sampler.batchable_args
    assert len(sampler.static_args) == len(
        batched_models.data_residuals["data"].data_args
    )

    batched_models, _ = construct_models(B, N_DATA, batchable_args=True)
    sampler = BatchedDataSampler(batched_models.data_residuals["data"])
    assert sampler.nb_d == N_DATA
    assert sampler.batchable_args
    assert len(sampler.static_args) == 0


def test_batched_data_sampler_init_errors():
    """Test initialization errors."""

    B = 10
    N_DATA = 11
    with pytest.warns():
        batched_models = construct_models_no_data(B, N_DATA)
    with pytest.raises(ValueError):
        BatchedDataSampler(batched_models.data_residuals["data"])

    model = construct_one_model(N_DATA)
    with pytest.raises(ValueError):
        BatchedDataSampler(model.data_residuals["data"])

    batched_models = construct_models_incorrect_sizes(B, N_DATA, batchable_args=False)
    with pytest.raises(ValueError):
        BatchedDataSampler(batched_models.data_residuals["data"])

    batched_models = construct_models_incorrect_sizes(B, N_DATA, batchable_args=True)
    with pytest.raises(ValueError):
        BatchedDataSampler(batched_models.data_residuals["data"])


def test_batched_data_sampler_check_n_argument():
    B = 10
    N_DATA = 11
    batched_models, _ = construct_models(B, N_DATA)
    data_sampler = BatchedDataSampler(batched_models.data_residuals["data"])

    with pytest.raises(TypeError):
        data_sampler._check_n_argument(1.0)

    with pytest.raises(ValueError):
        data_sampler._check_n_argument(-1)


def test_batched_data_sampler_sample():
    B = 10
    N_DATA = 11
    batched_models, list_models = construct_models(B, N_DATA, batchable_args=False)
    model_sampler = ModelSampler(batched_models, B)
    data_sampler = BatchedDataSampler(batched_models.data_residuals["data"])
    key = scimba.random.key(0)

    n = 10
    n_m = 5

    key, batched_pdes, idx = model_sampler.sample(key, n_m)
    nkey, sample = data_sampler.sample(key, n, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample[:-1])
    assert all(sam.shape == (n, 1) for sam in sample[:-1])
    assert isinstance(sample[-1], scimba.xp.ndarray)
    assert sample[-1].shape == (n_m, n, 1)

    # assert all(
    #     sam.shape[0] == n_m and sam.shape[1] == n for sam in sample
    # )

    for i in range(B):
        args = list_models[0].data_residuals["data"].data_args
        vals = list_models[i].data_residuals["data"].data_vals
        func = list_models[i].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    for i, id in enumerate(idx):
        args = list_models[0].data_residuals["data"].data_args
        vals = list_models[id].data_residuals["data"].data_vals
        func = list_models[id].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )

    n = 101
    nkey, sample = data_sampler.sample(key, n, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample[:-1])
    assert all(sam.shape == (n, 1) for sam in sample[:-1])
    assert isinstance(sample[-1], scimba.xp.ndarray)
    assert sample[-1].shape == (n_m, n, 1)

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )

    batched_models, list_models = construct_models(B, N_DATA, batchable_args=True)
    model_sampler = ModelSampler(batched_models, B)
    data_sampler = BatchedDataSampler(batched_models.data_residuals["data"])
    key = scimba.random.key(0)

    n = 10
    n_m = 5

    key, batched_pdes, idx = model_sampler.sample(key, n_m)
    nkey, sample = data_sampler.sample(key, n, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n_m and sam.shape[1] == n for sam in sample)

    for i in range(B):
        args = list_models[i].data_residuals["data"].data_args_dyn
        vals = list_models[i].data_residuals["data"].data_vals
        func = list_models[i].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    for i, id in enumerate(idx):
        args = list_models[id].data_residuals["data"].data_args_dyn
        vals = list_models[id].data_residuals["data"].data_vals
        func = list_models[id].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0][i, ...]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )

    n = 101
    nkey, sample = data_sampler.sample(key, n, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n_m and sam.shape[1] == n for sam in sample)

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0][i, ...]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )


def test_batched_data_sampler_build_sample_func():
    B = 10
    N_DATA = 11
    batched_models, list_models = construct_models(B, N_DATA, batchable_args=False)
    model_sampler = ModelSampler(batched_models, B)
    data_sampler = BatchedDataSampler(batched_models.data_residuals["data"])
    key = scimba.random.key(0)

    n = 10
    n_m = 5

    key, batched_pdes, idx = model_sampler.sample(key, n_m)
    sample_func_10 = data_sampler.build_sample_func(n)
    assert callable(sample_func_10)
    key = scimba.random.key(0)

    nkey, sample = sample_func_10(key, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample[:-1])
    assert all(sam.shape == (n, 1) for sam in sample[:-1])
    assert isinstance(sample[-1], scimba.xp.ndarray)
    assert sample[-1].shape == (n_m, n, 1)

    for i in range(B):
        args = list_models[0].data_residuals["data"].data_args
        vals = list_models[i].data_residuals["data"].data_vals
        func = list_models[i].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    for i, id in enumerate(idx):
        args = list_models[0].data_residuals["data"].data_args
        vals = list_models[id].data_residuals["data"].data_vals
        func = list_models[id].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )

    n = 101
    sample_func_101 = data_sampler.build_sample_func(n)
    assert callable(sample_func_101)

    key = scimba.random.key(0)

    nkey, sample = sample_func_101(key, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample[:-1])
    assert all(sam.shape == (n, 1) for sam in sample[:-1])
    assert isinstance(sample[-1], scimba.xp.ndarray)
    assert sample[-1].shape == (n_m, n, 1)

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )

    batched_models, list_models = construct_models(B, N_DATA, batchable_args=True)
    model_sampler = ModelSampler(batched_models, B)
    data_sampler = BatchedDataSampler(batched_models.data_residuals["data"])
    key = scimba.random.key(0)

    n = 10
    n_m = 5

    key, batched_pdes, idx = model_sampler.sample(key, n_m)
    sample_func_10 = data_sampler.build_sample_func(n)
    assert callable(sample_func_10)
    key = scimba.random.key(0)

    nkey, sample = sample_func_10(key, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n_m and sam.shape[1] == n for sam in sample)

    for i in range(B):
        args = list_models[i].data_residuals["data"].data_args_dyn
        vals = list_models[i].data_residuals["data"].data_vals
        func = list_models[i].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    for i, id in enumerate(idx):
        args = list_models[id].data_residuals["data"].data_args_dyn
        vals = list_models[id].data_residuals["data"].data_vals
        func = list_models[id].physical_residuals["interior"].f_rhs
        assert scimba.xp.all(func(*args) == vals[0])

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0][i, ...]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )

    n = 101
    sample_func_101 = data_sampler.build_sample_func(n)
    assert callable(sample_func_101)

    key = scimba.random.key(0)

    nkey, sample = sample_func_101(key, batched_pdes.data_residuals["data"])

    assert isinstance(nkey, scimba.xp.ndarray)
    assert not scimba.xp.all(nkey == key)
    assert isinstance(sample, tuple)
    assert len(sample) == 2
    assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
    assert all(sam.shape[0] == n_m and sam.shape[1] == n for sam in sample)

    assert all(
        scimba.xp.allclose(
            list_models[id].physical_residuals["interior"].f_rhs(sample[0][i, ...]),
            sample[1][i, ...],
        )
        for i, id in enumerate(idx)
    )


# def test_batched_data_sampler_build_sample_func():
#     B = 10
#     N_DATA = 11
#     batched_models, list_models = construct_models(B, N_DATA, batchable_args=False)
#     model_sampler = ModelSampler(batched_models, B)
#     data_sampler = BatchedDataSampler(batched_models.data_residuals["data"])
#     key = scimba.random.key(0)


#     n_m = 5

#     n = 10
#     key, batched_pdes, idx = model_sampler.sample(key, n_m)
#     sample_func_10 = data_sampler.build_sample_func(n)
#     assert callable(sample_func_10)

#     key = scimba.random.key(0)

#     nkey, sample = sample_func_10(key, batched_pdes.data_residuals["data"])

#     assert isinstance(nkey, scimba.xp.ndarray)
#     assert not scimba.xp.all(nkey == key)
#     assert isinstance(sample, tuple)
#     assert len(sample) == 2
#     assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
#     assert all(sam.shape[0] == n_m and sam.shape[1] == n for sam in sample)

#     assert all(
#         scimba.xp.allclose(
#             list_models[id].physical_residuals["interior"].f_rhs(sample[0][i, ...]),
#             sample[1][i, ...],
#         )
#         for i, id in enumerate(idx)
#     )

#     n = 102
#     sample_func_102 = data_sampler.build_sample_func(n)
#     assert callable(sample_func_102)

#     key = scimba.random.key(0)

#     nkey, sample = sample_func_102(key, batched_pdes.data_residuals["data"])

#     assert isinstance(nkey, scimba.xp.ndarray)
#     assert not scimba.xp.all(nkey == key)
#     assert isinstance(sample, tuple)
#     assert len(sample) == 2
#     assert all(isinstance(sam, scimba.xp.ndarray) for sam in sample)
#     assert all(sam.shape[0] == n_m and sam.shape[1] == n for sam in sample)

#     assert all(
#         scimba.xp.allclose(
#             list_models[id].physical_residuals["interior"].f_rhs(sample[0][i, ...]),
#             sample[1][i, ...],
#         )
#         for i, id in enumerate(idx)
#     )
