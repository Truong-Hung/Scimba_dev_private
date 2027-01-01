import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAY_TYPE,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.physical_models.ode.anti_derivative import (
    AntiDerivative1D,
    AntiDerivative1DResidualWithData,
    AntiDerivative1DWithData,
    make_grf_and_antiderivative,
)


def eval_poly_pointwise(x: NDARRAY_TYPE, coeffs: NDARRAY_TYPE) -> NDARRAY_TYPE:
    pows = scimba.xp.power(x, scimba.xp.arange(len(coeffs)))
    sum = scimba.xp.sum(pows * coeffs, axis=0, keepdims=True)
    return sum


def test_anti_derivative_1D_with_data_residual():
    key = scimba.random.key(42)

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_x.set_boundaries_dict(
        {
            "bc zero": ["bc left"],
        }
    )
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=False, model_type="x")

    N_data = 10
    antide = scimba.xp.array([0.0, 2.0, 3.0, 4.0])
    coeffs = scimba.xp.array([2.0, 6.0, 12.0, 0.0])
    x_data = scimba.xp.linspace(0.0, 1.0, N_data)[..., None]
    y_data = scimba.vmap(eval_poly_pointwise, in_axes=(0, None))(x_data, coeffs)
    residual = AntiDerivative1DResidualWithData((x_data, y_data), batchable_args=False)
    assert residual.size == 1

    var = ParamScalarFunction(
        {"x": 1}, lambda model, *args: eval_poly_pointwise(args[0], antide), f_type="x"
    )
    res = residual.construct_residual(var)
    vmapped_res = scimba.vmap(res, in_axes=(None, 0))
    key, _ = x_sampler.sample(key, 10)
    # an identical sampler reuses the compiled sampling function
    twin = TensorizedSampler([DomainSampler(domain_x)], bc=False, model_type="x")
    twin.sample(key, 10)
    assert list(twin._compiled_cache.values()) == list(
        x_sampler._compiled_cache.values()
    )
    assert scimba.xp.allclose(vmapped_res(None, x_data), y_data)


def test_anti_derivative_1D_with_data_init():
    # key = scimba.random.key(42)

    N_data = 11
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_x.set_boundaries_dict(
        {
            "bc zero": ["bc left"],
        }
    )
    antide = scimba.xp.array([0.0, 2.0, 3.0, 4.0])
    coeffs = scimba.xp.array([2.0, 6.0, 12.0, 0.0])
    x_data_interior = scimba.xp.linspace(0.0, 1.0, N_data)[..., None]
    f_data_interior = scimba.vmap(eval_poly_pointwise, in_axes=(0, None))(
        x_data_interior, coeffs
    )
    model = AntiDerivative1DWithData(
        main_domain=domain_x,
        data_interior=(x_data_interior, f_data_interior),
        batchable_args_interior=False,
    )

    assert len(model.physical_residuals) == 1
    assert len(model.data_residuals) == 1
    assert isinstance(
        model.data_residuals["interior"], AntiDerivative1DResidualWithData
    )
    assert isinstance(model.physical_residuals["bc zero"], DirichletResidual)

    x_data = scimba.xp.linspace(0, 1, 10)[..., None]
    F_data = scimba.vmap(eval_poly_pointwise, in_axes=(0, None))(x_data, antide)
    model = AntiDerivative1DWithData(
        main_domain=domain_x,
        data_interior=(x_data_interior, f_data_interior),
        batchable_args_interior=False,
        data=(x_data, F_data),
        batchable_args=False,
    )

    assert isinstance(
        model.data_residuals["interior"], AntiDerivative1DResidualWithData
    )
    assert isinstance(model.physical_residuals["bc zero"], DirichletResidual)
    assert isinstance(model.data_residuals["data"], CollocDataResidual)
    assert len(model.data_residuals["interior"].data_args) == 1
    assert len(model.data_residuals["interior"].data_args_dyn) == 0
    assert len(model.data_residuals["interior"].data_vals) == 1
    assert len(model.data_residuals["data"].data_args) == 1
    assert len(model.data_residuals["data"].data_args_dyn) == 0
    assert len(model.data_residuals["data"].data_vals) == 1

    model = AntiDerivative1DWithData(
        main_domain=domain_x,
        data_interior=(x_data_interior, f_data_interior),
        batchable_args_interior=True,
        data=(x_data, F_data),
        batchable_args=False,
    )

    assert isinstance(
        model.data_residuals["interior"], AntiDerivative1DResidualWithData
    )
    assert isinstance(model.physical_residuals["bc zero"], DirichletResidual)
    assert isinstance(model.data_residuals["data"], CollocDataResidual)
    assert len(model.data_residuals["interior"].data_args) == 0
    assert len(model.data_residuals["interior"].data_args_dyn) == 1
    assert len(model.data_residuals["interior"].data_vals) == 1
    assert len(model.data_residuals["data"].data_args) == 1
    assert len(model.data_residuals["data"].data_args_dyn) == 0
    assert len(model.data_residuals["data"].data_vals) == 1


def test_make_grf_and_antiderivative():
    N = 10
    key = scimba.random.key(42)

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_x.set_boundaries_dict(
        {
            "bc zero": ["bc left"],
        }
    )

    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")

    for _ in range(N):
        key, nkey = scimba.random.split(key, 2)
        grf, Grf = make_grf_and_antiderivative(nkey)
        # ogrf, oGrf = make_grf_and_antiderivative(key)
        x_data = scimba.xp.linspace(0, 1, 10)[..., None]
        y_data = scimba.vmap(Grf)(x_data)
        # print(x_data.shape)
        # print(y_data.shape)
        model = AntiDerivative1D(
            main_domain=domain_x,
            f_rhs=lambda *args: grf(*args),
            data=(x_data, y_data),
        )

        var = ParamScalarFunction(
            {"x": 1}, lambda model, *args: Grf(args[0]), f_type="x"
        )

        res = model.physical_residuals["interior"].construct_residual(var)
        res_bc = model.physical_residuals["bc zero"].construct_residual(var)
        res_dl = model.data_residuals["data"].construct_residual(var)

        vmapped_res = scimba.vmap(res, in_axes=(None, 0))
        vmapped_res_bc = scimba.vmap(res_bc, in_axes=(None, 0))
        vmapped_res_dl = scimba.vmap(res_dl, in_axes=(None, 0))

        key, dict_of_samples = x_sampler.sample(key, 10, 10)

        # print("x_data: ", x_data)
        # print("y_data: ", y_data)
        dict_of_samples["data"] = (x_data, y_data)
        # print(dict_of_samples["interior"][0])
        res = vmapped_res(None, dict_of_samples["interior"][0])
        f_rhs = scimba.vmap(grf)(dict_of_samples["interior"][0])
        res_bc = vmapped_res_bc(None, dict_of_samples["bc zero"][0])
        g_rhs = scimba.vmap(Grf)(dict_of_samples["data"][0])
        res_dl = vmapped_res_dl(None, dict_of_samples["data"][0])
        # print("res: ", res)
        # print("f_rhs: ", f_rhs)
        # print("res_bc: ", res_bc)
        # print("res_dl: ", res_dl)
        # print("g_rhs: ", g_rhs)

        assert scimba.xp.allclose(res, f_rhs)
        assert scimba.xp.allclose(res_bc, scimba.xp.zeros_like(res_bc), atol=1e-5)
        assert scimba.xp.allclose(res_dl, g_rhs)
