"""Unitary tests for the residuals classes in heat_equations.py."""

import jax

import scimba

# import pytest
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.initial_residuals import ProjectionResidual
from scimba_jax.physical_models.temporal_pde.heat_equations import (
    AnisotropicHeatND,
    AnisotropicHeatResidual,
    HeatND,
    HeatResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


def exact_solution(t: scimba.xp.ndarray, x: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    return scimba.xp.exp(-(t * scimba.xp.pi**2)) * scimba.xp.sin(scimba.xp.pi * x)


def f_rhs(t: scimba.xp.ndarray, x: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    return scimba.xp.zeros_like(x)


def f_init(x: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    t = scimba.xp.zeros_like(x)
    return exact_solution(t, x, mu)


def exact_solution_as_model(theta, t, x, mu):
    return exact_solution(t, x, mu)


def test_heat_residual_construct_residual():
    """Test construct_residual of HeatResidual."""

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)
    heat = HeatResidual(domain=domain_x, time_domain=domain_t)

    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace(
        {"x": 1, "t": 1}, [(nn, "scalar", None)], model_type="t_x_mu"
    )
    variables = space.create_variables()

    residual_batched = scimba.vmap(
        heat.construct_residual(*variables), in_axes=(None, 0, 0, 0)
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyt, keyx, keymu, key = scimba.random.split(key, 4)
    t = scimba.random.uniform(keyt, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 0), minval=-2.0, maxval=2.0)

    residual_batched(space, t, x, mu)

    func_sol = ParamScalarFunction(
        {"t": 1, "x": 1, "mu": 0}, exact_solution_as_model, "t_x_mu"
    )
    residual_batched = scimba.vmap(
        heat.construct_residual(func_sol), in_axes=(None, 0, 0, 0)
    )
    f_rhs_batched = scimba.vmap(heat.f_rhs, in_axes=(0, 0, 0))
    # exp(-pi^2 t) reaches 3.7e8 at t = -2, so d_t u reaches 3.6e9: the residual
    # is rounding, measured at most 6e-8 (1.6e-17 relative). Tolerance 1e-14 of
    # the size of d_t u, about 600 times that.
    scale = scimba.xp.max(
        scimba.xp.abs(
            scimba.vmap(func_sol.d_t(), in_axes=(None, 0, 0, 0))(space, t, x, mu)
        )
    )
    assert scimba.xp.allclose(
        residual_batched(space, t, x, mu)[:, None],
        f_rhs_batched(t, x, mu),
        atol=1e-14 * scale,
    )


def test_heat_nd_initialization():
    """Test initialization of HeatND."""

    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)

    model = HeatND(
        main_domain=domain_x,
        time_domain=domain_t,
        bc="weak",
        ic="weak",
        f_ic_rhs=f_init,
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], HeatResidual)
    assert "boundary" in model.physical_residuals
    assert isinstance(model.physical_residuals["boundary"], DirichletResidual)
    assert "ic interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["ic interior"], ProjectionResidual)
    assert model.physical_residuals["ic interior"].f_rhs.func is f_init
    assert model.data_residuals == {}

    model = HeatND(
        main_domain=domain_x,
        time_domain=domain_t,
        bc="strong",
        ic="strong",
    )

    assert "interior" in model.physical_residuals
    assert "boundary" not in model.physical_residuals
    assert "ic interior" not in model.physical_residuals
    assert model.data_residuals == {}


def variable_exact_solution(
    t: scimba.xp.ndarray, x: scimba.xp.ndarray, mu: scimba.xp.ndarray
):
    return scimba.xp.tanh(x * t)


def diffusion_coeff(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return (1.0 / scimba.xp.cosh(x * t)).reshape(1, 1)


def variable_f_rhs(t: scimba.xp.ndarray, x: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    return (1.0 / scimba.xp.cosh(x * t) ** 2) * (
        3 * t**2 * scimba.xp.tanh(x * t) / scimba.xp.cosh(x * t) + x
    )


def variable_f_init(x: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    t = scimba.xp.zeros_like(x)
    return variable_exact_solution(t, x, mu)


def variable_exact_solution_as_model(theta, t, x, mu):
    return variable_exact_solution(t, x, mu)


def test_anisotropic_heat_residual_default_A_matches_heat_residual():
    """Test that an explicit identity A recovers the plain heat equation."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)
    heat = HeatResidual(domain=domain_x, time_domain=domain_t)
    anisotropic_heat = AnisotropicHeatResidual(
        domain=domain_x, time_domain=domain_t, A=scimba.xp.eye(1)
    )

    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace(
        {"x": 1, "t": 1}, [(nn, "scalar", None)], model_type="t_x_mu"
    )
    variables = space.create_variables()

    heat_residual_batched = scimba.vmap(
        heat.construct_residual(*variables), in_axes=(None, 0, 0, 0)
    )
    anisotropic_residual_batched = scimba.vmap(
        anisotropic_heat.construct_residual(*variables), in_axes=(None, 0, 0, 0)
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyt, keyx, keymu, key = scimba.random.split(key, 4)
    t = scimba.random.uniform(keyt, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 0), minval=-2.0, maxval=2.0)

    assert scimba.xp.allclose(
        heat_residual_batched(space, t, x, mu),
        anisotropic_residual_batched(space, t, x, mu),
    )


def test_anisotropic_heat_residual_without_A_has_no_diffusion():
    """``A=None`` is no diffusion: the residual is ``d_t u`` alone."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)
    residual = AnisotropicHeatResidual(domain=domain_x, time_domain=domain_t)
    assert residual.A is None

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=scimba.random.key(0))
    space = ApproximationSpace(
        {"x": 1, "t": 1}, [(nn, "scalar", None)], model_type="t_x_mu"
    )
    variables = space.create_variables()
    batched = scimba.vmap(
        residual.construct_residual(*variables), in_axes=(None, 0, 0, 0)
    )
    d_t = scimba.vmap(variables[0].d_t(), in_axes=(None, 0, 0, 0))
    t = scimba.xp.linspace(0.0, 1.0, 5)[:, None]
    x = scimba.xp.linspace(-1.0, 1.0, 5)[:, None]
    mu = scimba.xp.zeros((5, 0))
    assert scimba.xp.allclose(batched(space, t, x, mu), d_t(space, t, x, mu))


def test_anisotropic_heat_residual_construct_residual():
    """Test construct_residual of AnisotropicHeatResidual against a manufactured
    solution with a variable diffusion coefficient."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)
    heat = AnisotropicHeatResidual(
        domain=domain_x, time_domain=domain_t, A=diffusion_coeff, f_rhs=variable_f_rhs
    )

    func_sol = ParamScalarFunction(
        {"t": 1, "x": 1, "mu": 0}, variable_exact_solution_as_model, "t_x_mu"
    )
    residual_batched = scimba.vmap(
        heat.construct_residual(func_sol), in_axes=(None, 0, 0, 0)
    )
    f_rhs_batched = scimba.vmap(heat.f_rhs, in_axes=(0, 0, 0))

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyt, keyx, keymu, key = scimba.random.split(key, 4)
    t = scimba.random.uniform(keyt, shape=(N_COLLOC, 1), minval=0.01, maxval=1.0)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-1.0, maxval=1.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 0), minval=-2.0, maxval=2.0)

    space = ApproximationSpace(
        {"x": 1, "t": 1},
        [(MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key), "scalar", None)],
        model_type="t_x_mu",
    )

    assert scimba.xp.allclose(
        residual_batched(space, t, x, mu),
        f_rhs_batched(t, x, mu),
        atol=1e-8,
    )


def test_anisotropic_heat_nd_initialization():
    """Test initialization of AnisotropicHeatND."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)

    model = AnisotropicHeatND(
        main_domain=domain_x,
        time_domain=domain_t,
        A=diffusion_coeff,
        bc="weak",
        ic="weak",
        f_ic_rhs=variable_f_init,
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], AnisotropicHeatResidual)
    assert "boundary" in model.physical_residuals
    assert isinstance(model.physical_residuals["boundary"], DirichletResidual)
    assert "ic interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["ic interior"], ProjectionResidual)
    assert model.data_residuals == {}

    model = AnisotropicHeatND(
        main_domain=domain_x,
        time_domain=domain_t,
        A=diffusion_coeff,
        bc="strong",
        ic="strong",
    )

    assert "interior" in model.physical_residuals
    assert "boundary" not in model.physical_residuals
    assert "ic interior" not in model.physical_residuals
    assert model.data_residuals == {}
