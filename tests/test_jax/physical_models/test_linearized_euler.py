"""Unitary tests for the residuals classes in linearized_euler.py."""

import jax

import scimba

# import pytest
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.initial_residuals import ProjectionResidual
from scimba_jax.physical_models.temporal_pde.linearized_euler import (
    LinearizedEuler,
    LinearizedEulerResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


def exact_solution(t: scimba.xp.ndarray, x: scimba.xp.ndarray):
    D = 0.02
    coeff = 1 / (4 * scimba.xp.pi * D) ** 0.5
    p_plus_u = coeff * scimba.xp.exp(-((x - t - 1) ** 2) / (4 * D))
    p_minus_u = coeff * scimba.xp.exp(-((x + t - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return scimba.xp.concatenate((p, u), axis=-1)


def f_rhs(t: scimba.xp.ndarray, x: scimba.xp.ndarray):
    return scimba.xp.zeros_like(x)


def f_init(x: scimba.xp.ndarray):
    t = scimba.xp.zeros_like(x)
    return exact_solution(t, x)


def exact_solution_as_model(theta, t, x):
    return exact_solution(t, x)


def test_linearized_euler_residual_construct_residual():
    """Test construct_residual of LinearizedEuler."""

    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)
    domain_t = (0.0, 0.5)
    residual = LinearizedEulerResidual(domain=domain_x, time_domain=domain_t)

    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=2, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace({"x": 1, "t": 1}, [(nn, "vec", 2)], model_type="t_x")
    variables = space.create_variables()

    residual_batched = scimba.vmap(
        residual.construct_residual(*variables), in_axes=(None, 0, 0)
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyt, keyx, key = scimba.random.split(key, 3)
    t = scimba.random.uniform(keyt, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)

    residual_batched(space, t, x)

    func_sol = ParamVecFunction(2, {"t": 1, "x": 1}, exact_solution_as_model, "t_x")
    residual_batched = scimba.vmap(
        residual.construct_residual(func_sol), in_axes=(None, 0, 0)
    )
    f_rhs_batched = scimba.vmap(residual.f_rhs, in_axes=(0, 0))
    # print(residual_batched(space, xy)[:, None])
    # print(f_rhs_batched(xy))
    assert scimba.xp.allclose(
        residual_batched(space, t, x)[:, None],
        f_rhs_batched(t, x),
    )


def test_linearized_euler_initialization():
    """Test initialization of HeatND."""

    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)
    domain_t = (0.0, 0.5)

    model = LinearizedEuler(
        main_domain=domain_x,
        time_domain=domain_t,
        bc="weak",
        ic="weak",
        f_ic_rhs=f_init,
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], LinearizedEulerResidual)
    assert "boundary" in model.physical_residuals
    assert isinstance(model.physical_residuals["boundary"], DirichletResidual)
    assert "ic interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["ic interior"], ProjectionResidual)
    assert model.physical_residuals["ic interior"].f_rhs.func is f_init
    assert model.data_residuals == {}

    model = LinearizedEuler(
        main_domain=domain_x,
        time_domain=domain_t,
        bc="strong",
        ic="strong",
    )

    assert "interior" in model.physical_residuals
    assert "boundary" not in model.physical_residuals
    assert "ic interior" not in model.physical_residuals
    assert model.data_residuals == {}
