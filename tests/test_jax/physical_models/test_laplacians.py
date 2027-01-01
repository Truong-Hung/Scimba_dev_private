"""Unitary tests for the residuals classes in laplacians.py."""

import jax

import scimba

# import pytest
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.elliptic_pde.laplacians import (
    LaplacianNeumannND,
    LaplacianResidual,
    ParametricLaplacianDirichletND,
    ParametricLaplacianResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


def f_rhs(xy: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def parametric_f_rhs(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def exact_solution(xy: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


def exact_solution_as_model(theta, x):
    return exact_solution(x)


def test_laplacian_residual_construct_residual():
    """Test construct_residual of LaplacianResidual."""

    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    lapl = LaplacianResidual(domain=domain_x, f_rhs=f_rhs)

    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x")
    variables = space.create_variables()

    residual_batched = scimba.vmap(
        lapl.construct_residual(*variables), in_axes=(None, 0)
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyxy, keymu, key = scimba.random.split(key, 3)
    xy = scimba.random.uniform(keyxy, shape=(N_COLLOC, 2), minval=-2.0, maxval=2.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 0), minval=-2.0, maxval=2.0)

    residual_batched(space, xy)

    func_sol = ParamScalarFunction({"x": 2}, exact_solution_as_model, "x")
    residual_batched = scimba.vmap(lapl.construct_residual(func_sol), in_axes=(None, 0))
    f_rhs_batched = scimba.vmap(lapl.f_rhs, in_axes=(0))
    assert scimba.xp.allclose(residual_batched(space, xy), f_rhs_batched(xy))

    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    lapl = LaplacianResidual(domain=domain_x, f_rhs=parametric_f_rhs, model_type="x_mu")
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x_mu")
    variables = space.create_variables()

    residual_batched = scimba.vmap(
        lapl.construct_residual(*variables), in_axes=(None, 0, 0)
    )

    residual_batched(space, xy, mu)


def f_rhs_parametric(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * (mu * scimba.xp.pi) ** 2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def exact_solution_parametric(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return mu * scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


def exact_solution_as_model_parametric(theta, x, mu):
    return exact_solution_parametric(x, mu)


def test_parametric_laplacian_residual_construct_residual():
    """Test construct_residual of ParametricLaplacianResidual."""

    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    lapl = ParametricLaplacianResidual(domain=domain_x, f_rhs=f_rhs_parametric)

    key = scimba.random.key(0)

    nn = MLP(in_size=3, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace(
        {"x": 2, "mu": 1}, [(nn, "scalar", None)], model_type="x_mu"
    )
    variables = space.create_variables()

    residual_batched = scimba.vmap(
        lapl.construct_residual(*variables), in_axes=(None, 0, 0)
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyxy, keymu, key = scimba.random.split(key, 3)
    xy = scimba.random.uniform(keyxy, shape=(N_COLLOC, 2), minval=-2.0, maxval=2.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)

    residual_batched(space, xy, mu)

    func_sol = ParamScalarFunction(
        {"x": 2, "mu": 1}, exact_solution_as_model_parametric, "x_mu"
    )
    residual_batched = scimba.vmap(
        lapl.construct_residual(func_sol), in_axes=(None, 0, 0)
    )
    f_rhs_batched = scimba.vmap(lapl.f_rhs, in_axes=(0, 0))
    assert scimba.xp.allclose(residual_batched(space, xy, mu), f_rhs_batched(xy, mu))


def test_laplacian_neumann_initialization():
    """Test initialization of LaplacianNeumannND."""

    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)

    dict_of_boundary_groups = {
        "S-E": ["bc south", "bc east"],
        "N-W": ["bc north", "bc west"],
    }

    domain_x.set_boundaries_dict(dict_of_boundary_groups)

    model = LaplacianNeumannND(main_domain=domain_x, f_rhs=f_rhs)

    assert "interior" in model.physical_residuals
    assert "S-E" in model.physical_residuals
    assert "N-W" in model.physical_residuals

    LaplacianNeumannND(main_domain=domain_x, f_rhs=parametric_f_rhs, model_type="x_mu")


def test_parametric_laplacian_dirichlet_initialization():
    """Test initialization of ParametricLaplacianDirichletND."""

    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)

    dict_of_boundary_groups = {
        "S-E": ["bc south", "bc east"],
        "N-W": ["bc north", "bc west"],
    }

    domain_x.set_boundaries_dict(dict_of_boundary_groups)

    model = ParametricLaplacianDirichletND(main_domain=domain_x, f_rhs=f_rhs)

    assert "interior" in model.physical_residuals
    assert "S-E" in model.physical_residuals
    assert "N-W" in model.physical_residuals
