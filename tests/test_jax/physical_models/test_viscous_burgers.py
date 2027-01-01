"""Unitary tests for the residuals classes in viscous_burgers.py."""

import jax

import scimba

# import pytest
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.initial_residuals import ProjectionResidual
from scimba_jax.physical_models.temporal_pde.viscous_burgers import (
    ViscousBurgers,
    ViscousBurgers1D,
    ViscousBurgers1DResidual,
    ViscousBurgersResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


def f_rhs(t: scimba.xp.ndarray, x: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    return scimba.xp.zeros_like(x)


def f_init(x: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    return -scimba.xp.sin(scimba.xp.pi * x)


def test_viscous_burgers_residual_construct_residual():
    """Test construct_residual of ViscousBurgers1DResidual."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)
    residual = ViscousBurgers1DResidual(domain=domain_x, time_domain=domain_t)

    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace(
        {"x": 1, "t": 1}, [(nn, "scalar", None)], model_type="t_x_mu"
    )
    variables = space.create_variables()

    residual_batched = scimba.vmap(
        residual.construct_residual(*variables), in_axes=(None, 0, 0, 0)
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyt, keyx, keymu, key = scimba.random.split(key, 4)
    t = scimba.random.uniform(keyt, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 0), minval=-2.0, maxval=2.0)

    y = residual_batched(space, t, x, mu)

    assert y.shape == (N_COLLOC, 1)


def test_viscous_burgers_initialization():
    """Test initialization of HeatND."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)

    model = ViscousBurgers1D(
        main_domain=domain_x,
        time_domain=domain_t,
        bc="weak",
        ic="weak",
        f_ic_rhs=f_init,
        sigma=1.0,
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], ViscousBurgers1DResidual)
    assert "boundary" in model.physical_residuals
    assert isinstance(model.physical_residuals["boundary"], DirichletResidual)
    assert "ic interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["ic interior"], ProjectionResidual)
    assert model.physical_residuals["ic interior"].f_rhs.func is f_init
    assert model.data_residuals == {}
    assert model.physical_residuals["interior"].sigma == 1.0

    model = ViscousBurgers1D(
        main_domain=domain_x,
        time_domain=domain_t,
        bc="strong",
        ic="strong",
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], ViscousBurgers1DResidual)
    assert "boundary" not in model.physical_residuals
    assert "ic interior" not in model.physical_residuals
    assert model.data_residuals == {}
    assert model.physical_residuals["interior"].sigma == 1e-2


def test_viscous_burgers_residual_steady_construct_residual():
    """Test construct_residual of ViscousBurgersResidual."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)
    residual = ViscousBurgersResidual(domain=domain_x, time_domain=domain_t)

    key = scimba.random.key(0)

    nn = MLP(in_size=1, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace({"x": 1}, [(nn, "scalar", None)], model_type="x")
    variables = space.create_variables()

    residual_batched = scimba.vmap(
        residual.construct_residual(*variables), in_axes=(None, 0)
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=-2.0, maxval=2.0)

    y = residual_batched(space, x)

    assert y.shape == (N_COLLOC, 1)


def test_viscous_burgers_steady_initialization():
    """Test initialization of ViscousBurgers."""

    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)

    model = ViscousBurgers(
        main_domain=domain_x,
        time_domain=domain_t,
        bc="weak",
        sigma=1.0,
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], ViscousBurgersResidual)
    assert "boundary" in model.physical_residuals
    assert isinstance(model.physical_residuals["boundary"], DirichletResidual)
    assert model.data_residuals == {}
    assert model.physical_residuals["interior"].sigma == 1.0

    model = ViscousBurgers(
        main_domain=domain_x,
        time_domain=domain_t,
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], ViscousBurgersResidual)
    assert "boundary" not in model.physical_residuals
    assert model.data_residuals == {}
    assert model.physical_residuals["interior"].sigma == 1e-2
