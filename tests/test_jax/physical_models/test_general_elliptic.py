"""Unitary tests for the residuals classes in general_elliptic.py."""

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
from scimba_jax.physical_models.elliptic_pde.general_elliptic import (
    GeneralElliptic,
    GeneralEllipticResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


def f_rhs(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def exact_solution(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


def diffusion_matrix(x: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.eye(2)


def b_func(x: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.zeros((2,))


def c_func(x: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.zeros((1,))


def alpha_func(
    x: scimba.xp.ndarray, n: scimba.xp.ndarray, mu: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    return scimba.xp.zeros((1,))


def beta_func(
    x: scimba.xp.ndarray, n: scimba.xp.ndarray, mu: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    return scimba.xp.ones((1,))


def exact_solution_as_model(theta, x, mu):
    return exact_solution(x, mu)


def test_general_elliptic_manipulate():
    """Test functionalities of GeneralElliptic."""

    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)

    dict_of_boundary_groups = {
        "S-E": ["bc south", "bc east"],
        "N-W": ["bc north", "bc west"],
    }

    domain_x.set_boundaries_dict(dict_of_boundary_groups)

    model = GeneralElliptic(
        main_domain=domain_x,
        f_rhs=f_rhs,
        A=diffusion_matrix,
        b=b_func,
        c=c_func,
        alpha=alpha_func,
        beta=beta_func,
    )

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyxy, keyn, keymu, key = scimba.random.split(key, 4)
    xy = scimba.random.uniform(keyxy, shape=(N_COLLOC, 2), minval=-2.0, maxval=2.0)
    n = scimba.random.uniform(keyn, shape=(N_COLLOC, 2), minval=-2.0, maxval=2.0)
    mu = scimba.random.uniform(keymu, shape=(N_COLLOC, 0), minval=-2.0, maxval=2.0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x_mu")
    variables = space.create_variables()

    eval_res = {
        key: model.physical_residuals[key].pre_processed_construct_residual(*variables)
        for key in model.physical_residuals
    }

    eval_res_batched = {
        key: (
            scimba.vmap(eval_res[key], in_axes=(None, 0, 0))
            if key == "interior"
            else scimba.vmap(eval_res[key], in_axes=(None, 0, 0, 0))
        )
        for key in eval_res
    }

    evals = {
        key: (
            eval_res_batched[key](space, xy, mu)
            if key == "interior"
            else eval_res_batched[key](space, xy, n, mu)
        )
        for key in eval_res_batched
    }

    rho_with_n = scimba.vmap(variables[0].with_normals(), in_axes=(None, 0, 0, 0))

    assert scimba.xp.all(evals["S-E"] == rho_with_n(space, xy, n, mu))


def test_general_elliptic_residual_no_diffusion_by_default():
    """``A=None`` is no diffusion (not the identity): the residual is then the
    zeroth-order term alone, and the identity must be passed explicitly."""

    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)

    def c_const(x, mu):
        return scimba.xp.asarray(2.0)

    func_sol = ParamScalarFunction({"x": 2, "mu": 0}, exact_solution_as_model, "x_mu")
    xy = scimba.xp.asarray([[0.3, 0.4], [0.6, 0.1]])
    mu = scimba.xp.zeros((2, 0))

    def residual(**kwargs):
        res = GeneralEllipticResidual(domain=domain_x, f_rhs=f_rhs, **kwargs)
        return scimba.vmap(res.construct_residual(func_sol), in_axes=(None, 0, 0))(
            None, xy, mu
        ).reshape(-1)

    u = scimba.vmap(exact_solution_as_model, in_axes=(None, 0, 0))(None, xy, mu)
    u = u.reshape(-1)
    assert scimba.xp.allclose(residual(c=c_const), 2.0 * u)
    laplacian = residual(A=scimba.xp.eye(2))
    assert not scimba.xp.allclose(laplacian, 0.0)
    assert scimba.xp.allclose(
        residual(A=scimba.xp.eye(2), c=c_const), laplacian + 2.0 * u
    )
