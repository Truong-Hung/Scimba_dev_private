"""One Robin convention, ``alpha (A grad u) . n + beta u = g``, PINN and weak form.

``RobinResidual`` (PINN) already wrote it so; the weak ``Robin`` called
``alpha`` the coefficient of ``u`` (the flux had coefficient 1). Now both
take ``alpha`` for the flux and ``beta`` for the value: the same
``(alpha, beta, g)`` describe the same condition. Checked on one
manufactured solution, ``u = x^2 + y/2 + 1`` (held exactly by Q2), with
``-Lap u = -2``, Dirichlet on three sides and Robin on ``x = 1``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Segment2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.boundary_residuals import RobinResidual
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Robin

ALPHA, BETA = 0.5, 3.0


def _u(x):
    return scimba.xp.reshape(x[..., 0] ** 2 + 0.5 * x[..., 1] + 1.0, (1,))


def _g_east(x):
    """``alpha d_x u + beta u`` on ``x = 1`` (outward normal ``(1, 0)``)."""
    return ALPHA * 2.0 * x[..., 0:1] + BETA * _u(x)


def _minus_two(x):
    return scimba.xp.reshape(-2.0 + 0.0 * x[..., 0], ())


def test_pinn_robin_residual_of_the_exact_solution_is_g():
    east = Segment2D(scimba.xp.array([1.0, 0.0]), scimba.xp.array([1.0, 1.0]))
    residual = RobinResidual(
        {"east": east}, model_type="x", A=scimba.xp.eye(2), alpha=ALPHA, beta=BETA
    )
    u = ParamScalarFunction({"x": 2, "n": 2}, lambda th, x, n: _u(x), "x_n")
    res = scimba.vmap(residual.construct_residual(u), in_axes=(None, 0, 0))
    y = scimba.xp.linspace(0.1, 0.9, 5)
    x = scimba.xp.stack([scimba.xp.ones_like(y), y], axis=-1)
    n = scimba.xp.stack([scimba.xp.ones_like(y), scimba.xp.zeros_like(y)], axis=-1)
    np.testing.assert_allclose(
        np.asarray(res(None, x, n)).reshape(-1),
        np.asarray(scimba.vmap(_g_east)(x)).reshape(-1),
        atol=1e-12,
    )


def test_fem_robin_with_the_same_coefficients_recovers_the_solution():
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_minus_two))
    for side in ("west", "south", "north"):
        model.add_boundary_condition(side, Dirichlet(_u))
    model.add_boundary_condition("east", Robin(BETA, _g_east, alpha=ALPHA))
    scheme = EllipticFEscheme(model, lagrange_space(mesh, 2, by_logical=False))
    scheme = EllipticFEscheme.solve(scheme, solver=LinearSolve())
    _, x_all = mesh.evaluate_mesh_weights_points()
    u_h = np.asarray(scheme.variables.evaluate_quad(x_all)).reshape(-1)
    u_ex = np.asarray(scimba.vmap(scimba.vmap(_u))(x_all)).reshape(-1)
    assert np.max(np.abs(u_h - u_ex)) < 1e-10


def test_weak_robin_refuses_alpha_zero():
    with pytest.raises(ValueError, match="Dirichlet"):
        Robin(1.0, _u, alpha=0.0)


def test_pinn_robin_residual_without_A_has_no_flux_term():
    """``A=None`` is no diffusion (as in the weak forms): beta u alone."""
    east = Segment2D(scimba.xp.array([1.0, 0.0]), scimba.xp.array([1.0, 1.0]))
    residual = RobinResidual({"east": east}, model_type="x", alpha=ALPHA, beta=BETA)
    u = ParamScalarFunction({"x": 2, "n": 2}, lambda th, x, n: _u(x), "x_n")
    res = scimba.vmap(residual.construct_residual(u), in_axes=(None, 0, 0))
    y = scimba.xp.linspace(0.1, 0.9, 5)
    x = scimba.xp.stack([scimba.xp.ones_like(y), y], axis=-1)
    n = scimba.xp.stack([scimba.xp.ones_like(y), scimba.xp.zeros_like(y)], axis=-1)
    expected = BETA * scimba.vmap(_u)(x)
    np.testing.assert_allclose(
        np.asarray(res(None, x, n)).reshape(-1),
        np.asarray(expected).reshape(-1),
        atol=1e-12,
    )
