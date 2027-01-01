"""Unitary tests for the residual classes in curvilinear_poisson.py/curvilinear_heat.py.

Each coordinate system (cylindrical, aka polar, and axisymmetric) is described
by a small case object giving a manufactured solution and its (hand-derived)
source term. Adding a test for a new coordinate transformation later is just
adding one more entry to ``ELLIPTIC_CASES`` / ``PARABOLIC_CASES``.

Manufactured solutions are kept polynomial/trigonometric on purpose, so that
the expected source term is trivial to check by hand:

* cylindrical (r, theta): u = r^2 cos(2 theta) is harmonic (classic result,
  Re(z^2) in polar form), so f = -Delta u = 0.
* axisymmetric (r, z): u = r^2 + z^2, so Delta u = (u_rr + u_r/r) + u_zz
  = (2 + 2) + 2 = 6, so f = -6.

Time-dependent versions multiply the same spatial profile by exp(-t), so
u_t = -u and f = u_t - Delta u = -u - Delta_spatial(u).
"""

from dataclasses import dataclass

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.elliptic_pde.curvilinear_poisson import (
    AxisymmetricPoissonDirichletND,
    AxisymmetricPoissonResidual,
    CylindricalPoissonDirichletND,
    CylindricalPoissonResidual,
)
from scimba_jax.physical_models.initial_residuals import ProjectionResidual
from scimba_jax.physical_models.temporal_pde.curvilinear_heat import (
    AxisymmetricHeatND,
    AxisymmetricHeatResidual,
    CylindricalHeatND,
    CylindricalHeatResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)

N_TEST_PTS = 5

# A single tiny, unused-but-valid approximation space, passed where the API
# expects one (the manufactured solutions below never query the network).
_KEY = scimba.random.key(0)

_NN = MLP(in_size=2, out_size=1, hidden_sizes=[2], key=_KEY)
_DUMMY_SPACE = ApproximationSpace({"x": 2}, [(_NN, "scalar", None)], model_type="x")


def _split_bounds(key, bounds, n):
    (b0min, b0max), (b1min, b1max) = bounds
    key0, key1 = scimba.random.split(key)
    x0 = scimba.random.uniform(key0, shape=(n, 1), minval=b0min, maxval=b0max)
    x1 = scimba.random.uniform(key1, shape=(n, 1), minval=b1min, maxval=b1max)
    return scimba.xp.concatenate([x0, x1], axis=-1)


# ── Elliptic (Poisson) cases ────────────────────────────────────────────────


@dataclass
class EllipticCase:
    name: str
    residual_cls: type
    bounds: list  # [(min_0, max_0), (min_1, max_1)], avoiding r = 0 if 1/r is used


def _cylindrical_exact_sol(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    r, theta = x[0:1], x[1:2]
    return r**2 * scimba.xp.cos(2.0 * theta)


def _axisymmetric_exact_sol(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    r, z = x[0:1], x[1:2]
    return r**2 + z**2


ELLIPTIC_EXACT_SOL = {
    "cylindrical": _cylindrical_exact_sol,
    "axisymmetric": _axisymmetric_exact_sol,
}
ELLIPTIC_F_RHS = {
    "cylindrical": lambda x: scimba.xp.zeros((1,)),
    "axisymmetric": lambda x: -6.0 * scimba.xp.ones((1,)),
}

ELLIPTIC_CASES = [
    EllipticCase(
        "cylindrical",
        CylindricalPoissonResidual,
        [(0.5, 1.5), (0.0, 2.0 * scimba.xp.pi)],
    ),
    EllipticCase("axisymmetric", AxisymmetricPoissonResidual, [(0.0, 1.0), (0.0, 1.0)]),
]


@pytest.mark.parametrize("case", ELLIPTIC_CASES, ids=lambda c: c.name)
def test_elliptic_residual_matches_manufactured_source(case: EllipticCase):
    """The residual, evaluated at the exact solution, must match f_rhs."""

    exact_sol = ELLIPTIC_EXACT_SOL[case.name]
    f_rhs = ELLIPTIC_F_RHS[case.name]

    domain = Square2D(case.bounds, is_main_domain=True)
    residual = case.residual_cls(domain=domain, f_rhs=f_rhs)

    def exact_sol_as_model(theta, x):
        return exact_sol(x)

    func_sol = ParamScalarFunction({"x": 2}, exact_sol_as_model, "x")
    residual_batched = scimba.vmap(
        residual.construct_residual(func_sol), in_axes=(None, 0)
    )
    f_rhs_batched = scimba.vmap(residual.f_rhs, in_axes=(0,))

    x = _split_bounds(scimba.random.key(1), case.bounds, N_TEST_PTS)

    assert scimba.xp.allclose(
        residual_batched(_DUMMY_SPACE, x), f_rhs_batched(x), atol=1e-8
    )


ELLIPTIC_ND_CASES = [
    (
        CylindricalPoissonDirichletND,
        CylindricalPoissonResidual,
        [(0.5, 1.5), (0.0, 2.0 * scimba.xp.pi)],
    ),
    (
        AxisymmetricPoissonDirichletND,
        AxisymmetricPoissonResidual,
        [(0.0, 1.0), (0.0, 1.0)],
    ),
]


@pytest.mark.parametrize(
    "model_cls,residual_cls,bounds",
    ELLIPTIC_ND_CASES,
    ids=["cylindrical", "axisymmetric"],
)
def test_elliptic_nd_model_wiring(model_cls, residual_cls, bounds):
    """The Dirichlet-ND wrapper must wire an interior + boundary residual."""

    domain = Square2D(bounds, is_main_domain=True)
    model = model_cls(main_domain=domain, bc="weak")

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], residual_cls)
    for boundary in model.boundaries:
        assert boundary in model.physical_residuals
        assert isinstance(model.physical_residuals[boundary], DirichletResidual)


# ── Parabolic (heat) cases ──────────────────────────────────────────────────


@dataclass
class ParabolicCase:
    name: str
    residual_cls: type
    bounds: list


def _cylindrical_heat_exact_sol(
    t: scimba.xp.ndarray, x: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    return scimba.xp.exp(-t) * _cylindrical_exact_sol(x)


def _axisymmetric_heat_exact_sol(
    t: scimba.xp.ndarray, x: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    return scimba.xp.exp(-t) * _axisymmetric_exact_sol(x)


PARABOLIC_EXACT_SOL = {
    "cylindrical": _cylindrical_heat_exact_sol,
    "axisymmetric": _axisymmetric_heat_exact_sol,
}
# u_t - Delta u = -u - Delta_spatial(u); Delta_spatial(u) = exp(-t) * (elliptic
# case's -Delta u), see ELLIPTIC_F_RHS above.
PARABOLIC_F_RHS = {
    "cylindrical": lambda t, x: -_cylindrical_heat_exact_sol(t, x),
    "axisymmetric": (
        lambda t, x: -_axisymmetric_heat_exact_sol(t, x) - 6.0 * scimba.xp.exp(-t)
    ),
}

TIME_BOUNDS = (0.0, 1.0)

PARABOLIC_CASES = [
    ParabolicCase(
        "cylindrical", CylindricalHeatResidual, [(0.5, 1.5), (0.0, 2.0 * scimba.xp.pi)]
    ),
    ParabolicCase("axisymmetric", AxisymmetricHeatResidual, [(0.0, 1.0), (0.0, 1.0)]),
]


@pytest.mark.parametrize("case", PARABOLIC_CASES, ids=lambda c: c.name)
def test_parabolic_residual_matches_manufactured_source(case: ParabolicCase):
    """The residual, evaluated at the exact solution, must match f_rhs."""

    exact_sol = PARABOLIC_EXACT_SOL[case.name]
    f_rhs = PARABOLIC_F_RHS[case.name]

    domain = Square2D(case.bounds, is_main_domain=True)
    residual = case.residual_cls(domain=domain, time_domain=TIME_BOUNDS, f_rhs=f_rhs)

    def exact_sol_as_model(theta, t, x):
        return exact_sol(t, x)

    func_sol = ParamScalarFunction({"t": 1, "x": 2}, exact_sol_as_model, "t_x")
    residual_batched = scimba.vmap(
        residual.construct_residual(func_sol), in_axes=(None, 0, 0)
    )
    f_rhs_batched = scimba.vmap(residual.f_rhs, in_axes=(0, 0))

    key = scimba.random.key(2)
    keyt, keyx = scimba.random.split(key)
    t = scimba.random.uniform(
        keyt, shape=(N_TEST_PTS, 1), minval=TIME_BOUNDS[0], maxval=TIME_BOUNDS[1]
    )
    x = _split_bounds(keyx, case.bounds, N_TEST_PTS)

    assert scimba.xp.allclose(
        residual_batched(_DUMMY_SPACE, t, x), f_rhs_batched(t, x), atol=1e-8
    )


PARABOLIC_ND_CASES = [
    (
        CylindricalHeatND,
        CylindricalHeatResidual,
        [(0.5, 1.5), (0.0, 2.0 * scimba.xp.pi)],
    ),
    (AxisymmetricHeatND, AxisymmetricHeatResidual, [(0.0, 1.0), (0.0, 1.0)]),
]


@pytest.mark.parametrize(
    "model_cls,residual_cls,bounds",
    PARABOLIC_ND_CASES,
    ids=["cylindrical", "axisymmetric"],
)
def test_parabolic_nd_model_wiring(model_cls, residual_cls, bounds):
    """The heat-ND wrapper must wire an interior + boundary + IC residual."""

    domain = Square2D(bounds, is_main_domain=True)
    model = model_cls(
        main_domain=domain,
        time_domain=TIME_BOUNDS,
        bc="weak",
        ic="weak",
        f_ic_rhs=lambda x: scimba.xp.zeros((1,)),
    )

    assert "interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["interior"], residual_cls)
    assert "ic interior" in model.physical_residuals
    assert isinstance(model.physical_residuals["ic interior"], ProjectionResidual)
    for boundary in model.boundaries:
        assert boundary in model.physical_residuals
        assert isinstance(model.physical_residuals[boundary], DirichletResidual)
