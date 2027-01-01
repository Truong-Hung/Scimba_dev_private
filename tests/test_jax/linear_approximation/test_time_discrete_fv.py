"""Explicit time stepping and hyperbolic Riemann fluxes for finite volumes."""

import pytest

import scimba
from scimba_jax.linear_approximation.finite_volume import (
    FiniteVolumeScheme,
    FVFaceContext,
    TimeDiscreteFVscheme,
)
from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
    BurgersGodunovFlux,
    HLLFlux,
    RusanovFlux,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
)
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.time_discrete.butcher_tableau import (
    build_implicit_euler_tableau,
)


class _BurgersPDE(AbstractConservativePDE):
    def __init__(self):
        super().__init__(dim=1)

    def construct_F(self, u):  # noqa: N802
        return ParamScalarFunction(
            u.dims,
            lambda scheme, x: 0.5 * u(scheme, x) ** 2,
            f_type=u.f_type,
        )

    def construct_A(self, u):  # noqa: N802
        return None

    def construct_R(self, u):  # noqa: N802
        return None


def _hll_speeds(_model, u_left, u_right, context):
    characteristic_left = context.normal[0] * u_left[0]
    characteristic_right = context.normal[0] * u_right[0]
    return (
        scimba.xp.minimum(characteristic_left, characteristic_right),
        scimba.xp.maximum(characteristic_left, characteristic_right),
    )


def _burgers_scheme(flux, n_cells=40):
    mesh = cartesian_mesh([n_cells], quad_order=2)
    model = AbstractPhysicalConservativeModel(_BurgersPDE())
    model.add_boundary_condition("west", Dirichlet(lambda _x: scimba.xp.array([1.0])))
    model.add_boundary_condition("east", Dirichlet(lambda _x: scimba.xp.array([-0.25])))
    return FiniteVolumeScheme(
        model,
        VariablesFV(mesh),
        flux,
        assemble_second_order=False,
        assemble_reaction=False,
        assemble_source=False,
    )


def test_rusanov_hll_and_burgers_godunov_fluxes_are_distinct():
    u_left, u_right = scimba.xp.array([1.0]), scimba.xp.array([-0.25])
    context = FVFaceContext(
        point=scimba.xp.array([0.5]),
        normal=scimba.xp.array([1.0]),
        center_left=scimba.xp.array([0.25]),
        distance_left=scimba.xp.array(0.25),
        physical_flux_left=scimba.xp.array([0.5]),
        physical_flux_right=scimba.xp.array([0.5 * 0.25**2]),
    )
    rusanov = RusanovFlux(lambda _model, u, _context: scimba.xp.abs(u[0]))
    hll = HLLFlux(_hll_speeds)
    godunov = BurgersGodunovFlux()

    assert scimba.xp.allclose(
        rusanov.first_order(None, u_left, u_right, context), 0.890625
    )
    assert scimba.xp.allclose(hll.first_order(None, u_left, u_right, context), 0.65625)
    assert scimba.xp.allclose(godunov.first_order(None, u_left, u_right, context), 0.5)


def test_time_discrete_fv_rejects_an_implicit_tableau():
    with pytest.raises(ValueError, match="purely explicit"):
        TimeDiscreteFVscheme(
            _burgers_scheme(BurgersGodunovFlux()),
            build_implicit_euler_tableau(),
            dt=0.01,
        )


def _burgers_speed(_model, u, _context):
    return scimba.xp.abs(u[0])


@pytest.mark.skipif(scimba.get_backend() != "torch", reason="torch.compile only")
def test_the_compiled_step_serves_every_step_and_every_solve(monkeypatch):
    """torch: one program for the steps of a solve and for the next solve,
    as the eager steps (the time loop is a Python loop: the step compiles)."""
    import torch._dynamo
    from torch._dynamo.utils import counters

    from scimba_jax.time_discrete.butcher_tableau import build_explicit_euler_tableau

    def solve(scheme):
        return scheme.solve_final(scimba.xp.full((8, 1), 0.5), t0=0.0, nt=4)

    scheme = TimeDiscreteFVscheme(
        _burgers_scheme(RusanovFlux(_burgers_speed), n_cells=8),
        build_explicit_euler_tableau(),
        0.01,
    )
    eager = solve(scheme)
    monkeypatch.setenv("SCIMBA_TORCH_COMPILE", "on")
    monkeypatch.setenv("SCIMBA_TORCH_STRICT_JIT", "1")
    torch._dynamo.reset()
    counters.clear()
    first, second = solve(scheme), solve(scheme)
    assert counters["stats"]["unique_graphs"] == 1
    for got in (first, second):
        assert scimba.xp.max(scimba.xp.abs(got - eager)) <= 1e-13
