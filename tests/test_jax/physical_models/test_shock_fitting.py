"""Shock-fitting space and residual, on a Burgers shock written by hand.

``u = 1`` left of ``s(t) = c t``, ``0`` right of it: an entropy shock of
Burgers if ``c = 1/2``, where both the PDE and the Rankine-Hugoniot residual
vanish; any other speed leaves the RH residual ``-c + 1/2``.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.shock_fitting_approximation_spaces import (  # noqa: E501
    ShockFittingApproximationSpace,
    cell_indicators,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_conservative_pde import ConservationLawPDE
from scimba_jax.physical_models.classical_weakform.conservation_law_fluxes import (
    burgers_flux,
)
from scimba_jax.physical_models.temporal_pde.shock_fitting import (
    ShockFittingConservationLaw1D,
)


def _space(speed=None):
    keys = scimba.random.split(scimba.random.key(0), 3)

    space = ShockFittingApproximationSpace(
        {"x": 1},
        states=[
            (MLP(in_size=2, out_size=1, hidden_sizes=[4], key=k), "scalar", None)
            for k in keys[:2]
        ],
        shocks=[MLP(in_size=1, out_size=1, hidden_sizes=[4], key=keys[2])],
        t0=0.0,
        s0=0.25,
    )
    if speed is not None:
        # replace the networks by the hand-written shock
        space.post_processings = [
            lambda y, t, x: scimba.xp.ones_like(y),
            lambda y, t, x: scimba.xp.zeros_like(y),
            lambda y, t, x: speed * t,
        ]
    return space


def test_space_variables():
    space = _space()
    u, n_minus, n_plus, s = space.create_variables()
    assert float(s(space, scimba.xp.zeros(1), scimba.xp.zeros(1))[0]) == 0.25
    t = scimba.xp.array([0.3])
    s_t = s(space, t, scimba.xp.zeros(1))
    left, right = s_t - 0.1, s_t + 0.1
    assert scimba.xp.allclose(u(space, t, left), n_minus(space, t, left))
    assert scimba.xp.allclose(u(space, t, right), n_plus(space, t, right))


def test_residual_of_a_shock(speed=1.0, rh=-0.5):
    domain = Segment1D((-1.0, 1.0), is_main_domain=True)
    model = ShockFittingConservationLaw1D(
        domain, (0.0, 1.0), ConservationLawPDE(burgers_flux)
    )
    residual = model.physical_residuals[domain.get_label()]
    assert residual.size == 2
    space = _space(speed)
    f = residual.construct_residual(*space.create_variables())
    ts = scimba.xp.linspace(0.05, 0.95, 7)
    values = scimba.vmap(lambda t: f(space, t[None], scimba.xp.array([0.1])))(ts)
    assert scimba.xp.allclose(values[:, 0], 0.0)
    assert scimba.xp.allclose(values[:, 1], rh)


def test_cells_cover_the_domain_once_after_crossings():
    # three lines, the first two crossed: s_2 < s_1 < s_3
    keys = scimba.random.split(scimba.random.key(1), 7)

    space = ShockFittingApproximationSpace(
        {"x": 1},
        states=[
            (MLP(in_size=2, out_size=1, hidden_sizes=[4], key=k), "scalar", None)
            for k in keys[:4]
        ],
        shocks=[MLP(in_size=1, out_size=1, hidden_sizes=[4], key=k) for k in keys[4:]],
    )
    positions = (0.2, -0.3, 0.6)
    space.post_processings = space.post_processings[:4] + [
        lambda y, t, x, p=p: p + 0.0 * y for p in positions
    ]
    shocks = space.create_variables()[5:]
    chis = cell_indicators(shocks)
    xs = scimba.xp.linspace(-1.0, 1.0, 41) + 0.013  # no point exactly on a line
    cover = scimba.vmap(
        lambda x: sum(chi(space, scimba.xp.array([0.5]), x[None]) for chi in chis)
    )(xs)
    assert scimba.xp.allclose(cover, 1.0)


class _ViscousBurgers(ConservationLawPDE):
    def construct_A(self, u):  # noqa: N802
        return ParamFunction(
            u.dims, lambda *args: scimba.xp.array(0.01), f_type=u.f_type
        )


def test_a_diffusion_is_refused():
    domain = Segment1D((-1.0, 1.0), is_main_domain=True)
    model = ShockFittingConservationLaw1D(
        domain, (0.0, 1.0), _ViscousBurgers(burgers_flux)
    )
    residual = model.physical_residuals[domain.get_label()]
    with pytest.raises(NotImplementedError, match="diffusion"):
        residual.construct_residual(*_space().create_variables())
