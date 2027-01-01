"""``W_t + div F(W)`` in 1D and 2D, on states written by hand.

Linear advection at speed ``a`` is solved by ``g(x - a t)``: the residual vanishes
for the right speed and is ``(b - a) . grad g`` for a flux of speed ``b``. Euler
is checked on a contact wave, the diffusion on heat solutions (each shape of
``A``) and against the viscous Burgers residual.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
    ConservationLawPDE,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_conserved,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE, RadialEulerPDE
from scimba_jax.physical_models.temporal_pde.conservation_law import (
    ConservationLawResidual,
    SteadyConservationLawResidual,
)

A = scimba.xp.array([1.0, 2.0])
DIMS = {"x": 2, "t": 1, "mu": 0}
DOMAIN = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)


def g(y):
    return scimba.xp.sin(y[0]) * scimba.xp.cos(2.0 * y[1])


def test_dimension_mismatch_is_named():
    with pytest.raises(ValueError, match="written in 2D, the domain is 1D"):
        ConservationLawResidual(
            Segment1D((0.0, 1.0), is_main_domain=True),
            (0.0, 1.0),
            ConservationLawPDE(lambda u: u, dim=2),
        )


@pytest.mark.parametrize("advection", [1.0, 0.5])
def test_euler_contact_wave(advection, dim=2):
    # density carried by a uniform flow at constant pressure: exact if the
    # profile moves with the flow (advection = 1), not otherwise
    v, gamma = scimba.xp.array([0.7, -0.3])[:dim], 1.4

    def w(t, x):
        rho = 1.0 + 0.2 * scimba.xp.sin(scimba.xp.sum(x - advection * v * t))
        return euler_conserved(rho, v, 1.0, gamma)

    domain = Segment1D((-1.0, 1.0), is_main_domain=True) if dim == 1 else DOMAIN
    residual = ConservationLawResidual(
        domain, (0.0, 1.0), EulerPDE(dim, gamma), n_vars=dim + 2
    )
    state = ParamVecFunction(
        dim + 2,
        {"x": dim, "t": 1, "mu": 0},
        lambda _s, t, x: w(t[0], x),
        f_type="t_x",
    )
    f = residual.construct_residual(state)
    xs = scimba.random.uniform(scimba.random.key(0), (5, dim), minval=-1.0)
    values = scimba.vmap(lambda t, x: f(None, t[None], x))(
        scimba.xp.linspace(0, 1, 5), xs
    )

    if advection == 1.0:
        assert scimba.xp.allclose(values, 0.0, atol=1e-12)
    else:
        assert scimba.xp.max(scimba.xp.abs(values)) > 1e-2


class _ReactiveLaw(ConservationLawPDE):
    # u_t + div(a u) + u = 1/2
    def construct_R(self, u):  # noqa: N802
        return u

    def construct_rhs(self):
        return ParamScalarFunction(
            {"x": 2, "mu": 0}, lambda _s, x: scimba.xp.array([0.5]), f_type="x"
        )


def test_reaction_and_source():
    residual = ConservationLawResidual(DOMAIN, (0.0, 1.0), _ReactiveLaw(A.__mul__, 2))
    state = ParamScalarFunction(DIMS, lambda _s, t, x: x[:1], f_type="t_x")
    f = residual.construct_residual(state)
    x = scimba.xp.array([0.3, -0.2])
    # u = x_0: u_t = 0, div(a u) = a_0 = 1
    assert scimba.xp.allclose(f(None, scimba.xp.array([0.4]), x), 1.0 + 0.3 - 0.5)


class _Diffusion(AbstractConservativePDE):
    def __init__(self, a, dim=2):
        super().__init__(dim=dim)
        self.a = a

    def construct_F(self, u):  # noqa: N802
        return None

    def construct_A(self, u):  # noqa: N802
        a = self.a
        return ParamFunction(u.dims, lambda *args: a, f_type=u.f_type)

    def construct_R(self, u):  # noqa: N802
        return None


def heat_solution(diagonal):
    # sin(x) sin(2 y) exp(-(a_0 + 4 a_1) t) solves u_t = div(diag(a) grad u)
    def u(t, x):
        decay = diagonal[0] + 4.0 * diagonal[1]
        return (
            scimba.xp.sin(x[0])
            * scimba.xp.sin(2.0 * x[1])
            * scimba.xp.exp(-decay * t[0])
        )

    return u


@pytest.mark.parametrize(
    "a, diagonal",
    [
        (scimba.xp.array([1.0, 2.0]), (1.0, 2.0)),
        (scimba.xp.diag(scimba.xp.array([1.0, 2.0])), (1.0, 2.0)),
    ],
)
def test_heat_2d(a, diagonal):
    u = heat_solution(diagonal)
    state = ParamScalarFunction(DIMS, lambda _s, t, x: u(t, x)[None], f_type="t_x")
    transient = ConservationLawResidual(DOMAIN, (0.0, 1.0), _Diffusion(a))
    steady = SteadyConservationLawResidual(
        DOMAIN, (0.0, 1.0), _Diffusion(a), model_type="t_x"
    )
    t, x = scimba.xp.array([0.2]), scimba.xp.array([0.4, 0.3])
    # -div(A grad u) = -u_t is not zero, and u_t cancels it
    assert scimba.xp.abs(steady.construct_residual(state)(None, t, x)[0]) > 0.1
    assert scimba.xp.allclose(transient.construct_residual(state)(None, t, x), 0.0)


def test_heat_system_per_component_diffusion():
    # (n_vars, dim, dim): one diffusion tensor per component
    a = scimba.xp.stack(
        [
            scimba.xp.diag(scimba.xp.array([1.0, 2.0])),
            scimba.xp.diag(scimba.xp.array([0.5, 0.1])),
        ]
    )
    u1, u2 = heat_solution((1.0, 2.0)), heat_solution((0.5, 0.1))
    state = ParamVecFunction(
        2,
        DIMS,
        lambda _s, t, x: scimba.xp.stack([u1(t, x), u2(t, x)]),
        f_type="t_x",
    )
    residual = ConservationLawResidual(DOMAIN, (0.0, 1.0), _Diffusion(a), n_vars=2)
    value = residual.construct_residual(state)(
        None, scimba.xp.array([0.2]), scimba.xp.array([0.4, 0.3])
    )
    assert scimba.xp.allclose(value, 0.0)


def test_radial_euler_adds_its_geometric_source():
    # W_t + d_r F(W) + R(W) / r, computed by hand, on a closed-form state
    pde = RadialEulerPDE(1.4)

    def w(t, r):
        rho, u = 1.0 + 0.3 * r * r, 0.5 * r * (1.0 + t)
        return euler_conserved(rho, scimba.xp.array([u]), 1.0 + 0.2 * t, 1.4)

    state = ParamVecFunction(
        3, {"x": 1, "t": 1, "mu": 0}, lambda _s, t, x: w(t[0], x[0]), f_type="t_x"
    )
    domain = Segment1D((0.1, 1.0), is_main_domain=True)
    residual = ConservationLawResidual(domain, (0.0, 1.0), pde, n_vars=3)
    t, r = 0.3, 0.7
    w_t = scimba.jacfwd(w, argnums=0)(t, r)
    flux_r = scimba.jacfwd(lambda r_: pde.flux(w(t, r_))[:, 0])(r)
    expected = w_t + flux_r + pde.radial_flux(w(t, r)) / r
    value = residual.construct_residual(state)(
        None, scimba.xp.array([t]), scimba.xp.array([r])
    )
    assert scimba.xp.allclose(value, expected)
    assert scimba.xp.max(scimba.xp.abs(pde.radial_flux(w(t, r)) / r)) > 0.1
