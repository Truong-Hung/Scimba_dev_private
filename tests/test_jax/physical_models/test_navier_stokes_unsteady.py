"""Unsteady incompressible Navier-Stokes model on the Ethier-Steinman flow.

The exact Beltrami flow solves the equations, so every residual of
``IncompressibleNavierStokesND`` read on it (interior, velocity Dirichlet,
initial velocity, with the exact data) is at round-off. The property is
pointwise: ten points per residual suffice.
"""

import jax
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.temporal_pde.navier_stokes import (
    IncompressibleNavierStokesND,
    ethier_steinman_solution,
)

jax.config.update("jax_enable_x64", True)

N = 10
A, D, NU = scimba.xp.pi / 4, scimba.xp.pi / 2, 1.0
CUBE = HypercubeND([(-1.0, 1.0)] * 3, is_main_domain=True)
TIME = (0.0, 1.0)


def _exact(t, x):
    return ethier_steinman_solution(t, x, A, D, NU)


def _model():
    return IncompressibleNavierStokesND(
        CUBE,
        TIME,
        dim=3,
        nu=NU,
        f_bc_rhs=lambda t, x, n: _exact(t, x)[:3],
        f_ic_rhs=lambda x: _exact(scimba.xp.zeros(1), x)[:3],
    )


def _uvwp(f_type):
    dims = {"t": 1, "x": 3, "n": 3} if "n" in f_type else {"t": 1, "x": 3}
    return ParamVecFunction(4, dims, lambda theta, t, x, *_: _exact(t, x), f_type)


def _points(key):
    kt, kx = scimba.random.split(key)
    return (
        scimba.random.uniform(kt, (N, 1)),
        scimba.random.uniform(kx, (N, 3), minval=-1.0, maxval=1.0),
    )


def test_exact_solution_has_zero_interior_residual():
    """Momentum (3) and continuity of the exact flow: round-off.

    The momentum terms are O(1) here (|u| up to 2.7, |grad p| larger), so
    1e-12 is a margin of 1e3 over the measured ~2e-15.
    """
    residual = _model().physical_residuals[CUBE.get_label()]
    res = scimba.vmap(residual.construct_residual(_uvwp("t_x")), in_axes=(None, 0, 0))
    t, x = _points(scimba.random.key(0))
    value = np.asarray(res(None, t, x))
    assert value.shape == (N, 4)
    assert np.abs(value).max() < 1e-12
    # the zero is a cancellation, not a vanishing residual: u_t alone is O(1)
    assert np.abs(np.asarray(_exact(t, x))[:, :3]).max() > 0.1


def test_exact_solution_satisfies_velocity_bc_and_ic():
    """Dirichlet and initial residuals read the velocity only (size 3)."""
    model = _model()
    t, x = _points(scimba.random.key(1))
    n = scimba.xp.zeros_like(x)
    bc = model.physical_residuals["boundary"]
    assert bc.size == 3
    bc_res = scimba.vmap(bc.construct_residual(_uvwp("t_x_n")), in_axes=(None, 0, 0, 0))
    np.testing.assert_allclose(
        np.asarray(bc_res(None, t, x, n)), np.asarray(_exact(t, x))[:, :3]
    )
    ic = model.physical_residuals["ic " + CUBE.get_label()]
    assert ic.size == 3
    # set at t0, the residual is a function of x alone
    ic_res = scimba.vmap(ic.construct_residual(_uvwp("t_x")), in_axes=(None, 0))
    np.testing.assert_allclose(
        np.asarray(ic_res(None, x)),
        np.asarray(_exact(scimba.xp.zeros_like(t), x))[:, :3],
    )
    # interior, one boundary label (the 6 faces), initial: p has no BC, no IC
    assert len(model.physical_residuals) == 3
