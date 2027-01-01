"""Untested PINN residuals, each evaluated on a function of known PDE operator.

One manufactured function per model, the residual read as a `ParamFunction`
of it, compared to the operator written by hand at a handful of random
points -- the property is algebraic, so ten points on a 2 x 2 domain suffice.
"""

import jax
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.elliptic_pde.helmholtz import (
    HelmholtzInteriorResidual,
)
from scimba_jax.physical_models.temporal_pde.allen_cahn import AllenCahnResidual
from scimba_jax.physical_models.temporal_pde.gray_scott import GrayScottResidual
from scimba_jax.physical_models.temporal_pde.kdv import KdVResidual
from scimba_jax.physical_models.temporal_pde.wave_equations import WaveResidual

jax.config.update("jax_enable_x64", True)

N = 10
SQUARE = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
SEGMENT = Segment1D((0.0, 1.0), is_main_domain=True)
TIME = (0.0, 1.0)


def _points(key, dim, with_t):
    kt, kx = scimba.random.split(key)
    x = scimba.random.uniform(kx, (N, dim))
    return (
        (scimba.random.uniform(kt, (N, 1)), x)
        if with_t
        else (x, scimba.xp.zeros((N, 0)))
    )


def _scalar(fn, dims, f_type):
    return ParamScalarFunction(dims, lambda theta, *args: fn(*args), f_type)


def test_helmholtz_two_networks_is_laplacian_plus_k_squared():
    """``Δu + k²u`` (the library convention, that of ``HelmholtzWeakForm``)."""
    k_re, k_im = 9.0, 2.0
    residual = HelmholtzInteriorResidual(SQUARE, k_sq_re=k_re, k_sq_im=k_im)
    u_r = _scalar(
        lambda x, mu: (
            scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(2 * scimba.xp.pi * x[1])
        ),
        {"x": 2, "mu": 0},
        "x_mu",
    )
    u_i = _scalar(lambda x, mu: x[0] ** 2 * x[1], {"x": 2, "mu": 0}, "x_mu")
    res = scimba.vmap(residual.construct_residual(u_r, u_i), in_axes=(None, 0, 0))
    x, mu = _points(scimba.random.key(0), 2, False)

    got = res(None, x, mu)
    ur = scimba.xp.sin(scimba.xp.pi * x[:, 0]) * scimba.xp.sin(
        2 * scimba.xp.pi * x[:, 1]
    )
    ui = x[:, 0] ** 2 * x[:, 1]
    lap_ur = -5 * scimba.xp.pi**2 * ur
    lap_ui = 2 * x[:, 1]
    expected = scimba.xp.stack(
        [lap_ur + k_re * ur - k_im * ui, lap_ui + k_im * ur + k_re * ui], axis=1
    )
    assert np.allclose(got, expected, atol=1e-10)


def test_allen_cahn_is_u_t_minus_eps_laplacian_plus_alpha_cubic():
    eps_sq, alpha = 0.3, 2.0
    residual = AllenCahnResidual(SQUARE, TIME, epsilon_sq=eps_sq, alpha=alpha)
    u = _scalar(
        lambda t, x: scimba.xp.exp(-t[0]) * scimba.xp.sin(scimba.xp.pi * x[0]) * x[1],
        {"t": 1, "x": 2},
        "t_x",
    )
    res = scimba.vmap(residual.construct_residual(u), in_axes=(None, 0, 0))
    t, x = _points(scimba.random.key(1), 2, True)
    value = scimba.xp.exp(-t[:, 0]) * scimba.xp.sin(scimba.xp.pi * x[:, 0]) * x[:, 1]
    expected = (
        -value - eps_sq * (-(scimba.xp.pi**2) * value) + alpha * (value**3 - value)
    )

    assert np.allclose(res(None, t, x).reshape(-1), expected, atol=1e-10)


def test_kdv_is_u_t_plus_alpha_u_u_x_plus_delta_u_xxx():
    alpha, delta = 6.0, 0.5
    residual = KdVResidual(SEGMENT, TIME, alpha=alpha, delta=delta)
    u = _scalar(lambda t, x: t[0] * scimba.xp.cos(2 * x[0]), {"t": 1, "x": 1}, "t_x")
    res = scimba.vmap(residual.construct_residual(u), in_axes=(None, 0, 0))
    t, x = _points(scimba.random.key(2), 1, True)

    tt, xx = t[:, 0], x[:, 0]
    value, u_x, u_xxx = (
        tt * scimba.xp.cos(2 * xx),
        -2 * tt * scimba.xp.sin(2 * xx),
        8 * tt * scimba.xp.sin(2 * xx),
    )
    expected = scimba.xp.cos(2 * xx) + alpha * value * u_x + delta * u_xxx
    assert np.allclose(res(None, t, x).reshape(-1), expected, atol=1e-10)


def test_wave_is_u_tt_minus_laplacian():
    residual = WaveResidual(SQUARE, TIME)
    u = _scalar(
        lambda t, x: (
            scimba.xp.sin(3 * t[0])
            * scimba.xp.sin(scimba.xp.pi * x[0])
            * scimba.xp.cos(scimba.xp.pi * x[1])
        ),
        {"t": 1, "x": 2},
        "t_x",
    )
    res = scimba.vmap(residual.construct_residual(u), in_axes=(None, 0, 0))
    t, x = _points(scimba.random.key(3), 2, True)
    value = (
        scimba.xp.sin(3 * t[:, 0])
        * scimba.xp.sin(scimba.xp.pi * x[:, 0])
        * scimba.xp.cos(scimba.xp.pi * x[:, 1])
    )
    expected = -9 * value + 2 * scimba.xp.pi**2 * value

    assert np.allclose(res(None, t, x).reshape(-1), expected, atol=1e-10)


def test_grey_scott_two_networks_couples_u_and_v_as_written():
    d_u, d_v, feed, kill = 0.2, 0.1, 0.04, 0.06
    residual = GrayScottResidual(SQUARE, TIME, D_u=d_u, D_v=d_v, F=feed, k=kill)
    u = _scalar(lambda t, x: t[0] + x[0] ** 2, {"t": 1, "x": 2}, "t_x")
    v = _scalar(lambda t, x: x[1] ** 2 - t[0], {"t": 1, "x": 2}, "t_x")
    res = scimba.vmap(residual.construct_residual(u, v), in_axes=(None, 0, 0))
    t, x = _points(scimba.random.key(4), 2, True)

    uu, vv = t[:, 0] + x[:, 0] ** 2, x[:, 1] ** 2 - t[:, 0]
    res_u = 1.0 - d_u * 2.0 + uu * vv**2 - feed * (1.0 - uu)
    res_v = -1.0 - d_v * 2.0 - uu * vv**2 + (feed + kill) * vv
    assert np.allclose(
        res(None, t, x), scimba.xp.stack([res_u, res_v], axis=1), atol=1e-10
    )
