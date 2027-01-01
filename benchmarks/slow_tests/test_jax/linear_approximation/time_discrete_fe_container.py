import copy
import logging

import jax
import numpy as np
import pytest
from test_jax.linear_approximation.test_time_discrete_fe_container import (
    _LAMBDAS,
    _LOCAL_BASES,
    _c1_error,
    _CompileCounter,
    _container_values,
    _Diffusion,
    _diffusion_scheme,
    _factorised,
    _matches_the_single_mesh,
    _sine,
    xp,
)

import scimba
from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (
    _ConstantFactory,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_pareschi_russo_tableau,
    build_rk4_tableau,
)


def bench_a_c1_spline_container_converges():
    """Cubic C^1 splines, 2 then 4 cells per patch side, dt / 4 (SDIRK2).

    Measured max error 3.3e-3 then 3.5e-4 (ratio 9.4) at t = 0.04.
    """
    coarse, fine = _c1_error(2, 2), _c1_error(4, 8)
    assert fine < 1e-3
    assert coarse / fine > 5.0


@pytest.mark.parametrize(
    "tableau, dt",
    [(build_pareschi_russo_tableau(), 0.01), (build_rk4_tableau(), 0.002)],
    ids=["sdirk2", "rk4"],
)
def bench_a_c0_container_follows_the_single_mesh(tableau, dt):
    """Measured 7e-14 (SDIRK2) and 5e-14 (RK4) on values of order 1."""
    gap, _, _, _ = _matches_the_single_mesh(tableau, dt, _LAMBDAS)
    assert gap < 1e-11


def bench_the_factorised_patches_follow_the_single_mesh(_factorised):
    """Known fields read off sum-factorised patches (``_KNOWN_JETS``); 7e-14."""
    gap, scheme, _, _ = _matches_the_single_mesh(
        build_pareschi_russo_tableau(), 0.01, _LOCAL_BASES
    )
    assert all(p._sumfact_plan is not None for p in scheme.variables.container.schemes)
    assert gap < 1e-11


def bench_vmap_over_a_coefficient_is_the_loop():
    """Two diffusivities batched equal the two solves; new values reuse the program."""
    scheme = _diffusion_scheme()
    start = scheme.initialize(_sine)

    def final(log_k):
        member = copy.copy(scheme)
        # its own state: `solve` writes the final DOFs there (a tracer here)
        member.variables = copy.copy(scheme.variables)
        member.spatial_weak_form_factory = _ConstantFactory(_Diffusion(log_k))
        end, _ = member.solve(start, 0.0, 2, no_tqdm=True, keep_history=False)
        return end

    batched = scimba.jit(scimba.vmap(final))
    values = xp.asarray([np.log(0.5), np.log(1.5)])
    together = batched(values)
    for i in range(2):
        np.testing.assert_allclose(
            np.asarray(together[i]), np.asarray(final(values[i])), atol=1e-12
        )
    # new values reuse the program: count XLA compilations of the second call
    # (``_cache_size`` is not usable here: the conftest drops the in-memory
    # caches every 75 tests, which can happen inside this very test)
    counter = _CompileCounter()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    logger.addHandler(counter)
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        out = batched(xp.asarray([np.log(0.7), np.log(1.1)]))
        jax.block_until_ready(out)
    finally:
        jax.config.update("jax_log_compiles", previous)
        logger.removeHandler(counter)
    assert counter.n == 0, counter.n


def bench_the_dirichlet_data_hold_on_the_container():
    """``u = (0.3 + t) x`` on the four sides at the final time (dt = 0.01, 3 steps)."""
    _, _, container, end = _matches_the_single_mesh(
        build_pareschi_russo_tableau(), 0.01, _LAMBDAS
    )
    s = np.linspace(0.05, 0.95, 7)
    sides = np.concatenate(
        [
            np.stack([s, 0 * s], 1),
            np.stack([s, 0 * s + 1], 1),
            np.stack([0 * s, s], 1),
            np.stack([0 * s + 1, s], 1),
        ]
    )
    values = _container_values(container, end, xp.asarray(sides))[:, 0]
    np.testing.assert_allclose(values, (0.3 + 0.03) * sides[:, 0], atol=1e-12)
