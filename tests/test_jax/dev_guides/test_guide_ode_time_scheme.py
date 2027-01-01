# ruff: noqa: E402
"""Worked examples of ``doc_dev/guide_ode_time_scheme.html``.

Two new one-step flows, written the way the library's own are (``scheme`` in
ParamFunction algebra on top of ``_OneStepFlow``):

* ``RalstonFlow``: the explicit 2-stage Runge-Kutta method of Ralston (order 2);
* ``Sdirk2Flow``: the 2-stage L-stable SDIRK of Alexander (order 2), each stage
  an implicit solve by ``ParamVecFunction.inverse``.

The code between ``# --8<-- name`` and ``# --8<-- end`` is shown verbatim in
the guide.
"""

from __future__ import annotations

import numpy as np
import pytest

import scimba

if scimba.get_backend() == "jax":
    import jax

    jax.config.update("jax_enable_x64", True)

# --8<-- imports
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    FlowsApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
    arg,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import _OneStepFlow

# --8<-- end

MU = scimba.xp.zeros((0,))


# --8<-- ralston
def _frac(c):
    """``dt -> c dt``, applied to the live ``flow.dt`` (a float stays a float)."""
    return lambda dt: c * dt


class RalstonFlow(_OneStepFlow):
    """Ralston's explicit RK2: ``x+ = x + dt (k1 / 4 + 3 k2 / 4)``.

        k1 = F(t,            x)
        k2 = F(t + 2 dt / 3, x + 2 dt / 3 k1)

    Args:
        dim: Dimension of the state x.
        vector_field: Network or callable mapping ``[x, cond] -> F``.
        dt: Time step.
        time_dependent: Whether t is part of the signature.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        x = arg(f, self.state_var)
        k1 = f
        # stage 2: substitute the state by x + (2/3) dt k1, and t by t + (2/3) dt
        k2 = f << self._stage(x + k1 * self._dt(k1, _frac(2 / 3)), _frac(2 / 3))
        k = 0.25 * k1 + 0.75 * k2
        return x + k * self._dt(k)


# --8<-- end


# --8<-- sdirk2
class Sdirk2Flow(_OneStepFlow):
    """Alexander's 2-stage L-stable SDIRK, ``gamma = 1 - 1/sqrt(2)``.

        X1 = x + gamma dt F(t + gamma dt, X1)
        X2 = x + dt ((1 - gamma) F(t + gamma dt, X1) + gamma F(t + dt, X2))
        x+ = X2                                  (stiffly accurate)

    Each stage is the root of ``X - gamma dt F(X) = rhs`` found by a fixed
    number of Newton iterations (``ParamVecFunction.inverse``).

    Args:
        dim: Dimension of the state x.
        vector_field: Network or callable mapping ``[x, cond] -> F``.
        dt: Time step.
        time_dependent: Whether t is part of the signature.
        params_dim: Dimension of mu.
        newton_iter: Newton iterations per stage (fixed, ``lax.fori_loop``).
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    GAMMA = 1.0 - 1.0 / 2.0**0.5

    def __init__(self, *args, newton_iter: int = 8, **kwargs):
        self.newton_iter = newton_iter  # before super().__init__, which calls scheme
        super().__init__(*args, **kwargs)

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        g = self.GAMMA
        x = arg(f, self.state_var)

        def stage_map(c):
            # X -> X - gamma dt F(t + c dt, X): a function of the unknown X
            return x - (f << self._stage(x, _frac(c))) * self._dt(f, _frac(g))

        # stage 1 solves  stage_map(g)(X1) = x_old ; "x" is both target and guess
        x_old = arg(f, self.state_var)
        x1 = stage_map(g).inverse(
            x_old, wrt=self.state_var, x0=x_old, n_iter=self.newton_iter
        )
        # stage 2: right-hand side x + (1 - gamma) dt F(t + gamma dt, X1)
        f1 = f << self._stage(x1, _frac(g))
        rhs = x_old + f1 * self._dt(f1, _frac(1.0 - g))
        return stage_map(1.0).inverse(
            rhs, wrt=self.state_var, x0=x1, n_iter=self.newton_iter
        )


# --8<-- end


def decay(t, u, mu):
    """``u' = -2 u + cos t``, exact solution known in closed form."""
    return -2.0 * u + scimba.xp.cos(t)


def exact(t, u0):
    """Solution of ``u' = -2u + cos t``, ``u(0) = u0``."""
    particular = (2.0 * np.cos(t) + np.sin(t)) / 5.0
    return (u0 - 2.0 / 5.0) * np.exp(-2.0 * t) + particular


def final_error(flow_class, n_steps, **kwargs):
    t_end = 1.0
    flow = flow_class(
        dim=1, vector_field=decay, dt=t_end / n_steps, time_dependent=True, **kwargs
    )
    # --8<-- run
    space = FlowsApproximationSpace(
        state_dim=1, model=flow, model_type="t_u_mu", rollout=1
    )
    traj = space.rollout_trajectory(
        space, scimba.xp.asarray([1.0]), MU, n_steps, t=scimba.xp.asarray([0.0])
    )  # (n_steps + 1, 1), starts with the initial state
    # --8<-- end
    return abs(float(traj[-1, 0]) - exact(t_end, 1.0))


@pytest.mark.parametrize("flow_class", [RalstonFlow, Sdirk2Flow])
def test_second_order_convergence(flow_class):
    errors = [final_error(flow_class, n) for n in (10, 20, 40)]
    orders = [np.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert errors[-1] < 1e-4
    assert all(1.9 < p < 2.3 for p in orders), orders


def test_ralston_matches_its_tableau_by_hand():
    """One step against the written-out formulas (no ParamFunction in the oracle)."""
    dt = 0.1
    flow = RalstonFlow(dim=1, vector_field=decay, dt=dt, time_dependent=True)
    t, u = 0.3, 0.7
    out = flow.step(flow, scimba.xp.asarray([t]), scimba.xp.asarray([u]), MU)
    k1 = -2 * u + np.cos(t)
    k2 = -2 * (u + 2 * dt / 3 * k1) + np.cos(t + 2 * dt / 3)
    assert np.allclose(out, u + dt * (k1 / 4 + 3 * k2 / 4), atol=1e-14)


def test_sdirk2_is_l_stable_on_a_stiff_problem():
    """``u' = -1e4 u``, dt = 0.1: the explicit schemes blow up, the SDIRK damps."""

    def stiff(u, mu):
        return -1.0e4 * u

    sdirk = Sdirk2Flow(dim=1, vector_field=stiff, dt=0.1, newton_iter=4)
    u = scimba.xp.asarray([1.0])
    for _ in range(5):
        u = sdirk.step(sdirk, u, MU)
    assert abs(float(u[0])) < 1e-6
    ralston = RalstonFlow(dim=1, vector_field=stiff, dt=0.1)
    v = scimba.xp.asarray([1.0])
    for _ in range(5):
        v = ralston.step(ralston, v, MU)
    assert abs(float(v[0])) > 1e6


def test_gradient_through_the_flow_and_a_runtime_dt():
    """Reverse mode crosses the Newton ``fori_loop`` and the scan; ``dt`` is a leaf."""
    from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

    class Decay(ScimbaPytree):
        rate = trainable(True)

        def __init__(self, rate):
            self.rate = scimba.xp.asarray(rate)

        def __call__(self, u, mu):
            return -self.rate * u

    def end_state(rate, dt):
        flow = Sdirk2Flow(dim=1, vector_field=Decay(rate), dt=dt)
        space = FlowsApproximationSpace(state_dim=1, model=flow, model_type="u_mu")
        traj = space.rollout_trajectory(space, scimba.xp.asarray([1.0]), MU, 10)
        return traj[-1, 0]

    rate, dt = scimba.xp.asarray(2.0), scimba.xp.asarray(0.05)
    g = scimba.grad(end_state)(rate, dt)
    h = 1e-6
    fd = (end_state(rate + h, dt) - end_state(rate - h, dt)) / (2 * h)
    assert scimba.xp.allclose(g, fd, rtol=1e-6)
    # exact: d/dr exp(-r T) = -T exp(-r T), T = 0.5, up to the scheme's error
    assert abs(float(g) + 0.5 * np.exp(-1.0)) < 5e-3
