"""The one-step and multistep flows on a scalar ODE with a closed form: one step each.

``x' = -mu x^3``, ``x(t) = x0 / sqrt(1 + 2 mu x0^2 t)``. One step of each
scheme is compared to its own Taylor expansion, so the test says WHICH
scheme is implemented -- Euler and RK2 differ at ``dt^2``, RK2 and RK4 at
``dt^3`` -- with no convergence study, which is the non-regression suite's.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    AdamsBashforth2Flow,
    AdamsBashforth3Flow,
    ExplicitEulerFlow,
    ImplicitEulerFlow,
    Rk2Flow,
    Rk4Flow,
    bootstrap_multistep_window,
)

jax.config.update("jax_enable_x64", True)

X0, MU, DT = scimba.xp.array([2.0]), scimba.xp.array([1.0]), 0.01


def field(x, mu):
    return scimba.xp.array([-mu[0] * x[0] ** 3])


def exact(t):
    return X0 / scimba.xp.sqrt(1.0 + 2.0 * MU * X0**2 * t)


def _one_step(flow_class, **kwargs):
    flow = flow_class(dim=1, vector_field=field, dt=DT, params_dim=1, **kwargs)
    return flow, flow.step(flow, X0, MU)


def test_explicit_euler_is_x_plus_dt_f():
    _, x1 = _one_step(ExplicitEulerFlow)
    assert np.allclose(x1, X0 + DT * field(X0, MU), atol=1e-14)


def test_rk2_and_rk4_have_their_own_local_errors():
    """The local error of order p+1 identifies the scheme: no two agree."""
    x_exact = exact(DT)
    errors = {}
    for name, cls in (("euler", ExplicitEulerFlow), ("rk2", Rk2Flow), ("rk4", Rk4Flow)):
        _, x1 = _one_step(cls)
        errors[name] = float(scimba.xp.abs(x1 - x_exact)[0])
    # x0 = 2, mu = 1, dt = 0.01: measured 4.5e-3, 2.0e-4, 5.7e-9
    assert errors["euler"] > 10 * errors["rk2"] > 10 * errors["rk4"]
    assert errors["rk4"] < 1e-7


def test_implicit_euler_solves_its_own_equation():
    """``x1 = x0 + dt F(x1)`` to the inner solver's tolerance, not the explicit one."""
    _, x1 = _one_step(ImplicitEulerFlow)
    residual = x1 - X0 - DT * field(x1, MU)
    assert float(scimba.xp.abs(residual)[0]) < 1e-8
    _, x_explicit = _one_step(ExplicitEulerFlow)
    assert float(scimba.xp.abs(x1 - x_explicit)[0]) > 1e-3


def test_the_flows_are_pytrees_with_no_trainable_leaf_for_a_plain_callable():
    flow, _ = _one_step(Rk4Flow)
    assert flow.ndof() == 0
    assert flow.dt == DT and flow.dim == 1


@pytest.mark.parametrize("cls, k", [(AdamsBashforth2Flow, 2), (AdamsBashforth3Flow, 3)])
def test_adams_bashforth_steps_from_a_bootstrapped_window(cls, k):
    """AB-k from an RK4 window: one step within its local error of the exact flow."""
    starter = Rk4Flow(dim=1, vector_field=field, dt=DT, params_dim=1)
    window = bootstrap_multistep_window(starter, X0, MU, k)
    assert len(window) == k
    assert np.allclose(window[-1], X0)  # newest first: the start is last
    for i in range(k - 1):  # window[i] = x_{k-1-i}, RK4-accurate (6e-9 measured)
        assert np.allclose(window[i], exact((k - 1 - i) * DT), atol=1e-7)
    flow = cls(dim=1, vector_field=field, dt=DT, params_dim=1)
    x_next = flow.step(flow, *window, MU)
    error = float(scimba.xp.abs(x_next - exact(k * DT))[0])
    # measured 6.3e-4 (AB2) and 1.3e-4 (AB3): AB3 beats AB2, both beat Euler
    assert error < (1e-3 if k == 2 else 2e-4)


def test_ndof_counts_only_the_declared_trainable_leaves():
    """``ndof`` is the optimiser's ``n_theta``: a frozen array is not counted."""
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        ApproximationSpace,
    )
    from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

    class Field(ScimbaPytree):
        beta = trainable(True)

        def __init__(self):
            self.beta = scimba.xp.array([0.3])
            self.scale = scimba.xp.array([1.0, 2.0, 3.0])  # frozen: not declared

        def ndof(self):
            return 1

        def __call__(self, inputs):
            return self.scale * inputs[:3] * self.beta[0]

    space = ApproximationSpace(
        dims={"u": 3, "mu": 1}, list_models=[(Field(), "vec", 3)], model_type="u_mu"
    )
    flow = Rk2Flow(dim=3, vector_field=space, dt=0.1, params_dim=1)
    assert flow.ndof() == 1  # used to count beta and scale: 4
