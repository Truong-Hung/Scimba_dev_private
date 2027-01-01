"""The time slot is read from the TOKENS of ``model_type``, not its characters.

``"t" in model_type`` is a substring test: a state named ``theta`` (or any
name holding a ``t``) gave ``dims["t"] = 1`` to a time-independent space.
The spaces now test ``"t" in model_type.split("_")``, as the multistep ones
already did.
"""

from test_jax.nonlinear_approximation.approximation_spaces.test_flow_approximation_spaces import (  # noqa: E501
    _make_symplectic_euler_model,
    create_invertible_net,
)

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    FlowsApproximationSpace,
    PhaseSpaceFlowApproximationSpace,
)


def test_a_state_named_theta_is_not_a_time():
    net = create_invertible_net(2, 1, scimba.random.key(0))
    space = FlowsApproximationSpace(
        state_dim=2, params_dim=1, model=net, model_type="theta_mu"
    )
    assert space.dims["t"] == 0
    timed = FlowsApproximationSpace(
        state_dim=2, params_dim=1, model=net, model_type="t_theta_mu"
    )
    assert timed.dims["t"] == 1


def test_phase_space_variables_with_a_t_are_not_a_time():
    space = PhaseSpaceFlowApproximationSpace(
        state_dim=1,
        params_dim=1,
        model=_make_symplectic_euler_model(pos_var="theta", vel_var="omega"),
        model_type="theta_omega_mu",
    )
    assert space.dims["t"] == 0
