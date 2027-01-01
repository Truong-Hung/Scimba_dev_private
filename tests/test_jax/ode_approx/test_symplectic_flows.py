"""Non-separable symplectic flows and the DVI: one step against its own equations.

``H = p^2 (1 + q^2) / 2 + q^2 / 2`` (position-dependent mass), one degree of
freedom: a map of the plane is symplectic if and only if its Jacobian has
determinant 1.
"""

import jax
import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
    MultistepPhaseSpaceApproxSpace,
)
from scimba_jax.ode_approx.symplec_discrete_ode_nets import (
    DegenerateVariationalIntegratorFlow,
    SymplecticEulerFlowNonSep,
    VerletFlowNonSep,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)

MU = scimba.xp.zeros((0,))
Q0, P0, DT = scimba.xp.array([0.8]), scimba.xp.array([0.4]), 0.1


def hamiltonian(q, p, mu):
    return scimba.xp.array([0.5 * p[0] ** 2 * (1.0 + q[0] ** 2) + 0.5 * q[0] ** 2])


def dh_dq(q, p):
    return p**2 * q + q


def dh_dp(q, p):
    return p * (1.0 + q**2)


def _flow(cls, dt=DT):
    return cls(dim=2, hamiltonian_net=hamiltonian, dt=dt, newton_iter=30)


def _step(flow, q, p):
    out = flow.step(flow, q, p, MU)
    return out[:1], out[1:]


def _jacobian_determinant(flow):
    jac = scimba.jacfwd(lambda z: flow.step(flow, z[:1], z[1:], MU), argnums=0)(
        scimba.xp.concatenate([Q0, P0])
    )
    return float(np.linalg.det(np.asarray(jac)))


def test_symplectic_euler_nonsep_solves_its_equations_and_is_symplectic():
    """``p1 = p0 - dt dH/dq(q0, p1)``, ``q1 = q0 + dt dH/dp(q0, p1)``."""
    flow = _flow(SymplecticEulerFlowNonSep)
    q1, p1 = _step(flow, Q0, P0)
    assert np.allclose(p1, P0 - DT * dh_dq(Q0, p1), atol=1e-12)
    assert np.allclose(q1, Q0 + DT * dh_dp(Q0, p1), atol=1e-12)
    assert abs(_jacobian_determinant(flow) - 1.0) < 1e-10


def test_verlet_nonsep_solves_its_equations_is_symplectic_and_symmetric():
    """The generalized leapfrog, half steps of dt/2; a step of -dt undoes it."""
    flow = _flow(VerletFlowNonSep)
    q1, p1 = _step(flow, Q0, P0)
    h = DT / 2
    # p_mid from the last equation (a fixed point), then the others must hold.
    p_mid = p1
    for _ in range(50):
        p_mid = p1 + h * dh_dq(q1, p_mid)
    assert np.allclose(p_mid, P0 - h * dh_dq(Q0, p_mid), atol=1e-12)
    q_mid = Q0 + h * dh_dp(Q0, p_mid)
    assert np.allclose(q1, q_mid + h * dh_dp(q1, p_mid), atol=1e-12)
    assert abs(_jacobian_determinant(flow) - 1.0) < 1e-10
    back = _flow(VerletFlowNonSep, dt=-DT)
    q_back, p_back = _step(back, q1, p1)
    assert np.allclose(q_back, Q0, atol=1e-12) and np.allclose(p_back, P0, atol=1e-12)


def test_verlet_nonsep_energy_error_is_one_order_below_symplectic_euler():
    """Local energy error: O(dt^3) for the second-order scheme, O(dt^2) for Euler.

    Measured at dt = 0.1: 4.9e-3 (Euler) against 3.2e-4 (Verlet).
    """
    h0 = float(hamiltonian(Q0, P0, MU)[0])
    errors = {}
    for cls in (SymplecticEulerFlowNonSep, VerletFlowNonSep):
        q1, p1 = _step(_flow(cls), Q0, P0)
        errors[cls] = abs(float(hamiltonian(q1, p1, MU)[0]) - h0)
    assert errors[VerletFlowNonSep] < 0.2 * errors[SymplecticEulerFlowNonSep]


class _Analytic(ScimbaPytree):
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, inputs):
        return self.fn(inputs)

    def ndof(self):
        return 0


EPS, H = 0.3, 0.05


def _dvi():
    """``theta = p + eps q``, ``H = (p^2 + q^2)/2``, in the q/p-split convention."""
    potentials = ApproximationSpace(
        dims={"q": 1, "p": 1, "mu": 0},
        list_models=[
            (_Analytic(lambda u: u[1:2] + EPS * u[0:1]), "vec", 1),
            (_Analytic(lambda u: 0.5 * (u[0:1] ** 2 + u[1:2] ** 2)), "scalar", None),
        ],
        model_type="q_p_mu",
    )
    return DegenerateVariationalIntegratorFlow(
        dim=2, potentials_hamiltonian_space=potentials, dt=H
    )


def test_dvi_step_matches_its_closed_form_on_a_linear_problem():
    """On this linear problem the scheme is a linear system.

    ``q1 = q0 + h p1`` and ``p1 + eps q1 = p0 + eps q0 + eps (q0 - qm) - h q0``,
    so ``p1 = (p0 + eps (q0 - qm) - h q0) / (1 + eps h)``.
    """
    flow = _dvi()
    q0, p0, qm, pm = (scimba.xp.array([v]) for v in (0.9, 0.2, 0.88, 0.25))
    out = flow.step(flow, q0, p0, qm, pm, MU)
    p1 = (p0 + EPS * (q0 - qm) - H * q0) / (1.0 + EPS * H)
    q1 = q0 + H * p1
    assert np.allclose(out, scimba.xp.concatenate([q1, p1]), atol=1e-12)


def test_dvi_rollout_matches_its_steps_one_by_one():
    """The compiled multistep rollout shifts the (q, p) window between steps."""
    flow = _dvi()
    space = MultistepPhaseSpaceApproxSpace(state_dim=1, model=flow)
    window = tuple(scimba.xp.array([v]) for v in (0.9, 0.2, 0.88, 0.25))
    qs, ps = space.rollout_trajectory(space, window, MU, 2)
    q, p, qm, pm = window
    for k in range(2):
        out = flow.step(flow, q, p, qm, pm, MU)
        q, p, qm, pm = out[:1], out[1:], q, p
        assert np.allclose(qs[k + 1], q, atol=1e-13)
        assert np.allclose(ps[k + 1], p, atol=1e-13)
