"""The structured vector fields of ``vector_fields.py`` against analytic fields."""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.ode_approx.vector_fields import (
    GenericVectorFieldSpace,
    GradientFlowVectorFieldSpace,
    HamiltonianVectorFieldSpace,
    LagrangianVectorFieldSpace,
)

jax.config.update("jax_enable_x64", True)

MU = scimba.xp.zeros((0,))
U = scimba.xp.array([0.3, -0.7, 1.1, 0.4])  # [q1, q2, p1, p2] or [pos, vel]


def _field(space, u=U):
    (F,) = space.create_variables()
    return F(space, u, MU)


def test_hamiltonian_field_is_j_grad_h():
    """``H = |p|^2/2 + sum q^4/4``: ``F = [p, -q^3]``."""

    def hamiltonian(u, mu):
        q, p = u[:2], u[2:]
        return scimba.xp.array([0.5 * scimba.xp.sum(p**2) + 0.25 * scimba.xp.sum(q**4)])

    F = _field(HamiltonianVectorFieldSpace(4, hamiltonian))
    q, p = U[:2], U[2:]
    assert np.allclose(F, scimba.xp.concatenate([p, -(q**3)]), atol=1e-13)


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX only: jaxpr size")
def test_hamiltonian_field_trace_does_not_grow_with_the_dimension():
    """One gradient, two slices: the same trace at d = 2 and d = 20.

    Measured 21 and 84 equations with one ``component`` per entry, 19 and 19
    with the slices.
    """

    def n_equations(d):
        space = HamiltonianVectorFieldSpace(
            d, lambda u, mu: (0.5 * scimba.xp.sum(u**2))[None]
        )
        (F,) = space.create_variables()
        jaxpr = jax.make_jaxpr(lambda u: F(space, u, MU))(scimba.xp.ones(d))
        return len(jaxpr.jaxpr.eqns)

    assert n_equations(20) == n_equations(2)


def test_lagrangian_field_is_the_euler_lagrange_acceleration():
    """``L = v^T M v / 2 - sum pos^4/4``, M SPD constant: ``F = [v, -M^-1 pos^3]``."""
    m = scimba.xp.array([[2.0, 0.5], [0.5, 1.0]])

    def lagrangian(u, mu):
        pos, vel = u[:2], u[2:]
        return scimba.xp.array([0.5 * vel @ m @ vel - 0.25 * scimba.xp.sum(pos**4)])

    F = _field(LagrangianVectorFieldSpace(4, lagrangian))
    pos, vel = U[:2], U[2:]
    accel = -scimba.xp.linalg.solve(m, pos**3)
    assert np.allclose(F, scimba.xp.concatenate([vel, accel]), atol=1e-12)


def test_gradient_flow_field_is_minus_g_grad_e():
    """``E = sum u^4/4``: ``-u^3`` without a metric, ``-G u^3`` with one."""
    g = scimba.xp.array(
        [
            [2.0, 0.1, 0.0, 0.0],
            [0.1, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.3],
            [0.0, 0.0, 0.3, 3.0],
        ]
    )

    def energy(u, mu):
        return scimba.xp.array([0.25 * scimba.xp.sum(u**4)])

    F_plain = _field(GradientFlowVectorFieldSpace(4, energy))
    assert np.allclose(F_plain, -(U**3), atol=1e-13)
    F_metric = _field(
        GradientFlowVectorFieldSpace(4, energy, metric=lambda u, mu: g.reshape(-1))
    )
    assert np.allclose(F_metric, -(g @ U**3), atol=1e-13)


def test_generic_field_is_j_grad_h_plus_g_grad_s():
    """Constant J skew, G symmetric: ``F = J grad H + G grad S`` by hand."""
    j = scimba.xp.array([[0.0, 1.0], [-1.0, 0.0]])
    g = scimba.xp.array([[0.5, 0.2], [0.2, 0.3]])
    u = U[:2]

    def h(u, mu):
        return scimba.xp.array([0.5 * scimba.xp.sum(u**2) + u[0] ** 3])

    def s(u, mu):
        return scimba.xp.array([scimba.xp.sin(u[0]) + u[0] * u[1]])

    space = GenericVectorFieldSpace(
        2, lambda u, mu: j.reshape(-1), h, lambda u, mu: g.reshape(-1), s
    )
    grad_h = scimba.xp.array([u[0] + 3 * u[0] ** 2, u[1]])
    grad_s = scimba.xp.array([scimba.xp.cos(u[0]) + u[1], u[0]])
    assert np.allclose(_field(space, u), j @ grad_h + g @ grad_s, atol=1e-13)
