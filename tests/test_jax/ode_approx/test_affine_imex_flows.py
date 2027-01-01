"""Generic affine/IMEX flows of ``ode_approx``, standalone."""

import jax
import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    ExplicitEulerFlow,
    ExponentialEulerFlow,
    ImexEulerFlow,
    ImexExponentialFlow,
    ImplicitEulerFlow,
    exponential_euler_step,
    exponential_phi,
    noise_increment,
)

jax.config.update("jax_enable_x64", True)


def test_exponential_phi_is_the_continuous_extension():
    """``phi(s) = (e^s - 1) / s``, and ``1`` exactly at ``s = 0``."""
    s = scimba.xp.array([-3.0, -1e-13, 0.0, 1e-13, 2.0])
    expected = scimba.xp.array(
        [
            (np.exp(-3.0) - 1) / -3.0,
            1.0,
            1.0,
            1.0,
            (np.exp(2.0) - 1) / 2.0,
        ]
    )
    assert np.allclose(exponential_phi(s), expected, atol=1e-12)


def test_exponential_euler_step_is_exact_on_a_constant_affine_ode():
    """``du/dt = a - nu u``, ``a``/``nu`` constant: the step matches the true solution.

    Solved in closed form, ``u(t) = a/nu + (u0 - a/nu) e^{-nu t}``, whatever
    the number of steps or their size -- no accumulated error, unlike a
    generic (Runge-Kutta) integrator on the same problem.
    """
    a, nu, u0, dt = 2.0, 0.7, 5.0, 0.3
    u = scimba.xp.array([u0])
    for k in range(1, 8):
        u = exponential_euler_step(u, scimba.xp.array([a]), scimba.xp.array([nu]), dt)
        exact = a / nu + (u0 - a / nu) * scimba.xp.exp(-nu * k * dt)
        assert np.allclose(u, exact, atol=1e-12), (k, u, exact)


def test_exponential_euler_step_leaves_an_inert_component_untouched():
    """``a = nu = 0``: the identity whatever ``dt``, an inert part of a mixed state."""
    u = scimba.xp.array([1.0, -2.5, 0.0])
    out = exponential_euler_step(u, scimba.xp.zeros(3), scimba.xp.zeros(3), dt=100.0)
    assert np.array_equal(out, u)


def test_exponential_euler_step_matches_plain_euler_at_nu_zero():
    """Pure emission (``nu = 0``): ``u_new = u + a * dt``, the ``0 / 0`` resolved."""
    u, a, dt = scimba.xp.array([1.0]), scimba.xp.array([3.0]), 0.1
    out = exponential_euler_step(u, a, scimba.xp.zeros(1), dt)
    assert np.allclose(out, u + a * dt, atol=1e-14)


def _affine_field(dim):
    """``[a, nu] = [2, ..., nu_fixed, ...]`` constant, one array of size ``2 * dim``."""
    a = scimba.xp.arange(1, dim + 1, dtype=float)
    nu = scimba.xp.full((dim,), 0.5)

    def field(u, mu):
        del u, mu
        return scimba.xp.concatenate([a, nu])

    return field, a, nu


def test_flow_step_matches_the_exact_solution_over_several_steps():
    """The flow's ``.step``, called directly: exact, ``dim > 1``."""
    dim, dt, n_steps = 3, 0.2, 5
    field, a, nu = _affine_field(dim)
    flow = ExponentialEulerFlow(dim=dim, vector_field=field, dt=dt, params_dim=0)
    u = scimba.xp.array([1.0, -1.0, 0.5])
    mu = scimba.xp.zeros((0,))
    for k in range(1, n_steps + 1):
        u = flow.step(flow, u, mu)
        exact = a / nu + (scimba.xp.array([1.0, -1.0, 0.5]) - a / nu) * scimba.xp.exp(
            -nu * k * dt
        )
        assert np.allclose(u, exact, atol=1e-12), (k, u, exact)


def test_time_offset_shifts_the_coefficients_read_time():
    """``time_offset``: the field is read at ``t + time_offset * dt``, not at ``t``."""
    dt = 0.1

    def field(t, u, mu):
        del u, mu
        # a(t) = t, nu = 0: the step becomes u + a(read_time) * dt
        return scimba.xp.concatenate([t, scimba.xp.zeros(1)])

    flow0 = ExponentialEulerFlow(
        dim=1,
        vector_field=field,
        dt=dt,
        time_dependent=True,
        params_dim=0,
        time_offset=0.0,
    )
    flow_mid = ExponentialEulerFlow(
        dim=1,
        vector_field=field,
        dt=dt,
        time_dependent=True,
        params_dim=0,
        time_offset=0.5,
    )
    t, u, mu = scimba.xp.array([1.0]), scimba.xp.array([0.0]), scimba.xp.zeros((0,))
    out0 = flow0.step(flow0, t, u, mu)
    out_mid = flow_mid.step(flow_mid, t, u, mu)
    assert np.allclose(out0, u + t * dt, atol=1e-14)
    assert np.allclose(out_mid, u + (t + 0.5 * dt) * dt, atol=1e-14)
    assert not np.allclose(out0, out_mid)


def test_a_trainable_network_stays_differentiable_through_the_flow():
    """``vector_field`` as an ``ApproximationSpace``: gradients reach its weights.

    The repo's idiom for a flow with a trainable field
    (``gradient_flow_learning.py``): the flow goes into a
    ``FlowsApproximationSpace`` and THAT space is what ``scimba.grad``
    differentiates, ``rollout_trajectory`` reading the live weights through
    the ``space`` it is handed. A plain, two-dimensional affine flow: the
    standalone use ``ExponentialEulerFlow`` serves.
    """
    from scimba_jax.nonlinear_approximation.approximation_spaces.flow_approximation_spaces import (  # noqa: E501
        FlowsApproximationSpace,
    )

    key = scimba.random.key(0)

    # [u(2), mu(0)] -> [a, nu](4)
    net = MLP(in_size=2, out_size=4, hidden_sizes=[8], key=key)
    field = ApproximationSpace({"u": 2, "mu": 0}, [(net, "vec", 4)], model_type="u_mu")
    flow = ExponentialEulerFlow(dim=2, vector_field=field, dt=0.05, params_dim=0)
    space = FlowsApproximationSpace(
        state_dim=2, params_dim=0, model=flow, model_type="u_mu", rollout=1
    )
    u0 = scimba.xp.array([1.0, -0.5])
    mu = scimba.xp.zeros((0,))

    def loss(sp):
        traj = sp.rollout_trajectory(sp, u0, mu, 4)
        return scimba.xp.sum(traj[-1] ** 2)

    grads = scimba.grad(loss)(space)
    leaves = scimba.tree_util.tree_leaves(grads)
    assert any(np.any(np.asarray(leaf) != 0.0) for leaf in leaves)


# ----------------------------------------------------------------------
# IMEX
# ----------------------------------------------------------------------
def _stiff_linear(u, mu):
    """``-nu u`` with ``nu = 50``: stiff, what the implicit part must own."""
    del mu
    return -50.0 * u


def _soft_nonlinear(u, mu):
    """``sin(u)``: not stiff, the explicit part."""
    del mu
    return scimba.xp.sin(u)


def test_imex_euler_reduces_to_its_two_parents():
    """Either part zero: the step is ``ImplicitEulerFlow`` / ``ExplicitEulerFlow``."""
    dt, u0, mu = 0.1, scimba.xp.array([0.7]), scimba.xp.zeros((0,))
    zero = lambda u, mu: scimba.xp.zeros_like(u)  # noqa: E731
    imex_i = ImexEulerFlow(1, _stiff_linear, zero, dt=dt, params_dim=0, newton_iter=20)
    impl = ImplicitEulerFlow(1, _stiff_linear, dt=dt, params_dim=0, newton_iter=20)
    assert np.allclose(imex_i.step(imex_i, u0, mu), impl.step(impl, u0, mu), atol=1e-12)
    imex_e = ImexEulerFlow(
        1, zero, _soft_nonlinear, dt=dt, params_dim=0, newton_iter=20
    )
    expl = ExplicitEulerFlow(1, _soft_nonlinear, dt=dt, params_dim=0)
    assert np.allclose(imex_e.step(imex_e, u0, mu), expl.step(expl, u0, mu), atol=1e-12)


def test_backward_euler_reads_the_implicit_part_at_the_new_time():
    """``du/dt = -lam u + g(t)``: ``u_1 = (u_0 + dt g(t_0 + dt)) / (1 + lam dt)``.

    Backward Euler reads the field at ``t_{n+1}``, in ``ImplicitEulerFlow`` and
    in the implicit part of ``ImexEulerFlow`` (the explicit part at ``t_n``).
    """
    lam, dt, mu = 3.0, 0.2, scimba.xp.zeros((0,))
    t0, u0 = scimba.xp.array([1.0]), scimba.xp.array([0.5])

    def field(t, u, mu):
        del mu
        return -lam * u + scimba.xp.sin(t)

    def explicit(t, u, mu):
        del u, mu
        return scimba.xp.cos(t)

    def implicit(t, u, mu):
        del mu
        return -lam * u

    impl = ImplicitEulerFlow(1, field, dt=dt, time_dependent=True, newton_iter=1)
    expected = (u0 + dt * np.sin(1.0 + dt)) / (1.0 + lam * dt)
    assert np.allclose(impl.step(impl, t0, u0, mu), expected, atol=1e-14)
    imex = ImexEulerFlow(1, implicit, explicit, dt=dt, time_dependent=True)
    expected = (u0 + dt * np.cos(1.0)) / (1.0 + lam * dt)
    assert np.allclose(imex.step(imex, t0, u0, mu), expected, atol=1e-14)


def test_imex_euler_is_stable_where_explicit_euler_blows_up():
    """``du/dt = -50 u + sin(u)``, ``dt = 0.1``, ``dt nu = 5``: explicit Euler diverges.

    The IMEX step treats ``-50 u`` implicitly and stays bounded (the true
    solution decays to the fixed point ``u = sin(u) / 50``, near 0); the
    all-explicit step has amplification ``|1 - 5| = 4`` per step.
    """
    dt, u0, mu, n = 0.1, scimba.xp.array([1.0]), scimba.xp.zeros((0,)), 20
    imex = ImexEulerFlow(1, _stiff_linear, _soft_nonlinear, dt=dt, params_dim=0)
    expl = ExplicitEulerFlow(
        1, lambda u, m: _stiff_linear(u, m) + _soft_nonlinear(u, m), dt=dt, params_dim=0
    )
    u_imex, u_expl = u0, u0
    for _ in range(n):
        u_imex = imex.step(imex, u_imex, mu)
        u_expl = expl.step(expl, u_expl, mu)
    assert float(scimba.xp.abs(u_imex[0])) < 0.05, u_imex
    assert float(scimba.xp.abs(u_expl[0])) > 1e6, u_expl


def test_imex_euler_matches_the_by_hand_formula():
    """``u_new - dt F_i(u_new) = u_old + dt F_e(u_old)``, against the closed form.

    With ``F_i = -nu u`` linear the Newton solve is exact in one iteration:
    ``u_new = (u_old + dt sin(u_old)) / (1 + dt nu)``.
    """
    dt, u0, mu = 0.1, scimba.xp.array([0.7]), scimba.xp.zeros((0,))
    imex = ImexEulerFlow(1, _stiff_linear, _soft_nonlinear, dt=dt, params_dim=0)
    expected = (u0 + dt * scimba.xp.sin(u0)) / (1.0 + dt * 50.0)
    assert np.allclose(imex.step(imex, u0, mu), expected, atol=1e-12)


def _affine_plus_g(dim, a_val, nu_val):
    """``[a, nu, g]`` with ``g = sin(u)``: the ImexExponentialFlow's three pieces."""

    def field(u, mu):
        del mu
        return scimba.xp.concatenate(
            [
                scimba.xp.full((dim,), a_val),
                scimba.xp.full((dim,), nu_val),
                scimba.xp.sin(u),
            ]
        )

    return field


def test_imex_exponential_matches_the_by_hand_lie_splitting():
    """Explicit Euler on ``g`` at ``u_n``, then the exact affine step on the result."""
    dim, dt, a_val, nu_val = 2, 0.1, 2.0, 50.0
    u0, mu = scimba.xp.array([0.3, -0.6]), scimba.xp.zeros((0,))
    flow = ImexExponentialFlow(
        dim, _affine_plus_g(dim, a_val, nu_val), dt=dt, params_dim=0
    )
    u_star = u0 + dt * scimba.xp.sin(u0)
    expected = exponential_euler_step(
        u_star, scimba.xp.full((dim,), a_val), scimba.xp.full((dim,), nu_val), dt
    )
    assert np.allclose(flow.step(flow, u0, mu), expected, atol=1e-12)


def test_imex_exponential_with_no_g_is_the_exponential_euler_flow():
    """``g = 0``: the same numbers as ``ExponentialEulerFlow`` on ``[a, nu]``."""
    dim, dt = 2, 0.3
    a = scimba.xp.array([1.0, 2.0])
    nu = scimba.xp.array([0.5, 3.0])
    u0, mu = scimba.xp.array([0.3, -0.6]), scimba.xp.zeros((0,))

    def three(u, m):
        del m
        return scimba.xp.concatenate([a, nu, scimba.xp.zeros_like(u)])

    def two(u, m):
        del u, m
        return scimba.xp.concatenate([a, nu])

    imex = ImexExponentialFlow(dim, three, dt=dt, params_dim=0)
    expo = ExponentialEulerFlow(dim, two, dt=dt, params_dim=0)
    assert np.allclose(imex.step(imex, u0, mu), expo.step(expo, u0, mu), atol=1e-13)


def test_imex_exponential_is_stable_on_the_stiff_affine_part():
    """``du/dt = a - 50 u + sin(u)``, ``dt = 0.1``: bounded, ends near ``a / 50``."""
    dim, dt, a_val, nu_val, n = 1, 0.1, 2.0, 50.0, 30
    u, mu = scimba.xp.array([1.0]), scimba.xp.zeros((0,))
    flow = ImexExponentialFlow(
        dim, _affine_plus_g(dim, a_val, nu_val), dt=dt, params_dim=0
    )
    for _ in range(n):
        u = flow.step(flow, u, mu)
    # fixed point of a - nu u + sin(u) = 0 near a / nu = 0.04: sin(0.04) ~ 0.04
    assert abs(float(u[0]) - (a_val + scimba.xp.sin(0.04)) / nu_val) < 2e-3, u


def test_noise_increment_euler_maruyama_and_exact_ornstein_uhlenbeck():
    """Euler-Maruyama: ``sigma sqrt(dt) xi``; with a rate, the exact OU variance.

    For ``dv = -nu (v - u) dt + sqrt(2 nu T) dW`` the transition variance over
    ``dt`` is ``T (1 - e^{-2 nu dt})``, whatever ``nu dt``; a matrix ``sigma``
    multiplies the scaled draws.
    """
    xi = scimba.xp.array([0.3, -1.2])
    dt, nu, temp = 0.2, 7.0, 1.5
    assert np.allclose(noise_increment(xi, 2.0, dt), 2.0 * np.sqrt(dt) * xi, atol=1e-15)
    sigma = np.sqrt(2 * nu * temp)
    out = noise_increment(xi, scimba.xp.asarray(sigma), dt, rate=nu)
    std = np.sqrt(temp * (1 - np.exp(-2 * nu * dt)))
    assert np.allclose(out, std * xi, atol=1e-14)
    mat = scimba.xp.array([[1.0, 0.5], [0.0, 2.0]])
    expected = mat @ (np.sqrt(dt) * xi)
    assert np.allclose(noise_increment(xi, mat, dt), expected, atol=1e-15)
