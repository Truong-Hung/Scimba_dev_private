r"""Compressible Euler equations: n-D DG weak form, n-D flux tensor, fluxes.

``W = (rho, rho u, E)``, ``F(W) = (rho u, rho u^2 + p, u (E + p))``,
``p = (gamma - 1)(E - 1/2 rho u^2)``. Also an exact 1D Riemann solver.
"""

from typing import Callable

import numpy as np

import scimba
from scimba_jax.physical_models.classical_weakform.conservative_weak_form import (
    ConservativeWeakForm,
)
from scimba_jax.utils.scimba_pytree import KeyEquality


def euler_pressure_fn(
    gamma: float,
) -> Callable[
    [scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray], scimba.xp.ndarray
]:
    """Ideal-gas pressure ``p = (gamma-1)(E - 1/2 mom*u)`` from the conserved state.

    Args:
        gamma: Ratio of specific heats.

    Returns:
        ``pressure(rho, mom, energy) -> p``, elementwise.
    """

    def pressure(
        rho: scimba.xp.ndarray, mom: scimba.xp.ndarray, energy: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        u = mom / rho
        return (gamma - 1.0) * (energy - 0.5 * mom * u)

    return pressure


def make_euler_flux_fns(gamma: float) -> tuple[Callable, Callable]:
    """1D Euler flux ``(mom, mom*u + p, u*(E+p))`` and wave-speed bound ``|u| + c``.

    For ``LocalLaxFriedrichsFlux`` and ``ArtificialViscosity``.

    Args:
        gamma: Ratio of specific heats.

    Returns:
        ``(flux_fn, wave_speed_fn)``, on ``w`` of shape ``(3,)`` and ``(..., 3)``.
    """
    pressure = euler_pressure_fn(gamma)

    def flux_fn(w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        rho, mom, energy = w[0], w[1], w[2]
        u = mom / rho
        p = pressure(rho, mom, energy)
        return scimba.xp.stack([mom, mom * u + p, u * (energy + p)])

    def wave_speed_fn(w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        # Same shape as w: ArtificialViscosity reduces over the output axis.
        rho = w[..., 0]
        mom = w[..., 1]
        energy = w[..., 2]
        u = mom / rho
        p = pressure(rho, mom, energy)
        c = scimba.xp.sqrt(gamma * p / rho)
        speed = scimba.xp.abs(u) + c
        return speed[..., None] * scimba.xp.ones_like(w)

    return flux_fn, wave_speed_fn


class EulerWeakForm(ConservativeWeakForm):
    """Volume weak form for the Euler system ``W_t + div F(W) = 0``, any dimension.

    Integrated by parts once per component; the numerical flux supplies the
    face terms. State ``(rho, rho v, E)`` (``dim + 2`` components) on a
    ``basis_type="vec"`` space. :class:`ConservativeWeakForm` of
    ``EulerPDE(dim, gamma)``.

    Args:
        dim: Physical dimension.
        gamma: Ratio of specific heats.
    """

    def __init__(self, dim: int, gamma: float = 1.4):
        # local import: conservative_pde.euler imports this module's helpers
        from scimba_jax.physical_models.conservative_pde.euler import EulerPDE

        super().__init__(EulerPDE(dim, gamma))


# Historical name, from when only the 1D case was used; same class.
EulerWeakForm1D = EulerWeakForm


def euler_wave_speed_bound(gamma: float) -> Callable:
    """``|v| + c`` of a batch of conserved states, any dimension.

    The speed scale of :class:`ArtificialViscosity` for the n-D Euler system
    (the 1D one of :func:`make_euler_flux_fns` is the same bound at ``dim = 1``).

    Args:
        gamma: Ratio of specific heats.

    Returns:
        ``speed(w) -> |v| + c``, ``w`` of shape ``(n, dim + 2)``, result ``(n,)``.
    """

    def speed(w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        rho, momentum, energy = w[..., 0], w[..., 1:-1], w[..., -1]
        velocity = momentum / rho[..., None]
        kinetic = 0.5 * scimba.xp.sum(momentum * velocity, axis=-1)
        pressure = (gamma - 1.0) * (energy - kinetic)
        # c^2 clipped at 0: the viscosity reads mode 0 of a Taylor basis, the
        # centre value, which can be inadmissible at Q2 while the check points of
        # a positivity limiter are not (a NaN viscosity then spread everywhere).
        sound_speed = scimba.xp.sqrt(scimba.xp.maximum(gamma * pressure / rho, 0.0))
        return scimba.xp.linalg.norm(velocity, axis=-1) + sound_speed

    return speed


class EulerPressure(KeyEquality):
    """``p(w) = (gamma - 1)(E - |rho v|^2 / (2 rho))``, over the last axis of ``w``.

    Concave in the conserved variables where ``rho > 0``: the constraint
    ``p >= eps`` of a positivity limiter. Equal by ``gamma``.

    Args:
        gamma: Ratio of specific heats.
    """

    def __init__(self, gamma: float):
        self.gamma = float(gamma)

    def __call__(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The pressure of each state ``w[..., :]``."""
        rho, momentum, energy = w[..., 0], w[..., 1:-1], w[..., -1]
        kinetic = 0.5 * scimba.xp.sum(momentum * momentum, axis=-1) / rho
        return (self.gamma - 1.0) * (energy - kinetic)

    def _eq_key(self):
        return self.gamma


def euler_positivity_limiter(gamma: float, eps: float = 1e-13, **options):
    """Zhang-Shu positivity limiter of the Euler state: ``rho >= eps``, ``p >= eps``.

    The density is a linear constraint (closed-form scaling), the pressure a
    quadratic one once multiplied by the density (closed-form root, bisection
    as a fallback); see
    :class:`~scimba_jax.linear_approximation.galerkin.dg.limiters.PositivityLimiter`.

    Args:
        gamma: Ratio of specific heats.
        eps: The lower bound on the density and on the pressure.
        **options: Passed to ``PositivityLimiter`` (``n_bisection``,
            ``zhang_shu_points``).

    Returns:
        The (unprepared) limiter, for ``TimeDiscreteDGscheme(limiter=...)``.
    """
    # Local import: the DG package imports the physical models.
    from scimba_jax.linear_approximation.galerkin.dg.limiters import (
        ComponentConstraint,
        PositivityLimiter,
        QuadraticConstraint,
    )

    # rho p / (gamma - 1) = rho E - |rho v|^2 / 2: quadratic in the state.
    return PositivityLimiter(
        [ComponentConstraint(0), QuadraticConstraint(EulerPressure(gamma), 0)],
        eps=eps,
        **options,
    )


# ── n-D Euler for the finite-volume schemes ─────────────────────────────────


def euler_primitives(
    w: scimba.xp.ndarray, gamma: float
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray, scimba.xp.ndarray]:
    """``(rho, v, p, c)`` from a conserved state ``(rho, rho v_1..v_d, E)``.

    Any dimension: the velocity is what sits between density and energy.

    Args:
        w: Conserved state, shape ``(dim + 2,)``.
        gamma: Ratio of specific heats.

    Returns:
        Density, velocity ``(dim,)``, pressure and sound speed.
    """
    rho, momentum, energy = w[0], w[1:-1], w[-1]
    velocity = momentum / rho
    pressure = (gamma - 1.0) * (energy - 0.5 * scimba.xp.dot(momentum, velocity))
    sound_speed = scimba.xp.sqrt(gamma * pressure / rho)
    return rho, velocity, pressure, sound_speed


def euler_flux_tensor(w: scimba.xp.ndarray, gamma: float) -> scimba.xp.ndarray:
    """The physical flux ``F(w)``, shape ``(dim + 2, dim)``: column ``j`` is ``F_j``.

    ``F_j = (rho v_j, rho v v_j + p e_j, v_j (E + p))``.

    Args:
        w: Conserved state, shape ``(dim + 2,)``.
        gamma: Ratio of specific heats.

    Returns:
        The flux tensor.
    """
    rho, velocity, pressure, _ = euler_primitives(w, gamma)
    energy = w[-1]
    dim = velocity.shape[0]
    mass = rho * velocity
    momentum = scimba.xp.outer(rho * velocity, velocity) + pressure * scimba.xp.eye(dim)
    energy_flux = velocity * (energy + pressure)
    return scimba.xp.concatenate(
        [mass[None, :], momentum, energy_flux[None, :]], axis=0
    )


def euler_normal_flux(
    w: scimba.xp.ndarray, n: scimba.xp.ndarray, gamma: float
) -> scimba.xp.ndarray:
    """The normal flux ``F(w) . n`` of Euler, without building the flux tensor.

    ``(rho v.n, rho v (v.n) + p n, (v.n) (E + p))``, written as scalar
    operations per state (the dimension is static).

    Args:
        w: Conserved state, shape ``(dim + 2,)``.
        n: Unit normal, shape ``(dim,)``.
        gamma: Ratio of specific heats.

    Returns:
        The normal flux, shape ``(dim + 2,)``.
    """
    dim = w.shape[0] - 2
    rho, energy = w[0], w[-1]
    momentum = [w[1 + i] for i in range(dim)]
    velocity = [m / rho for m in momentum]
    kinetic = momentum[0] * velocity[0]
    normal_velocity = velocity[0] * n[0]
    for i in range(1, dim):
        kinetic = kinetic + momentum[i] * velocity[i]
        normal_velocity = normal_velocity + velocity[i] * n[i]
    pressure = (gamma - 1.0) * (energy - 0.5 * kinetic)
    return scimba.xp.stack(
        [rho * normal_velocity]
        + [momentum[i] * normal_velocity + pressure * n[i] for i in range(dim)]
        + [normal_velocity * (energy + pressure)]
    )


def euler_conserved(
    rho: scimba.xp.ndarray,
    velocity: scimba.xp.ndarray,
    pressure: scimba.xp.ndarray,
    gamma: float,
) -> scimba.xp.ndarray:
    """Conserved state ``(rho, rho v, E)`` from primitives.

    Args:
        rho: Density.
        velocity: Velocity, shape ``(dim,)``.
        pressure: Pressure.
        gamma: Ratio of specific heats.

    Returns:
        The conserved state, shape ``(dim + 2,)``.
    """
    velocity = scimba.xp.atleast_1d(velocity)
    energy = pressure / (gamma - 1.0) + 0.5 * rho * scimba.xp.dot(velocity, velocity)
    return scimba.xp.concatenate(
        [scimba.xp.atleast_1d(rho), rho * velocity, scimba.xp.atleast_1d(energy)]
    )


# ── Exact Riemann solver (reference) ────────────────────────────────────────


def euler_exact_riemann(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
    gamma: float = 1.4,
    tol: float = 1e-12,
) -> Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The exact solution of the 1D Riemann problem, sampled at ``x / t``.

    Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed.,
    ch. 4 (Newton on the star pressure, then sampling). ``numpy`` reference.

    Args:
        left: Left primitive state ``(rho, u, p)``.
        right: Right primitive state ``(rho, u, p)``.
        gamma: Ratio of specific heats.
        tol: Relative tolerance of the Newton iteration on ``p*``.

    Returns:
        ``sample(x, t) -> (rho, u, p)``, discontinuity at ``x = 0``.

    Raises:
        ValueError: If the two states generate vacuum.
    """
    rho_l, u_l, p_l = left
    rho_r, u_r, p_r = right
    c_l = np.sqrt(gamma * p_l / rho_l)
    c_r = np.sqrt(gamma * p_r / rho_r)
    g1 = (gamma - 1.0) / (2.0 * gamma)
    g2 = (gamma + 1.0) / (2.0 * gamma)
    g3 = 2.0 * gamma / (gamma - 1.0)
    g4 = 2.0 / (gamma - 1.0)
    g5 = 2.0 / (gamma + 1.0)
    g6 = (gamma - 1.0) / (gamma + 1.0)
    g7 = (gamma - 1.0) / 2.0

    if g4 * (c_l + c_r) <= u_r - u_l:
        raise ValueError("the two states generate vacuum")

    def pressure_function(p, rho_k, p_k, c_k):
        # f_K(p) and its derivative: shock branch above p_K, rarefaction below.
        if p > p_k:
            a_k = g5 / rho_k
            b_k = g6 * p_k
            root = np.sqrt(a_k / (p + b_k))
            return (p - p_k) * root, root * (1.0 - 0.5 * (p - p_k) / (p + b_k))
        ratio = p / p_k
        return g4 * c_k * (ratio**g1 - 1.0), ratio ** (-g2) / (rho_k * c_k)

    # Two-rarefaction guess, positive and usually close.
    p_star = max(
        tol,
        ((c_l + c_r - g7 * (u_r - u_l)) / (c_l / p_l**g1 + c_r / p_r**g1)) ** g3,
    )
    for _ in range(50):
        f_l, df_l = pressure_function(p_star, rho_l, p_l, c_l)
        f_r, df_r = pressure_function(p_star, rho_r, p_r, c_r)
        step = (f_l + f_r + u_r - u_l) / (df_l + df_r)
        p_new = max(tol, p_star - step)
        converged = 2.0 * abs(p_new - p_star) / (p_new + p_star) < tol
        p_star = p_new
        if converged:
            break
    f_l, _ = pressure_function(p_star, rho_l, p_l, c_l)
    f_r, _ = pressure_function(p_star, rho_r, p_r, c_r)
    u_star = 0.5 * (u_l + u_r + f_r - f_l)

    def sample(x, t):
        xi = np.asarray(x, dtype=float) / t
        rho = np.empty_like(xi)
        u = np.empty_like(xi)
        p = np.empty_like(xi)

        # Left of the contact.
        left_side = xi <= u_star
        if p_star > p_l:  # left shock
            s_l = u_l - c_l * np.sqrt(g2 * p_star / p_l + g1)
            pre = left_side & (xi <= s_l)
            post = left_side & (xi > s_l)
            rho[pre], u[pre], p[pre] = rho_l, u_l, p_l
            rho[post] = rho_l * (p_star / p_l + g6) / (g6 * p_star / p_l + 1.0)
            u[post], p[post] = u_star, p_star
        else:  # left rarefaction
            c_star = c_l * (p_star / p_l) ** g1
            head, tail = u_l - c_l, u_star - c_star
            pre = left_side & (xi <= head)
            fan = left_side & (xi > head) & (xi < tail)
            post = left_side & (xi >= tail)
            rho[pre], u[pre], p[pre] = rho_l, u_l, p_l
            c_fan = g5 * (c_l + g7 * (u_l - xi[fan]))
            rho[fan] = rho_l * (c_fan / c_l) ** g4
            u[fan] = g5 * (c_l + g7 * u_l + xi[fan])
            p[fan] = p_l * (c_fan / c_l) ** g3
            rho[post] = rho_l * (p_star / p_l) ** (1.0 / gamma)
            u[post], p[post] = u_star, p_star

        # Right of the contact.
        right_side = ~left_side
        if p_star > p_r:  # right shock
            s_r = u_r + c_r * np.sqrt(g2 * p_star / p_r + g1)
            pre = right_side & (xi >= s_r)
            post = right_side & (xi < s_r)
            rho[pre], u[pre], p[pre] = rho_r, u_r, p_r
            rho[post] = rho_r * (p_star / p_r + g6) / (g6 * p_star / p_r + 1.0)
            u[post], p[post] = u_star, p_star
        else:  # right rarefaction
            c_star = c_r * (p_star / p_r) ** g1
            head, tail = u_r + c_r, u_star + c_star
            pre = right_side & (xi >= head)
            fan = right_side & (xi < head) & (xi > tail)
            post = right_side & (xi <= tail)
            rho[pre], u[pre], p[pre] = rho_r, u_r, p_r
            c_fan = g5 * (c_r - g7 * (u_r - xi[fan]))
            rho[fan] = rho_r * (c_fan / c_r) ** g4
            u[fan] = g5 * (-c_r + g7 * u_r + xi[fan])
            p[fan] = p_r * (c_fan / c_r) ** g3
            rho[post] = rho_r * (p_star / p_r) ** (1.0 / gamma)
            u[post], p[post] = u_star, p_star
        return rho, u, p

    return sample
