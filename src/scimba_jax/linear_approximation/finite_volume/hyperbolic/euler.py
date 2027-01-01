r"""Euler Riemann solvers in any dimension, written in the frame of the normal.

``u_n = v . n`` plays the 1D velocity and the tangential velocity rides with
the contact, so the 1D solver is the n-D one with ``n = (1,)``. States are
``(rho, rho v, E)``.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.finite_volume.hyperbolic.flux import (
    _ApproximateRiemannFlux,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_primitives,
)


def euler_wave_speed(gamma: float) -> Callable:
    """Rusanov bound ``|v . n| + c`` for the generic :class:`RusanovFlux`.

    Args:
        gamma: Ratio of specific heats.

    Returns:
        ``wave_speed(model, w, context)``.
    """

    def wave_speed(
        _model: Any, w: scimba.xp.ndarray, context: Any
    ) -> scimba.xp.ndarray:
        _, velocity, _, sound_speed = euler_primitives(w, gamma)
        return scimba.xp.abs(scimba.xp.dot(velocity, context.normal)) + sound_speed

    return wave_speed


def euler_hll_wave_speeds(gamma: float) -> Callable:
    """Davis bounds ``S_L = min(u_nL - c_L, u_nR - c_R)``, ``S_R = max(...)``.

    Args:
        gamma: Ratio of specific heats.

    Returns:
        ``wave_speeds(model, w_left, w_right, context) -> (S_L, S_R)``.
    """

    def wave_speeds(
        _model: Any, w_left: scimba.xp.ndarray, w_right: scimba.xp.ndarray, context: Any
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        _, v_l, _, c_l = euler_primitives(w_left, gamma)
        _, v_r, _, c_r = euler_primitives(w_right, gamma)
        u_l = scimba.xp.dot(v_l, context.normal)
        u_r = scimba.xp.dot(v_r, context.normal)
        return scimba.xp.minimum(u_l - c_l, u_r - c_r), scimba.xp.maximum(
            u_l + c_l, u_r + c_r
        )

    return wave_speeds


def _side_scalars(w: Any, normal: list, gamma: float) -> tuple:
    """Scalar primitives of one state: ``rho, v_i, p, c, v.n`` (static dimension)."""
    xp = scimba.xp
    dim = len(normal)
    rho = w[0]
    vel = [w[1 + i] / rho for i in range(dim)]
    kinetic = w[1] * vel[0]
    u_n = vel[0] * normal[0]
    for i in range(1, dim):
        kinetic = kinetic + w[1 + i] * vel[i]
        u_n = u_n + vel[i] * normal[i]
    pressure = (gamma - 1.0) * (w[-1] - 0.5 * kinetic)
    return rho, vel, pressure, xp.sqrt(gamma * pressure / rho), u_n


def _normal_flux_scalars(w: Any, rho: Any, vel: list, p: Any, u_n: Any, normal: list):
    """The Euler normal flux of one state from its scalars, as a list."""
    out = [rho * u_n]
    out += [rho * vel[i] * u_n + p * normal[i] for i in range(len(normal))]
    out.append(u_n * (w[-1] + p))
    return out


class EulerHLLFlux(_ApproximateRiemannFlux):
    r"""HLL two-wave solver for Euler with Davis bounds, on scalars.

    Same flux as ``HLLFlux(euler_hll_wave_speeds(gamma))``; the primitives are
    computed once per side and shared by the wave speeds and the normal fluxes,
    the branch is three scalar coefficients and the state is combined once.

    Args:
        gamma: Ratio of specific heats.
    """

    def __init__(self, gamma: float = 1.4):
        self.gamma = gamma

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: Any,
    ) -> scimba.xp.ndarray:
        """The HLL normal flux leaving the left cell.

        Args:
            model: The physical model.
            u_left: The left conserved state.
            u_right: The right conserved state.
            context: The FV face context (normal).

        Returns:
            The numerical flux, shape ``(dim + 2,)``.
        """
        xp = scimba.xp
        dim = u_left.shape[0] - 2
        normal = [context.normal[i] for i in range(dim)]
        rho_l, v_l, p_l, c_l, un_l = _side_scalars(u_left, normal, self.gamma)
        rho_r, v_r, p_r, c_r, un_r = _side_scalars(u_right, normal, self.gamma)
        s_l = xp.minimum(un_l - c_l, un_r - c_r)
        s_r = xp.maximum(un_l + c_l, un_r + c_r)
        f_l = _normal_flux_scalars(u_left, rho_l, v_l, p_l, un_l, normal)
        f_r = _normal_flux_scalars(u_right, rho_r, v_r, p_r, un_r, normal)
        # F = a F_L - b F_R + c (U_R - U_L): (1, 0, 0) if S_L >= 0, (0, -1, 0)
        # if S_R <= 0, else the HLL coefficients (safe denominator).
        left, right = s_l >= 0.0, s_r <= 0.0
        inv = 1.0 / xp.where(left | right, 1.0, s_r - s_l)
        a = xp.where(left, 1.0, xp.where(right, 0.0, s_r * inv))
        b = xp.where(left, 0.0, xp.where(right, -1.0, s_l * inv))
        c = xp.where(left | right, 0.0, s_l * s_r * inv)
        return xp.stack(
            [
                a * f_l[k] - b * f_r[k] + c * (u_right[k] - u_left[k])
                for k in range(dim + 2)
            ]
        )


class EulerRusanovFlux(_ApproximateRiemannFlux):
    r"""Rusanov (local Lax--Friedrichs) solver for Euler, on scalars.

    Same flux as ``RusanovFlux(euler_wave_speed(gamma))`` with the primitives
    computed once per side.

    Args:
        gamma: Ratio of specific heats.
    """

    def __init__(self, gamma: float = 1.4):
        self.gamma = gamma

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: Any,
    ) -> scimba.xp.ndarray:
        """The Rusanov normal flux leaving the left cell.

        Args:
            model: The physical model.
            u_left: The left conserved state.
            u_right: The right conserved state.
            context: The FV face context (normal).

        Returns:
            The numerical flux, shape ``(dim + 2,)``.
        """
        xp = scimba.xp
        dim = u_left.shape[0] - 2
        normal = [context.normal[i] for i in range(dim)]
        rho_l, v_l, p_l, c_l, un_l = _side_scalars(u_left, normal, self.gamma)
        rho_r, v_r, p_r, c_r, un_r = _side_scalars(u_right, normal, self.gamma)
        alpha = xp.maximum(xp.abs(un_l) + c_l, xp.abs(un_r) + c_r)
        f_l = _normal_flux_scalars(u_left, rho_l, v_l, p_l, un_l, normal)
        f_r = _normal_flux_scalars(u_right, rho_r, v_r, p_r, un_r, normal)
        return xp.stack(
            [
                0.5 * (f_l[k] + f_r[k]) - 0.5 * alpha * (u_right[k] - u_left[k])
                for k in range(dim + 2)
            ]
        )


class EulerHLLCFlux(_ApproximateRiemannFlux):
    r"""HLLC three-wave solver for Euler in ``n`` dimensions (Toro, sec. 10.4-10.6).

    Davis bounds ``S_L, S_R``; the normal velocity jumps to ``S*`` in the star
    states, the tangential part is carried unchanged.

    Args:
        gamma: Ratio of specific heats.
    """

    def __init__(self, gamma: float = 1.4):
        self.gamma = gamma

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: Any,
    ) -> scimba.xp.ndarray:
        """The HLLC normal flux leaving the left cell.

        Args:
            model: The physical model.
            u_left: The left conserved state.
            u_right: The right conserved state.
            context: The FV face context (normal and physical fluxes).

        Returns:
            The numerical flux, shape ``(dim + 2,)``.
        """
        xp = scimba.xp
        gamma = self.gamma
        dim = u_left.shape[0] - 2
        normal = [context.normal[i] for i in range(dim)]

        rho_l, v_l, p_l, c_l, un_l = _side_scalars(u_left, normal, gamma)
        rho_r, v_r, p_r, c_r, un_r = _side_scalars(u_right, normal, gamma)
        s_l = xp.minimum(un_l - c_l, un_r - c_r)
        s_r = xp.maximum(un_l + c_l, un_r + c_r)
        m_l = rho_l * (s_l - un_l)
        m_r = rho_r * (s_r - un_r)
        s_star = (p_r - p_l + un_l * m_l - un_r * m_r) / (m_l - m_r)

        # One side decides the face: the left one if S_L >= 0 or S* >= 0. The
        # flux is F_k + w (U*_k - U_k) with w = S_k in the star region of side
        # k and 0 where the side is supersonic: the scalars of the chosen side
        # are selected once, the vectors are built once.
        left = (s_l >= 0.0) | (s_star >= 0.0)
        weight = xp.where(left, xp.where(s_l >= 0.0, 0.0, s_l), xp.maximum(s_r, 0.0))
        rho = xp.where(left, rho_l, rho_r)
        pressure = xp.where(left, p_l, p_r)
        u_n = xp.where(left, un_l, un_r)
        s_k = xp.where(left, s_l, s_r)
        m_k = xp.where(left, m_l, m_r)
        energy = xp.where(left, u_left[-1], u_right[-1])
        vel = [xp.where(left, v_l[i], v_r[i]) for i in range(dim)]
        # Safe denominator where the weight vanishes (the star state is unused).
        gap = xp.where(weight == 0.0, 1.0, s_k - s_star)
        factor = m_k / gap
        jump = s_star - u_n
        star = [factor]
        star += [factor * (vel[i] + jump * normal[i]) for i in range(dim)]
        star.append(factor * (energy / rho + jump * (s_star + pressure / m_k)))
        # Normal flux of the chosen side from the same scalars, then one stack.
        # The state is selected component by component (scalar selects).
        momentum = [rho * vel[i] for i in range(dim)]
        out = [rho * u_n + weight * (star[0] - rho)]
        for i in range(dim):
            state_i = xp.where(left, u_left[1 + i], u_right[1 + i])
            out.append(
                momentum[i] * u_n
                + pressure * normal[i]
                + weight * (star[1 + i] - state_i)
            )
        out.append(u_n * (energy + pressure) + weight * (star[-1] - energy))
        return xp.stack(out)


class EulerRoeFlux(_ApproximateRiemannFlux):
    r"""Roe's linearised solver for Euler in ``n`` dimensions (Toro, sec. 11.2-11.3).

    ``F = 1/2 (F_L + F_R) . n - 1/2 sum_k |lambda_k| alpha_k r_k``, with Harten's
    entropy fix on the two acoustic waves.

    Args:
        gamma: Ratio of specific heats.
        entropy_fix: Width of Harten's fix, as a fraction of ``c~``.
    """

    def __init__(self, gamma: float = 1.4, entropy_fix: float = 0.1):
        self.gamma = gamma
        self.entropy_fix = entropy_fix

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: Any,
    ) -> scimba.xp.ndarray:
        """The Roe normal flux leaving the left cell.

        Args:
            model: The physical model.
            u_left: The left conserved state.
            u_right: The right conserved state.
            context: The FV face context (normal and physical fluxes).

        Returns:
            The numerical flux, shape ``(dim + 2,)``.
        """
        xp = scimba.xp
        gamma = self.gamma
        dim = u_left.shape[0] - 2
        normal = [context.normal[i] for i in range(dim)]
        rho_l, v_l, p_l, c_l, un_l = _side_scalars(u_left, normal, gamma)
        rho_r, v_r, p_r, c_r, un_r = _side_scalars(u_right, normal, gamma)
        f_l = _normal_flux_scalars(u_left, rho_l, v_l, p_l, un_l, normal)
        f_r = _normal_flux_scalars(u_right, rho_r, v_r, p_r, un_r, normal)
        h_l = (u_left[-1] + p_l) / rho_l
        h_r = (u_right[-1] + p_r) / rho_r

        # Roe averages.
        sqrt_l, sqrt_r = xp.sqrt(rho_l), xp.sqrt(rho_r)
        weight = 1.0 / (sqrt_l + sqrt_r)
        rho = sqrt_l * sqrt_r
        v = [(sqrt_l * v_l[i] + sqrt_r * v_r[i]) * weight for i in range(dim)]
        h = (sqrt_l * h_l + sqrt_r * h_r) * weight
        u_n = v[0] * normal[0]
        v2 = v[0] * v[0]
        for i in range(1, dim):
            u_n = u_n + v[i] * normal[i]
            v2 = v2 + v[i] * v[i]
        kinetic = 0.5 * v2
        c = xp.sqrt((gamma - 1.0) * (h - kinetic))

        # Wave strengths from the primitive jumps.
        d_rho = rho_r - rho_l
        d_p = p_r - p_l
        d_v = [v_r[i] - v_l[i] for i in range(dim)]
        d_un = d_v[0] * normal[0]
        v_dv = v[0] * d_v[0]
        for i in range(1, dim):
            d_un = d_un + d_v[i] * normal[i]
            v_dv = v_dv + v[i] * d_v[i]
        inv_c2 = 1.0 / (c * c)
        rho_c_dun = rho * c * d_un
        alpha_minus = (d_p - rho_c_dun) * (0.5 * inv_c2)
        alpha_plus = (d_p + rho_c_dun) * (0.5 * inv_c2)
        alpha_entropy = d_rho - d_p * inv_c2

        delta = self.entropy_fix * c
        inv_2delta = 1.0 / (2.0 * delta)

        def fixed_abs(lam):
            return xp.where(
                xp.abs(lam) < delta,
                (lam * lam + delta * delta) * inv_2delta,
                xp.abs(lam),
            )

        w_minus = fixed_abs(u_n - c) * alpha_minus
        w_plus = fixed_abs(u_n + c) * alpha_plus
        w_entropy = xp.abs(u_n) * alpha_entropy
        w_shear = xp.abs(u_n) * rho
        # The shear waves (all at u_n) carry (0, rho d_vt, rho v . d_vt) with
        # d_vt = d_v - d_un n.
        out = [0.5 * (f_l[0] + f_r[0]) - 0.5 * (w_minus + w_entropy + w_plus)]
        for i in range(dim):
            d_vt = d_v[i] - d_un * normal[i]
            diss = (
                w_minus * (v[i] - c * normal[i])
                + w_entropy * v[i]
                + w_shear * d_vt
                + w_plus * (v[i] + c * normal[i])
            )
            out.append(0.5 * (f_l[1 + i] + f_r[1 + i]) - 0.5 * diss)
        diss = (
            w_minus * (h - u_n * c)
            + w_entropy * kinetic
            + w_shear * (v_dv - d_un * u_n)
            + w_plus * (h + u_n * c)
        )
        out.append(0.5 * (f_l[-1] + f_r[-1]) - 0.5 * diss)
        return xp.stack(out)
