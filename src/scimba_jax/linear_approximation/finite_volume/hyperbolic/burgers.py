"""Burgers-specific exact Godunov flux."""

from __future__ import annotations

import scimba
from scimba_jax.linear_approximation.finite_volume.flux import GodunovFlux


def _burgers_godunov_x(
    u_left: scimba.xp.ndarray, u_right: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Exact entropy flux for ``f(u)=u²/2`` in the positive x direction."""
    left = u_left[0]
    right = u_right[0]
    f_left = 0.5 * left**2
    f_right = 0.5 * right**2
    rarefaction = scimba.xp.where(
        left >= 0.0, f_left, scimba.xp.where(right <= 0.0, f_right, 0.0)
    )
    shock = scimba.xp.where(0.5 * (left + right) >= 0.0, f_left, f_right)
    return scimba.xp.atleast_1d(scimba.xp.where(left <= right, rarefaction, shock))


class BurgersGodunovFlux(GodunovFlux):
    """Exact scalar Burgers Riemann solver, including face orientation."""

    def __init__(self):
        super().__init__(self._riemann_flux)

    @staticmethod
    def _riemann_flux(_model, u_left, u_right, context):
        sign = context.normal[0]
        a = scimba.xp.where(sign > 0.0, u_left, u_right)
        b = scimba.xp.where(sign > 0.0, u_right, u_left)
        return sign * _burgers_godunov_x(a, b)
