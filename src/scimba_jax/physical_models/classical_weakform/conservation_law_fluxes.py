"""Flux functions for the canonical 1D scalar conservation laws.

Plain elementwise arithmetic: each works on an array and on a ParamFunction.
"""

from typing import Callable

import scimba


def burgers_flux(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """f(u) = u^2/2, the Burgers flux, elementwise.

    Args:
        u: Scalar conservation-law state, evaluated elementwise.

    Returns:
        The Burgers flux ``f(u) = u^2/2``, evaluated elementwise.
    """
    return 0.5 * (u * u)


def dburgers_flux(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """f'(u) = u, the Burgers characteristic speed (Rusanov wave bound).

    Args:
        u: Scalar conservation-law state, evaluated elementwise.

    Returns:
        The Burgers flux derivative ``f'(u) = u``, evaluated elementwise.
    """
    return u


def make_linear_advection_flux_fns(speed: float) -> tuple[Callable, Callable]:
    """Constant-speed 1D linear-advection flux pair for ``LocalLaxFriedrichsFlux``.

    ``f(u) = speed * u``, ``f'(u) = speed``: the Rusanov flux is then exact upwind.

    Args:
        speed: Constant advection speed ``a``.

    Returns:
        ``(flux_fn, dflux_fn)``, each ``u -> ...`` elementwise.
    """

    def flux_fn(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return speed * u

    def dflux_fn(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return speed * scimba.xp.ones_like(u)

    return flux_fn, dflux_fn
