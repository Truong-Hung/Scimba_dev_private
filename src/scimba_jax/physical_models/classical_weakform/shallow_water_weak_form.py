r"""DG weak forms and numerical fluxes for the shallow water system, 1D and 2D.

``W = (h, q)`` or ``(h, q_x, q_y)``, integrated by parts once per component; the
bathymetry source ``Z(x, *args)`` is the reaction of ``ShallowWaterPDE`` (it
depends on ``h``).
"""

from typing import Callable

import scimba
from scimba_jax.physical_models.classical_weakform.conservative_weak_form import (
    ConservativeWeakForm,
)
from scimba_jax.physical_models.conservative_pde.shallow_water import ShallowWaterPDE

# ── 1D ───────────────────────────────────────────────────────────────────────


def make_shallow_water_flux_fns(gravity: float):
    """1D flux ``(q, q^2/h + g h^2/2)`` and wave-speed bound ``|u| + sqrt(g h)``.

    Args:
        gravity: Gravitational acceleration.

    Returns:
        The ``(flux_fn, wave_speed_fn)`` pair.
    """

    def flux_fn(w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        h, q = w[0], w[1]
        u = q / h
        return scimba.xp.stack([q, q * u + 0.5 * gravity * h * h])

    def wave_speed_fn(w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        h = w[..., 0]
        q = w[..., 1]
        u = q / h
        c = scimba.xp.sqrt(gravity * h)
        speed = scimba.xp.abs(u) + c
        return speed[..., None] * scimba.xp.ones_like(w)

    return flux_fn, wave_speed_fn


class ShallowWaterWeakForm1D(ConservativeWeakForm):
    r"""Volume weak form for ``W_t + F(W)_x = S(W, x)``, ``W = (h, q)``.

    :class:`ConservativeWeakForm` of ``ShallowWaterPDE``.

    Args:
        dim: Physical dimension.
        gravity: Gravitational acceleration.
        bathymetry: The bathymetry ``Z(x, *args)``, or ``None`` for a flat
            bottom.
        args: Extra arguments of ``bathymetry``, as arrays (not in a closure).
    """

    def __init__(
        self,
        dim: int,
        gravity: float,
        bathymetry: Callable[..., scimba.xp.ndarray] | None = None,
        args: tuple = (),
    ):
        super().__init__(ShallowWaterPDE(dim, gravity, bathymetry, args))


# ── 2D ───────────────────────────────────────────────────────────────────────


def make_shallow_water_flux_fns_2d(gravity: float):
    """2D flux ``F(W) . n`` and wave-speed bound ``|Q|/h + sqrt(g h)``.

    ``F = (Q, Q ox Q / h + 1/2 g h^2 Id)``; the 2-argument ``flux_dot_n_fn``
    selects the ND branch of ``LocalLaxFriedrichsFlux``.

    Args:
        gravity: Gravitational acceleration.

    Returns:
        The ``(flux_dot_n_fn, wave_speed_fn)`` pair.
    """

    def flux_dot_n_fn(w: scimba.xp.ndarray, n: scimba.xp.ndarray) -> scimba.xp.ndarray:
        h, qx, qy = w[0], w[1], w[2]
        u, v = qx / h, qy / h
        head = 0.5 * gravity * h * h
        f_x = scimba.xp.stack([qx, qx * u + head, qx * v])
        f_y = scimba.xp.stack([qy, qx * v, qy * v + head])
        return f_x * n[0] + f_y * n[1]

    def wave_speed_fn(w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        h, qx, qy = w[0], w[1], w[2]
        return scimba.xp.sqrt(qx * qx + qy * qy) / h + scimba.xp.sqrt(gravity * h)

    return flux_dot_n_fn, wave_speed_fn


class ShallowWater2DWeakForm(ConservativeWeakForm):
    r"""Volume weak form for the 2D shallow-water system ``W_t + div F(W) = S(W, x)``.

    ``W = (h, Q)``, integrated by parts once per component.
    :class:`ConservativeWeakForm` of ``ShallowWaterPDE``.

    Args:
        dim: Physical dimension.
        gravity: Gravitational acceleration.
        bathymetry: The bathymetry ``Z(x, *args)``, or ``None`` for a flat
            bottom.
        args: Extra arguments of ``bathymetry``, as arrays (not in a closure).
    """

    def __init__(
        self,
        dim: int,
        gravity: float,
        bathymetry: Callable[..., scimba.xp.ndarray] | None = None,
        args: tuple = (),
    ):
        super().__init__(ShallowWaterPDE(dim, gravity, bathymetry, args))
