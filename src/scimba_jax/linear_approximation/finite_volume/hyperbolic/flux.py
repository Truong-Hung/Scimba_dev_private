"""Generic approximate Riemann fluxes for conservative finite volumes."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.linear_approximation.finite_volume.flux import (
    AbstractFVFlux,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    rusanov_flux,
    two_wave_flux,
)
from scimba_jax.physical_models.abstract_conservative_pde import normal_component
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Wall


def _normal_physical_flux(
    physical_flux: Any, normal: scimba.xp.ndarray, state: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Contract a physical flux with the face normal."""
    if physical_flux is None:
        raise ValueError(
            "A hyperbolic numerical flux requires construct_F to return the "
            "physical conservative flux"
        )
    return normal_component(physical_flux, normal, state)


def _side_flux(
    normal_flux: Any, physical_flux: Any, normal: Any, state: Any
) -> scimba.xp.ndarray:
    """``F . n`` of one side: the PDE's ``normal_flux`` if given, else the tensor."""
    if normal_flux is not None:
        return normal_flux
    return _normal_physical_flux(physical_flux, normal, state)


class _ApproximateRiemannFlux(AbstractFVFlux):
    """Shared boundary and physical-flux mechanics for two-wave solvers."""

    def _physical_fluxes(
        self, u_left: scimba.xp.ndarray, u_right: scimba.xp.ndarray, context: Any
    ) -> tuple:
        return (
            _side_flux(
                context.normal_flux_left,
                context.physical_flux_left,
                context.normal,
                u_left,
            ),
            _side_flux(
                context.normal_flux_right,
                context.physical_flux_right,
                context.normal,
                u_right,
            ),
        )

    def boundary_first_order(
        self,
        model: Any,
        u_inside: scimba.xp.ndarray,
        boundary_condition: Any,
        context: Any,
    ) -> scimba.xp.ndarray:
        """Use the ghost state prepared by the FV assembly (Dirichlet or Wall).

        Args:
            model: The physical model.
            u_inside: The interior state.
            boundary_condition: The Dirichlet boundary condition.
            context: The FV face context.

        Returns:
            The boundary flux.

        Raises:
            NotImplementedError: If the boundary condition is neither a
                Dirichlet nor a Wall.
            ValueError: If the FV boundary context did not provide the
                exterior physical flux.
        """
        if context.physical_flux_right is None and context.normal_flux_right is None:
            raise ValueError(
                "the FV boundary context did not provide the exterior "
                "physical flux of the ghost state"
            )
        if isinstance(boundary_condition, Dirichlet):
            exterior = boundary_condition.value(context.point)
        elif isinstance(boundary_condition, Wall):
            exterior = model.conservative_pde.reflect(u_inside, context.normal)
        else:
            raise NotImplementedError(
                f"{type(self).__name__} needs a Dirichlet or Wall ghost state; "
                "override boundary_first_order for another boundary condition"
            )
        return self.first_order(model, u_inside, exterior, context)


class RusanovFlux(_ApproximateRiemannFlux):
    r"""Generic local Lax--Friedrichs/Rusanov flux.

    ``wave_speed(model, state, context)`` supplies a spectral-radius bound.

    Args:
        wave_speed: A callable returning a spectral-radius bound.
    """

    def __init__(self, wave_speed: Any):
        self.wave_speed = wave_speed

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: Any,
    ) -> scimba.xp.ndarray:
        """Return ``{F.n} - alpha/2 * (u_right - u_left)``.

        Args:
            model: The physical model.
            u_left: The left state.
            u_right: The right state.
            context: The FV face context.

        Returns:
            The Lax--Friedrichs numerical flux.
        """
        f_left, f_right = self._physical_fluxes(u_left, u_right, context)
        alpha = scimba.xp.maximum(
            scimba.xp.max(scimba.xp.abs(self.wave_speed(model, u_left, context))),
            scimba.xp.max(scimba.xp.abs(self.wave_speed(model, u_right, context))),
        )
        return rusanov_flux(f_left, f_right, u_left, u_right, alpha)


class HLLFlux(_ApproximateRiemannFlux):
    r"""Generic Harten--Lax--van Leer two-wave flux.

    ``wave_speeds(model, u_left, u_right, context)`` returns scalar bounds
    ``(S_L, S_R)`` on the eigenvalues of ``d(F.n)/du``.

    Args:
        wave_speeds: A callable returning the lower and upper wave speeds.
    """

    def __init__(self, wave_speeds: Any):
        self.wave_speeds = wave_speeds

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: Any,
    ) -> scimba.xp.ndarray:
        """Return the HLL numerical flux with safe sonic branching.

        Args:
            model: The physical model.
            u_left: The left state.
            u_right: The right state.
            context: The FV face context.

        Returns:
            The HLL numerical flux.
        """
        f_left, f_right = self._physical_fluxes(u_left, u_right, context)
        s_left, s_right = self.wave_speeds(model, u_left, u_right, context)
        return two_wave_flux(f_left, f_right, u_left, u_right, s_left, s_right)


class UpwindFlux(_ApproximateRiemannFlux):
    """Generic upwind flux for a prescribed linear transport velocity.

    ``normal_speed(model, context)`` returns ``b(x).n``; the physical flux
    comes from ``construct_F``.

    Args:
        normal_speed: A callable returning the normal transport velocity.
    """

    def __init__(self, normal_speed: Any):
        self.normal_speed = normal_speed

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: Any,
    ) -> scimba.xp.ndarray:
        """Select ``F(u_left).n`` on outflow and ``F(u_right).n`` on inflow.

        Args:
            model: The physical model.
            u_left: The left state.
            u_right: The right state.
            context: The FV face context.

        Returns:
            The upwind numerical flux.
        """
        f_left, f_right = self._physical_fluxes(u_left, u_right, context)
        return scimba.xp.where(
            self.normal_speed(model, context) >= 0.0, f_left, f_right
        )
