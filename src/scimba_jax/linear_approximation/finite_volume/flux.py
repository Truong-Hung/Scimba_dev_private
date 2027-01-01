"""Numerical fluxes for cell-centred finite-volume schemes."""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class FVFaceContext(ScimbaPytree):
    """Pointwise physical data made available to a finite-volume flux.

    ``normal`` is outward from the left (interior) cell; the distances are
    normal centre-to-face distances.

    Args:
        point: The face point.
        normal: The outward unit normal from the left cell.
        center_left: The left cell centre.
        distance_left: The left centre-to-face distance.
        center_right: The right cell centre, or None on a boundary face.
        distance_right: The right centre-to-face distance.
        diffusion_left: The diffusion coefficient on the left state.
        diffusion_right: The diffusion coefficient on the right state.
        physical_flux_left: The evaluated physical flux on the left state.
        physical_flux_right: The evaluated physical flux on the right state.
        time: The time, or None for a steady scheme.
        mu: The transport velocity, or None.
        normal_flux_left: ``F(u_left) . n``, set when the PDE overrides
            ``normal_flux`` (the flux tensors stay set as well).
        normal_flux_right: ``F(u_right) . n``, set as ``normal_flux_left``.
    """

    def __init__(
        self,
        point: scimba.xp.ndarray,
        normal: scimba.xp.ndarray,
        center_left: scimba.xp.ndarray,
        distance_left: scimba.xp.ndarray,
        center_right: scimba.xp.ndarray | None = None,
        distance_right: scimba.xp.ndarray | None = None,
        diffusion_left: scimba.xp.ndarray | None = None,
        diffusion_right: scimba.xp.ndarray | None = None,
        physical_flux_left: scimba.xp.ndarray | None = None,
        physical_flux_right: scimba.xp.ndarray | None = None,
        time: scimba.xp.ndarray | None = None,
        mu: scimba.xp.ndarray | None = None,
        normal_flux_left: scimba.xp.ndarray | None = None,
        normal_flux_right: scimba.xp.ndarray | None = None,
    ):
        self.normal_flux_left = normal_flux_left
        self.normal_flux_right = normal_flux_right
        self.point = point
        self.normal = normal
        self.center_left = center_left
        self.center_right = center_right
        self.distance_left = distance_left
        self.distance_right = distance_right
        self.diffusion_left = diffusion_left
        self.diffusion_right = diffusion_right
        self.physical_flux_left = physical_flux_left
        self.physical_flux_right = physical_flux_right
        self.time = time
        self.mu = mu


class AbstractFVFlux(ScimbaPytree):
    """A pointwise numerical normal flux.

    The scheme adds the integrated density to the left cell and its opposite
    to the right cell.
    """

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Return the first-order flux density leaving the left cell.

        Args:
            model: The physical model.
            u_left: The left cell state.
            u_right: The right cell state.
            context: The face context.

        Returns:
            The first-order flux density leaving the left cell.
        """
        return scimba.xp.zeros_like(u_left)

    def second_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Return the second-order flux density leaving the left cell.

        Args:
            model: The physical model.
            u_left: The left cell state.
            u_right: The right cell state.
            context: The face context.

        Returns:
            The second-order flux density leaving the left cell.
        """
        return scimba.xp.zeros_like(u_left)

    def boundary_first_order(
        self,
        model: Any,
        u_inside: scimba.xp.ndarray,
        boundary_condition: Any,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Return the first-order boundary flux density.

        Args:
            model: The physical model.
            u_inside: The interior cell state.
            boundary_condition: The boundary condition.
            context: The face context.

        Returns:
            The first-order boundary flux density.
        """
        return scimba.xp.zeros_like(u_inside)

    def boundary_second_order(
        self,
        model: Any,
        u_inside: scimba.xp.ndarray,
        boundary_condition: Any,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Return the second-order boundary flux density.

        Args:
            model: The physical model.
            u_inside: The interior cell state.
            boundary_condition: The boundary condition.
            context: The face context.

        Returns:
            The second-order boundary flux density.
        """
        return scimba.xp.zeros_like(u_inside)


class GodunovFlux(AbstractFVFlux):
    """Generic Godunov-type flux delegated to a Riemann flux callable.

    ``riemann_flux(model, u_left, u_right, context)`` returns the normal flux
    leaving the left state (exact or approximate Riemann solver).

    Args:
        riemann_flux: Exact or approximate Riemann flux callable.
        boundary_state: Optional ``(u_inside, condition, context) -> u_ext``
            constructor; without it, the Dirichlet value is the exterior state.
    """

    def __init__(self, riemann_flux: Callable, boundary_state: Callable | None = None):
        self.riemann_flux = riemann_flux
        self.boundary_state = boundary_state

    def first_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Evaluate the supplied Riemann flux.

        Args:
            model: The physical model.
            u_left: The left cell state.
            u_right: The right cell state.
            context: The face context.

        Returns:
            The flux density leaving the left cell.
        """
        return self.riemann_flux(model, u_left, u_right, context)

    def boundary_first_order(
        self,
        model: Any,
        u_inside: scimba.xp.ndarray,
        boundary_condition: Any,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Use a supplied exterior state, or the Dirichlet state by default.

        Args:
            model: The physical model.
            u_inside: The interior cell state.
            boundary_condition: The boundary condition.
            context: The face context.

        Returns:
            The boundary flux density.

        Raises:
            NotImplementedError: If no exterior-state constructor was supplied
                and the boundary condition is not a Dirichlet.
        """
        if self.boundary_state is not None:
            exterior = self.boundary_state(u_inside, boundary_condition, context)
        elif isinstance(boundary_condition, Dirichlet):
            exterior = boundary_condition.value(context.point)
        else:
            raise NotImplementedError(
                "GodunovFlux needs boundary_state for a non-Dirichlet boundary"
            )
        return self.first_order(model, u_inside, exterior, context)


def _normal_diffusivity(
    diffusion: scimba.xp.ndarray | None, normal: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Return ``n.T A n`` for scalar or componentwise diffusion data."""
    if diffusion is None:
        return scimba.xp.asarray(1.0, dtype=normal.dtype)
    diffusion = scimba.xp.asarray(diffusion)
    if diffusion.ndim == 0:
        return diffusion
    if diffusion.ndim == 1:
        return scimba.xp.sum(diffusion * normal * normal)
    if diffusion.ndim == 2:
        return normal @ diffusion @ normal
    if diffusion.ndim == 3:
        return scimba.xp.einsum("i,vij,j->v", normal, diffusion, normal)
    raise ValueError(
        "TPFADiffusionFlux supports scalar, spatial-tensor, or per-component "
        "diffusion coefficients, not a coupled component diffusion tensor"
    )


class TPFADiffusionFlux(AbstractFVFlux):
    """Two-point flux approximation for ``-div(A grad(u))``.

    Consistent on (``A``-)orthogonal meshes. ``A`` is a scalar, a spatial
    diagonal or tensor, or ``(n_variables, dim, dim)`` for uncoupled components.
    """

    def second_order(
        self,
        model: Any,
        u_left: scimba.xp.ndarray,
        u_right: scimba.xp.ndarray,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Harmonic two-point flux density leaving the left cell.

        Args:
            model: The physical model.
            u_left: The left cell state.
            u_right: The right cell state.
            context: The face context.

        Returns:
            The two-point flux density leaving the left cell.
        """
        a_left = _normal_diffusivity(context.diffusion_left, context.normal)
        a_right = _normal_diffusivity(context.diffusion_right, context.normal)
        resistance = context.distance_left / a_left + context.distance_right / a_right
        return (u_left - u_right) / resistance

    def boundary_second_order(
        self,
        model: Any,
        u_inside: scimba.xp.ndarray,
        boundary_condition: Any,
        context: FVFaceContext,
    ) -> scimba.xp.ndarray:
        """Dirichlet, Neumann and Robin physical boundary fluxes.

        Args:
            model: The physical model.
            u_inside: The interior cell state.
            boundary_condition: The boundary condition.
            context: The face context.

        Returns:
            The boundary flux density.

        Raises:
            NotImplementedError: If the boundary condition is not a Dirichlet,
                Neumann, or Robin.
        """
        if isinstance(boundary_condition, Dirichlet):
            a_inside = _normal_diffusivity(context.diffusion_left, context.normal)
            return (
                a_inside
                * (u_inside - boundary_condition.value(context.point))
                / (context.distance_left)
            )
        if isinstance(boundary_condition, Neumann):
            # The condition gives A grad(u).n; the outward flux is its opposite.
            return -boundary_condition.value(context.point)
        if isinstance(boundary_condition, Robin):
            # alpha A grad(u).n + beta u = g: the outward flux -A grad(u).n
            # is (beta u - g) / alpha.
            alpha, beta = boundary_condition.alpha, boundary_condition.beta
            alpha = alpha(context.point) if callable(alpha) else alpha
            beta = beta(context.point) if callable(beta) else beta
            return (beta * u_inside - boundary_condition.value(context.point)) / alpha
        raise NotImplementedError(
            f"TPFADiffusionFlux does not support {type(boundary_condition).__name__}"
        )
