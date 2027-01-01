"""Weak form for the ND advection-reaction balance law.

u_t + div(speed * u) = reaction(u), speed constant.
"""

from typing import Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm


class AdvectionReactionWeakForm(AbstractWeakForm):
    r"""``a(u, v)`` for :math:`\partial_t u + a(u, v) = 0`, no ``linear_form``.

    ``a(u, v) = -u speed . grad v - reaction(u, *args) v``; ``reaction`` composes
    ParamFunctions, e.g. ``lambda u: a * u + b * u * u``.

    Args:
        dim: Physical dimension.
        speed: Constant advection speed, a Python float (1D) or a
            ``(dim,)`` array (ND).
        reaction: Optional callable of the trial function ``u`` plus the
            frozen extra ``args``; defaults to ``None`` (pure advection).
        args: Extra fixed arguments forwarded to ``reaction``.
    """

    jacobian_symmetric = False

    def __init__(
        self,
        dim: int,
        speed: float | scimba.xp.ndarray,
        reaction: Callable[..., PARAM_FUNC_TYPE] | None = None,
        args: tuple = (),
    ):
        super().__init__(dim=dim)
        self.speed = speed
        # Leading underscore: get_fields() would register a public callable.
        self._reaction = reaction
        self._args = args

    def bilinear_form(
        self, u: ParamScalarFunction, v: ParamScalarFunction
    ) -> ParamScalarFunction:
        """Advection flux term plus the (sign-flipped) reaction term.

        Args:
            u: the trial function.
            v: the test function.

        Returns:
            The flux term plus the sign-flipped reaction term.
        """
        flux_term = -u * v.gradient("x").dot(self.speed)
        if self._reaction is None:
            return flux_term
        reaction_term = -self._reaction(u, *self._args) * v
        return flux_term + reaction_term

    def linear_form(self, v: ParamScalarFunction) -> ParamScalarFunction:
        """Zero linear form (no source).

        Args:
            v: the test function.

        Returns:
            the zero linear form.
        """
        return v * 0.0


def make_advection_flux_fns(velocity: scimba.xp.ndarray) -> tuple[Callable, Callable]:
    r"""``f(u) . n = (velocity . n) u`` and the Rusanov wave-speed bound.

    The bound is the isotropic ``max_i |velocity_i|``; the 2-argument
    ``flux_fn`` selects the ND branch of ``LocalLaxFriedrichsFlux``.

    Args:
        velocity: Constant advection velocity, shape ``(dim,)``.

    Returns:
        ``(flux_fn, dflux_fn)``, ready for ``LocalLaxFriedrichsFlux``.
    """

    def flux_fn(u: scimba.xp.ndarray, n: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.dot(velocity, n) * u

    def dflux_fn(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.max(scimba.xp.abs(velocity)) * scimba.xp.ones_like(u)

    return flux_fn, dflux_fn
