"""A module for representing equations like u = f."""

from typing import Callable

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)


class IdentityResidual(InteriorResidual):
    """An interior residual whose residual is the trial function itself.

    Args:
        domain: Interior volumetric domain, or ``None``.
        size: Number of solution components.
        model_type: The variable layout string.
        f_rhs: The right-hand side the trial function is fitted to.
        time_domain: The time domain, or ``None`` for a steady problem.
        rhs_shift: See :class:`PhysicalResidual`: fit ``f_rhs o phi`` with a
            non-local ``phi``.
    """

    def __init__(
        self,
        domain: VolumetricDomain | None,
        size: int,
        model_type: str,
        f_rhs: NDARRAYS_FUNC_TYPE,
        time_domain: tuple[float, float] | None = None,
        rhs_shift: Callable | None = None,
    ):
        super().__init__(domain, size, model_type, f_rhs, time_domain, rhs_shift)

    def construct_residual(self, *rho: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the trial function(s), concatenated into one residual.

        Args:
            *rho: The trial function(s) to concatenate.

        Returns:
            The trial function(s) concatenated into a single residual.
        """
        return ParamVecFunction.cat(rho)


class FunctionApproximator(AbstractPhysicalModel):
    """A physical model whose interior residual is ``u = f`` (u fits f).

    Args:
        main_domain: Interior volumetric domain, or ``None``.
        size: Number of solution components.
        model_type: The variable layout string.
        f_rhs: The right-hand side the trial function is fitted to.
        time_domain: The time domain, or ``None`` for a steady problem.
        rhs_shift: ``(*batch) -> batch``, a map applied to the batch of
            collocation points before ``f_rhs`` is evaluated: the fit is then
            to ``f_rhs o phi``, ``phi`` as non-local as it likes (a particle
            push). See :class:`PhysicalResidual`.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain | None,
        size: int,
        model_type: str,
        f_rhs: NDARRAYS_FUNC_TYPE,
        time_domain: tuple[float, float] | None = None,
        rhs_shift: Callable | None = None,
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        label = "interior" if self.main_domain is None else self.main_domain.get_label()
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            label: IdentityResidual(
                domain=main_domain,
                size=size,
                model_type=model_type,
                f_rhs=f_rhs,
                time_domain=time_domain,
                rhs_shift=rhs_shift,
            ),
        }
