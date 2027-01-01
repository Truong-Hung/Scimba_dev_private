"""Semi-discrete isentropic Euler equations in conserved variables ``W = (rho, q)``.

Pressure law ``p = rho^gamma``; the residual is the spatial operator ``L(W)`` with
``dt W + L(W) = 0``, for the flux of
:class:`~scimba_jax.physical_models.conservative_pde.euler.IsentropicEulerPDE`.
"""

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import NDARRAYS_FUNC_TYPE
from scimba_jax.physical_models.conservative_pde.euler import IsentropicEulerPDE
from scimba_jax.physical_models.temporal_pde.conservation_law import (
    SteadyConservationLawResidual,
    add_dirichlet_and_initial_conditions,
)


class SteadyIsentropicEulerResidual(SteadyConservationLawResidual):
    """Semi-discrete interior residual for isentropic Euler in conserved variables.

    ``L(W) = (∂q/∂x, ∂(q²/ρ + ρ^γ)/∂x) = -∂_t W``.

    Args:
        domain: the spatial domain.
        time_domain: the time interval (t_min, t_max).
        gamma: the adiabatic exponent γ > 1. Default: 1.4 (air).
        f_rhs: optional source term (callable or None).
        model_type: model type string; default "x" for semi-discrete.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        gamma: float = 1.4,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(
            domain, time_domain, IsentropicEulerPDE(gamma), 2, model_type, f_rhs
        )


class SteadyIsentropicEuler(AbstractPhysicalModel):
    """Semi-discrete model for isentropic Euler in conserved variables (ρ, q).

    Args:
        main_domain: the spatial domain.
        time_domain: the time interval (t_min, t_max).
        gamma: the adiabatic exponent γ > 1. Default: 1.4 (air).
        f_rhs: optional interior source term.
        bc: ``"weak"`` (default) or ``"strong"`` boundary conditions.
        f_bc_rhs: optional Dirichlet boundary target (used only when bc="weak").
        model_type: model type string; default "x" for semi-discrete.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        gamma: float = 1.4,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyIsentropicEulerResidual(
                main_domain, time_domain, gamma, f_rhs=f_rhs, model_type=model_type
            ),
        }
        add_dirichlet_and_initial_conditions(
            self, 2, bc, f_bc_rhs, None, None, model_type
        )
