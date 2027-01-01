"""Temporal PDE model: linearized Euler equations in 1D.

A conservation law with the flux ``F(W) = (q, rho)`` of
:class:`~scimba_jax.physical_models.conservative_pde.euler.LinearizedEulerPDE`.
"""

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import NDARRAYS_FUNC_TYPE
from scimba_jax.physical_models.conservative_pde.euler import LinearizedEulerPDE
from scimba_jax.physical_models.temporal_pde.conservation_law import (
    ConservationLawResidual,
    SteadyConservationLawResidual,
    add_dirichlet_and_initial_conditions,
)


class SteadyLinearizedEulerResidual(SteadyConservationLawResidual):
    """Semi-discrete linearized Euler interior residual in 1D.

    For ``W = (ρ, q)``, returns ``L(W) = (∂_x q, ∂_x ρ)``.

    Args:
        domain: the spatial domain.
        time_domain: the time interval (t_min, t_max).
        f_rhs: optional source term (callable or None).
        model_type: model type string; default "x" for space-dependent setting.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(
            domain, time_domain, LinearizedEulerPDE(), 2, model_type, f_rhs
        )


class SteadyLinearizedEuler(AbstractPhysicalModel):
    """Semi-discrete linearized Euler model in 1D.

    Network output ``W = (ρ, q)``; the time derivative is left to the time scheme.

    Args:
        main_domain: the spatial domain.
        time_domain: the time interval (t_min, t_max).
        f_rhs: optional source term (callable or None).
        bc: boundary condition type, "weak" or "strong". Default "weak".
        f_bc_rhs: optional boundary condition source term (callable or None).
        model_type: model type string; default "x" for space-dependent setting.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyLinearizedEulerResidual(
                main_domain, time_domain, f_rhs=f_rhs, model_type=model_type
            ),
        }
        add_dirichlet_and_initial_conditions(
            self, 2, bc, f_bc_rhs, None, None, model_type
        )


class LinearizedEulerResidual(ConservationLawResidual):
    """Linearized Euler interior residual in 1D.

    For ``W = (ρ, q)``, returns ``∂_t W + (∂_x q, ∂_x ρ)``.

    Args:
        domain: the spatial domain.
        time_domain: the time interval (t_min, t_max).
        f_rhs: optional source term (callable or None).
        model_type: model type string; default "t_x" for time-space setting.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(
            domain, time_domain, LinearizedEulerPDE(), 2, model_type, f_rhs
        )


class LinearizedEuler(AbstractPhysicalModel):
    """Linearized Euler model in 1D.

    Args:
        main_domain: the spatial domain.
        time_domain: the time interval (t_min, t_max).
        f_rhs: optional source term (callable or None).
        bc: boundary condition type, "weak" or "strong". Default "weak".
        f_bc_rhs: optional boundary condition source term (callable or None).
        ic: initial condition type, "weak" or "strong". Default "weak".
        f_ic_rhs: optional initial condition source term (callable or None).
        model_type: model type string; default "t_x" for time-space setting.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): LinearizedEulerResidual(
                main_domain, time_domain, f_rhs=f_rhs, model_type=model_type
            ),
        }
        add_dirichlet_and_initial_conditions(
            self, 2, bc, f_bc_rhs, ic, f_ic_rhs, model_type
        )
