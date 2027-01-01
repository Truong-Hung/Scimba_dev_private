"""Implementation of the viscous Burgers equation in 1D.

This file provides implementations for both the semi-discrete and fully
continuous settings.
"""

from __future__ import annotations

from typing import Callable

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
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
from scimba_jax.physical_models.boundary_residuals import (
    DirichletResidual,
)
from scimba_jax.physical_models.initial_residuals import (
    ProjectionResidual,
)


class ViscousBurgersResidual(InteriorResidual):
    """Residual for the viscous Burgers equation in the semi-discrete setting.

    Args:
        domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        f_rhs: Right-hand side, called as ``f_rhs(t, x, sigma=sigma)`` (None: zero).
        sigma: The viscosity coefficient. Defaults to 1e-2.
        model_type: The type of the model, either "t_x" or "x". Defaults to "x".
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: Callable | None = None,
        sigma: float = 1e-2,
        model_type: str = "x",
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=(
                (lambda *args: f_rhs(*args, sigma=sigma)) if f_rhs is not None else None
            ),
            time_domain=time_domain,
        )
        self.sigma = sigma

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the steady viscous Burgers residual (u^2/2)' - sigma * u''.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The steady viscous Burgers residual as a scalar function.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        rho2_x = ((rho**2) / 2.0).gradient("x")
        lap_x = rho.laplacian("x")
        return rho2_x - self.sigma * lap_x


class ViscousBurgers(AbstractPhysicalModel):
    """Viscous Burgers equation in 1D, in the semi-discrete setting.

    Args:
        main_domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        f_rhs: Right-hand side, called as ``f_rhs(t, x, sigma=sigma)`` (None: zero).
        sigma: The viscosity coefficient. Defaults to 1e-2.
        bc: "weak" or "strong" (default) boundary conditions.
        f_bc_rhs: Right-hand side of the boundary conditions (None: homogeneous).
        model_type: The type of the model, either "t_x" or "x". Defaults to "x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: Callable | None = None,
        sigma: float = 1e-2,
        bc: str = "strong",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ViscousBurgersResidual(
                domain=main_domain,
                time_domain=time_domain,
                f_rhs=f_rhs,
                sigma=sigma,
                model_type=model_type,
            ),
        }

        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                size=1,
                model_type=model_type,
                f_rhs=f_bc_rhs,
                time_domain=time_domain,
            )


class ViscousBurgers1DResidual(InteriorResidual):
    """Residual for the viscous Burgers equation in the fully continuous setting.

    Args:
        domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        f_rhs: The right-hand side function of the PDE.
        sigma: The viscosity coefficient. Defaults to 1e-2.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: Callable | None = None,
        sigma: float = 1e-2,
        model_type: str = "t_x",
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=(
                (lambda *args: f_rhs(*args, sigma=sigma)) if f_rhs is not None else None
            ),
            time_domain=time_domain,
        )
        self.sigma = sigma

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the transient viscous Burgers residual u_t + (u^2/2)' - sigma*u''.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The transient viscous Burgers residual as a scalar function.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        rho2_x = ((rho**2) / 2.0).gradient("x")
        lap_x = rho.laplacian("x")
        rho_t = rho.d_t()
        return rho_t + rho2_x - self.sigma * lap_x


class ViscousBurgers1D(AbstractPhysicalModel):
    """Viscous Burgers equation in 1D, in the fully continuous setting.

    Args:
        main_domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        f_rhs: The right-hand side function of the PDE.
        bc: The type of boundary conditions to apply, either "weak" or "strong".
        f_bc_rhs: The right-hand side function for the boundary conditions.
        ic: "weak" for ProjectionResidual, or None for no IC.
        f_ic_rhs: The right-hand side function for the initial condition.
        sigma: The viscosity coefficient. Defaults to 1e-2.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: Callable | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
        sigma: float = 1e-2,
        model_type: str = "t_x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals = {
            self.main_domain.get_label(): ViscousBurgers1DResidual(
                domain=main_domain,
                time_domain=time_domain,
                f_rhs=f_rhs,
                sigma=sigma,
                model_type=model_type,
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                size=1,
                model_type=model_type,
                f_rhs=f_bc_rhs,
                time_domain=time_domain,
            )
        if ic == "weak":
            self.add_initial_condition(
                ProjectionResidual,
                size=1,
                model_type=model_type,
                f_rhs=f_ic_rhs,
            )
