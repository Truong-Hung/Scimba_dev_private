"""Implementation of the advection equation in ND.

This file provides implementations for both the semi-discrete and fully
discrete settings.
"""

from typing import Callable

import scimba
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


class SteadyAdvectionResidualND(InteriorResidual):
    """Interior residual for the steady advection equation v . grad(u) = f.

    Args:
        domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        velocity: Advection velocity field (callable, array, or scalar).
        model_type: The model type ("x" by default).
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        velocity: NDARRAYS_FUNC_TYPE | scimba.xp.ndarray | float,
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

        self.velocity = velocity

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the steady advection residual v . grad(u) - f.

        Args:
            *vars: The network variables (rho).

        Returns:
            The steady advection residual as a ParamScalarFunction.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        return rho.advection("x", self.velocity)


class SteadyAdvectionND(AbstractPhysicalModel):
    """Steady advection equation on a volumetric domain, with weak Dirichlet BCs.

    Args:
        main_domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        velocity: Advection velocity field (callable, array, or scalar).
        model_type: The model type ("x" by default).
        f_rhs: Optional source term.
        bc: "weak" for weak Dirichlet BCs.
        f_bc_rhs: Optional boundary source term.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        velocity: NDARRAYS_FUNC_TYPE | scimba.xp.ndarray | float,
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        assert isinstance(self.main_domain, VolumetricDomain), (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyAdvectionResidualND(
                domain=main_domain,
                time_domain=time_domain,
                velocity=velocity,
                model_type=model_type,
                f_rhs=f_rhs,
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


class SteadyAdvectionReactionResidualND(InteriorResidual):
    r"""Steady advection-reaction law v . grad(u) = reaction(*variables, *args).

    ``reaction(*variables, *args)`` is a ParamFunction expression of the
    variables (``variables[0]`` is ``u``); ``reaction=None`` is pure advection.

    Args:
        domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        velocity: Advection velocity field (callable, array, or scalar).
        reaction: Optional reaction callable.
        args: Extra fixed arguments passed to reaction.
        model_type: The model type ("x" by default).
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        velocity: NDARRAYS_FUNC_TYPE | scimba.xp.ndarray | float,
        reaction: Callable[..., PARAM_FUNC_TYPE] | None = None,
        args: tuple = (),
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

        self.velocity = velocity
        self.reaction = reaction
        self.args = args

    def construct_residual(self, *variables: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the steady advection-reaction residual v . grad(u) - reaction.

        Args:
            *variables: The network variables.

        Returns:
            The advection-reaction residual as a ParamScalarFunction.
        """
        rho = variables[0]
        assert isinstance(rho, ParamScalarFunction)
        residual = rho.advection("x", self.velocity)
        if self.reaction is not None:
            residual = residual - self.reaction(*variables, *self.args)
        return residual


class SteadyAdvectionReactionND(AbstractPhysicalModel):
    """Steady advection-reaction equation on a volumetric domain, with weak BCs.

    Args:
        main_domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        velocity: Advection velocity field (callable, array, or scalar).
        reaction: Optional reaction callable.
        args: Extra fixed arguments passed to reaction.
        model_type: The model type ("x" by default).
        f_rhs: Optional source term.
        bc: "weak" for weak BCs, or None.
        f_bc_rhs: Optional boundary source term.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        velocity: NDARRAYS_FUNC_TYPE | scimba.xp.ndarray | float,
        reaction: Callable[..., PARAM_FUNC_TYPE] | None = None,
        args: tuple = (),
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str | None = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        assert isinstance(self.main_domain, VolumetricDomain), (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyAdvectionReactionResidualND(
                domain=main_domain,
                time_domain=time_domain,
                velocity=velocity,
                reaction=reaction,
                args=args,
                model_type=model_type,
                f_rhs=f_rhs,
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


class AdvectionResidual(SteadyAdvectionResidualND):
    """Interior residual for the advection equation d_t(u) + v . grad(u) = f.

    ``d_t(u)`` plus :class:`SteadyAdvectionResidualND`.

    Args:
        domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        velocity: Advection velocity field (callable, array, or scalar).
        model_type: The model type ("t_x" by default).
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        velocity: NDARRAYS_FUNC_TYPE | scimba.xp.ndarray | float,
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(
            domain, time_domain, velocity, model_type=model_type, f_rhs=f_rhs
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the transient advection residual d_t(u) + v . grad(u) - f.

        Args:
            *vars: The network variables (rho).

        Returns:
            The transient advection residual as a ParamScalarFunction.
        """
        return vars[0].d_t() + super().construct_residual(*vars)


class AdvectionND(AbstractPhysicalModel):
    """Transient advection equation on a volumetric domain, with weak BCs and IC.

    Args:
        main_domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        velocity: Advection velocity field (callable, array, or scalar).
        model_type: The model type ("t_x" by default).
        f_rhs: Optional source term.
        bc: "weak" for weak Dirichlet BCs.
        f_bc_rhs: Optional boundary source term.
        ic: "weak" for weak initial condition.
        f_ic_rhs: Optional initial source term.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        velocity: NDARRAYS_FUNC_TYPE | scimba.xp.ndarray | float,
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        assert isinstance(self.main_domain, VolumetricDomain), (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): AdvectionResidual(
                domain=main_domain,
                time_domain=time_domain,
                velocity=velocity,
                model_type=model_type,
                f_rhs=f_rhs,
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
