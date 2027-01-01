"""Implementation of the wave equation in ND."""

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    DOMAIN_TYPE,
    F_RHS_TYPE,
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InitialResidual,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import (
    DirichletResidual,
)


class InitialWaveResidual(InitialResidual):
    """Residual for the initial condition of the wave equation.

    Enforces both ``u(t0)`` and ``d_t u(t0)``.

    Args:
        domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        size: The size of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
    """

    def __init__(
        self,
        domain: DOMAIN_TYPE | None = None,
        time_domain: tuple[float] | float | int = (0.0,),
        size: int = 1,
        model_type: str = "t_x_mu",
        f_rhs: F_RHS_TYPE = None,
    ):
        time_domain_arg = (
            (float(time_domain),)
            if isinstance(time_domain, float | int)
            else time_domain
        )
        super().__init__(
            domain=domain,
            time_domain=time_domain_arg,
            size=size,
            model_type=model_type,
            f_rhs=f_rhs,
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Constructs the residual for the initial condition of the wave equation.

        Args:
            *vars: A tuple containing the variables of the problem.

        Returns:
            The residual of the initial condition.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction) or isinstance(rho, ParamVecFunction)
        dt_rho = rho.d_t()
        t0 = self.time_domain[0]
        return ParamVecFunction.cat([rho.set_t_0(t0), dt_rho.set_t_0(t0)])


class WaveResidual(InteriorResidual):
    """Residual for the wave equation in the fully continuous setting.

    Args:
        domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

        self.dim = self.domain.dim

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Constructs the residual for the wave equation.

        Args:
            *vars: A tuple containing the variables of the problem.

        Returns:
            The residual of the wave equation.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        lap = rho.laplacian("x")
        dtt_rho = rho.d_tt()
        return dtt_rho - lap


class WaveND(AbstractPhysicalModel):
    """Implementation of the wave equation in ND, in the fully continuous setting.

    Args:
        main_domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
        bc: "weak" (default) or "strong" boundary condition.
        f_bc_rhs: Right-hand side of the boundary condition (None: homogeneous).
        ic: "weak" (default) or "strong" initial condition.
        f_ic_rhs: Right-hand side of the initial condition (None: zero).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): WaveResidual(
                domain=main_domain,
                time_domain=time_domain,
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
                InitialWaveResidual,
                size=2,
                model_type=model_type,
                f_rhs=f_ic_rhs,
            )
