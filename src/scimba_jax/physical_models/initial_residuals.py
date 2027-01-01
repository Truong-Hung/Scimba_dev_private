"""Initial-condition residuals."""

from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_residuals import (
    DOMAIN_TYPE,
    F_RHS_TYPE,
    # NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InitialResidual,
)


class ProjectionResidual(InitialResidual):
    """An initial residual projecting the trial function at ``t = t_0``.

    Args:
        domain: Domain (or None).
        time_domain: Initial time as a single-element tuple, float, or int.
        size: Number of components (1 by default).
        model_type: The model type ("t_x_mu" by default).
        f_rhs: Optional source term.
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
        """Return the trial function evaluated at the initial time.

        Args:
            *vars: The network variables (rho).

        Returns:
            The trial function projected to the initial time.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction) or isinstance(rho, ParamVecFunction)
        return rho.set_t_0(self.time_domain[0])
