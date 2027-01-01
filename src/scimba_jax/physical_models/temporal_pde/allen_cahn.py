"""Allen-Cahn equation: ∂_t u - ε² Δu + u³ - u = 0."""

from __future__ import annotations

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
    NeumannResidual,
    PeriodicDirichletResidual,
)
from scimba_jax.physical_models.initial_residuals import ProjectionResidual


class AllenCahnResidual(InteriorResidual):
    """Interior residual for ∂_t u - ε² Δu + α(u³ - u) = f.

    The double-well potential α(u³ - u) = αu(u²-1) drives phase separation.

    Args:
        domain: The volumetric domain where the interior residual is posed.
        time_domain: Time interval `(t0, T)` of the transient problem.
        f_rhs: Source term `f(t, x)` (callable, array, or None).
        epsilon_sq: Interface thickness parameter ε² (default 0.01).
        alpha: Scaling factor for the double-well potential (default 1.0).
        model_type: The `ParamFunction` model type, e.g. `"t_x"`.
    """

    epsilon_sq: float
    alpha: float

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        epsilon_sq: float = 0.01,
        alpha: float = 1.0,
        model_type: str = "t_x",
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.epsilon_sq = epsilon_sq
        self.alpha = alpha

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the Allen-Cahn residual, d_t(u) - eps_sq*lap(u) + alpha*(u^3-u).

        Args:
            *vars: The network variables (u).

        Returns:
            The Allen-Cahn residual as a ParamScalarFunction.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)
        return u.d_t() - self.epsilon_sq * u.laplacian("x") + self.alpha * (u**3 - u)


_BC_RESIDUALS = {
    "dirichlet": DirichletResidual,
    "weak": DirichletResidual,
    "neumann": NeumannResidual,
}


class AllenCahnND(AbstractPhysicalModel):
    """Allen-Cahn equation ∂_t u - ε² Δu + α(u³ - u) = f on a n-D domain.

    Args:
        main_domain: The volumetric domain where the PDE interior is posed.
        time_domain: Time interval `(t0, T)` of the transient problem.
        f_rhs: Source term `f(t, x)` (callable, array, or None).
        epsilon_sq: Interface thickness parameter ε² (default 0.01).
        alpha: Scaling factor for the double-well potential (default 1.0).
        bc: "dirichlet"/"weak", "neumann" (no-flux, default), or None for no BC.
        f_bc_rhs: Boundary source term `f_bc(t, x)` (callable, array, or None).
        ic: "weak" for ProjectionResidual, or None for no IC.
        f_ic_rhs: Initial-condition source `f_ic(x)` (callable, array, or None).
        model_type: The `ParamFunction` model type, e.g. `"t_x"`.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        epsilon_sq: float = 0.01,
        alpha: float = 1.0,
        bc: str | None = "neumann",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str | None = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): AllenCahnResidual(
                domain=main_domain,
                time_domain=time_domain,
                f_rhs=f_rhs,
                epsilon_sq=epsilon_sq,
                alpha=alpha,
                model_type=model_type,
            ),
        }
        if bc in _BC_RESIDUALS:
            self.add_on_every_boundary(
                _BC_RESIDUALS[bc],
                time_domain=time_domain,
                size=1,
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )
        elif bc == "periodic":
            x_left = main_domain.bounds[0, 0].item()
            x_right = main_domain.bounds[0, 1].item()
            self.add_on_every_boundary(
                PeriodicDirichletResidual,
                x_sum=x_left + x_right,
                size=1,
                model_type=model_type,
                time_domain=time_domain,
            )
        if ic == "weak":
            self.add_initial_condition(
                ProjectionResidual,
                size=1,
                model_type=model_type,
                f_rhs=f_ic_rhs,
            )
