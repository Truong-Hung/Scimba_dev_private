"""Korteweg-de Vries equation: ∂_t u + α u ∂_x u + δ ∂_xxx u = 0."""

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
)
from scimba_jax.physical_models.initial_residuals import ProjectionResidual


class KdVResidual(InteriorResidual):
    """Interior residual for ∂_t u + α u ∂_x u + δ ∂_xxx u = f.

    Standard soliton form: α=6, δ=1.

    Args:
        domain: Volumetric domain.
        time_domain: Time interval ``(t0, T)``.
        model_type: Variable type string (default ``"t_x"``).
        f_rhs: Right-hand side function.
        alpha: Nonlinear advection coefficient (default 6).
        delta: Dispersion coefficient (default 1).
    """

    alpha: float
    delta: float

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        alpha: float = 6.0,
        delta: float = 1.0,
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.alpha = alpha
        self.delta = delta

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the KdV residual, d_t(u) + alpha*u*u_x + delta*u_xxx.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The KdV residual as a scalar function.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)
        u_t = u.d_t()
        u_x = u.partial_derivative("x", 0)
        u_xxx = u_x.partial_derivative("x", 0).partial_derivative("x", 0)
        return u_t + self.alpha * u * u_x + self.delta * u_xxx


_BC_RESIDUALS = {
    "dirichlet": DirichletResidual,
    "weak": DirichletResidual,
    "neumann": NeumannResidual,
}


class KdV1D(AbstractPhysicalModel):
    """KdV equation ∂_t u + α u ∂_x u + δ ∂_xxx u = f on a 1-D domain.

    Args:
        main_domain: 1-D volumetric domain.
        time_domain: Time interval ``(t0, T)``.
        f_rhs: Right-hand side.
        alpha: Nonlinear advection coefficient (default 6).
        delta: Dispersion coefficient (default 1).
        bc: "dirichlet"/"weak", "neumann", or None for no BC.
        f_bc_rhs: BC right-hand side.
        ic: "weak" for ProjectionResidual, or None for no IC.
        f_ic_rhs: IC right-hand side.
        model_type: Variable type string (default ``"t_x"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        alpha: float = 6.0,
        delta: float = 1.0,
        bc: str | None = "weak",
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
            self.main_domain.get_label(): KdVResidual(
                domain=main_domain,
                time_domain=time_domain,
                model_type=model_type,
                f_rhs=f_rhs,
                alpha=alpha,
                delta=delta,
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
        if ic == "weak":
            self.add_initial_condition(
                ProjectionResidual,
                size=1,
                model_type=model_type,
                f_rhs=f_ic_rhs,
            )
