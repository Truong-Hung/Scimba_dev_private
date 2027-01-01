"""Heat equation in cylindrical (r, theta) and axisymmetric (r, z) coordinates.

The unknown is a function of the physical coordinates, as in
:mod:`scimba_jax.physical_models.elliptic_pde.curvilinear_poisson`.
"""

from __future__ import annotations

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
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
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.elliptic_pde.curvilinear_poisson import (
    _r_coord,
    cylindrical_laplacian,
    r_axisymmetric_laplacian,
)
from scimba_jax.physical_models.initial_residuals import ProjectionResidual


class CylindricalHeatResidual(InteriorResidual):
    r"""Interior residual for the heat equation in cylindrical coordinates.

    .. math::

        \partial_t u - \left(u_{rr} + \frac{1}{r} u_r
        + \frac{1}{r^2} u_{\theta\theta}\right) = f

    Args:
        domain: interior volumetric domain, with physical coordinates (r, theta).
        time_domain: the time domain of the problem.
        model_type: variable type string (default ``"t_x"``).
        f_rhs: right-hand side source term f(t, x), with x = (r, theta).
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

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the cylindrical heat residual, d_t(u) - laplacian_cyl(u).

        Args:
            *vars: The trial function (scalar field).

        Returns:
            The cylindrical heat residual ``d_t(u) - laplacian_cyl(u)``.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)

        return u.d_t() - cylindrical_laplacian(u)


class CylindricalHeatND(AbstractPhysicalModel):
    """Heat equation in 2D cylindrical (r, theta) coordinates.

    Args:
        main_domain: 2D volumetric domain whose physical coordinates are (r, theta),
            typically obtained through a
            :class:`~scimba_jax.domains.domain_mapping.DomainMapping`.
        time_domain: the time domain of the problem.
        model_type: the type of the model (default ``"t_x"``).
        f_rhs: right-hand side source term f(t, x), with x = (r, theta).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: right-hand side for the Dirichlet boundary condition.
        ic: ``"weak"`` (default) or ``"strong"``.
        f_ic_rhs: right-hand side for the initial condition.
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

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): CylindricalHeatResidual(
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
                ProjectionResidual,
                size=1,
                model_type=model_type,
                f_rhs=f_ic_rhs,
            )


class AxisymmetricHeatResidual(InteriorResidual):
    r"""Interior residual for the heat equation in axisymmetric coordinates.

    Posed multiplied by ``r`` to remove the singularity at the axis ``r = 0``:
    ``r u_t - (r u_rr + u_r + r u_zz) = r f``.

    Args:
        domain: interior volumetric domain, with physical coordinates (r, z).
        time_domain: the time domain of the problem.
        model_type: variable type string (default ``"t_x"``).
        f_rhs: right-hand side source term f(t, x), with x = (r, z).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        weighted_f_rhs = None
        if f_rhs is not None:

            def weighted_f_rhs(t, x):
                return _r_coord(x) * f_rhs(t, x)

        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=weighted_f_rhs,
            time_domain=time_domain,
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the axisymmetric heat residual, r*d_t(u) - r_laplacian_axisym(u).

        Args:
            *vars: The trial function (scalar field).

        Returns:
            The axisymmetric heat residual
            ``r*d_t(u) - r_laplacian_axisym(u)``.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)

        return u.d_t() * _r_coord - r_axisymmetric_laplacian(u)


class AxisymmetricHeatND(AbstractPhysicalModel):
    """Heat equation in axisymmetric (r, z) coordinates.

    Args:
        main_domain: 2D volumetric domain whose physical coordinates are (r, z),
            typically obtained through a
            :class:`~scimba_jax.domains.domain_mapping.DomainMapping`.
        time_domain: the time domain of the problem.
        model_type: the type of the model (default ``"t_x"``).
        f_rhs: right-hand side source term f(t, x), with x = (r, z).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: right-hand side for the Dirichlet boundary condition.
        ic: ``"weak"`` (default) or ``"strong"``.
        f_ic_rhs: right-hand side for the initial condition.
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

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): AxisymmetricHeatResidual(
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
                ProjectionResidual,
                size=1,
                model_type=model_type,
                f_rhs=f_ic_rhs,
            )
