"""Poisson's equation in curvilinear coordinates.

The unknown is a function of the physical coordinates: polar ``(r, theta)``
or axisymmetric ``(r, z)`` (3D cylindrical, no azimuthal dependence).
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


def _r_coord(x):
    return x[0]


def _r2_coord(x):
    return x[0] ** 2


def cylindrical_laplacian(u: ParamScalarFunction) -> ParamScalarFunction:
    """``u_rr + u_r / r + u_thetatheta / r^2``, with ``x = (r, theta)``.

    Args:
        u: The scalar field.

    Returns:
        Its Laplacian in cylindrical coordinates.
    """
    u_r = u.partial_derivative("x", 0)
    u_rr = u_r.partial_derivative("x", 0)
    u_theta = u.partial_derivative("x", 1)
    u_thetatheta = u_theta.partial_derivative("x", 1)
    return u_rr + u_r / _r_coord + u_thetatheta / _r2_coord


def r_axisymmetric_laplacian(u: ParamScalarFunction) -> ParamScalarFunction:
    """``r u_rr + u_r + r u_zz``: ``r`` times the Laplacian, with ``x = (r, z)``.

    Regular on the axis ``r = 0``.

    Args:
        u: The scalar field.

    Returns:
        ``r`` times its axisymmetric Laplacian.
    """
    u_r = u.partial_derivative("x", 0)
    u_rr = u_r.partial_derivative("x", 0)
    u_z = u.partial_derivative("x", 1)
    u_zz = u_z.partial_derivative("x", 1)
    return u_rr * _r_coord + u_r + u_zz * _r_coord


class CylindricalPoissonResidual(InteriorResidual):
    r"""Interior residual for the Poisson equation in cylindrical coordinates.

    .. math::

        -\left(u_{rr} + \frac{1}{r} u_r + \frac{1}{r^2} u_{\theta\theta}\right) = f

    Args:
        domain: interior volumetric domain, with physical coordinates (r, theta).
        f_rhs: right-hand side source term f(x), with x = (r, theta).
        model_type: variable type string (default ``"x"``).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the cylindrical Poisson residual.

        Args:
            *vars: The network variables (u).

        Returns:
            The cylindrical Poisson residual as a ParamScalarFunction.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)

        return -cylindrical_laplacian(u)


class CylindricalPoissonDirichletND(AbstractPhysicalModel):
    """Poisson equation in 2D cylindrical (r, theta) coordinates, Dirichlet BC.

    Args:
        main_domain: 2D volumetric domain whose physical coordinates are (r, theta),
            typically obtained through a
            :class:`~scimba_jax.domains.domain_mapping.DomainMapping`.
        f_rhs: right-hand side source term f(x), with x = (r, theta).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: right-hand side for the Dirichlet boundary condition.
        model_type: variable type (default ``"x"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): CylindricalPoissonResidual(
                domain=main_domain, f_rhs=f_rhs, model_type=model_type
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )


class AxisymmetricPoissonResidual(InteriorResidual):
    r"""Interior residual for the Poisson equation in axisymmetric coordinates.

    .. math::

        -\left(u_{rr} + \frac{1}{r} u_r + u_{zz}\right) = f

    Solved multiplied by :math:`r`, regular on the axis :math:`r = 0`:
    :math:`-(r u_{rr} + u_r + r u_{zz}) = r f`.

    Args:
        domain: interior volumetric domain, with physical coordinates (r, z).
        f_rhs: right-hand side source term f(x), with x = (r, z).
        model_type: variable type string (default ``"x"``).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        weighted_f_rhs = None
        if f_rhs is not None:

            def weighted_f_rhs(x):
                return _r_coord(x) * f_rhs(x)

        super().__init__(
            domain=domain, size=1, model_type=model_type, f_rhs=weighted_f_rhs
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the axisymmetric Poisson residual, weighted by r.

        Args:
            *vars: The network variables (u).

        Returns:
            The axisymmetric Poisson residual as a ParamScalarFunction.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)

        return -r_axisymmetric_laplacian(u)


class AxisymmetricPoissonDirichletND(AbstractPhysicalModel):
    """Poisson equation in axisymmetric (r, z) coordinates, Dirichlet BC.

    Args:
        main_domain: 2D volumetric domain whose physical coordinates are (r, z),
            typically obtained through a
            :class:`~scimba_jax.domains.domain_mapping.DomainMapping`.
        f_rhs: right-hand side source term f(x), with x = (r, z).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: right-hand side for the Dirichlet boundary condition.
        model_type: variable type (default ``"x"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): AxisymmetricPoissonResidual(
                domain=main_domain, f_rhs=f_rhs, model_type=model_type
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )
