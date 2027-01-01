"""Implementation of the heat equation in ND.

This file provides implementations for both the semi-discrete and fully
continuous settings.
"""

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
    NDARRAY_TYPE,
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

VALUE_TYPE = float | int | NDARRAY_TYPE


class SteadyHeatResidual(InteriorResidual):
    """Residual for the heat equation in the semi-discrete setting.

    Args:
        domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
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

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the steady heat equation residual -laplacian(u) - f.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The steady heat equation residual as a scalar function.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        lap = rho.laplacian("x")
        return -lap


class SteadyHeatND(AbstractPhysicalModel):
    """Implementation of the heat equation in ND, in the semi-discrete setting.

    Args:
        main_domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
        bc: "weak" (default) or "strong" boundary conditions.
        f_bc_rhs: Right-hand side of the boundary conditions (None: homogeneous).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyHeatResidual(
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


class HeatResidual(SteadyHeatResidual):
    """Residual for the heat equation in the fully continuous setting.

    ``d_t(u)`` plus :class:`SteadyHeatResidual`.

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
        super().__init__(domain, time_domain, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Constructs the residual for the heat equation, d_t(u) - laplacian(u).

        Args:
            *vars: A tuple containing the variables of the problem.

        Returns:
            The residual of the heat equation.
        """
        return vars[0].d_t() + super().construct_residual(*vars)


class HeatND(AbstractPhysicalModel):
    """Implementation of the heat equation in ND, in the fully continuous setting.

    Args:
        main_domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
        bc: "weak" (default) or "strong" boundary conditions.
        f_bc_rhs: Right-hand side of the boundary conditions (None: homogeneous).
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
            self.main_domain.get_label(): HeatResidual(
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


class AnisotropicHeatResidual(InteriorResidual):
    r"""Residual for the heat equation with a variable diffusion coefficient.

    ``d_t(u) - div(A grad(u)) = f``, with ``A`` depending on ``t`` and ``x``.

    Args:
        domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
        A: Constant or callable of ``t``/``x`` giving a `(dim, dim)` matrix;
            ``None`` means no diffusion (pass ``np.eye(dim)`` for the heat
            equation).
    """

    A: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        A: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None = None,  # noqa: N803
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.A = A

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Constructs the residual for the variable-coefficient heat equation.

        Args:
            *vars: A tuple containing the variables of the problem.

        Returns:
            The residual ``d_t(u) - div(A grad(u))``.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)
        if self.A is None:
            return u.d_t()
        if callable(self.A):
            a = self.A
        else:
            a_const = scimba.xp.asarray(self.A)

            def a(x):
                return a_const

        # anisotropic_laplacian already carries the minus sign: -div(A grad(u))
        return u.d_t() + u.anisotropic_laplacian("x", a)


class AnisotropicHeatND(AbstractPhysicalModel):
    """Heat equation in ND with a variable diffusion coefficient.

    Args:
        main_domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        model_type: The type of the model, either "t_x" or "x". Defaults to "t_x".
        f_rhs: Right-hand side of the PDE (None: homogeneous).
        A: Constant or callable of ``t``/``x`` giving a `(dim, dim)` matrix;
            ``None`` means no diffusion (pass ``np.eye(dim)`` for the heat
            equation).
        bc: "weak" (default) or "strong" boundary conditions.
        f_bc_rhs: Right-hand side of the boundary conditions (None: homogeneous).
        ic: "weak" (default) or "strong" initial condition.
        f_ic_rhs: Right-hand side of the initial condition (None: zero).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        A: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None = None,  # noqa: N803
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
            self.main_domain.get_label(): AnisotropicHeatResidual(
                domain=main_domain,
                time_domain=time_domain,
                model_type=model_type,
                f_rhs=f_rhs,
                A=A,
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
