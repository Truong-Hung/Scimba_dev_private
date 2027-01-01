"""Some laplacian equations."""

import scimba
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
from scimba_jax.physical_models.boundary_residuals import (
    DirichletResidual,
    NeumannResidual,
)


class LaplacianResidual(InteriorResidual):
    """Interior residual for -laplacian(rho) = f_rhs.

    Args:
        domain: interior volumetric domain.
        f_rhs: right-hand side function (callable, array, or None).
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
        """Construct the -laplacian(rho) residual.

        Args:
            *vars: The network variables (rho).

        Returns:
            The negative Laplacian of rho.
        """
        rho = vars[0]
        lap = rho.laplacian("x")
        return -lap


class ParametricDiffusionResidual(InteriorResidual):
    r"""Interior residual for ``-alpha * laplacian(rho) = f_rhs``.

    ``alpha`` is a ``scimba.xp`` attribute of the instance, so it can differ across a
    ``scimba.vmap`` batch of solves.

    Args:
        domain: interior volumetric domain.
        alpha: diffusivity, a scalar (array).
        f_rhs: right-hand side function (callable, array, or None).
        model_type: variable type string (default ``"x"``).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        alpha: scimba.xp.ndarray,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)
        self.alpha = scimba.xp.asarray(alpha)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the ``-alpha * laplacian(rho)`` residual.

        Args:
            *vars: The network variables (rho).

        Returns:
            The negative Laplacian of rho, scaled by ``alpha``.
        """
        rho = vars[0]
        lap = rho.laplacian("x")
        return -self.alpha * lap


class ParametricLaplacianResidual(InteriorResidual):
    """Interior residual for ``-mu * laplacian(rho) = f``, parametrized by mu.

    The parameter ``mu`` scales the Laplacian; ``f`` is ``f_rhs``.

    Args:
        domain: interior volumetric domain.
        f_rhs: right-hand side function (callable, array, or None).
        model_type: variable type string (default ``"x_mu"``).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x_mu",
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the -laplacian(rho) * mu residual.

        Args:
            *vars: The network variables (rho).

        Returns:
            The negative Laplacian of rho scaled by mu.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        lap = rho.laplacian("x")
        return -lap * (lambda x, mu: mu)


class LaplacianDirichletND(AbstractPhysicalModel):
    """A n D laplacian equation with no parameter.

    Args:
        main_domain: The spatial domain.
        f_rhs: Right-hand side function (callable, array, or None).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: Boundary right-hand side (callable, array, or None).
        model_type: Variable type string (default ``"x"``).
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
            self.main_domain.get_label(): LaplacianResidual(
                domain=main_domain, f_rhs=f_rhs, model_type=model_type
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )


class LaplacianDirichletDG(AbstractPhysicalModel):
    """Laplacian for DG approximation spaces (``model_type='x_dofsl'`` throughout).

    Args:
        main_domain: The spatial domain.
        f_rhs: RHS function with signature ``f(x) -> scimba.xp.ndarray`` (no mu).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: Boundary right-hand side (callable, array, or None).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): LaplacianResidual(
                domain=main_domain,
                f_rhs=f_rhs,
                model_type="x_dofsl",
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                model_type="x_dofsl",
                f_rhs=f_bc_rhs,
            )


class LaplacianNeumannND(AbstractPhysicalModel):
    """A n D laplacian equation with no parameter.

    Args:
        main_domain: The spatial domain.
        f_rhs: Right-hand side function (callable, array, or None).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: Boundary right-hand side (callable, array, or None).
        model_type: Variable type string (default ``"x"``).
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
            self.main_domain.get_label(): LaplacianResidual(
                domain=main_domain,
                f_rhs=f_rhs,
                model_type=model_type,
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                NeumannResidual,
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )


class ParametricLaplacianDirichletND(AbstractPhysicalModel):
    """A n D laplacian equation with one parameter.

    Args:
        main_domain: The spatial domain.
        f_rhs: Right-hand side function (callable, array, or None).
        bc: ``"weak"`` (default) or ``"strong"``.
        f_bc_rhs: Boundary right-hand side (callable, array, or None).
        model_type: Variable type string (default ``"x_mu"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x_mu",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ParametricLaplacianResidual(
                domain=main_domain,
                f_rhs=f_rhs,
                model_type=model_type,
            ),
        }

        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )
