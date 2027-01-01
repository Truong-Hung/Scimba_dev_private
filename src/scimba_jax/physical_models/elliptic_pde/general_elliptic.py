"""Some laplacian equations."""

from typing import cast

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
    NDARRAY_TYPE,
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import RobinResidual

VALUE_TYPE = float | int | NDARRAY_TYPE


class GeneralEllipticResidual(InteriorResidual):
    """Residual for -div(A grad(rho)) + b.grad(rho) + c*rho = f_rhs.

    ``A``, ``b`` and ``c`` are fixed data (no gradient). A coefficient left
    ``None`` is an absent term (``A=None`` is no diffusion, not the identity;
    pass ``np.eye(dim)`` for a Laplacian).

    Args:
        domain: Spatial domain.
        model_type: The model type ("x" by default).
        f_rhs: Optional source term.
        A: Diffusion matrix (value or callable); ``None``: no diffusion.
        b: Advection coefficient (callable or None).
        c: Reaction coefficient (callable or None).
    """

    A: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None
    b: NDARRAYS_FUNC_TYPE | None
    c: NDARRAYS_FUNC_TYPE | None

    def __init__(
        self,
        domain: VolumetricDomain,
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        A: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None = None,  # noqa: N803
        b: NDARRAYS_FUNC_TYPE | None = None,
        c: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)
        self.A = A
        self.b = b
        self.c = c

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the -div(A grad(rho)) + b.grad(rho) + c*rho residual.

        Args:
            *vars: The network variables (rho).

        Returns:
            The residual as a ParamScalarFunction.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        # A value A becomes a callable (an array on the left of `@` raises);
        # its argument must be named after a model variable.
        terms = []
        if self.A is not None:
            if callable(self.A):
                a = self.A
            else:
                a_const = scimba.xp.asarray(self.A)

                def a(x):
                    return a_const

            terms.append(rho.anisotropic_laplacian("x", a))
        if self.b is not None:
            b_val = self.b if callable(self.b) else scimba.xp.asarray(self.b)
            terms.append(rho.advection("x", b_val))
        if self.c is not None:
            c_val = self.c if callable(self.c) else scimba.xp.asarray(self.c)
            terms.append(rho * c_val)
        return sum(terms[1:], terms[0]) if terms else 0.0 * rho


class GeneralElliptic(AbstractPhysicalModel):
    """A n D laplacian equation with no parameter.

    Args:
        main_domain: Spatial domain.
        model_type: The model type ("x" by default).
        f_rhs: Optional source term.
        bc: "weak" for Robin BC.
        f_bc_rhs: Optional boundary source term.
        A: Diffusion matrix (value or callable); ``None``: no diffusion.
        b: Advection coefficient (callable or None).
        c: Reaction coefficient (callable or None).
        alpha: Robin alpha coefficient.
        beta: Robin beta coefficient.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        A: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None = None,  # noqa: N803
        b: NDARRAYS_FUNC_TYPE | None = None,
        c: NDARRAYS_FUNC_TYPE | None = None,
        alpha: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None = None,
        beta: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): GeneralEllipticResidual(
                domain=main_domain,
                model_type=model_type,
                f_rhs=f_rhs,
                A=A,
                b=b,
                c=c,
            ),
        }
        if bc == "weak":
            A_n: VALUE_TYPE | NDARRAYS_FUNC_TYPE | None = A
            if callable(A):

                def a_n(
                    x: NDARRAY_TYPE, n: NDARRAY_TYPE, mu: NDARRAY_TYPE
                ) -> NDARRAY_TYPE:
                    return A(x, mu)

                A_n = cast(NDARRAYS_FUNC_TYPE, a_n)

            self.add_on_every_boundary(
                RobinResidual,
                model_type=model_type,
                f_rhs=f_bc_rhs,
                A=A_n,
                alpha=alpha,
                beta=beta,
            )
