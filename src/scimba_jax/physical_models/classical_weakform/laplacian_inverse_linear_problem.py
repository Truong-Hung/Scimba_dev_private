"""Weak form -Δu + c(x)u = f(x) with a learnable c(x) and a static f(x)."""

from typing import Callable

from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_weak_form import (
    AbstractWeakForm,
)
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    identity_matrix,
)


class LaplacianReactionWeakFormLearnableCoeff(AbstractWeakForm):
    """Weak form for -Δu + c(x)u = f(x).

    Args:
        dim: Spatial dimension.
        c: Approximation space for the dynamic coefficient c(x).
        f: Static callable ``x -> scalar`` for the right-hand side.

    Raises:
        ValueError: If ``c`` or ``f`` is ``None``.
    """

    def __init__(self, dim: int = 1, c: AbstractApproxSpace = None, f: Callable = None):
        super().__init__(dim=dim)
        if c is None:
            raise ValueError("c (an AbstractApproxSpace) is required.")
        self.c = c
        if f is None:
            raise ValueError("f is required.")
        self.f = f
        self.A = identity_matrix(dim)

    def bilinear_form(
        self,
        u: ParamScalarFunction,
        v: ParamScalarFunction,
    ) -> ParamScalarFunction:
        """Laplacian plus reaction terms of the bilinear form.

        Args:
            u: The trial function.
            v: The test function.

        Returns:
            The bilinear form evaluated at ``u`` and ``v``.
        """
        # a(u, v) = ∫ ∇u·∇v dx + ∫ c(x) u v dx
        c = self.get_fields()["c"]
        return u.gradient("x").dot(v.gradient("x")) + c * u * v

    def linear_form(
        self,
        v: ParamScalarFunction,
    ) -> ParamScalarFunction:
        """Source term of the linear form.

        Args:
            v: The test function.

        Returns:
            The linear form evaluated at ``v``.
        """
        # l(v) = ∫ f(x) v dx
        f = self.get_fields()["f"]
        return f * v
