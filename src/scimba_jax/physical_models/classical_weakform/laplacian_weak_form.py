"""Module defining classes for elliptic PDEs and their weak forms."""

from typing import Callable

from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    identity_matrix,
    zero_scalar,
    zero_vector,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)


class LaplacianWeakForm(EllipticWeakForm):
    """Weak form for the Laplacian problem -Δu = f.

    ``EllipticWeakForm`` with ``A = I``, ``b = 0``, ``c = 0``.

    Args:
        dim: Physical dimension of the problem.
        f: Optional source-term callable ``f(x)`` for the right-hand side;
            defaults to ``None`` (homogeneous problem).
    """

    def __init__(
        self,
        dim: int,
        f: Callable = None,
    ):
        super().__init__(
            dim=dim,
            A=identity_matrix(dim),
            b=zero_vector(dim),
            c=zero_scalar,
            f=f,
        )

    def bilinear_form(
        self, u: ParamScalarFunction, v: ParamScalarFunction
    ) -> ParamScalarFunction:
        """Compute ``a(u, v) = ∫ ∇u · ∇v``.

        Args:
            u: the trial function.
            v: the test function.

        Returns:
            The volume term ``∇u · ∇v``.
        """
        # No A = I matmul, no zero advection or reaction terms in the graph.
        return u.gradient("x").dot(v.gradient("x"))
