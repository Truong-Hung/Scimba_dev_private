"""Classes for diffusion-advection-reaction PDEs and their weak forms."""

from typing import Callable

from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_weak_form import (
    AbstractWeakForm,
)


class EllipticWeakForm(AbstractWeakForm):
    """Weak form for ``-div(A ∇u) + b·∇u + c u = f``.

    ``a(u, v) = ∫ (A ∇u)·∇v + (b·∇u) v + c u v``, ``l(v) = ∫ f v``.

    Args:
        dim: Spatial dimension.
        A: Diffusion coefficient callable (dim×dim matrix-valued).
        b: Advection field callable (dim-valued vector).
        c: Reaction coefficient callable (scalar).
        f: Source term callable (scalar).

    A coefficient or source left ``None`` is an absent term.
    """

    def __init__(
        self,
        dim: int,
        A: Callable = None,  # noqa: N803
        b: Callable = None,
        c: Callable = None,
        f: Callable = None,
    ):
        super().__init__(dim=dim)
        self.A = A
        self.b = b
        self.c = c
        self.f = f

    def bilinear_form(
        self,
        u: ParamScalarFunction,
        v: ParamScalarFunction,
    ) -> ParamScalarFunction:
        """Diffusion, advection and reaction terms of the bilinear form.

        Args:
            u: The trial field.
            v: The test field.

        Returns:
            The bilinear form evaluated at u and v.
        """
        fields = self.get_fields()
        grad_u = u.gradient("x")
        grad_v = v.gradient("x")
        # A coefficient left None is an absent term.
        # A @ grad_u is a ParamVecFunction (no .dot), hence grad_v.dot(...).
        terms = []
        if self.A is not None:
            terms.append(grad_v.dot(fields["A"] @ grad_u))
        if self.b is not None:
            terms.append(grad_u.dot(fields["b"]) * v)
        if self.c is not None:
            terms.append(fields["c"] * u * v)
        return sum(terms[1:], terms[0]) if terms else 0.0 * u * v

    def linear_form(
        self,
        v: ParamScalarFunction,
    ) -> ParamScalarFunction:
        """Source term of the linear form.

        Args:
            v: The test field.

        Returns:
            The linear form evaluated at v.
        """
        if self.f is None:
            return 0.0 * v
        return self.get_fields()["f"] * v
