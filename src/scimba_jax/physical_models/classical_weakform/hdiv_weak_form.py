"""Weak form of the H(div) problem ``u - grad(div u) = f``."""

from typing import Callable

from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm


class HdivWeakForm(AbstractWeakForm):
    """``a(u, v) = (u, v) + gamma (div u, div v)``, ``l(v) = (f, v)``.

    Coercive on H(div): one space, symmetric positive definite system. Needs a
    ``"field"`` basis (``divergence`` lives on :class:`ParamFieldFunction`).

    Args:
        dim: Physical dimension.
        f: The vector-valued source, ``f(x) -> (dim,)``.
        gamma: Weight of the divergence term (large: the grad-div regime
            where a point smoother fails and a smoother must see the kernel
            of the divergence).
    """

    def __init__(self, dim: int, f: Callable = None, gamma: float = 1.0):
        super().__init__(dim=dim)
        self.f = f
        self.gamma = gamma

    def bilinear_form(
        self, u: ParamFieldFunction, v: ParamFieldFunction
    ) -> ParamFieldFunction:
        """Compute ``(u, v) + gamma (div u, div v)``.

        Args:
            u: The trial field.
            v: The test field.

        Returns:
            The bilinear form evaluated at ``u`` and ``v``.
        """
        div = u.divergence("x") * v.divergence("x")
        return u.dot(v) + (div if self.gamma == 1.0 else self.gamma * div)

    def linear_form(self, v: ParamFieldFunction) -> ParamFieldFunction:
        """Compute ``(f, v)``.

        Args:
            v: The test field.

        Returns:
            The linear form evaluated at ``v``.
        """
        if self.f is None:
            return 0.0 * v.divergence("x")
        # get_fields wraps a vector-valued source as a ParamFieldFunction.
        return v.dot(self.get_fields()["f"])
