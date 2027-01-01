"""Weak form of the H(curl) problem ``curl curl u + u = f``."""

from typing import Callable

from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm


class HcurlWeakForm(AbstractWeakForm):
    """``a(u, v) = (curl u, curl v) + (u, v)``, ``l(v) = (f, v)``.

    Coercive on H(curl): one space, symmetric positive definite system.

    Args:
        dim: Physical dimension.
        f: The vector-valued source, ``f(x) -> (dim,)``.
    """

    def __init__(self, dim: int, f: Callable = None):
        super().__init__(dim=dim)
        self.f = f

    def bilinear_form(
        self, u: ParamFieldFunction, v: ParamFieldFunction
    ) -> ParamFieldFunction:
        """Compute ``(curl u, curl v) + (u, v)``.

        Args:
            u: The trial field.
            v: The test field.

        Returns:
            The bilinear form evaluated at ``u`` and ``v``.
        """
        # The curl is a scalar in 2D, a vector in 3D.
        curl_u, curl_v = u.curl("x"), v.curl("x")
        product = curl_u.dot(curl_v) if self.dim == 3 else curl_u * curl_v
        return u.dot(v) + product

    def linear_form(self, v: ParamFieldFunction) -> ParamFieldFunction:
        """Compute ``(f, v)``.

        Args:
            v: The test field.

        Returns:
            The linear form evaluated at ``v``.
        """
        if self.f is None:
            return 0.0 * v.dot(v)
        return v.dot(self.get_fields()["f"])
