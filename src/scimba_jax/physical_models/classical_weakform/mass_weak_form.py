"""Weak form of the mass operator ``(c u, v)``, scalar or vector."""

from typing import Any

from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm


class MassWeakForm(AbstractWeakForm):
    """``a(u, v) = c (u, v)``, the linear form zero.

    For any space, scalar, vector or field.

    Args:
        dim: Physical dimension.
        coefficient: The constant ``c``.
    """

    def __init__(self, dim: int, coefficient: float = 1.0):
        super().__init__(dim=dim)
        self.coefficient = coefficient

    def bilinear_form(self, u: Any, v: Any) -> Any:
        """``c u . v``.

        Args:
            u: Trial function.
            v: Test function.

        Returns:
            The integrand.
        """
        return self.coefficient * (u * v)

    def linear_form(self, v: Any) -> Any:
        """Zero.

        Args:
            v: Test function.

        Returns:
            ``0 * v``.
        """
        return 0.0 * v
