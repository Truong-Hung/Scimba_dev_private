"""Frictionless contact with a rigid obstacle, as a boundary energy.

Signorini conditions ``g >= 0``, ``p >= 0``, ``p g = 0`` on the boundary, with
``g`` the gap of the current position ``x + u`` and ``p`` the nominal contact
pressure (per reference area).
"""

from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.classical_weakform.energy_weak_form import (
    _first_variation,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryWeakForm,
)


class Contact(AbstractBoundaryWeakForm):
    """Energy ``int (p^2 - s^2) / (2 k) ds``, ``p = max(0, -k g(x + u) - s)``.

    ``k = sigma / h`` and ``s`` is the normal stress ``nu . P n`` (``nu = -grad g``):
    Nitsche's method, consistent. Without ``material``, ``s = 0``: a penalty.

    Args:
        gap: Signed distance to the obstacle, ``y -> scalar``, positive outside
            it. A :class:`~scimba_jax.utils.functional_fields.ParametricField`
            keeps its parameters as leaves (an obstacle moved without
            recompiling).
        sigma: Penalty coefficient, a stress: large against the elastic moduli.
        material: Stored energy ``W(F)`` of the interior form, for Nitsche's
            terms; ``None`` for the penalty.
        dim: Physical dimension, optional.
    """

    def __init__(
        self,
        gap: Callable,
        sigma: float,
        material: Callable | None = None,
        dim: int | None = None,
    ):
        super().__init__(dim=dim)
        self.sigma = sigma
        # Leading underscore: called directly, not wrapped by get_fields().
        self._gap = gap
        self._material = material

    def _normal_stress(self, y: Any, n: Any, grad: Any) -> Any:
        """``s = nu . P n``, zero for the penalty."""
        if self._material is None:
            return 0.0
        piola = scimba.grad(self._material)(scimba.xp.eye(n.shape[-1]) + grad)
        return -scimba.xp.dot(scimba.grad(self._gap)(y), piola @ n)

    def pressure(self, x: Any, n: Any, h: Any, u_val: Any, grad: Any) -> Any:
        """The contact pressure ``p`` at one boundary point.

        Args:
            x: The point.
            n: The outward unit normal there (reference configuration).
            h: The local mesh size.
            u_val: The displacement.
            grad: Its gradient, ``(dim, dim)``.

        Returns:
            ``max(0, -k g(x + u) - s)``.
        """
        y = x + u_val
        trial = -self.sigma / h * self._gap(y) - self._normal_stress(y, n, grad)
        return scimba.xp.maximum(trial, 0.0)

    def _energy(self, x: Any, n: Any, h: Any, u_val: Any, grad: Any) -> Any:
        """``(p^2 - s^2) / (2 k)``."""
        s = self._normal_stress(x + u_val, n, grad)
        p = self.pressure(x, n, h, u_val, grad)
        return 0.5 * h / self.sigma * (p * p - s * s)

    def bilinear_form(
        self, u: ParamFieldFunction, v: ParamFieldFunction
    ) -> ParamVecFunction:
        """The first variation of the contact energy.

        Args:
            u: The trial field (its signature carries the normal and ``h``).
            v: The test field.

        Returns:
            One equation per component.
        """
        x, n, h = (u.argnums[name] for name in ("x", "n", "h"))
        return _first_variation(u, v, self._energy, lambda a: (a[x], a[n], a[h][0]))
