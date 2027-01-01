"""Weak forms of a variational problem: the first variation of an energy density.

The problem is ``min_u Pi(u)``, ``Pi(u) = int psi(x, u, grad u) dx + int_bnd
phi(x, n, u, grad u) ds``. Its weak form is the first variation
``dPi(u)[v] = 0``: equation ``k`` reads ``dpsi/du_k v_k + dpsi/dG_k . grad v_k``
(``G = grad u``, row ``k`` the gradient of component ``k``), the derivatives of
the density taken by automatic differentiation at each quadrature point.
"""

from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryWeakForm,
)


def _first_variation(
    u: ParamFieldFunction, v: ParamFieldFunction, density: Callable, extra: Callable
) -> ParamVecFunction:
    """``dpsi/du_k v_k + (dpsi/dG grad v_k)_k`` for every component ``k``.

    ``density(*extra(args), u_val, G)`` is the scalar density, ``extra`` picks
    its leading arguments (the point, the normal) from the trial's arguments.
    """
    jac = u.jacobian("x")

    def d_value(*args: Any) -> Any:
        return scimba.grad(lambda w: density(*extra(args), w, jac(*args)))(u(*args))

    def d_gradient(*args: Any) -> Any:
        return scimba.grad(lambda g: density(*extra(args), u(*args), g))(jac(*args))

    du = ParamFieldFunction(u.dims, d_value, f_type=u.f_type)
    dg = ParamMatrixFunction(u.dims, d_gradient, f_type=u.f_type)
    return ParamVecFunction.cat(
        [
            du.component(k) * v.component(k)
            + (dg @ v.component(k).gradient("x")).component(k)
            for k in range(v.size)
        ]
    )


class EnergyWeakForm(AbstractWeakForm):
    """``dPi(u)[v]`` of ``Pi(u) = int psi(x, u, grad u) dx`` on one ``"field"`` space.

    Args:
        dim: Physical dimension.
        density: ``psi(x, u_val, G) -> scalar``, ``u_val`` of shape
            ``(n_comp,)`` and ``G = grad u`` of shape ``(n_comp, dim)``. A
            :class:`~scimba_jax.utils.functional_fields.ParametricField` keeps
            its parameters as leaves (a load changed without recompiling).
    """

    def __init__(self, dim: int, density: Callable):
        super().__init__(dim=dim)
        # Leading underscore: called directly, not wrapped by get_fields().
        self._density = density

    @property
    def density(self) -> Callable:
        """The energy density ``psi(x, u_val, G)``."""
        return self._density

    def bilinear_form(
        self, u: ParamFieldFunction, v: ParamFieldFunction
    ) -> ParamVecFunction:
        """The first variation of the energy, one equation per component.

        Args:
            u: The trial field.
            v: The test field.

        Returns:
            The equations ``dpsi/du_k v_k + dpsi/dG_k . grad v_k``.
        """
        x_slot = u.argnums["x"]
        return _first_variation(u, v, self._density, lambda a: (a[x_slot],))

    def linear_form(self, v: ParamFieldFunction) -> ParamVecFunction:
        """Zero: every load is part of the density.

        Args:
            v: The test field.

        Returns:
            ``0 v``.
        """
        return v * 0.0


class EnergyBoundaryWeakForm(AbstractBoundaryWeakForm):
    """``dPi(u)[v]`` of a boundary energy ``int phi(x, n, u, grad u) ds``.

    Args:
        density: ``phi(x, n, u_val, G) -> scalar``, ``n`` the outward unit
            normal of the mesh (reference configuration).
        dim: Physical dimension, optional.
    """

    def __init__(self, density: Callable, dim: int | None = None):
        super().__init__(dim=dim)
        self._density = density

    @property
    def density(self) -> Callable:
        """The boundary energy density ``phi(x, n, u_val, G)``."""
        return self._density

    def bilinear_form(
        self, u: ParamFieldFunction, v: ParamFieldFunction
    ) -> ParamVecFunction:
        """The first variation of the boundary energy.

        Args:
            u: The trial field (its signature carries the normal).
            v: The test field.

        Returns:
            One equation per component.
        """
        x_slot, n_slot = u.argnums["x"], u.argnums["n"]
        return _first_variation(u, v, self._density, lambda a: (a[x_slot], a[n_slot]))
