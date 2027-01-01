"""Hyperelasticity in the reference configuration: ``min_u int W(I + grad u) - f.u``.

The weak form is the first variation of the stored energy (an
:class:`~.energy_weak_form.EnergyWeakForm`): ``(P(F) grad v_k)_k = f_k v_k``,
``P = dW/dF`` the first Piola-Kirchhoff stress, by automatic differentiation.
"""

from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.classical_weakform.energy_weak_form import (
    EnergyWeakForm,
)
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree


class _LameEnergy(KeyEquality, ScimbaPytree):
    """A stored energy of the two Lame coefficients.

    Args:
        mu: Shear modulus.
        lam: First Lame coefficient.
    """

    def __init__(self, mu: float, lam: float):
        self.mu = mu
        self.lam = lam

    def _eq_key(self) -> tuple:
        return self.mu, self.lam


class NeoHookean(_LameEnergy):
    """``W(F) = mu/2 (|F|^2 - d - 2 ln J) + lam/2 (ln J)^2``, ``J = det F``."""

    def __call__(self, F: Any) -> Any:  # noqa: N803
        """The stored energy at one deformation gradient ``(d, d)``."""
        d = F.shape[-1]
        log_j = scimba.xp.log(scimba.xp.linalg.det(F))
        return 0.5 * self.mu * (scimba.xp.sum(F * F) - d - 2.0 * log_j) + (
            0.5 * self.lam * log_j**2
        )


class SaintVenantKirchhoff(_LameEnergy):
    """``W(F) = mu E:E + lam/2 tr(E)^2``, ``E = (F^T F - I) / 2``."""

    def __call__(self, F: Any) -> Any:  # noqa: N803
        """The stored energy at one deformation gradient ``(d, d)``."""
        green = 0.5 * (F.T @ F - scimba.xp.eye(F.shape[-1]))
        return self.mu * scimba.xp.sum(green * green) + 0.5 * self.lam * (
            scimba.xp.trace(green) ** 2
        )


class _HyperelasticDensity(KeyEquality, ScimbaPytree):
    """``psi(x, u, G) = W(I + G) - f(x).u``."""

    def __init__(self, material: Callable, body_force: Callable | None):
        self.material = material
        self.body_force = body_force

    def _eq_key(self) -> tuple:
        return self.material, self.body_force

    def __call__(self, x: Any, u_val: Any, grad: Any) -> Any:
        energy = self.material(scimba.xp.eye(grad.shape[-1]) + grad)
        if self.body_force is None:
            return energy
        return energy - scimba.xp.dot(self.body_force(x), u_val)


class HyperelasticWeakForm(EnergyWeakForm):
    """Hyperelastic body under a dead body force, one ``"field"`` Lagrange space.

    Args:
        dim: Physical dimension.
        material: Stored energy ``W(F)`` (:class:`NeoHookean`,
            :class:`SaintVenantKirchhoff` or any callable of a ``(d, d)`` array).
        body_force: Dead body force ``f(x) -> (dim,)`` per reference volume,
            or ``None``.
    """

    def __init__(
        self, dim: int, material: Callable, body_force: Callable | None = None
    ):
        super().__init__(dim, _HyperelasticDensity(material, body_force))
        self._material = material

    @property
    def material(self) -> Callable:
        """The stored energy ``W(F)``."""
        return self._material

    def deformation_gradient(self, u: ParamFieldFunction) -> ParamMatrixFunction:
        """``F = I + grad u``.

        Args:
            u: The displacement.

        Returns:
            ``F`` as a matrix-valued function.
        """
        return u.jacobian("x") + scimba.xp.eye(self.dim)

    def first_piola(self, u: ParamFieldFunction) -> ParamMatrixFunction:
        """``P = dW/dF``, the first Piola-Kirchhoff stress.

        Args:
            u: The displacement.

        Returns:
            ``P`` as a matrix-valued function.
        """
        F = self.deformation_gradient(u)  # noqa: N806
        material = self._material
        return ParamMatrixFunction(
            u.dims, lambda *a: scimba.grad(material)(F(*a)), f_type=u.f_type
        )

    def cauchy_stress(self, u: ParamFieldFunction) -> ParamMatrixFunction:
        """``sigma = P F^T / J``, the Cauchy stress.

        Args:
            u: The displacement.

        Returns:
            ``sigma`` as a matrix-valued function.
        """
        F = self.deformation_gradient(u)  # noqa: N806
        material = self._material

        def sigma(*a: Any) -> Any:
            f = F(*a)
            return scimba.grad(material)(f) @ f.T / scimba.xp.linalg.det(f)

        return ParamMatrixFunction(u.dims, sigma, f_type=u.f_type)
