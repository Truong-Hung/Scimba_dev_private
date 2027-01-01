"""Weak form of linear elasticity ``-div sigma(u) = f``.

``sigma(u) = 2 mu eps(u) + lambda tr(eps(u)) I`` on one ``"field"`` Lagrange
space, one equation per displacement component.
"""

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm


def lame_parameters(
    young: float, poisson: float, plane_stress: bool = False
) -> tuple[float, float]:
    """Lame coefficients ``(mu, lambda)`` from Young's modulus and Poisson's ratio.

    Args:
        young: Young's modulus ``E``.
        poisson: Poisson's ratio ``nu``.
        plane_stress: In 2D, zero out-of-plane stress (thin plate): ``lambda``
            becomes ``2 mu lambda / (lambda + 2 mu)``.

    Returns:
        The pair ``(mu, lambda)``.
    """
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    if plane_stress:
        lam = 2.0 * mu * lam / (lam + 2.0 * mu)
    return mu, lam


def mandel_basis(dim: int) -> np.ndarray:
    """Orthonormal basis of the symmetric ``dim x dim`` matrices (Mandel).

    Args:
        dim: Dimension (2 or 3).

    Returns:
        ``(dim (dim + 1) / 2, dim, dim)``: the diagonal unit matrices, then
        ``(e_i e_j^T + e_j e_i^T) / sqrt(2)`` ordered (12, 13, 23) in 3D.
    """
    basis = [np.diag(np.eye(dim)[i]) for i in range(dim)]
    for i, j in ((0, 1), (0, 2), (1, 2))[: dim * (dim - 1) // 2]:
        e = np.zeros((dim, dim))
        e[i, j] = e[j, i] = 1.0 / np.sqrt(2.0)
        basis.append(e)
    return np.stack(basis)


def isotropic_mandel_stiffness(dim: int, young: float, poisson: float) -> np.ndarray:
    """The Mandel matrix of an isotropic material (the homogeneous reference).

    Args:
        dim: Dimension.
        young: Young's modulus.
        poisson: Poisson's ratio.

    Returns:
        ``C_ab = E_a : C : E_b``.
    """
    mu, lam = lame_parameters(young, poisson)
    basis = mandel_basis(dim)
    trace = np.trace(basis, axis1=1, axis2=2)
    return 2.0 * mu * np.einsum("aij,bij->ab", basis, basis) + lam * np.outer(
        trace, trace
    )


class LinearElasticityWeakForm(AbstractWeakForm):
    """``a(u, v) = (sigma(u), eps(v))``, ``l(v) = (f, v)`` on one ``"field"`` space.

    Equation ``k`` is ``(sigma(u) grad v_k)_k``; ``strain`` and ``stress`` are
    public for post-processing.

    Args:
        dim: Physical dimension.
        f: Body force, ``f(x) -> (dim,)``; ``None`` for no body force.
        mu: First Lame coefficient (shear modulus).
        lam: Second Lame coefficient (see :func:`lame_parameters`).
        macro_strain: Constant symmetric ``(dim, dim)`` macroscopic strain
            ``E`` of a periodic homogenisation cell: the displacement is the
            periodic fluctuation and the load is ``-(sigma(E), eps(v))``
            (``l(v) = -sigma(E) : eps(v)``, added to the body force).
    """

    def __init__(
        self,
        dim: int,
        f: Callable | None = None,
        mu: float = 1.0,
        lam: float = 1.0,
        macro_strain: Any = None,
    ):
        super().__init__(dim=dim)
        self.f = f
        self.mu = mu
        self.lam = lam
        # Leading underscore: get_fields() would register a public attribute.
        self._macro_stress = None
        if macro_strain is not None:
            # A leaf (xp), traceable: one value per load case, the same
            # compiled solve, and a batch of strains under vmap.
            strain = scimba.xp.reshape(
                scimba.xp.asarray(macro_strain, dtype=float), (dim, dim)
            )
            self._macro_stress = 2.0 * mu * strain + lam * scimba.xp.trace(
                strain
            ) * scimba.xp.eye(dim)

    def strain(self, u: ParamFieldFunction) -> ParamMatrixFunction:
        """Symmetric gradient ``eps(u) = (grad u + grad u^T) / 2``.

        Args:
            u: The displacement field.

        Returns:
            The strain tensor, a ``(dim, dim)`` matrix-valued function.
        """
        jac = u.jacobian("x")
        return (jac + jac.T) * 0.5

    def stress(self, u: ParamFieldFunction) -> ParamMatrixFunction:
        """Cauchy stress ``sigma(u) = 2 mu eps(u) + lambda tr(eps(u)) I``.

        Args:
            u: The displacement field.

        Returns:
            The stress tensor, a ``(dim, dim)`` matrix-valued function.
        """
        eps = self.strain(u)
        identity = scimba.xp.eye(self.dim)
        return eps * (2.0 * self.mu) + eps.trace() * (self.lam * identity)

    def bilinear_form(
        self, u: ParamFieldFunction, v: ParamFieldFunction
    ) -> ParamVecFunction:
        """``sigma(u) : eps(v)``, one equation per test component.

        Args:
            u: The trial displacement.
            v: The test displacement.

        Returns:
            The ``dim`` equations ``(sigma(u) grad v_k)_k``.
        """
        sigma = self.stress(u)
        return ParamVecFunction.cat(
            [
                (sigma @ v.component(k).gradient("x")).component(k)
                for k in range(self.dim)
            ]
        )

    def linear_form(self, v: ParamFieldFunction) -> ParamVecFunction:
        """``f . v``, one equation per test component; zero without a body force.

        Args:
            v: The test displacement.

        Returns:
            The ``dim`` equations ``f_k v_k``.
        """
        if self._macro_stress is not None:
            # -sigma(E) : eps(v), equation k: -(sigma(E) grad v_k)_k.
            load = ParamVecFunction.cat(
                [
                    v.component(k).gradient("x").dot(-self._macro_stress[k])
                    for k in range(self.dim)
                ]
            )
            if self.f is None:
                return load
            return load + self.get_fields()["f"] * v
        if self.f is None:
            return v * 0.0
        return self.get_fields()["f"] * v
