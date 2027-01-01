"""Linear elasticity in strong form, for collocation and PINNs.

    -div sigma(u) = f,   sigma(u) = 2 mu eps(u) + lambda tr(eps(u)) I,
    eps(u) = (grad u + grad u^T) / 2,

with constant Lame coefficients, so ``-div sigma = -mu lap u - (lambda + mu)
grad div u``. The displacement is one field variable with ``dim`` components
(a ``"field"`` basis or network). The boundary conditions are keyed by
boundary group: a prescribed displacement (``DirichletResidual``) or a
prescribed traction ``sigma(u) n`` (``TractionResidual``).
"""

from __future__ import annotations

from typing import Any

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    DICT_OF_DOMAINS_TYPE,
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    BoundaryResidual,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual


def _components(vars: tuple, dim: int) -> list[ParamScalarFunction]:
    """The displacement components of the one field variable."""
    u = vars[0]
    return [u.component(i) for i in range(dim)]


def _divergence(u: list[ParamScalarFunction]) -> ParamScalarFunction:
    div = u[0].partial_derivative("x", 0)
    for j in range(1, len(u)):
        div = div + u[j].partial_derivative("x", j)
    return div


class LinearElasticityResidual(InteriorResidual):
    """Interior residual ``-mu lap u - (lambda + mu) grad div u = f``.

    Args:
        domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        mu: Shear modulus.
        lam: First Lame coefficient.
        f_rhs: Body force ``(x, mu) -> (dim,)``, or None for zero.
        model_type: Variable type string (default ``"x"``).
    """

    mu: float = 1.0
    lam: float = 1.0

    def __init__(
        self,
        domain: VolumetricDomain,
        dim: int = 2,
        mu: float = 1.0,
        lam: float = 1.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(domain=domain, size=dim, model_type=model_type, f_rhs=f_rhs)
        self.dim = dim
        self.mu = mu
        self.lam = lam

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``-div sigma(u)``, one equation per component.

        Args:
            *vars: The displacement field.

        Returns:
            The vector residual.
        """
        u = _components(vars, self.dim)
        div = _divergence(u)
        return ParamVecFunction.cat(
            [
                -self.mu * u[i].laplacian("x")
                - (self.lam + self.mu) * div.partial_derivative("x", i)
                for i in range(self.dim)
            ]
        )


class TractionResidual(BoundaryResidual):
    """Boundary residual ``sigma(u) n = t``.

    Args:
        domain: Boundary domains (label to boundary domain mapping).
        dim: Spatial dimension (2 or 3).
        mu: Shear modulus.
        lam: First Lame coefficient.
        f_rhs: Prescribed traction ``(x, n, mu) -> (dim,)``, or None for a
            free surface.
        model_type: Variable type string (default ``"x"``).
    """

    mu: float = 1.0
    lam: float = 1.0

    def __init__(
        self,
        domain: DICT_OF_DOMAINS_TYPE,
        dim: int = 2,
        mu: float = 1.0,
        lam: float = 1.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(domain=domain, size=dim, model_type=model_type, f_rhs=f_rhs)
        self.dim = dim
        self.mu = mu
        self.lam = lam

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``(sigma(u) n)_i = mu (d_j u_i + d_i u_j) n_j + lambda div(u) n_i``.

        Args:
            *vars: The displacement field on the boundary (with normals).

        Returns:
            The traction, one equation per component.
        """
        u = _components(vars, self.dim)
        ref = u[0]
        n = [
            ParamScalarFunction(
                ref.dims,
                lambda *args, _j=j: args[ref.argnums["n"]][..., _j : _j + 1],
                f_type=ref.f_type,
            )
            for j in range(self.dim)
        ]
        div = _divergence(u)
        traction = []
        for i in range(self.dim):
            t_i = self.lam * div * n[i]
            for j in range(self.dim):
                shear = u[i].partial_derivative("x", j) + u[j].partial_derivative(
                    "x", i
                )
                t_i = t_i + self.mu * shear * n[j]
            traction.append(t_i)
        return ParamVecFunction.cat(traction)


class LinearElasticityND(AbstractPhysicalModel):
    """Linear elasticity on a volumetric domain, conditions per boundary group.

    The groups are the domain's (``set_boundaries_dict``, e.g. ``{"west":
    ["west"], ...}`` on a ``Square2D``); every group needs a condition.

    Args:
        main_domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        mu: Shear modulus.
        lam: First Lame coefficient.
        f_rhs: Body force ``(x, mu) -> (dim,)``, or None for zero.
        displacement: ``{group: g}``, prescribed ``u = g(x, n, mu)``.
        traction: ``{group: t}``, prescribed ``sigma(u) n = t(x, n, mu)``;
            ``None`` as a value for a free surface.
        model_type: Variable type string (default ``"x"``).

    Raises:
        ValueError: If a boundary group has no condition, or two.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        dim: int = 2,
        mu: float = 1.0,
        lam: float = 1.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        displacement: dict[str, Any] | None = None,
        traction: dict[str, Any] | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        displacement = displacement or {}
        traction = traction or {}
        both = set(displacement) & set(traction)
        missing = set(self.boundaries) - set(displacement) - set(traction)
        if both or missing:
            raise ValueError(
                f"one condition per boundary group: {sorted(both)} have two, "
                f"{sorted(missing)} none (groups: {sorted(self.boundaries)})."
            )
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            main_domain.get_label(): LinearElasticityResidual(
                main_domain, dim, mu, lam, f_rhs, model_type
            )
        }
        for label, g in displacement.items():
            self.physical_residuals[label] = DirichletResidual(
                domain=self.boundaries[label],
                size=dim,
                model_type=model_type,
                f_rhs=g,
            )
        for label, t in traction.items():
            self.physical_residuals[label] = TractionResidual(
                self.boundaries[label], dim, mu, lam, t, model_type
            )
