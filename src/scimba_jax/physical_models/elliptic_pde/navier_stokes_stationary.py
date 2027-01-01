"""Stationary Stokes, Navier-Stokes and Boussinesq Navier-Stokes PINN models.

Variable layouts (``mode``): ``"vec"`` (one network ``[u, p(, T)]``),
``"field_scalar"`` (a field network for u, scalars for p and T), ``"scalar"``
(one scalar network per variable).
"""

from __future__ import annotations

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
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

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_scalar_param(
    value: float,
    ref_var: PARAM_FUNC_TYPE,
    mu_idx: int | None,
) -> float | ParamScalarFunction:
    """Return a scalar parameter as a float or a ParamScalarFunction."""
    if mu_idx is not None:
        pos = ref_var.argnums["mu"]
        return ParamScalarFunction(
            ref_var.dims,
            lambda *args, _i=mu_idx: args[pos][_i : _i + 1],
            f_type=ref_var.f_type,
        )
    return value


# ──────────────────────────────────────────────────────────────────────────────
# Variable extraction helpers (per mode)
# ──────────────────────────────────────────────────────────────────────────────


def _extract_u_p(
    vars: list, mode: str, dim: int
) -> tuple[ParamFieldFunction, ParamScalarFunction]:
    """Return (u, p) from the variable list according to the mode."""
    if mode == "vec":
        uup = vars[0]
        u_comps = [uup.component(i) for i in range(dim)]
        u = ParamFieldFunction.cat(u_comps, main_var="x")
        p = uup.component(dim)
    elif mode == "field_scalar":
        u = vars[0]  # ParamFieldFunction, size=dim
        p = vars[1]  # ParamScalarFunction
    else:  # "scalar"
        u_comps = [vars[i] for i in range(dim)]
        u = ParamFieldFunction.cat(u_comps, main_var="x")
        p = vars[dim]
    return u, p


def _extract_u_p_t(
    vars: list, mode: str, dim: int
) -> tuple[ParamFieldFunction, ParamScalarFunction, ParamScalarFunction]:
    """Return (u, p, T) for the thermal case."""
    u, p = _extract_u_p(vars, mode, dim)
    if mode == "vec":
        T = vars[0].component(dim + 1)
    elif mode == "field_scalar":
        T = vars[2]
    else:
        T = vars[dim + 1]
    return u, p, T


# ──────────────────────────────────────────────────────────────────────────────
# Interior residuals
# ──────────────────────────────────────────────────────────────────────────────


class StokesResidual(InteriorResidual):
    """Interior residual for stationary Stokes: -ν∆u + ∇p = f,  ∇·u = 0.

    Args:
        domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity (fixed float).
        nu_mu_idx: If set, ν is read from ``mu[nu_mu_idx]`` (parametric PINN).
        mode: ``"vec"``, ``"field_scalar"``, or ``"scalar"``.
        f_rhs: Body force ``(x, mu) -> scimba.xp.ndarray`` of shape ``(dim+1,)``.
        model_type: Variable type string (default ``"x"``).
    """

    nu: float = 1.0
    nu_mu_idx: int | None
    mode: str = "vec"

    def __init__(
        self,
        domain: VolumetricDomain,
        dim: int = 2,
        nu: float = 1.0,
        nu_mu_idx: int | None = None,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(
            domain=domain, size=dim + 1, model_type=model_type, f_rhs=f_rhs
        )
        self.nu = nu
        self.nu_mu_idx = nu_mu_idx
        self.dim = dim
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the Stokes momentum + continuity residual.

        Args:
            *vars: The network variables (u and p in layout order).

        Returns:
            The Stokes momentum and continuity residual vector.
        """
        u, p = _extract_u_p(vars, self.mode, self.dim)
        nu = _resolve_scalar_param(self.nu, u, self.nu_mu_idx)
        lap_u = u.laplacian("x")
        momentum = [
            -nu * lap_u.component(i) + p.partial_derivative("x", i)
            for i in range(self.dim)
        ]
        return ParamVecFunction.cat(momentum + [u.divergence("x")])


class NavierStokesResidual(InteriorResidual):
    """Interior residual for stationary NS: (u·∇)u - ν∆u + ∇p = f,  ∇·u = 0.

    Args:
        domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity (fixed float).
        nu_mu_idx: If set, ν from ``mu[nu_mu_idx]`` (parametric PINN).
        mode: ``"vec"``, ``"field_scalar"``, or ``"scalar"``.
        f_rhs: Body force. Defaults to zero.
        model_type: Variable type string (default ``"x"``).
    """

    nu: float = 1.0
    nu_mu_idx: int | None
    mode: str = "vec"

    def __init__(
        self,
        domain: VolumetricDomain,
        dim: int = 2,
        nu: float = 1.0,
        nu_mu_idx: int | None = None,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(
            domain=domain, size=dim + 1, model_type=model_type, f_rhs=f_rhs
        )
        self.nu = nu
        self.nu_mu_idx = nu_mu_idx
        self.dim = dim
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the Navier-Stokes momentum + continuity residual.

        Args:
            *vars: The network variables (u and p in layout order).

        Returns:
            The Navier-Stokes momentum and continuity residual vector.
        """
        u, p = _extract_u_p(vars, self.mode, self.dim)
        nu = _resolve_scalar_param(self.nu, u, self.nu_mu_idx)
        lap_u = u.laplacian("x")
        momentum = [
            u.component(i).advection("x", u)
            - nu * lap_u.component(i)
            + p.partial_derivative("x", i)
            for i in range(self.dim)
        ]
        return ParamVecFunction.cat(momentum + [u.divergence("x")])


class NavierStokesThermalResidual(InteriorResidual):
    """Interior residual for Boussinesq NS + energy equation.

    * (u·∇)u - ν∆u + ∇p = f - α(T - T_ref)g

    With the default ``g = (0, …, 0, -1)`` the buoyancy ``-α(T - T_ref)g``
    pushes warm fluid (``T > T_ref``) upwards.
    * ∇·u = 0
    * (u·∇)T - κ∆T = Q

    Args:
        domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity (fixed float).
        kappa: Thermal diffusivity (fixed float).
        alpha: Thermal expansion coefficient (fixed float).
        T_ref: Reference temperature for buoyancy.
        gravity: Gravity vector of shape ``(dim,)``. Default: ``(0,…,0,-1)``.
        nu_mu_idx: Parametric viscosity index into ``mu``, or ``None``.
        kappa_mu_idx: Parametric diffusivity index into ``mu``, or ``None``.
        alpha_mu_idx: Parametric expansion coefficient index into ``mu``,
            or ``None``.
        mode: ``"vec"``, ``"field_scalar"``, or ``"scalar"``.
        f_rhs: Source ``(x, mu) -> scimba.xp.ndarray`` of shape ``(dim+2,)``.
        model_type: Variable type string (default ``"x"``).
    """

    nu: float = 1.0
    kappa: float = 1.0
    alpha: float = 0.0
    T_ref: float = 0.0
    gravity: tuple = ()
    nu_mu_idx: int | None
    kappa_mu_idx: int | None
    alpha_mu_idx: int | None
    mode: str = "vec"

    def __init__(
        self,
        domain: VolumetricDomain,
        dim: int = 2,
        nu: float = 1.0,
        kappa: float = 1.0,
        alpha: float = 0.0,
        T_ref: float = 0.0,  # noqa: N803
        gravity: tuple | None = None,
        nu_mu_idx: int | None = None,
        kappa_mu_idx: int | None = None,
        alpha_mu_idx: int | None = None,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(
            domain=domain, size=dim + 2, model_type=model_type, f_rhs=f_rhs
        )
        self.nu = nu
        self.kappa = kappa
        self.alpha = alpha
        self.T_ref = T_ref
        self.gravity = (
            tuple(gravity) if gravity is not None else tuple([0.0] * (dim - 1) + [-1.0])
        )
        self.nu_mu_idx = nu_mu_idx
        self.kappa_mu_idx = kappa_mu_idx
        self.alpha_mu_idx = alpha_mu_idx
        self.dim = dim
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the Boussinesq momentum, continuity and energy residual.

        Args:
            *vars: The network variables (u, p, T in layout order).

        Returns:
            The momentum, continuity, and energy residual vector.
        """
        u, p, T = _extract_u_p_t(vars, self.mode, self.dim)
        nu = _resolve_scalar_param(self.nu, u, self.nu_mu_idx)
        kappa = _resolve_scalar_param(self.kappa, u, self.kappa_mu_idx)
        alpha = _resolve_scalar_param(self.alpha, u, self.alpha_mu_idx)
        lap_u = u.laplacian("x")
        buoyancy = alpha * (T - self.T_ref)
        momentum = [
            u.component(i).advection("x", u)
            - nu * lap_u.component(i)
            + p.partial_derivative("x", i)
            + buoyancy * self.gravity[i]
            for i in range(self.dim)
        ]
        energy = T.advection("x", u) - kappa * T.laplacian("x")
        return ParamVecFunction.cat(momentum + [u.divergence("x"), energy])


# ──────────────────────────────────────────────────────────────────────────────
# Private default BC helpers
# ──────────────────────────────────────────────────────────────────────────────


class _NoSlipResidual(BoundaryResidual):
    """No-slip BC: u = 0.

    Args:
        domain: Boundary domains (label to boundary domain mapping).
        dim: Spatial dimension (2 or 3).
        mode: Variable layout (``"vec"``, ``"field_scalar"``, or ``"scalar"``).
        model_type: Variable type string (default ``"x"``).
    """

    _ns_dim: int = 2
    _ns_mode: str = "vec"

    def __init__(
        self,
        domain: DICT_OF_DOMAINS_TYPE,
        dim: int = 2,
        mode: str = "vec",
        model_type: str = "x",
    ):
        super().__init__(domain=domain, size=dim, model_type=model_type)
        self._ns_dim = dim
        self._ns_mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        u, _ = _extract_u_p(vars, self._ns_mode, self._ns_dim)
        return u


class _TemperatureZeroResidual(BoundaryResidual):
    """Homogeneous Dirichlet BC on temperature: T = 0.

    Args:
        domain: Boundary domains (label to boundary domain mapping).
        dim: Spatial dimension (2 or 3).
        mode: Variable layout (``"vec"``, ``"field_scalar"``, or ``"scalar"``).
        model_type: Variable type string (default ``"x"``).
    """

    _ns_dim: int = 2
    _ns_mode: str = "vec"

    def __init__(
        self,
        domain: DICT_OF_DOMAINS_TYPE,
        dim: int = 2,
        mode: str = "vec",
        model_type: str = "x",
    ):
        super().__init__(domain=domain, size=1, model_type=model_type)
        self._ns_dim = dim
        self._ns_mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        _, _, T = _extract_u_p_t(vars, self._ns_mode, self._ns_dim)
        return T


def _default_noslip_bc(boundaries, dim, mode):
    return {
        label: _NoSlipResidual(domain=boundaries[label], dim=dim, mode=mode)
        for label in boundaries
    }


# ──────────────────────────────────────────────────────────────────────────────
# High-level models
# ──────────────────────────────────────────────────────────────────────────────


class StokesND(AbstractPhysicalModel):
    """Stationary Stokes on a volumetric domain.

    Args:
        main_domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity.
        mode: Variable layout, ``"vec"``, ``"field_scalar"`` or ``"scalar"``.
        f_rhs: Body force.
        bc_residuals: Custom BC dict. If ``None``, no-slip Dirichlet on all walls.
        model_type: Variable type string (default ``"x"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        dim: int = 2,
        nu: float = 1.0,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc_residuals: dict[str, BoundaryResidual] | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            main_domain.get_label(): StokesResidual(
                domain=main_domain,
                dim=dim,
                nu=nu,
                mode=mode,
                f_rhs=f_rhs,
                model_type=model_type,
            )
        }
        self.physical_residuals.update(
            bc_residuals
            if bc_residuals is not None
            else _default_noslip_bc(self.boundaries, dim, mode)
        )


class NavierStokesND(AbstractPhysicalModel):
    """Stationary Navier-Stokes on a volumetric domain.

    Args:
        main_domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity.
        mode: Variable layout, ``"vec"``, ``"field_scalar"`` or ``"scalar"``.
        f_rhs: Body force.
        bc_residuals: Custom BC dict. If ``None``, no-slip Dirichlet on all walls.
        model_type: Variable type string (default ``"x"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        dim: int = 2,
        nu: float = 1.0,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc_residuals: dict[str, BoundaryResidual] | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            main_domain.get_label(): NavierStokesResidual(
                domain=main_domain,
                dim=dim,
                nu=nu,
                mode=mode,
                f_rhs=f_rhs,
                model_type=model_type,
            )
        }
        self.physical_residuals.update(
            bc_residuals
            if bc_residuals is not None
            else _default_noslip_bc(self.boundaries, dim, mode)
        )


class NavierStokesThermalND(AbstractPhysicalModel):
    """Stationary NS + Boussinesq thermal coupling.

    Args:
        main_domain: Volumetric domain.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity.
        kappa: Thermal diffusivity.
        alpha: Thermal expansion coefficient.
        T_ref: Reference temperature for buoyancy.
        gravity: Gravity vector of shape ``(dim,)``.
        mode: Variable layout, ``"vec"``, ``"field_scalar"`` or ``"scalar"``.
        f_rhs: Combined source ``(x, mu) -> [f_momentum..., Q]``.
        bc_residuals: Custom BC dict. If ``None``, no-slip + homogeneous T on
            all walls.
        model_type: Variable type string (default ``"x"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        dim: int = 2,
        nu: float = 1.0,
        kappa: float = 1.0,
        alpha: float = 0.0,
        T_ref: float = 0.0,  # noqa: N803
        gravity: tuple | None = None,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc_residuals: dict[str, BoundaryResidual] | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            main_domain.get_label(): NavierStokesThermalResidual(
                domain=main_domain,
                dim=dim,
                nu=nu,
                kappa=kappa,
                alpha=alpha,
                T_ref=T_ref,
                gravity=gravity,
                mode=mode,
                f_rhs=f_rhs,
                model_type=model_type,
            )
        }
        if bc_residuals is not None:
            self.physical_residuals.update(bc_residuals)
        else:
            for label in self.boundaries:
                self.physical_residuals[label + "_vel"] = _NoSlipResidual(
                    domain=self.boundaries[label],
                    dim=dim,
                    mode=mode,
                    model_type=model_type,
                )
                self.physical_residuals[label + "_T"] = _TemperatureZeroResidual(
                    domain=self.boundaries[label],
                    dim=dim,
                    mode=mode,
                    model_type=model_type,
                )
