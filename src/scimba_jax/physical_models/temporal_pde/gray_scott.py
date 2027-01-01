"""Gray-Scott reaction-diffusion system.

∂_t u = D_u Δu - uv² + F(1 - u)
∂_t v = D_v Δv + uv² - (F + k)v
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
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    BoundaryResidual,
    InitialResidual,
    InteriorResidual,
)

# Shared helpers


def _gs_pde(u, v, D_u, D_v, F, k, c_u=1.0, c_v=1.0):  # noqa: N803
    uv2 = u * v**2
    res_u = u.d_t() - D_u * u.laplacian("x") + c_u * uv2 - F * (1.0 - u)
    res_v = v.d_t() - D_v * v.laplacian("x") - c_v * uv2 + (F + k) * v
    return ParamVecFunction.cat([res_u, res_v])


def _gs_pde_vec(
    uv: ParamVecFunction,
    D_u: float,  # noqa: N803
    D_v: float,  # noqa: N803
    F: float,  # noqa: N803
    k: float,
    c_u: float = 1.0,
    c_v: float = 1.0,
) -> ParamVecFunction:
    """Vectorial variant: single hessian call on the 2-output network."""
    lap = uv.laplacian("x")  # one hessian → [Δu, Δv]
    dt = uv.d_t()  # one jacrev  → [∂_t u, ∂_t v]
    u, v = uv.component(0), uv.component(1)
    lap_u, lap_v = lap.component(0), lap.component(1)
    dt_u, dt_v = dt.component(0), dt.component(1)
    uv2 = u * v**2
    res_u = dt_u - D_u * lap_u + c_u * uv2 - F * (1.0 - u)
    res_v = dt_v - D_v * lap_v - c_v * uv2 + (F + k) * v
    return ParamVecFunction.cat([res_u, res_v])


def _gs_neumann(u, v):
    n_model = ParamFieldFunction(u.dims, lambda *args: args[u.argnums["n"]], u.f_type)
    return ParamVecFunction.cat(
        [u.gradient("x").dot(n_model), v.gradient("x").dot(n_model)]
    )


# Interior residual


class GrayScottResidual(InteriorResidual):
    """Interior residual for the Gray-Scott system.

    Args:
        domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        f_rhs: Optional source term.
        D_u: Diffusion coefficient for u.
        D_v: Diffusion coefficient for v.
        F: Feed rate.
        k: Kill rate.
        c_u: Reaction coefficient for the u equation.
        c_v: Reaction coefficient for the v equation.
        mode: "single" (one 2-output network) or "two" (two scalar networks).
        model_type: The model type ("t_x" by default).
    """

    D_u: float
    D_v: float
    F: float
    k: float
    c_u: float
    c_v: float
    mode: str

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        D_u: float = 2e-5,  # noqa: N803
        D_v: float = 1e-5,  # noqa: N803
        F: float = 0.04,  # noqa: N803
        k: float = 0.06,  # noqa: N803
        c_u: float = 1.0,
        c_v: float = 1.0,
        mode: str = "two",
        model_type: str = "t_x",
    ):
        super().__init__(
            domain=domain,
            size=2,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.D_u = D_u
        self.D_v = D_v
        self.F = F
        self.k = k
        self.c_u = c_u
        self.c_v = c_v
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the Gray-Scott interior residual, ``single`` or ``two`` networks.

        Args:
            *vars: The network variables (one or two networks depending on mode).

        Returns:
            The interior residual as a ParamVecFunction.
        """
        # Dispatch in a method: a stored bound method breaks treedef equality.
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return _gs_pde_vec(
            vars[0], self.D_u, self.D_v, self.F, self.k, self.c_u, self.c_v
        )

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        u, v = vars[0], vars[1]
        assert isinstance(u, ParamScalarFunction) and isinstance(v, ParamScalarFunction)
        return _gs_pde(u, v, self.D_u, self.D_v, self.F, self.k, self.c_u, self.c_v)


# Boundary residuals


class GrayScottDirichletResidual(BoundaryResidual):
    """Dirichlet BC: u = g_u, v = g_v.

    Args:
        domain: The boundary domain (a dict of domain labels).
        model_type: The model type ("t_x" by default).
        f_rhs: Optional boundary source term.
        mode: "single" (one 2-output network) or "two" (two scalar networks).
        time_domain: The time domain, or ``None`` for a steady problem.
    """

    mode: str

    def __init__(
        self,
        domain: dict,
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        mode: str = "two",
        time_domain: tuple[float, ...] | None = None,
    ):
        super().__init__(
            domain=domain,
            size=2,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the Dirichlet residual, ``single`` or ``two`` networks.

        Args:
            *vars: The network variables.

        Returns:
            The Dirichlet boundary residual as a ParamVecFunction.
        """
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return vars[0]

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return ParamVecFunction.cat([vars[0], vars[1]])


class GrayScottNeumannResidual(BoundaryResidual):
    """Neumann BC: ∂_n u = g_u, ∂_n v = g_v (typically 0 for no-flux).

    Args:
        domain: The boundary domain (a dict of domain labels).
        model_type: The model type ("t_x" by default).
        f_rhs: Optional boundary source term.
        mode: "single" (one 2-output network) or "two" (two scalar networks).
        time_domain: The time domain, or ``None`` for a steady problem.
    """

    mode: str

    def __init__(
        self,
        domain: dict,
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        mode: str = "two",
        time_domain: tuple[float, ...] | None = None,
    ):
        super().__init__(
            domain=domain,
            size=2,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the Neumann residual, ``single`` or ``two`` networks.

        Args:
            *vars: The network variables.

        Returns:
            The Neumann boundary residual as a ParamVecFunction.
        """
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        uv = vars[0]
        return _gs_neumann(uv.component(0), uv.component(1))

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return _gs_neumann(vars[0], vars[1])


# Initial condition residual


class GrayScottICResidual(InitialResidual):
    """IC residual: u(t0) = u0, v(t0) = v0.

    Args:
        domain: Spatial domain.
        time_domain: Initial time (single-element tuple ``(t0,)``).
        model_type: The model type ("t_x" by default).
        f_rhs: Optional source term.
        mode: "single" (one 2-output network) or "two" (two scalar networks).
    """

    mode: str

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float],
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        mode: str = "two",
    ):
        super().__init__(
            domain=domain,
            time_domain=time_domain,
            size=2,
            model_type=model_type,
            f_rhs=f_rhs,
        )
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the initial-condition residual, ``single`` or ``two`` networks.

        Args:
            *vars: The network variables.

        Returns:
            The initial-condition residual as a ParamVecFunction.
        """
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return vars[0].set_t_0(self.time_domain[0])

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        t0 = self.time_domain[0]
        return ParamVecFunction.cat([vars[0].set_t_0(t0), vars[1].set_t_0(t0)])


# Model

_BC_CLASSES = {
    "dirichlet": GrayScottDirichletResidual,
    "weak": GrayScottDirichletResidual,
    "neumann": GrayScottNeumannResidual,
}


class GrayScottND(AbstractPhysicalModel):
    """Gray-Scott reaction-diffusion system on a n-D domain.

    Args:
        main_domain: Spatial domain.
        time_domain: Time interval.
        f_rhs: Optional source term.
        D_u: Diffusion coefficient for u.
        D_v: Diffusion coefficient for v.
        F: Feed rate.
        k: Kill rate.
        c_u: Reaction coefficient for the u equation.
        c_v: Reaction coefficient for the v equation.
        mode: "single" (one 2-output network) or "two" (two scalar networks).
        bc: "neumann" (no-flux, default), "dirichlet"/"weak", or None.
        f_bc_rhs: Optional boundary source (Neumann).
        ic: "weak" for IC residual, or None.
        f_ic_rhs: Optional initial source term.
        model_type: The model type.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        D_u: float = 2e-5,  # noqa: N803
        D_v: float = 1e-5,  # noqa: N803
        F: float = 0.04,  # noqa: N803
        k: float = 0.06,  # noqa: N803
        c_u: float = 1.0,
        c_v: float = 1.0,
        mode: str = "two",
        bc: str | None = "neumann",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str | None = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): GrayScottResidual(
                domain=main_domain,
                time_domain=time_domain,
                f_rhs=f_rhs,
                D_u=D_u,
                D_v=D_v,
                F=F,
                k=k,
                c_u=c_u,
                c_v=c_v,
                mode=mode,
                model_type=model_type,
            ),
        }
        if bc in _BC_CLASSES:
            self.add_on_every_boundary(
                _BC_CLASSES[bc],
                model_type=model_type,
                f_rhs=f_bc_rhs,
                mode=mode,
                time_domain=time_domain,
            )
        if ic == "weak":
            self.add_initial_condition(
                GrayScottICResidual,
                model_type=model_type,
                f_rhs=f_ic_rhs,
                mode=mode,
            )
