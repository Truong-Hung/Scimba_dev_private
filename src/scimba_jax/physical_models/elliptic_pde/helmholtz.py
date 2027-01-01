"""Helmholtz equation with real/imaginary split: Δu + k²u = f, u = u_r + i*u_i.

The library-wide convention (2026-10-31), the one of ``HelmholtzWeakForm``
(``Δu + κ u = f``, ``κ = k²``): the same ``f`` gives the same solution with a
PINN, CG-FEM or DG. Until then these residuals were written for
``-Δu - k²u = f``, the opposite sign of ``f``.
"""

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
    InteriorResidual,
)

# ──────────────────────────────────────────────────────────────────────────────
# Shared physics helpers
# ──────────────────────────────────────────────────────────────────────────────


def _helmholtz_pde(
    u_r: ParamScalarFunction,
    u_i: ParamScalarFunction,
    k_sq_re: float,
    k_sq_im: float,
) -> ParamVecFunction:
    """The 2-component residual of ``Δu + k²u`` from scalar (u_r, u_i).

    ``k² u = (k_re u_r - k_im u_i) + i (k_im u_r + k_re u_i)``.
    """
    res_r = u_r.laplacian("x") + k_sq_re * u_r - k_sq_im * u_i
    res_i = u_i.laplacian("x") + k_sq_im * u_r + k_sq_re * u_i
    return ParamVecFunction.cat([res_r, res_i])


def _helmholtz_neumann(
    u_r: ParamScalarFunction, u_i: ParamScalarFunction
) -> ParamVecFunction:
    """∂_n u_r = g_r, ∂_n u_i = g_i."""
    n_model = ParamFieldFunction(
        u_r.dims, lambda *args: args[u_r.argnums["n"]], u_r.f_type
    )
    return ParamVecFunction.cat(
        [u_r.gradient("x").dot(n_model), u_i.gradient("x").dot(n_model)]
    )


def _helmholtz_robin(
    u_r: ParamScalarFunction,
    u_i: ParamScalarFunction,
    alpha_re: float,
    alpha_im: float,
    beta_re: float,
    beta_im: float,
) -> ParamVecFunction:
    """α*(n·∇u) + β*u = g, with complex α and β."""
    n_model = ParamFieldFunction(
        u_r.dims, lambda *args: args[u_r.argnums["n"]], u_r.f_type
    )
    dn_ur = u_r.gradient("x").dot(n_model)
    dn_ui = u_i.gradient("x").dot(n_model)
    res_r = alpha_re * dn_ur - alpha_im * dn_ui + beta_re * u_r - beta_im * u_i
    res_i = alpha_im * dn_ur + alpha_re * dn_ui + beta_im * u_r + beta_re * u_i
    return ParamVecFunction.cat([res_r, res_i])


def _components(
    var: ParamVecFunction,
) -> tuple[ParamScalarFunction, ParamScalarFunction]:
    """Extract (u_r, u_i) from a size-2 ParamVecFunction."""
    return var.component(0), var.component(1)


# ──────────────────────────────────────────────────────────────────────────────
# Interior residual
# ──────────────────────────────────────────────────────────────────────────────


class HelmholtzInteriorResidual(InteriorResidual):
    """Interior residual for Δu + k²u = f, with k² = k_sq_re + i*k_sq_im.

    Args:
        domain: The interior domain on which the residual lives.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Interior right-hand side, ``[f_r, f_i]``, or ``None``.
        k_sq_re: Real part of the wavenumber squared.
        k_sq_im: Imaginary part of the wavenumber squared.
        mode: "single" (one 2-output vec network) or "two" (two scalar networks).
    """

    k_sq_re: float
    k_sq_im: float
    mode: str

    def __init__(
        self,
        domain: VolumetricDomain,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        k_sq_re: float = 1.0,
        k_sq_im: float = 0.0,
        mode: str = "two",
    ):
        super().__init__(domain=domain, size=2, model_type=model_type, f_rhs=f_rhs)
        self.k_sq_re = k_sq_re
        self.k_sq_im = k_sq_im
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Dispatch to the single- or two-network interior residual.

        Args:
            *vars: The trial function(s); one vector field in single mode,
                two scalar fields in two mode.

        Returns:
            The 2-component interior residual.
        """
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        u_r, u_i = _components(vars[0])
        return _helmholtz_pde(u_r, u_i, self.k_sq_re, self.k_sq_im)

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        u_r, u_i = vars[0], vars[1]
        assert isinstance(u_r, ParamScalarFunction) and isinstance(
            u_i, ParamScalarFunction
        )
        return _helmholtz_pde(u_r, u_i, self.k_sq_re, self.k_sq_im)


# ──────────────────────────────────────────────────────────────────────────────
# Boundary residuals
# ──────────────────────────────────────────────────────────────────────────────


class HelmholtzDirichletResidual(BoundaryResidual):
    """Dirichlet BC: u_r = g_r, u_i = g_i.

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Prescribed boundary values ``[g_r, g_i]``, or ``None``.
        mode: "single" or "two"; see :class:`HelmholtzInteriorResidual`.
    """

    mode: str

    def __init__(
        self,
        domain: dict,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        mode: str = "two",
    ):
        super().__init__(domain=domain, size=2, model_type=model_type, f_rhs=f_rhs)
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Dispatch to the single- or two-network Dirichlet residual.

        Args:
            *vars: The trial function(s) on the boundary.

        Returns:
            The 2-component Dirichlet residual.
        """
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return vars[0]

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return ParamVecFunction.cat([vars[0], vars[1]])


class HelmholtzNeumannResidual(BoundaryResidual):
    """Neumann BC: ∂_n u_r = g_r, ∂_n u_i = g_i.

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Prescribed normal flux ``[g_r, g_i]``, or ``None``.
        mode: "single" or "two"; see :class:`HelmholtzInteriorResidual`.
    """

    mode: str

    def __init__(
        self,
        domain: dict,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        mode: str = "two",
    ):
        super().__init__(domain=domain, size=2, model_type=model_type, f_rhs=f_rhs)
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Dispatch to the single- or two-network Neumann residual.

        Args:
            *vars: The trial function(s) on the boundary.

        Returns:
            The 2-component Neumann residual.
        """
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        u_r, u_i = _components(vars[0])
        return _helmholtz_neumann(u_r, u_i)

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return _helmholtz_neumann(vars[0], vars[1])


class HelmholtzRobinResidual(BoundaryResidual):
    """Robin BC: α*(n·∇u) + β*u = g, with complex α and β.

    For first-order Sommerfeld (∂_n u - iku = 0): alpha_re=1, beta_im=-k.

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Prescribed boundary data ``[g_r, g_i]``, or ``None``.
        alpha_re: Real part of the complex Robin coefficient α.
        alpha_im: Imaginary part of the complex Robin coefficient α.
        beta_re: Real part of the complex Robin coefficient β.
        beta_im: Imaginary part of the complex Robin coefficient β.
        mode: "single" or "two"; see :class:`HelmholtzInteriorResidual`.
    """

    alpha_re: float
    alpha_im: float
    beta_re: float
    beta_im: float
    mode: str

    def __init__(
        self,
        domain: dict,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        alpha_re: float = 1.0,
        alpha_im: float = 0.0,
        beta_re: float = 0.0,
        beta_im: float = 0.0,
        mode: str = "two",
    ):
        super().__init__(domain=domain, size=2, model_type=model_type, f_rhs=f_rhs)
        self.alpha_re = alpha_re
        self.alpha_im = alpha_im
        self.beta_re = beta_re
        self.beta_im = beta_im
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Dispatch to the single- or two-network Robin residual.

        Args:
            *vars: The trial function(s) on the boundary.

        Returns:
            The 2-component Robin residual.
        """
        return self._single(*vars) if self.mode == "single" else self._two(*vars)

    def _single(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        u_r, u_i = _components(vars[0])
        return _helmholtz_robin(
            u_r, u_i, self.alpha_re, self.alpha_im, self.beta_re, self.beta_im
        )

    def _two(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return _helmholtz_robin(
            vars[0], vars[1], self.alpha_re, self.alpha_im, self.beta_re, self.beta_im
        )


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────

_BC_CLASSES = {
    "dirichlet": HelmholtzDirichletResidual,
    "neumann": HelmholtzNeumannResidual,
    "robin": HelmholtzRobinResidual,
    "strong_dirichlet": HelmholtzDirichletResidual,
}


class HelmholtzND(AbstractPhysicalModel):
    """Helmholtz equation Δu + k²u = f with complex solution u = u_r + i*u_i.

    Args:
        main_domain: The interior domain the problem lives on.
        model_type: The variable layout, e.g. ``"x_mu"``.
        k_sq_re: Real part of k² (wavenumber squared).
        k_sq_im: Imaginary part of k² (default 0 for real wavenumber).
        f_rhs: Interior RHS returning size-2 array [f_r, f_i].
        bc: "dirichlet", "neumann", "robin", or "strong_dirichlet".
        f_bc_rhs: Boundary RHS returning size-2 array.
        alpha_re: Real part of α for the Robin BC.
        alpha_im: Imaginary part of α for the Robin BC.
        beta_re: Real part of β for the Robin BC.
        beta_im: Imaginary part of β for the Robin BC.
        mode: "single" (one 2-output vec network) or "two" (two scalar networks).

    Raises:
        ValueError: If ``bc`` is not one of the supported boundary conditions.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        model_type: str = "x_mu",
        k_sq_re: float = 1.0,
        k_sq_im: float = 0.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "dirichlet",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        alpha_re: float = 1.0,
        alpha_im: float = 0.0,
        beta_re: float = 0.0,
        beta_im: float = 0.0,
        mode: str = "two",
    ):
        if bc not in _BC_CLASSES:
            raise ValueError(f"Unknown bc '{bc}'. Expected one of {list(_BC_CLASSES)}.")

        super().__init__(main_domain=main_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): HelmholtzInteriorResidual(
                domain=main_domain,
                model_type=model_type,
                f_rhs=f_rhs,
                k_sq_re=k_sq_re,
                k_sq_im=k_sq_im,
                mode=mode,
            ),
        }

        if not bc == "strong_dirichlet":
            bc_kwargs: dict = {"mode": mode}
            if bc == "robin":
                bc_kwargs |= {
                    "alpha_re": alpha_re,
                    "alpha_im": alpha_im,
                    "beta_re": beta_re,
                    "beta_im": beta_im,
                }

            bc_class = _BC_CLASSES[bc]
            self.add_on_every_boundary(
                bc_class,
                model_type=model_type,
                f_rhs=f_bc_rhs,
                **bc_kwargs,
            )
