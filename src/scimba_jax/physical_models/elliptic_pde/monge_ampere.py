"""Optimal-transport PINN: Monge-Ampère formulation.

Convex potential u (ICNN); the OT map T = ∇u solves g(∇u) det(∇²u) = f.
To fit T ≈ ∇u afterwards, use ``InvertibleNetBasedICNN`` separately.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.domains.meshless_domains.base import SurfacicDomain, VolumetricDomain
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    PARAM_FUNC_TYPE,
    BoundaryResidual,
    InteriorResidual,
    ParamFieldFunction,
)

# ── Residuals ──────────────────────────────────────────────────────────────────


def id_func(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Return x unchanged.

    Args:
        x: The input array.

    Returns:
        The input array, unchanged.
    """
    return x


class MongeAmpereResidual(InteriorResidual):
    """Interior residual for the 2-D Monge-Ampère equation.

    vars = (u,), size 1:  g(∇u(x)) det(∇²u(x)) − f(x) = 0

    Args:
        domain: interior volumetric domain.
        f: source density callable ``f(x) → scalar``.
        g: target density callable ``g(y) → scalar``.
        model_type: Variable type string (default ``"x_mu"``).
        use_log: Whether to compute the residual in log form (more stable
            for peaked densities).
    """

    f: Callable = id_func
    g: Callable = id_func
    use_log: bool = False

    def __init__(
        self,
        domain: VolumetricDomain,
        f: Callable = id_func,
        g: Callable = id_func,
        model_type: str = "x_mu",
        use_log: bool = False,
    ):
        super().__init__(domain=domain, size=1, model_type=model_type)
        self.f = f
        self.g = g
        self.use_log = use_log

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the Monge-Ampère residual, plain or in log form.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The Monge-Ampère residual as a scalar function.
        """
        u = vars[0]
        grad_u = u.gradient("x")

        if not self.use_log:
            # Standard: g(∇u) det(∇²u) − f = 0
            det_H = u.det_hessian("x")
            g_of_grad = self.g << grad_u
            return g_of_grad * det_H - self.f

        # Log: log g(∇u) + log det(∇²u) − log f = 0 (stable for a peaked g)
        g_of_grad = self.g << grad_u
        log_g = g_of_grad.compose_post_processing_with(
            lambda v, _: scimba.xp.log(scimba.xp.clip(v, 1e-30))
        )
        log_det_H = u.log_det_hessian("x")
        _f = self.f

        def log_f_fn(x):
            return scimba.xp.log(scimba.xp.clip(_f(x), 1e-30))

        return log_g + log_det_H - log_f_fn


class MongeAmperePicardResidual(InteriorResidual):
    r"""Picard-linearised Monge-Ampère residual (Eq. 4.3 of Bahari et al.).

    ``-Δu + ε u + G(u_frozen) = 0`` with
    ``G(v) = ((Δv)^2 + f/g(∇v) - det(∇²v))^{1/2}`` in 2D, RHS frozen.

    Args:
        domain: Interior volumetric domain.
        f: Source density callable.
        g: Target density callable.
        eps_reg: Picard regularisation parameter.
        model_type: Variable type string (default ``"x_mu"``).
    """

    f: Callable = id_func
    g: Callable = id_func
    eps_reg: float = 1e-8

    def __init__(
        self,
        domain: VolumetricDomain,
        f: Callable = id_func,
        g: Callable = id_func,
        eps_reg: float = 1e-8,
        model_type: str = "x_mu",
    ):
        super().__init__(domain=domain, size=1, model_type=model_type)
        self.f = f
        self.g = g
        self.eps_reg = eps_reg

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the Picard-linearised Monge-Ampère residual.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The Picard-linearised Monge-Ampère residual as a scalar function.
        """
        u = vars[0]

        # LHS (differentiable w.r.t. model parameters)
        lap_u = u.laplacian("x")

        # Frozen copy: no gradient through model weights
        u_frozen = u.freeze()
        lap_frozen = u_frozen.laplacian("x")
        det_H_frozen = u_frozen.det_hessian("x")
        g_of_grad_frozen = self.g << u_frozen.gradient("x")

        # G = √( (Δu*)² + f(x)/g(∇u*) - det(∇²u*) )
        # Fixed point: det(∇²u) = f/g  (d! cancels with paper's ρ = f/(d!·g))
        f_over_g = self.f / g_of_grad_frozen
        G_sq = lap_frozen * lap_frozen + f_over_g - det_H_frozen

        G = G_sq.compose_post_processing_with(
            lambda v, *a: scimba.xp.sqrt(scimba.xp.clip(v, 1e-12))
        )

        return -lap_u + self.eps_reg * u + G


class MongeAmperePicard2D(AbstractPhysicalModel):
    r"""Picard-linearised Monge-Ampère on a 2-D domain.

    Solves :math:`g(\nabla u)\det(\nabla^2 u)=f(x)` by the Picard iteration of
    Bahari et al. (Eq. 4.3); the frozen RHS is updated between epochs.

    Args:
        main_domain: volumetric domain.
        f: source density.
        g: target density.
        eps_reg: Picard regularisation (default 1e-8).
        model_type: Variable type string (default ``"x_mu"``).
        bc: ``"weak"`` (Neumann) or ``"none"``.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f: Callable,
        g: Callable,
        eps_reg: float = 1e-8,
        model_type: str = "x_mu",
        bc: str = "weak",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): MongeAmperePicardResidual(
                domain=main_domain,
                f=f,
                g=g,
                eps_reg=eps_reg,
                model_type=model_type,
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                MongeAmpereNeumannResidual,
                model_type=model_type,
            )


class InverseFlowResidual(InteriorResidual):
    r"""Residual for learning the inverse map v ≈ (∇u)⁻¹.

    Seeks v : ℝ² → ℝ² with v(∇u(x)) = x; ``grad_u_fn`` captures ``space_u``.

    Args:
        domain: interior volumetric domain.
        grad_u_fn: callable ``x → ∇u(x)`` with explicit signature ``(x,)``.
        model_type: Variable type string (default ``"x_mu"``).
    """

    grad_u_fn: object  # callable x → ∇u(x), captures space_u

    def __init__(
        self,
        domain: VolumetricDomain,
        grad_u_fn: Callable,
        model_type: str = "x_mu",
    ):
        super().__init__(domain=domain, size=2, model_type=model_type)
        self.grad_u_fn = grad_u_fn

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the v(grad u(x)) - x residual.

        Args:
            *vars: The network variables (v as the first element).

        Returns:
            The inverse-flow residual as a vector field.
        """
        v = vars[0]  # ParamFieldFunction: the invertible network to train

        # `<<` calls a plain callable with args=(x, mu): take args[0].

        def id_x(*args):
            return args[0]  # x coordinate

        # Residual: v(∇u(x)) − x = 0
        return (v << self.grad_u_fn) - id_x


def boundary_post_processing(
    T_x: scimba.xp.ndarray,  # noqa: N803
    x: scimba.xp.ndarray,
    level_sets: list[Callable],
    eps: float = 0.02,
):
    """Boundary-preserving correction for transport maps.

    T_post(x) = T(x) - Σ_i e^{-φ_i(x)/ε} (n_i ⊗ n_i)(T(x) - x), one level set
    φ_i per boundary face.

    Args:
        T_x: transport map value T(x), shape (d,).
        x: source point, shape (d,).
        level_sets: list of callables [φ_1, φ_2, ...], each x → scalar
            (positive inside domain, zero on boundary face).
        eps: sharpness of the boundary layer.

    Returns:
        The corrected transport map value.
    """
    displacement = T_x - x
    correction = scimba.xp.zeros_like(T_x)
    for phi_fn in level_sets:
        phi = phi_fn(x)
        grad_phi = scimba.grad(phi_fn)(x)
        grad_norm = scimba.xp.linalg.norm(grad_phi) + 1e-12
        n = grad_phi / grad_norm
        correction = (
            correction + scimba.xp.exp(-phi / eps) * scimba.xp.dot(displacement, n) * n
        )
    return T_x - correction


class InverseFlowMongeAmpere2D(AbstractPhysicalModel):
    """Model to learn the inverse transport map v ≈ T_post⁻¹.

    Trains v such that v(T_post(x)) = x, where
    T_post = boundary_post_processing(∇u(x), x, level_sets).

    Args:
        main_domain: volumetric domain.
        space_u: trained approximation space of u.
        level_sets: list of callables [φ_1, φ_2, ...], one per boundary face.
        model_type: Variable type string (default ``"x_mu"``).
        eps_post: sharpness of the boundary correction layer.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        space_u: Any,
        level_sets: list[Callable],
        model_type: str = "x_mu",
        eps_post: float = 0.02,
    ):
        super().__init__(main_domain=main_domain)

        _space_u = space_u
        _grad_u_eval = (
            space_u.create_variables()[0].gradient("x").vmap_on_physical_variables()
        )
        _level_sets = level_sets
        _eps = eps_post

        def grad_u_fn(*args):
            x = args[0]
            T_x = _grad_u_eval(
                scimba.lax.stop_gradient(_space_u), x[None], scimba.xp.zeros((1, 0))
            )[0]
            return boundary_post_processing(T_x, x, _level_sets, _eps)

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): InverseFlowResidual(
                domain=main_domain,
                grad_u_fn=grad_u_fn,
                model_type=model_type,
            ),
        }


class MongeAmpereNeumannResidual(BoundaryResidual):
    """Neumann BC: ∇u·n = x·n  (T maps ∂Ω → ∂Ω on [0,1]²).

    Args:
        domain: Boundary domain.
        model_type: Variable type string (default ``"x_mu"``).
    """

    def __init__(self, domain: SurfacicDomain, model_type: str = "x_mu"):
        super().__init__(domain=domain, size=1, model_type=model_type)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the grad(u).n - x.n Neumann residual.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The Neumann boundary residual as a scalar function.
        """
        u = vars[0]
        grad_u = u.gradient("x")
        n = ParamFieldFunction(
            u.dims,
            lambda *args: args[u.argnums["n"]],
            u.f_type,
        )
        x = ParamFieldFunction(
            u.dims,
            lambda *args: args[u.argnums["x"]],
            u.f_type,
        )
        return grad_u.dot(n) - x.dot(n)


class MongeAmpere2D(AbstractPhysicalModel):
    r"""Monge-Ampère optimal-transport PINN on a 2-D domain.

    Trains the convex potential u (ICNN) such that

    .. math::

        g(\nabla u(x))\,\det(\nabla^2 u(x)) = f(x)

    The OT map is then  T = ∇u.

    Args:
        main_domain: volumetric domain (e.g. ``Square2D``).
        f: source density callable ``f(x) → scalar``.
        g: target density callable ``g(y) → scalar``.
        model_type: Variable type string (default ``"x_mu"``).
        bc: ``"weak"`` (Neumann OT BC, default) or ``"none"``.
        use_log: Whether to compute the residual in log form.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        f: Callable,
        g: Callable,
        model_type: str = "x_mu",
        bc: str = "weak",
        use_log: bool = False,
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): MongeAmpereResidual(
                domain=main_domain,
                f=f,
                g=g,
                model_type=model_type,
                use_log=use_log,
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                MongeAmpereNeumannResidual,
                model_type=model_type,
            )
