r"""Unsteady incompressible Navier-Stokes PINN model, in 2D or 3D.

.. math::

    \partial_t \mathbf u + (\mathbf u \cdot \nabla) \mathbf u - \nu \Delta \mathbf u
    + \nabla p = \mathbf f, \qquad \nabla \cdot \mathbf u = 0,

with Dirichlet data on the velocity at the boundary and an initial velocity.
The pressure has no boundary or initial condition: it is defined up to a
constant. The variable layouts (``mode``) are those of the stationary models
of :mod:`scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary`.

:func:`ethier_steinman_solution` is the exact 3D Beltrami flow of Ethier and
Steinman (1994), the usual check of a 3D Navier-Stokes solver.
"""

from __future__ import annotations

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    DICT_OF_DOMAINS_TYPE,
    NDARRAY_TYPE,
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    BoundaryResidual,
    InitialResidual,
    InteriorResidual,
)
from scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary import (
    _extract_u_p,
    _resolve_scalar_param,
)


class IncompressibleNavierStokesResidual(InteriorResidual):
    r"""Interior residual ``u_t + (u.grad) u - nu lap u + grad p``, ``div u``.

    The ``dim`` momentum components come first, the continuity last, as in
    :class:`~scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary.NavierStokesResidual`.

    Args:
        domain: Volumetric domain.
        time_domain: The time interval ``(t0, t1)``.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity (fixed float).
        nu_mu_idx: If set, ``nu`` is read from ``mu[nu_mu_idx]``.
        mode: ``"vec"``, ``"field_scalar"`` or ``"scalar"``.
        f_rhs: Source of shape ``(dim + 1,)`` (body force, then the mass
            source); ``None`` for zero.
        model_type: Variable type string (default ``"t_x"``).
    """

    nu: float = 1.0
    nu_mu_idx: int | None
    mode: str = "vec"

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        dim: int = 2,
        nu: float = 1.0,
        nu_mu_idx: int | None = None,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(
            domain=domain,
            size=dim + 1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.nu = nu
        self.nu_mu_idx = nu_mu_idx
        self.dim = dim
        self.mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the momentum and continuity residual.

        Args:
            *vars: The network variables (u and p in layout order).

        Returns:
            The ``dim`` momentum components followed by the divergence.
        """
        u, p = _extract_u_p(vars, self.mode, self.dim)
        nu = _resolve_scalar_param(self.nu, u, self.nu_mu_idx)
        u_t = u.d_t()
        lap_u = u.laplacian("x")
        momentum = [
            u_t.component(i)
            + u.component(i).advection("x", u)
            - nu * lap_u.component(i)
            + p.partial_derivative("x", i)
            for i in range(self.dim)
        ]
        return ParamVecFunction.cat(momentum + [u.divergence("x")])


class VelocityDirichletResidual(BoundaryResidual):
    """Dirichlet condition on the velocity only, ``u = g`` (``p`` is free).

    Args:
        domain: Boundary domains (label to boundary domain mapping).
        time_domain: The time interval, or ``None`` for a steady model.
        dim: Spatial dimension (2 or 3).
        mode: Variable layout (``"vec"``, ``"field_scalar"`` or ``"scalar"``).
        f_rhs: The prescribed velocity ``g``, shape ``(dim,)``; ``None`` for
            no-slip.
        model_type: Variable type string (default ``"t_x"``).
    """

    _ns_dim: int = 2
    _ns_mode: str = "vec"

    def __init__(
        self,
        domain: DICT_OF_DOMAINS_TYPE,
        time_domain: tuple[float, float] | None = None,
        dim: int = 2,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(
            domain=domain,
            size=dim,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self._ns_dim = dim
        self._ns_mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the velocity on the boundary.

        Args:
            *vars: The network variables (u and p in layout order).

        Returns:
            The velocity field.
        """
        u, _ = _extract_u_p(vars, self._ns_mode, self._ns_dim)
        return u


class VelocityInitialResidual(InitialResidual):
    """Initial condition on the velocity only, ``u(t0) = u0`` (``p`` is free).

    Args:
        domain: The main volumetric domain.
        time_domain: The initial time, as ``(t0,)``.
        dim: Spatial dimension (2 or 3).
        mode: Variable layout (``"vec"``, ``"field_scalar"`` or ``"scalar"``).
        f_rhs: The initial velocity ``u0(x)``, shape ``(dim,)``; ``None`` for
            a fluid at rest.
        model_type: Variable type string of the model (default ``"t_x"``).
    """

    _ns_dim: int = 2
    _ns_mode: str = "vec"

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float] = (0.0,),
        dim: int = 2,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(
            domain=domain,
            time_domain=time_domain,
            size=dim,
            model_type=model_type,
            f_rhs=f_rhs,
        )
        self._ns_dim = dim
        self._ns_mode = mode

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the velocity at the initial time.

        Args:
            *vars: The network variables (u and p in layout order).

        Returns:
            The velocity field at ``t0``.
        """
        u, _ = _extract_u_p(vars, self._ns_mode, self._ns_dim)
        return u.set_t_0(self.time_domain[0])


class IncompressibleNavierStokesND(AbstractPhysicalModel):
    """Unsteady incompressible Navier-Stokes on a volumetric domain.

    Interior residual :class:`IncompressibleNavierStokesResidual`, under the
    main domain's label; velocity Dirichlet data on every boundary label
    (:class:`VelocityDirichletResidual`) unless ``bc_residuals`` is given;
    initial velocity under ``"ic " + main label``
    (:class:`VelocityInitialResidual`).

    Args:
        main_domain: Volumetric domain.
        time_domain: The time interval ``(t0, t1)``.
        dim: Spatial dimension (2 or 3).
        nu: Kinematic viscosity.
        mode: Variable layout, ``"vec"``, ``"field_scalar"`` or ``"scalar"``.
        f_rhs: Interior source, shape ``(dim + 1,)``; ``None`` for zero.
        bc: ``"weak"`` (default): velocity Dirichlet residuals on every
            boundary; ``"strong"``: none (imposed by the approximation space).
        f_bc_rhs: Boundary velocity ``g(t, x, n)``; ``None`` for no-slip.
        bc_residuals: Custom boundary residuals by label (inflow, wall,
            outflow...); replaces ``bc`` when given.
        ic: ``"weak"`` (default) or ``"strong"`` initial condition.
        f_ic_rhs: Initial velocity ``u0(x)``; ``None`` for rest.
        model_type: Variable type string (default ``"t_x"``).
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        dim: int = 2,
        nu: float = 1.0,
        mode: str = "vec",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc_residuals: dict[str, BoundaryResidual] | None = None,
        ic: str = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            main_domain.get_label(): IncompressibleNavierStokesResidual(
                domain=main_domain,
                time_domain=time_domain,
                dim=dim,
                nu=nu,
                mode=mode,
                f_rhs=f_rhs,
                model_type=model_type,
            )
        }
        if bc_residuals is not None:
            self.physical_residuals.update(bc_residuals)
        elif bc == "weak":
            self.add_on_every_boundary(
                VelocityDirichletResidual,
                time_domain=time_domain,
                dim=dim,
                mode=mode,
                f_rhs=f_bc_rhs,
                model_type=model_type,
            )
        if ic == "weak":
            self.add_initial_condition(
                VelocityInitialResidual,
                dim=dim,
                mode=mode,
                f_rhs=f_ic_rhs,
                model_type=model_type,
            )


def ethier_steinman_solution(
    t: NDARRAY_TYPE,
    x: NDARRAY_TYPE,
    a: float = scimba.xp.pi / 4,
    d: float = scimba.xp.pi / 2,
    nu: float = 1.0,
) -> NDARRAY_TYPE:
    r"""The 3D Beltrami flow of Ethier and Steinman (1994), ``(u, v, w, p)``.

    .. math::

        u &= -a \left[e^{ax} \sin(ay + dz) + e^{az} \cos(ax + dy)\right]
        e^{-\nu d^2 t}, \\
        p &= -\frac{a^2}{2} \left[e^{2ax} + e^{2ay} + e^{2az}
        + 2 \sin(ax + dy) \cos(az + dx) e^{a(y + z)} + \dots\right]
        e^{-2 \nu d^2 t},

    ``v`` and ``w`` by the cyclic permutation ``x -> y -> z -> x``. Exact
    solution of the incompressible Navier-Stokes equations with ``rho = 1``
    and no source, for any ``a``, ``d``, ``nu``.

    Args:
        t: Times, shape ``(..., 1)``.
        x: Points, shape ``(..., 3)``.
        a: The exponential rate (Ethier-Steinman: ``pi / 4``).
        d: The wave number (Ethier-Steinman: ``pi / 2``).
        nu: The kinematic viscosity.

    Returns:
        ``(u, v, w, p)``, shape ``(..., 4)``.
    """
    xp = scimba.xp
    x_, y_, z_ = x[..., 0:1], x[..., 1:2], x[..., 2:3]
    decay = xp.exp(-nu * d * d * t)
    ex, ey, ez = xp.exp(a * x_), xp.exp(a * y_), xp.exp(a * z_)
    s_xy, s_yz, s_zx = (
        xp.sin(a * x_ + d * y_),
        xp.sin(a * y_ + d * z_),
        xp.sin(a * z_ + d * x_),
    )
    c_xy, c_yz, c_zx = (
        xp.cos(a * x_ + d * y_),
        xp.cos(a * y_ + d * z_),
        xp.cos(a * z_ + d * x_),
    )
    u = -a * (ex * s_yz + ez * c_xy) * decay
    v = -a * (ey * s_zx + ex * c_yz) * decay
    w = -a * (ez * s_xy + ey * c_zx) * decay
    p = (
        -0.5
        * a
        * a
        * (
            ex * ex
            + ey * ey
            + ez * ez
            + 2.0 * s_xy * c_zx * ey * ez
            + 2.0 * s_yz * c_xy * ez * ex
            + 2.0 * s_zx * c_yz * ex * ey
        )
        * decay
        * decay
    )
    return xp.concatenate([u, v, w, p], axis=-1)
