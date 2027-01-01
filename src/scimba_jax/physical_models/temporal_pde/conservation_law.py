"""Conservation law ``W_t + div F(W) - div(A grad W) + R(W) = f``, any dimension.

The flux comes from an :class:`AbstractConservativePDE`, as for the
finite-volume schemes.
"""

from __future__ import annotations

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
    diffusive_flux,
)
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.initial_residuals import ProjectionResidual


class SteadyConservationLawResidual(InteriorResidual):
    """``div F(W) - div(A grad W) + R(W) - f``, one component per variable.

    The spatial operator of ``W_t + div F(W) - div(A grad W) + R(W) = f``, for
    time-discrete schemes, with the terms of the ``AbstractConservativePDE``
    that are not ``None``. ``construct_F`` must return a function with a
    ``divergence`` (the ``(n_vars, dim)`` tensor as a ``ParamMatrixFunction``,
    or a scalar law's flux as a ``ParamFieldFunction``); ``construct_A`` the
    shapes of ``TPFADiffusionFlux``. ``f_rhs`` adds a source that may depend on
    ``t``, which ``construct_rhs`` cannot.

    Args:
        domain: The spatial domain.
        time_domain: The time domain.
        conservative_pde: The conservation law, its flux given by ``construct_F``.
        n_vars: The number of conserved variables.
        model_type: The model type. Defaults to "x".
        f_rhs: The source term (None: zero).

    Raises:
        ValueError: If the conservation law and the domain differ in dimension.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        conservative_pde: AbstractConservativePDE,
        n_vars: int = 1,
        model_type: str = "x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        if conservative_pde.dim != domain.dim:
            raise ValueError(
                f"the conservation law is written in {conservative_pde.dim}D, "
                f"the domain is {domain.dim}D"
            )
        super().__init__(
            domain=domain,
            size=n_vars,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.conservative_pde = conservative_pde

    def construct_residual(self, w: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``div F(W) - div(A grad W) + R(W) - f``.

        Args:
            w: The conserved state.

        Returns:
            The residual.
        """
        return w._like(conservative_operator(self.conservative_pde, w))


class ConservationLawResidual(SteadyConservationLawResidual):
    """``W_t + div F(W) - ...``: ``W_t`` plus :class:`SteadyConservationLawResidual`.

    Args:
        domain: The spatial domain.
        time_domain: The time domain.
        conservative_pde: The conservation law, its flux given by ``construct_F``.
        n_vars: The number of conserved variables.
        model_type: The model type. Defaults to "t_x".
        f_rhs: The source term (None: zero).
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        conservative_pde: AbstractConservativePDE,
        n_vars: int = 1,
        model_type: str = "t_x",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(
            domain, time_domain, conservative_pde, n_vars, model_type, f_rhs
        )

    def construct_residual(self, w: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """``W_t`` plus the spatial operator.

        Args:
            w: The conserved state.

        Returns:
            The residual.
        """
        return w.d_t() + super().construct_residual(w)


class SteadyConservationLawND(AbstractPhysicalModel):
    """Spatial operator of a conservation law, in any dimension, with Dirichlet BC.

    Args:
        main_domain: The spatial domain.
        time_domain: The time domain.
        conservative_pde: The conservation law, its flux given by ``construct_F``.
        n_vars: The number of conserved variables.
        f_rhs: The source term (None: zero).
        bc: "weak" for a Dirichlet residual, anything else for none (imposed by
            the approximation space).
        f_bc_rhs: The Dirichlet data.
        model_type: The model type. Defaults to "x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        conservative_pde: AbstractConservativePDE,
        n_vars: int = 1,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyConservationLawResidual(
                main_domain, time_domain, conservative_pde, n_vars, model_type, f_rhs
            )
        }
        add_dirichlet_and_initial_conditions(
            self, n_vars, bc, f_bc_rhs, None, None, model_type
        )


class ConservationLawND(AbstractPhysicalModel):
    """Conservation law in any dimension, with Dirichlet BC and IC.

    Args:
        main_domain: The spatial domain.
        time_domain: The time domain.
        conservative_pde: The conservation law, its flux given by ``construct_F``.
        n_vars: The number of conserved variables.
        f_rhs: The source term (None: zero).
        bc: "weak" for a Dirichlet residual, anything else for none (imposed by
            the approximation space).
        f_bc_rhs: The Dirichlet data, ``f(t, x, n)``.
        ic: "weak" for a projection residual, None for none.
        f_ic_rhs: The initial condition, ``f(x)``.
        model_type: The model type. Defaults to "t_x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        conservative_pde: AbstractConservativePDE,
        n_vars: int = 1,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str | None = "weak",
        f_ic_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "t_x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ConservationLawResidual(
                main_domain, time_domain, conservative_pde, n_vars, model_type, f_rhs
            )
        }
        add_dirichlet_and_initial_conditions(
            self, n_vars, bc, f_bc_rhs, ic, f_ic_rhs, model_type
        )


def conservative_operator(
    conservative_pde: AbstractConservativePDE,
    w: PARAM_FUNC_TYPE,
    flux: PARAM_FUNC_TYPE | None = None,
    diffusion: bool = True,
) -> ParamFunction:
    """``div F(W) - div(A grad W) + R(W) - f``, with the terms the PDE defines.

    Args:
        conservative_pde: The conservation law.
        w: The conserved state.
        flux: ``F(w)``, if already built (``None``: built here).
        diffusion: Whether a diffusion is accepted.

    Returns:
        The operator, untyped (retype it with ``w._like``).

    Raises:
        NotImplementedError: If the PDE has a diffusion and ``diffusion`` is False.
        ValueError: If the PDE defines no term at all.
    """
    terms = []
    flux = conservative_pde.construct_F(w) if flux is None else flux
    if flux is not None:
        terms.append(flux.divergence("x"))
    a = conservative_pde.construct_A(w)
    if a is not None:
        if not diffusion:
            raise NotImplementedError(
                f"{type(conservative_pde).__name__} has a diffusion (construct_A), "
                "which this model does not take into account"
            )
        a, jac = a.get_paramfunc_promoted(w.jacobian("x"))
        diffusive = ParamMatrixFunction(
            a.dims,
            lambda *args: diffusive_flux(a(*args), jac(*args)),
            f_type=a.f_type,
        )
        terms.append(-diffusive.divergence("x"))
    reaction = conservative_pde.construct_R(w)
    if reaction is not None:
        terms.append(reaction)
    rhs = conservative_pde.construct_rhs()
    if rhs is not None:
        terms.append(-rhs)
    if not terms:
        raise ValueError(f"{type(conservative_pde).__name__} defines no term")
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    return total


def add_dirichlet_and_initial_conditions(
    model: AbstractPhysicalModel,
    size: int,
    bc: str,
    f_bc_rhs: NDARRAYS_FUNC_TYPE | None,
    ic: str | None,
    f_ic_rhs: NDARRAYS_FUNC_TYPE | None,
    model_type: str,
) -> None:
    """Weak Dirichlet BC on every boundary and weak IC, on the first variable.

    Args:
        model: The physical model.
        size: The number of components of the first variable.
        bc: "weak" for a Dirichlet residual, anything else for none.
        f_bc_rhs: The Dirichlet data, ``f(t, x, n)``.
        ic: "weak" for a projection residual, None for none.
        f_ic_rhs: The initial condition, ``f(x)``.
        model_type: The model type.
    """
    if bc == "weak":
        model.add_on_every_boundary(
            DirichletResidual,
            size=size,
            model_type=model_type,
            f_rhs=f_bc_rhs,
            time_domain=model.time_domain,
        )
    if ic == "weak":
        model.add_initial_condition(
            ProjectionResidual, size=size, model_type=model_type, f_rhs=f_ic_rhs
        )
