"""Semi-discrete compressible Euler equations, multiscale (low-Mach) form.

State ``W = (rho, m, E)`` with ``E`` the total energy, flux scaled by the reference
Mach number ``M`` (``M = 1`` is standard Euler); the residual is ``L(W) = div F(W)``
with ``dt W + L(W) = 0``.
"""

from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamVecFunction,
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


class _SteadyEulerResidualBase(InteriorResidual):
    """The parameters and the construction shared by the Euler residuals.

    ``W = (rho, q_1..q_d, E)``. A subclass sets ``SPACE_DIM`` and writes
    ``construct_residual``.

    Args:
        domain: The spatial domain, of dimension ``SPACE_DIM``.
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions. Default 1e-8.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional source term.
        model_type: Model type string; default "x" for semi-discrete setting.
    """

    SPACE_DIM = 0
    gamma: float = 1.4
    M: float = 1.0
    positivity_eps: float = 1e-8
    p_background: float = 0.0
    dim: int = 1

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        gamma: float = 1.4,
        M: float = 1.0,  # noqa: N803
        positivity_eps: float = 1e-8,
        p_background: float = 0.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        d = domain.dim
        msg = (
            f"{type(self).__name__} is written for dimension {self.SPACE_DIM}, got {d}."
        )
        assert d == self.SPACE_DIM, msg
        super().__init__(
            domain=domain,
            size=d + 2,  # (ρ, q_1..q_d, E)
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )
        self.gamma = gamma
        self.M = M
        self.positivity_eps = positivity_eps
        self.p_background = p_background
        self.dim = d


class SteadyEulerResidual1D(_SteadyEulerResidualBase):
    r"""Semi-discrete interior residual for full compressible Euler in 1 dimension.

    ``W = (rho, q, E)``, ``p = (gamma - 1)(E - M^2 rho u^2 / 2)``, momentum flux
    ``rho u^2 + p / M^2``. With ``p_background``, ``E`` is the fluctuation around
    ``p_background / (gamma - 1)`` and the energy flux gains ``h_bg * div(u)``.

    Args:
        domain: The spatial domain (dimension read from domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions. Default 1e-8.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional source term.
        model_type: Model type string; default "x" for semi-discrete setting.
    """

    SPACE_DIM = 1

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute L(W) = partial_x F(W) for the 1D multiscale Euler system.

        Args:
            *vars: The trial conserved state (the full solution ``W``).

        Returns:
            The 1D multiscale Euler flux divergence.
        """
        # E is the fluctuation around E0 = p_background / (gamma - 1).
        w = vars[0]

        rho, q, E = w.components()
        u = q / (rho + self.positivity_eps)
        p = (self.gamma - 1) * (E - self.M**2 * 0.5 * rho * u**2)
        h_bg = self.p_background * self.gamma / (self.gamma - 1)

        # density flux
        flux_rho = q.gradient("x")

        # momentum flux
        flux_q = (rho * u**2).gradient("x") + (1.0 / self.M**2) * p.gradient("x")

        # energy flux, plus the background-enthalpy term h_bg * div(u)
        flux_e = (u * (E + p)).gradient("x") + h_bg * u.gradient("x")

        # return in the same order as W = (rho, q, E)
        return ParamVecFunction.cat((flux_rho, flux_q, flux_e))


class SteadyEulerResidual2D(_SteadyEulerResidualBase):
    """Semi-discrete interior residual for full compressible Euler in 2 dimensions.

    ``W = (rho, q1, q2, E)``; ``M`` and ``p_background`` as in
    :class:`SteadyEulerResidual1D`.

    Args:
        domain: The spatial domain (dimension read from domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions. Default 1e-8.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional source term.
        model_type: Model type string; default "x" for semi-discrete setting.
    """

    SPACE_DIM = 2

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute L(W) = div F(W) for the 2D multiscale Euler system.

        Args:
            *vars: The trial conserved state (the full solution ``W``).

        Returns:
            The 2D multiscale Euler flux divergence.
        """
        # vars[0] is the full solution W = (rho, q1, q2, E), see p_background
        w = vars[0]

        rho, q1, q2, E = w.components()
        rho_ = rho + self.positivity_eps
        q = ParamFieldFunction.cat([q1, q2])

        norm_m2 = q1**2 + q2**2
        p = (self.gamma - 1) * (E - self.M**2 * 0.5 * norm_m2 / rho_)
        h_bg = self.p_background * self.gamma / (self.gamma - 1)

        # density flux
        flux_rho = q.divergence("x")

        # momentum flux; q * rho is a ParamFieldFunction, rho * q a scalar one
        flux_q1 = (q * q1 / rho_).divergence("x")
        flux_q2 = (q * q2 / rho_).divergence("x")
        flux_q = ParamVecFunction.cat([flux_q1, flux_q2]) + (
            1.0 / self.M**2
        ) * p.gradient("x")

        # energy flux, plus the background-enthalpy term h_bg * div(u)
        div_u = (q / rho_).divergence("x")
        flux_e = (q / rho_ * (E + p)).divergence("x") + h_bg * div_u

        # return in the same order as W = (rho, q1, q2, E)
        return ParamVecFunction.cat((flux_rho, flux_q, flux_e))


class SteadyEulerResidualExplicit1D(_SteadyEulerResidualBase):
    r"""Explicit part of the 1D multiscale Euler flux, for IMEX schemes.

    The terms without a ``1/M**2`` stiff factor: convection, the kinetic part of
    the pressure gradient and the ``O(M**2)`` kinetic part of the energy flux.
    Sums with :class:`SteadyEulerResidualImplicit1D` to :class:`SteadyEulerResidual1D`.

    Args:
        domain: The spatial domain (dimension read from domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions. Default 1e-8.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional source term.
        model_type: Model type string; default "x" for semi-discrete setting.
    """

    SPACE_DIM = 1

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the explicit (non-stiff) part of the 1D Euler flux divergence.

        Args:
            *vars: The trial conserved state (the full solution ``W``).

        Returns:
            The explicit (non-stiff) 1D Euler flux divergence.
        """
        w = vars[0]

        rho, q, E = w.components()
        u = q / (rho + self.positivity_eps)
        # M**2 part of the pressure law: non-stiff once scaled by 1/M**2
        kinetic_pressure = (self.gamma - 1) * 0.5 * rho * u**2
        kinetic_energy = 0.5 * rho * u**2

        # density flux (no pressure term: the continuity equation is purely convective)
        flux_rho = q.gradient("x")

        # convective momentum flux plus the non-stiff part of the pressure gradient
        flux_q = (rho * u**2).gradient("x") - kinetic_pressure.gradient("x")

        # O(M**2) kinetic part of the energy flux
        flux_e = -(self.gamma - 1) * self.M**2 * (u * kinetic_energy).gradient("x")

        return ParamVecFunction.cat((flux_rho, flux_q, flux_e))


class SteadyEulerResidualImplicit1D(_SteadyEulerResidualBase):
    r"""Implicit part of the 1D multiscale Euler flux, for IMEX schemes.

    The stiff pressure gradient ``dx((gamma - 1) E) / M^2`` and the energy flux
    ``gamma dx(u E) + h_bg * div(u)``; no density term.
    Sums with :class:`SteadyEulerResidualExplicit1D` to :class:`SteadyEulerResidual1D`.

    Args:
        domain: The spatial domain (dimension read from domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions. Default 1e-8.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional source term.
        model_type: Model type string; default "x" for semi-discrete setting.
    """

    SPACE_DIM = 1

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the implicit (stiff) part of the 1D Euler flux divergence.

        Args:
            *vars: The trial conserved state (the full solution ``W``).

        Returns:
            The implicit (stiff) 1D Euler flux divergence.
        """
        w = vars[0]

        rho, q, E = w.components()
        u = q / (rho + self.positivity_eps)
        # M-independent part of the pressure law: the stiff one
        p_leading = (self.gamma - 1) * E
        h_bg = self.p_background * self.gamma / (self.gamma - 1)

        # the continuity equation has no implicit contribution
        flux_rho = rho * 0.0

        # the stiff part of the pressure gradient
        flux_q = (1.0 / self.M**2) * p_leading.gradient("x")

        # O(1) part of the energy flux, plus the background-enthalpy term
        flux_e = self.gamma * (u * E).gradient("x") + h_bg * u.gradient("x")

        return ParamVecFunction.cat((flux_rho, flux_q, flux_e))


class SteadyEulerResidualExplicit2D(_SteadyEulerResidualBase):
    r"""Explicit part of the 2D multiscale Euler flux, for IMEX schemes.

    Same splitting as :class:`SteadyEulerResidualExplicit1D`, except that the
    density flux is carried by the implicit part.
    Sums with :class:`SteadyEulerResidualImplicit2D` to :class:`SteadyEulerResidual2D`.

    Args:
        domain: The spatial domain (dimension read from domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions. Default 1e-8.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional source term.
        model_type: Model type string; default "x" for semi-discrete setting.
    """

    SPACE_DIM = 2

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the explicit (non-stiff) part of the 2D Euler flux divergence.

        Args:
            *vars: The trial conserved state (the full solution ``W``).

        Returns:
            The explicit (non-stiff) 2D Euler flux divergence.
        """
        w = vars[0]

        rho, q1, q2, _E = w.components()
        rho_ = rho + self.positivity_eps
        q = ParamFieldFunction.cat([q1, q2])

        norm_m2 = q1**2 + q2**2
        # M**2 part of the pressure law: non-stiff once scaled by 1/M**2
        kinetic_pressure = (self.gamma - 1) * 0.5 * norm_m2 / rho_
        kinetic_energy = 0.5 * norm_m2 / rho_

        # density flux: carried by SteadyEulerResidualImplicit2D in 2D
        flux_rho = rho * 0.0

        # convective momentum flux plus the non-stiff part of the pressure gradient
        flux_q1 = (q * q1 / rho_).divergence("x")
        flux_q2 = (q * q2 / rho_).divergence("x")
        grad_pressure = kinetic_pressure.gradient("x")
        flux_q = ParamVecFunction.cat([flux_q1, flux_q2]) - grad_pressure

        # O(M**2) kinetic part of the energy flux
        flux_e = (
            -(self.gamma - 1) * self.M**2 * (q / rho_ * kinetic_energy).divergence("x")
        )

        return ParamVecFunction.cat((flux_rho, flux_q, flux_e))


class SteadyEulerResidualImplicit2D(_SteadyEulerResidualBase):
    r"""Implicit part of the 2D multiscale Euler flux, for IMEX schemes.

    Same splitting as :class:`SteadyEulerResidualImplicit1D`, plus the density
    flux ``div(q)``.
    Sums with :class:`SteadyEulerResidualExplicit2D` to :class:`SteadyEulerResidual2D`.

    Args:
        domain: The spatial domain (dimension read from domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions. Default 1e-8.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional source term.
        model_type: Model type string; default "x" for semi-discrete setting.
    """

    SPACE_DIM = 2

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute the implicit (stiff) part of the 2D Euler flux divergence.

        Args:
            *vars: The trial conserved state (the full solution ``W``).

        Returns:
            The implicit (stiff) 2D Euler flux divergence.
        """
        w = vars[0]

        rho, q1, q2, E = w.components()
        rho_ = rho + self.positivity_eps
        q = ParamFieldFunction.cat([q1, q2])

        # M-independent part of the pressure law: the stiff one
        p_leading = (self.gamma - 1) * E
        h_bg = self.p_background * self.gamma / (self.gamma - 1)

        # density flux (carried here in 2D, by the explicit part in 1D)
        flux_rho = q.divergence("x")

        # the stiff part of the pressure gradient
        flux_q = (1.0 / self.M**2) * p_leading.gradient("x")

        # O(1) part of the energy flux, plus the background-enthalpy term
        div_u = (q / rho_).divergence("x")
        flux_e = self.gamma * (q / rho_ * E).divergence("x") + h_bg * div_u

        return ParamVecFunction.cat((flux_rho, flux_q, flux_e))


def _select_euler_residual(dim: int, residual_1d: type, residual_2d: type) -> type:
    if dim == 1:
        return residual_1d
    elif dim == 2:
        return residual_2d
    msg = "Only 1D and 2D Euler are currently implemented."
    raise NotImplementedError(msg)


class SteadyEuler(AbstractPhysicalModel):
    """Semi-discrete model for full compressible Euler in dimensions 1 or 2.

    The spatial dimension d is inferred from main_domain.dim and the system
    size is d + 2 (density, d momentum components, total energy).

    Args:
        main_domain: Spatial domain (dimension read from main_domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional interior source term.
        bc: "weak" adds soft Dirichlet residuals on all boundaries;
            "strong" skips them (use with periodic embeddings or post-processing).
        f_bc_rhs: Dirichlet boundary target when bc="weak".
        model_type: Model type string; default "x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        gamma: float = 1.4,
        M: float = 1.0,  # noqa: N803
        positivity_eps: float = 1e-8,
        p_background: float = 0.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        d = self.main_domain.dim
        size = d + 2  # (ρ, v_1, …, v_d, E)

        residual = _select_euler_residual(
            d, SteadyEulerResidual1D, SteadyEulerResidual2D
        )

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): residual(
                domain=main_domain,
                time_domain=time_domain,
                M=M,
                gamma=gamma,
                positivity_eps=positivity_eps,
                p_background=p_background,
                f_rhs=f_rhs,
                model_type=model_type,
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                size=size,
                model_type=model_type,
                f_rhs=f_bc_rhs,
                time_domain=time_domain,
            )


class SteadyExplicitMultiscaleEuler(AbstractPhysicalModel):
    r"""Explicit (convective) part of an IMEX splitting of compressible Euler.

    ``explicit_pde`` of a ``DiscretePINN`` IMEX scheme, paired with
    :class:`SteadyImplicitMultiscaleEuler`; the two sum to :class:`SteadyEuler`.

    Args:
        main_domain: Spatial domain (dimension read from main_domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional interior source term.
        bc: "weak" adds soft Dirichlet residuals on all boundaries;
            "strong" skips them (use with periodic embeddings or post-processing).
        f_bc_rhs: Dirichlet boundary target when bc="weak".
        model_type: Model type string; default "x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        gamma: float = 1.4,
        M: float = 1.0,  # noqa: N803
        positivity_eps: float = 1e-8,
        p_background: float = 0.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        d = self.main_domain.dim
        size = d + 2  # (ρ, v_1, …, v_d, E)

        residual = _select_euler_residual(
            d, SteadyEulerResidualExplicit1D, SteadyEulerResidualExplicit2D
        )

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): residual(
                domain=main_domain,
                time_domain=time_domain,
                gamma=gamma,
                M=M,
                positivity_eps=positivity_eps,
                p_background=p_background,
                f_rhs=f_rhs,
                model_type=model_type,
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                size=size,
                model_type=model_type,
                f_rhs=f_bc_rhs,
                time_domain=time_domain,
            )


class SteadyImplicitMultiscaleEuler(AbstractPhysicalModel):
    r"""Implicit (acoustic) part of an IMEX splitting of compressible Euler.

    ``implicit_pde`` of a ``DiscretePINN`` IMEX scheme, paired with
    :class:`SteadyExplicitMultiscaleEuler`; the two sum to :class:`SteadyEuler`.

    Args:
        main_domain: Spatial domain (dimension read from main_domain.dim).
        time_domain: Time interval (t_min, t_max).
        gamma: Adiabatic exponent (>1). Default 1.4.
        M: Reference Mach number. Default 1.0.
        positivity_eps: Small floor added to ρ in divisions.
        p_background: Known constant background pressure. Default 0.0.
        f_rhs: Optional interior source term.
        bc: "weak" adds soft Dirichlet residuals on all boundaries;
            "strong" skips them (use with periodic embeddings or post-processing).
        f_bc_rhs: Dirichlet boundary target when bc="weak".
        model_type: Model type string; default "x".
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        gamma: float = 1.4,
        M: float = 1.0,  # noqa: N803
        positivity_eps: float = 1e-8,
        p_background: float = 0.0,
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        bc: str = "weak",
        f_bc_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)

        msg = (
            f"main_domain should be an instance of VolumetricDomain, "
            f"got {self.main_domain}"
        )
        assert isinstance(self.main_domain, VolumetricDomain), msg

        d = self.main_domain.dim
        size = d + 2  # (ρ, v_1, …, v_d, E)

        residual = _select_euler_residual(
            d, SteadyEulerResidualImplicit1D, SteadyEulerResidualImplicit2D
        )

        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): residual(
                domain=main_domain,
                time_domain=time_domain,
                gamma=gamma,
                M=M,
                positivity_eps=positivity_eps,
                p_background=p_background,
                f_rhs=f_rhs,
                model_type=model_type,
            ),
        }
        if bc == "weak":
            self.add_on_every_boundary(
                DirichletResidual,
                size=size,
                model_type=model_type,
                f_rhs=f_bc_rhs,
                time_domain=time_domain,
            )
