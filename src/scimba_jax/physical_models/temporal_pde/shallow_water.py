"""Steady shallow water (Saint-Venant) PINN residuals, 1D and 2D.

``bathymetry`` is a callable ``Z(x, ...)`` of canonical variable names; its gradient
is taken by autodiff. ``bathymetry=None`` is a flat bottom.
"""

from typing import Callable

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
    InteriorResidual,
)


def _bathymetry_gradient(
    ref: ParamScalarFunction, bathymetry: Callable
) -> ParamFieldFunction:
    """Gradient of the bathymetry, as a ``ParamScalarFunction``."""
    z_raw = ref._to_paramfunc(bathymetry)
    z = ParamScalarFunction(z_raw.dims, z_raw.fn, f_type=z_raw.f_type)
    return z.gradient("x")


class SteadyShallowWaterResidual1D(InteriorResidual):
    r"""Steady 1D momentum-balance residual for a PINN prior on ``h`` alone.

    ``dx(q_0^2 / h + g h^2 / 2) + g h Z'(x) = 0``, the discharge ``q_0`` being fixed.

    Args:
        domain: Spatial domain.
        gravity: Gravitational acceleration.
        discharge: The fixed steady discharge ``q_0``.
        bathymetry: Optional bathymetry callable ``Z(x, ...) -> Z(x)``.
        model_type: The model type ("x_mu" by default).
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        gravity: float,
        discharge: float,
        bathymetry: Callable[..., PARAM_FUNC_TYPE] | None = None,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)
        self.gravity = gravity
        self.discharge = discharge
        self.bathymetry = bathymetry

    def construct_residual(self, *variables: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the steady 1D momentum-balance residual.

        Args:
            *variables: The network variables (``h``).

        Returns:
            The steady 1D momentum-balance residual.
        """
        h = variables[0]
        assert isinstance(h, ParamScalarFunction)

        momentum_flux = (self.discharge * self.discharge) / h + 0.5 * self.gravity * (
            h * h
        )
        residual = momentum_flux.partial_derivative("x", 0)

        if self.bathymetry is not None:
            grad_z = _bathymetry_gradient(h, self.bathymetry)
            residual = residual + self.gravity * h * grad_z[0]
        return residual


class SteadyShallowWater1D(AbstractPhysicalModel):
    """Physical model wrapping :class:`SteadyShallowWaterResidual1D`.

    Args:
        main_domain: Spatial domain.
        gravity: Gravitational acceleration.
        discharge: The fixed steady discharge ``q_0``.
        bathymetry: Optional bathymetry callable ``Z(x, ...) -> Z(x)``.
        model_type: The model type ("x_mu" by default).
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        gravity: float,
        discharge: float,
        bathymetry: Callable[..., PARAM_FUNC_TYPE] | None = None,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyShallowWaterResidual1D(
                domain=main_domain,
                gravity=gravity,
                discharge=discharge,
                bathymetry=bathymetry,
                model_type=model_type,
                f_rhs=f_rhs,
            ),
        }


def _identity_components(h, qx, qy):
    return h, qx, qy


class SteadyShallowWaterResidual2D(InteriorResidual):
    r"""Steady 2D momentum-balance residual.

    ``div(Q ⊗ Q / h) + grad(g h^2 / 2) + g h grad(Z) = 0`` on ``(h, qx, qy)``, which
    ``components`` extracts from the network outputs (identity by default).

    Args:
        domain: Spatial domain.
        gravity: Gravitational acceleration.
        bathymetry: Optional bathymetry callable ``Z(x, ...) -> Z(x)``.
        components: ``(*variables[0].components()) -> (h, qx, qy)`` (identity).
        model_type: The model type ("x_mu" by default).
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        gravity: float,
        bathymetry: Callable[..., PARAM_FUNC_TYPE] | None = None,
        components: Callable[..., tuple[PARAM_FUNC_TYPE, ...]] | None = None,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(domain=domain, size=2, model_type=model_type, f_rhs=f_rhs)
        self.gravity = gravity
        self.bathymetry = bathymetry
        self.components = components

    def construct_residual(self, *variables: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the steady 2D momentum-balance residual.

        Args:
            *variables: The network variables (the conserved state).

        Returns:
            The steady 2D momentum-balance residual.
        """
        w = variables[0]
        assert isinstance(w, ParamVecFunction)
        extract = (
            self.components if self.components is not None else _identity_components
        )
        h, qx, qy = extract(*w.components())
        q = ParamFieldFunction.cat([qx, qy])

        flux_q1 = (q * qx / h).divergence("x")
        flux_q2 = (q * qy / h).divergence("x")
        grad_p = (0.5 * self.gravity * (h * h)).gradient("x")
        flux_q = ParamVecFunction.cat([flux_q1, flux_q2]) + grad_p

        if self.bathymetry is None:
            return flux_q

        grad_z = _bathymetry_gradient(h, self.bathymetry)
        return flux_q + self.gravity * h * grad_z


class SteadyShallowWater2D(AbstractPhysicalModel):
    """Physical model wrapping :class:`SteadyShallowWaterResidual2D`.

    Args:
        main_domain: Spatial domain.
        gravity: Gravitational acceleration.
        bathymetry: Optional bathymetry callable ``Z(x, ...) -> Z(x)``.
        components: Optional hook ``(*raw) -> (h, qx, qy)``; defaults to identity.
        model_type: The model type ("x_mu" by default).
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        gravity: float,
        bathymetry: Callable[..., PARAM_FUNC_TYPE] | None = None,
        components: Callable[..., tuple[PARAM_FUNC_TYPE, ...]] | None = None,
        model_type: str = "x_mu",
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyShallowWaterResidual2D(
                domain=main_domain,
                gravity=gravity,
                bathymetry=bathymetry,
                components=components,
                model_type=model_type,
                f_rhs=f_rhs,
            ),
        }
