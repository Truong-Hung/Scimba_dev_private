"""A model for residuals."""

from __future__ import annotations

import functools
import inspect
import warnings
from abc import abstractmethod
from typing import Callable

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.base import SurfacicDomain, VolumetricDomain
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
    model_type_with_normals,
    model_type_without_time,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.utils.functional_fields import (
    AbstractFunctionalField,
    FixedFunction,
    ParametricField,
)
from scimba_jax.utils.model_type import check_model_type
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.scimba_pytree import dynamic as dynamic  # re-export
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE, NDARRAYS_FUNC_TYPE

PARAM_FUNC_TYPE = (
    ParamScalarFunction
    | ParamFieldFunction
    | ParamVecFunction
    | ParamMatrixFunction
    | ParamFunction
)
DICT_OF_DOMAINS_TYPE = dict["str", SurfacicDomain]
DOMAIN_TYPE = VolumetricDomain | DICT_OF_DOMAINS_TYPE
F_RHS_TYPE = NDARRAYS_FUNC_TYPE | AbstractFunctionalField | ParametricField | None


# Base residual


@functools.cache
def _accepts_precomputed(residual_class: type) -> bool:
    """Whether ``residual_class.construct_residual`` takes ``precomputed`` (cached)."""
    parameters = inspect.signature(residual_class.construct_residual).parameters
    return "precomputed" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


class AbstractResidual(ScimbaPytree):
    """A class for generic residuals.

    Args:
        size: The number of scalar equations of the residual.
        model_type: The symbols (t, x, n, v, mu) involved, e.g. ``"x_mu"``;
            empty for the initial condition of an ODE.
    """

    size: int
    model_type: str

    def __init__(
        self,
        size: int = 1,
        model_type: str = "x_mu",
    ):
        self.size = size
        check_model_type(model_type, "model_type")
        self.model_type = model_type

    def _pre_processing(self, *rho: PARAM_FUNC_TYPE) -> tuple[PARAM_FUNC_TYPE, ...]:
        return rho

    def pre_processed_construct_residual(
        self, *rho: PARAM_FUNC_TYPE, precomputed: dict | None = None
    ) -> PARAM_FUNC_TYPE:
        """Apply pre-processing to the variables, then construct the residual.

        Args:
            *rho: Variables of the approximation space.
            precomputed: Optional dict of pre-computed quantities.

        Returns:
            The residual evaluation function.
        """
        processed = self._pre_processing(*rho)
        # Forwarded only to residuals that declare the keyword.
        if precomputed is not None and _accepts_precomputed(type(self)):
            return self.construct_residual(*processed, precomputed=precomputed)
        return self.construct_residual(*processed)

    @abstractmethod
    def construct_residual(
        self, *rho: PARAM_FUNC_TYPE, precomputed: dict | None = None
    ) -> PARAM_FUNC_TYPE:
        """Construct the residual evaluation function from variables.

        Args:
            *rho: Variables of the approximations space.
            precomputed: Optional dict of pre-computed quantities.

        Returns:
            The residual evaluation function.
        """


@functools.cache
def build_rhs_zero(size: int) -> NDARRAYS_FUNC_TYPE:
    """Build a right-hand side function that is identically zero (one per size).

    Args:
        size: The number of equations (vector dimension).

    Returns:
        A callable that returns a zero array of the given size.
    """

    def f_rhs_zero(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.zeros((size,), dtype=scimba.xp.float64)

    return f_rhs_zero


class PhysicalResidual(AbstractResidual):
    """A class for physical residuals.

    Args:
        domain: The space domain of the residual.
        size: The number of scalar equations of the residual.
        model_type: The symbols (t, x, n, v, mu) involved, e.g. ``"x_mu"``;
            empty for the initial condition of an ODE (then no domain is needed).
        f_rhs: The right-hand side (source term), zero by default.
        time_domain: The time domain of the residual.
        rhs_shift: A map applied to the BATCH of collocation points before the
            right-hand side is evaluated, ``(*batch) -> batch`` in ``model_type``
            order (``lambda x, mu: (phi(x), mu)``): ``f_rhs(phi(x))`` with a
            non-local ``phi`` (a particle push). The residual, the trial
            function and the assembly keep the unshifted points.
    """

    #: See the constructor; a callable, so static, and shared by every batch.
    rhs_shift: Callable | None = None

    def __init__(
        self,
        domain: DOMAIN_TYPE | None = None,
        size: int = 1,
        model_type: str = "x_mu",
        f_rhs: F_RHS_TYPE = None,
        time_domain: tuple[float, ...] | None = None,
        rhs_shift: Callable | None = None,
    ):
        super().__init__(size, model_type)

        self.domain = domain
        self.f_rhs = self._construct_rhs(f_rhs)
        self.rhs_shift = rhs_shift
        self.time_domain = tuple() if time_domain is None else time_domain

        assert (len(self.time_domain) == 2) or ("t" not in model_type.split("_")), (
            "a time-dependent physical residual must have a time_domain"
        )
        assert (domain is not None) or ("x" not in model_type.split("_")), (
            "a space-dependent physical residual must have a domain"
        )

    def _construct_rhs(
        self, f_rhs: F_RHS_TYPE
    ) -> AbstractFunctionalField | FixedFunction:
        # A functional field only when one is given; one source is a FixedFunction.
        if isinstance(f_rhs, (AbstractFunctionalField, FixedFunction, ParametricField)):
            return f_rhs
        if f_rhs is None:
            return FixedFunction(build_rhs_zero(self.size))
        return FixedFunction(f_rhs)


class InteriorResidual(PhysicalResidual):
    """A physical residual defined on the interior of a volumetric domain.

    Args:
        domain: Interior volumetric domain (or None for time-only models).
        size: Number of scalar equations.
        model_type: Variable type string (default ``"x_mu"``).
        f_rhs: Right-hand side of the residual.
        time_domain: Time domain as a 2-element tuple (or None).
        rhs_shift: See :class:`PhysicalResidual`.
    """

    def __init__(
        self,
        domain: VolumetricDomain | None = None,
        size: int = 1,
        model_type: str = "x_mu",
        f_rhs: F_RHS_TYPE = None,
        time_domain: tuple[float, ...] | None = None,
        rhs_shift: Callable | None = None,
    ):
        super().__init__(
            domain,
            size=size,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
            rhs_shift=rhs_shift,
        )

        assert (self.domain is not None) or (len(self.time_domain) == 2), (
            "an InteriorResidual must be attached to at least a domain or a time_domain"
        )
        self.dim = (0 if domain is None else domain.dim) + int(time_domain is not None)


class BoundaryResidual(PhysicalResidual):
    """A physical residual defined on the labeled boundaries of a domain.

    Args:
        domain: Dictionary of boundary domains (label → SurfacicDomain).
        size: Number of scalar equations.
        model_type: Variable type string (default ``"x_mu"``).
        f_rhs: Right-hand side of the residual.
        time_domain: Time domain as a 2-element tuple (or None).
    """

    def __init__(
        self,
        domain: DICT_OF_DOMAINS_TYPE,
        size: int = 1,
        model_type: str = "x_mu",
        f_rhs: F_RHS_TYPE = None,
        time_domain: tuple[float, ...] | None = None,
    ):
        assert "x" in model_type.split("_"), (
            "BoundaryResiduals are for space-dependent models, got " + model_type
        )

        super().__init__(
            domain=domain,
            size=size,
            model_type=model_type_with_normals(model_type),
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

        self.dim = {
            label: domain[label].dim + int(time_domain is not None) for label in domain
        }

    def _pre_processing(self, *rho: PARAM_FUNC_TYPE) -> tuple[PARAM_FUNC_TYPE, ...]:
        return tuple(var.with_normals() for var in rho)


class InitialResidual(PhysicalResidual):
    """A physical residual defined at the initial time of a time-dependent model.

    Args:
        domain: Interior volumetric domain (or None for ODE initial conditions).
        time_domain: Initial time as a single-element tuple (default ``(0.0,)``).
        size: Number of scalar equations.
        model_type: Variable type string (default ``"t_x_mu"``).
        f_rhs: Right-hand side of the residual.
    """

    def __init__(
        self,
        domain: DOMAIN_TYPE | None = None,
        time_domain: tuple[float] = (0.0,),
        size: int = 1,
        model_type: str = "t_x_mu",
        f_rhs: F_RHS_TYPE = None,
    ):
        assert "t" in model_type.split("_"), (
            "InitialResiduals are for time-dependent models, got " + model_type
        )

        super().__init__(
            domain=domain,
            size=size,
            model_type=model_type_without_time(model_type),
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

        self.dim = (
            0
            if self.domain is None
            else (
                domain.dim
                if isinstance(domain, VolumetricDomain)
                else {label: domain[label].dim for label in domain}
            )
        )


class DataResidual(AbstractResidual):
    """A class for data residuals.

    Args:
        size: The number of scalar equations of the residual.
        model_type: The symbols (t, x, n, v, mu) involved, e.g. ``"x_mu"``.
        data: Batched arrays ``(args..., values)`` with ``values = f(*args)``;
            empty (deprecated) creates the residual without data.
        batchable_args: Whether the args vary across a batch of residuals;
            when False they are shared constants (``numpy``, in the aux_data).

    Raises:
        ValueError: When data is given with fewer than two arrays.
    """

    # data_args: numpy, one copy shared by a batch; data_args_dyn: one per model.
    data_args: tuple[NDARRAY_TYPE, ...] = ()
    data_args_dyn: tuple[NDARRAY_TYPE, ...] = dynamic()
    data_vals: tuple[NDARRAY_TYPE, ...] = dynamic()

    def __init__(
        self,
        size: int = 1,
        model_type: str = "x_mu",
        data: tuple[NDARRAY_TYPE, ...] = tuple(),
        batchable_args: bool = False,
    ):
        super().__init__(size, model_type)
        if (data is None) or len(data) == 0:
            warnings.warn(
                "DataResidual instantiated without data. "
                "Data should now be attached to the residual itself, "
                "not to the sampler. This backward-compatible behavior "
                "will be removed in a future version."
            )
            self.data_args = tuple()
            self.data_args_dyn = tuple()
            self.data_vals = tuple()
        elif len(data) <= 1:
            raise ValueError("DataResidual requires at least two data arrays.")
        else:
            if batchable_args:
                self.data_args = tuple()
                self.data_args_dyn = data[:-1]
            else:
                # Shared without duplication; a tracer here raises, as it should.
                self.data_args = tuple(np.asarray(a) for a in data[:-1])
                self.data_args_dyn = tuple()

            self.data_vals = (data[-1],)
