"""Time-dependent kernel collocation via Runge-Kutta (Butcher tableau) stepping.

Solves ``du/dt + A(u) = f(t)`` for a spatial interior residual ``A`` with an
explicit or diagonally implicit tableau (IMEX rejected). Each stage is a
stationary problem solved by :class:`EllipticCollocationScheme`.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.galerkin.galerkin import as_param_function
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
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
from scimba_jax.time_discrete.abstract_time_discrete_linear_solver import (
    AbstractTimeDiscreteLinearSolver,
)
from scimba_jax.time_discrete.butcher_tableau import ButcherTableau
from scimba_jax.utils.scimba_pytree import ScimbaPytree

#: Options of the collocation solve itself, not settings of its solver.
_SOLVE_OPTIONS = {
    "matrix_free",
    "matrix_regularization",
    "gauss_newton_adjoint",
    "danskin",
}


class _IdentityInteriorResidual(InteriorResidual):
    """``u - f = 0``: the residual an L2 fit to ``f`` minimizes at each point."""

    def construct_residual(self, *rho: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        return rho[0]


class _CollocationModel(AbstractPhysicalModel):
    """A collocation PDE model built from one interior residual and one datum.

    One Dirichlet residual per boundary group, all sharing ``dirichlet_rhs``.

    Args:
        main_domain: The spatial domain.
        interior_residual: The ``"interior"`` residual.
        dirichlet_rhs: ``(x, n, mu) -> value``, the Dirichlet datum; required
            when the scheme has boundary collocation points.
        model_type: Passed to :class:`DirichletResidual`.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        interior_residual: InteriorResidual,
        dirichlet_rhs: NDARRAYS_FUNC_TYPE | None = None,
        model_type: str = "x_mu",
    ):
        super().__init__(main_domain=main_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            "interior": interior_residual
        }
        if dirichlet_rhs is not None:
            for boundary in self.boundaries:
                self.physical_residuals[boundary] = DirichletResidual(
                    domain=self.boundaries[boundary],
                    model_type=model_type,
                    f_rhs=dirichlet_rhs,
                )


class _RKStageResidual(InteriorResidual):
    """The interior residual solved for one Runge-Kutta stage's unknown ``U_i``.

    ``U_i + a_ii dt A(U_i) = u_n + a_ii dt f(t_i) - dt sum_j w_j (A(U_j) - f(t_j))``,
    the known stages ``U_j`` entering as fixed fields.

    Args:
        spatial_residual_i: The spatial residual bound to ``t_i`` (implicit
            term only, unused when ``a_ii == 0``).
        variables: The collocation variables, shared by every stage.
        u_n_dofsl: Coefficients of ``u_n``, the unconditional base of
            every stage.
        known: ``(weight, dofsl_j, spatial_residual_j)`` for every
            already-known stage ``U_j`` entering the explicit sum, with
            ``spatial_residual_j`` bound to ``U_j``'s own time ``t_j``.
        a_ii: The (possibly zero) diagonal Runge-Kutta coefficient of this
            stage.
        dt: The time step.
        domain: The spatial domain (passed through to ``InteriorResidual``).
    """

    def __init__(
        self,
        spatial_residual_i: InteriorResidual,
        variables: CollocationVariables,
        u_n_dofsl: scimba.xp.ndarray,
        known: list[tuple[float, scimba.xp.ndarray, InteriorResidual]],
        a_ii: float,
        dt: float,
        domain: VolumetricDomain,
    ):
        self.spatial_residual_i = spatial_residual_i
        self.variables = variables
        self.u_n_dofsl = u_n_dofsl
        self.known_weights = [float(w) for w, _, _ in known]
        self.known_dofsl = [d for _, d, _ in known]
        self.known_spatial_residuals = [r for _, _, r in known]
        self.a_ii = float(a_ii)
        self.dt = float(dt)
        super().__init__(
            domain=domain,
            size=spatial_residual_i.size,
            model_type=spatial_residual_i.model_type,
            f_rhs=self._stage_rhs,
        )

    def _known_field(self, dofsl: scimba.xp.ndarray) -> PARAM_FUNC_TYPE:
        """Wrap solved coefficients as a ParamFunction of ``(x, mu)``."""
        variables = self.variables
        dim = variables.basis.dim

        def fn(_scheme_pytree, x, _mu):
            return CollocationVariables._classical_evaluate_vmap_pure(
                variables, dofsl, x
            )

        return as_param_function(
            variables.basis, dim, fn, "x_mu", variables.basis.output_dim
        )

    def _stage_rhs(self, x: scimba.xp.ndarray, mu: Any = None) -> scimba.xp.ndarray:
        """The stage's source terms (``f(t_i)``, ``f(t_j)``) at one point."""
        total = scimba.xp.zeros((self.size,))
        if self.a_ii != 0.0:
            total = total + self.a_ii * self.dt * self.spatial_residual_i.f_rhs(x, mu)
        for w, res_j in zip(self.known_weights, self.known_spatial_residuals):
            if w == 0.0:
                continue
            total = total - self.dt * w * res_j.f_rhs(x, mu)
        return total

    def construct_residual(self, *rho: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """The LHS of the stage equation, with ``u_n`` and every ``A(U_j)``.

        They read ``self`` through the traced pytree, so a trajectory stays
        differentiable with respect to the basis.

        Args:
            *rho: The stage's own trial variable(s) (``rho[0]`` is ``U_i``).

        Returns:
            The LHS ParamFunction of the stage equation.
        """
        u_i = rho[0]
        lhs = u_i
        if self.a_ii != 0.0:
            a_dt = self.a_ii * self.dt
            lhs = lhs + a_dt * self.spatial_residual_i.construct_residual(*rho)
        lhs = lhs - self._known_field(self.u_n_dofsl)
        for w, dofsl_j, res_j in zip(
            self.known_weights, self.known_dofsl, self.known_spatial_residuals
        ):
            if w == 0.0:
                continue
            u_j = self._known_field(dofsl_j)
            lhs = lhs + self.dt * w * res_j.construct_residual(u_j)
        return lhs


class TimeDiscreteCollocationScheme(AbstractTimeDiscreteLinearSolver, ScimbaPytree):
    """Time-steps a kernel collocation spatial residual with an RK method.

    Every stage is solved by :meth:`EllipticCollocationScheme.solve` on the same
    basis and points; only the coefficients change.

    Args:
        spatial_residual_factory: ``t -> InteriorResidual``, the spatial
            residual ``A(u) = f(t)`` with its time-dependent data (source,
            coefficients) bound to ``t``.
        variables: The kernel collocation variables, shared by every stage.
        collocation_points: Interior collocation points, shape ``(n_in, dim)``.
        bc_collocation_points: Boundary collocation points.
        main_domain: The spatial domain the residuals are attached to.
        butcher_tableau: The time integrator, explicit or diagonally implicit.
        dt: The (fixed) time step.
        dirichlet_factory: ``t -> (x, n, mu) -> g``, the Dirichlet datum at
            time ``t``; required whenever ``bc_collocation_points`` is given.
        model_type: Passed to the Dirichlet boundary residual at every stage.
        weights: Per-residual least-squares weights, forwarded to every stage;
            a ``0.0`` boundary entry leaves that component unconstrained.
        solver: The stage solver (``GaussNewton()`` by default,
            ``LinearLeastSquares`` for an affine residual).
        **options: Forwarded to :meth:`EllipticCollocationScheme.solve`: its
            own options (``matrix_free``, ``matrix_regularization``...), or
            deprecated solver settings (``max_iter``, ``tol``): pass ``solver=``.
    """

    def __init__(
        self,
        spatial_residual_factory: Callable[[float], InteriorResidual],
        variables: CollocationVariables,
        collocation_points: scimba.xp.ndarray,
        bc_collocation_points: scimba.xp.ndarray,
        main_domain: VolumetricDomain,
        butcher_tableau: ButcherTableau,
        dt: float,
        dirichlet_factory: Callable[[float], Callable] | None = None,
        model_type: str = "x_mu",
        weights: dict[str, list] | None = None,
        solver: Any = None,
        **options: Any,
    ):
        self._reject_imex_tableau(butcher_tableau)

        # Prime the domain's boundary cache outside any trace.
        main_domain.get_all_boundaries()

        self.spatial_residual_factory = spatial_residual_factory
        self.variables = variables
        # numpy: the stage schemes built inside a trace need concrete points.
        self.collocation_points = np.asarray(collocation_points)
        self.bc_collocation_points = np.asarray(bc_collocation_points)
        self.main_domain = main_domain
        self.butcher_tableau = butcher_tableau
        self.dt = float(dt)
        self.dirichlet_factory = dirichlet_factory
        self.model_type = model_type
        self.weights = weights
        settings = sorted(set(options) - _SOLVE_OPTIONS)
        if settings:
            warnings.warn(
                f"TimeDiscreteCollocationScheme: the solver options {settings} are"
                " deprecated; pass solver=GaussNewton(...) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        if solver is not None:
            options = {**options, "solver": solver}
        self.solver = solver
        self.newton_kwargs = options
        self.is_implicit = not butcher_tableau.no_implicit

    def initialize(self, u0: Callable) -> scimba.xp.ndarray:
        """Fit the initial condition onto the collocation coefficients.

        A collocation solve of ``u - u0 = 0`` at interior and boundary points.

        Args:
            u0: The initial condition, as :class:`EllipticCollocationScheme`
                residuals expect it: ``(x, mu) -> value`` for one point
                (vmapped internally over the collocation points).

        Returns:
            Coefficients of the fitted initial condition (also left on
            ``self.variables.dofsl``).
        """
        proj_interior = _IdentityInteriorResidual(
            domain=self.main_domain, model_type=self.model_type, f_rhs=u0
        )
        proj_pde = _CollocationModel(
            self.main_domain,
            proj_interior,
            dirichlet_rhs=lambda x, _n, mu: u0(x, mu),
            model_type=self.model_type,
        )
        scheme = EllipticCollocationScheme(
            proj_pde,
            self.variables,
            self.collocation_points,
            self.bc_collocation_points,
            weights=self.weights,
        )
        scheme = EllipticCollocationScheme.solve(scheme)
        return scheme.variables.dofsl

    def _stage_pde(
        self,
        known: list[tuple[float, scimba.xp.ndarray, InteriorResidual]],
        u_n_dofsl: scimba.xp.ndarray,
        a_ii: float,
        t_i: float,
        spatial_i: InteriorResidual,
    ) -> AbstractPhysicalModel:
        """Build the stationary model for one RK stage, at time ``t_i``."""
        stage_residual = _RKStageResidual(
            spatial_i,
            self.variables,
            u_n_dofsl,
            known,
            a_ii,
            self.dt,
            domain=self.main_domain,
        )
        dirichlet_rhs = self.dirichlet_factory(t_i) if self.dirichlet_factory else None
        return _CollocationModel(
            self.main_domain, stage_residual, dirichlet_rhs, model_type=self.model_type
        )

    def _stage_data(self, t: float, ctx: None = None) -> InteriorResidual:
        """The spatial residual at time ``t`` (see base class)."""
        return self.spatial_residual_factory(t)

    def _solve_stage(
        self,
        known: list[tuple[float, scimba.xp.ndarray, InteriorResidual]],
        dofsl_n: scimba.xp.ndarray,
        a_ii: float,
        t_i: float,
        data_i: InteriorResidual,
        ctx: None,
        guess: scimba.xp.ndarray | None = None,
        adjoint_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        stage_pde = self._stage_pde(known, dofsl_n, a_ii, t_i, data_i)
        scheme = EllipticCollocationScheme(
            stage_pde,
            self.variables,
            self.collocation_points,
            self.bc_collocation_points,
            weights=self.weights,
        )
        scheme = EllipticCollocationScheme.solve(
            scheme, dofsl_init=dofsl_n, **self.newton_kwargs
        )
        return scheme.variables.dofsl
