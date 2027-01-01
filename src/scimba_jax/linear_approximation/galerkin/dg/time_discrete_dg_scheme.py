"""Time-discrete DG scheme with Runge-Kutta (Butcher tableau) stages.

A stage residual is a linear combination of whole DG operators, each with its
own flux: ``M(U_i) - M(u_n) + a_ii dt A_h(U_i, t_i) + dt sum_j w_j A_h(U_j, t_j)``.
Each implicit stage is a :class:`GalerkinStage`, solved by the solver of every
stationary Galerkin problem (``NewtonKrylov``/``NewtonSolver`` through
``solve_with_implicit_diff``), adjoint included: ``scimba.grad`` goes through
the time loop as it does for the FEM schemes.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.galerkin.dg.artificial_viscosity import (
    ArtificialViscosity,
    WithArtificialViscosity,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme_mono_space import (
    EllipticDGschemeMonoSpace,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    AbstractFlux,
    SIPGFlux,
    SumFlux,
)
from scimba_jax.linear_approximation.galerkin.dg.limiters import AbstractLimiter
from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import _x_dim
from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (
    GalerkinStage,
    TimeDiscreteGalerkinScheme,
    learned_geometry,
)
from scimba_jax.linear_approximation.solvers.newton import deprecated_solver_options
from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec
from scimba_jax.linear_approximation.variables.variables_dg import (
    VariablesDG,
    _jitted_mass,
    factorise_cell_masses,
    solve_cell_masses,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryCondition,
)
from scimba_jax.time_discrete.butcher_tableau import ButcherTableau
from scimba_jax.utils.padded_batch import concrete_jit


def _limit_initial(scheme: Any, dofsl: Any, t0: Any) -> Any:
    """The scheme's limiter on the initial state (one compiled program)."""
    return scheme.limiter(dofsl, scheme._transform_context(0, t0, 0.0))


_limit_initial_compiled = concrete_jit(_limit_initial)


class _ZeroFlux(AbstractFlux):
    """The flux that adds nothing, so a mass weak form assembles exactly ``M(u)``."""

    def __call__(self, varL, varR):  # noqa: N803
        _, vL, *_ = varL
        _, vR, *_ = varR
        return scimba.xp.zeros_like(vL), scimba.xp.zeros_like(vR)

    def boundary_call(self, var_interior, n_interior, dirichlet_val):
        _, v, *_ = var_interior
        return scimba.xp.zeros_like(v)


class _MassWeakForm(AbstractWeakForm):
    """The mass weak form ``(u, v)``, assembled with :class:`_ZeroFlux`."""

    def bilinear_form(self, u, v):
        return u * v

    def linear_form(self, v):
        return v * 0.0


class TimeDiscreteDGscheme(TimeDiscreteGalerkinScheme):
    """Time-steps a DG spatial weak form with an explicit or implicit RK method.

    Args:
        spatial_weak_form_factory: See :class:`TimeDiscreteGalerkinScheme`.
        variables: The DG space (mesh + basis), shared by every stage.
        flux: The numerical flux (on curved cells, ``sigma`` above ``p (p + 1)``).
        butcher_tableau: See :class:`TimeDiscreteGalerkinScheme`.
        dt: The fixed time step.
        dirichlet: The Dirichlet datum ``x -> g``, imposed weakly through the flux.
        dirichlet_factory: See :class:`TimeDiscreteGalerkinScheme`.
        scheme_cls: Class of each stage's spatial scheme, same constructor and
            ``_assembly_scheme_pure``/``_jacobian_scheme`` signatures.
        artificial_viscosity: Shock-capturing term, re-flagged once per step from
            ``dofsl_n``; with an explicit tableau ``dt`` must meet its parabolic limit.
        stage_transforms: See :class:`TimeDiscreteGalerkinScheme`.
        solver: The stage solver; ``NewtonKrylov(tol=1e-13)`` by default
            (``NewtonSolver`` for the dense Jacobian).
        limiter: An :class:`AbstractLimiter` (e.g. ``PositivityLimiter``),
            prepared once before the loop, applied to the initial state and
            after every stage (positions ``1..s``); a ``stage_transforms`` hook
            at the same position runs first, then the limiter.
        boundary_conditions: ``{label: condition}`` (``"west"``, ``"boundary"``,
            ...), e.g. ``Transmissive()`` or ``Dirichlet(g)``; exclusive with
            ``dirichlet``/``dirichlet_factory``.
        **options: Deprecated flat settings (``max_iter``, ``tol``,
            ``matrix_free``, ``cg_solver``, ``preconditioner``,
            ``max_iter_linear``): pass ``solver=`` instead.

    Raises:
        ValueError: If ``boundary_conditions`` and a Dirichlet datum are both given.
    """

    def __init__(
        self,
        spatial_weak_form_factory: AbstractWeakForm
        | Callable[[float], AbstractWeakForm],
        variables: VariablesDG,
        flux: AbstractFlux,
        butcher_tableau: ButcherTableau,
        dt: float,
        dirichlet: Callable | None = None,
        dirichlet_factory: Callable[[float], Callable] | None = None,
        scheme_cls: type[EllipticDGschemeMonoSpace] = EllipticDGschemeMonoSpace,
        artificial_viscosity: ArtificialViscosity | None = None,
        stage_transforms: dict | None = None,
        solver: Any = None,
        limiter: AbstractLimiter | None = None,
        boundary_conditions: dict[str, AbstractBoundaryCondition] | None = None,
        **options: Any,
    ):
        if boundary_conditions and (
            dirichlet is not None or dirichlet_factory is not None
        ):
            raise ValueError(
                "pass boundary_conditions or dirichlet/dirichlet_factory, not both "
                "(a Dirichlet datum is Dirichlet(g) in boundary_conditions)"
            )
        super().__init__(
            spatial_weak_form_factory,
            variables,
            butcher_tableau,
            dt,
            dirichlet=dirichlet,
            dirichlet_factory=dirichlet_factory,
            stage_transforms=stage_transforms,
        )
        self._hold_solver(
            deprecated_solver_options(
                type(self).__name__, solver, options, {"tol": 1e-13}
            )
        )
        self.flux = flux
        self.scheme_cls = scheme_cls
        self.artificial_viscosity = artificial_viscosity
        self.limiter = limiter
        self.boundary_conditions = dict(boundary_conditions or {})

        self._mass_pde = AbstractPhysicalWeakModel.from_weak_form(
            _MassWeakForm(dim=_x_dim(variables.mesh)), dirichlet=None
        )

    @property
    def _mass_scheme(self) -> EllipticDGschemeMonoSpace:
        """The mass operator ``M(U)`` on this scheme's (current) space."""

        def build(pde, spaces):
            return EllipticDGschemeMonoSpace(
                pde,
                spaces,
                _ZeroFlux(),
            )

        scheme = self._from_template(("mass",), build, self._mass_pde)
        scheme.variables = self.variables
        return scheme

    def _build_spatial_scheme(
        self,
        t: float,
        spatial_weak_form_factory: Callable[[float], AbstractWeakForm],
        flux: AbstractFlux,
    ) -> EllipticDGschemeMonoSpace:
        """The full (volume + flux + boundary) DG operator at time ``t``."""
        spatial_weak_form = spatial_weak_form_factory(t)
        dirichlet = self.dirichlet_factory(t) if self.dirichlet_factory else None
        pde = AbstractPhysicalWeakModel.from_weak_form(
            spatial_weak_form, dirichlet=dirichlet
        )
        for label, condition in self.boundary_conditions.items():
            pde.add_boundary_condition(label, condition)

        def build(pde, spaces):
            return self.scheme_cls(
                pde,
                spaces,
                flux,
            )

        scheme = self._from_template((self.scheme_cls, flux), build, pde)
        scheme.variables = self.variables
        return scheme

    def _before_solve(self, dofsl_init: scimba.xp.ndarray, t0: float) -> None:
        """Build the stage templates now, before the time loop is traced."""
        self._mass_scheme  # noqa: B018 (builds the mass template)
        self._build_spatial_scheme(t0, self.spatial_weak_form_factory, self.flux)
        if self.artificial_viscosity is not None:
            # The viscous operator has its own template (another flux key);
            # built inside the loop, its preparation would read the traced
            # viscosity of the step.
            factory, flux = self._step_operator(dofsl_init)
            self._build_spatial_scheme(t0, factory, flux)
        if self.limiter is not None and not self.limiter.prepared:
            # Host work (basis values at the check points), once per scheme.
            self.limiter = self.limiter.prepare(self.variables)

    def _initial_state(
        self, dofsl_init: scimba.xp.ndarray, t0: float
    ) -> scimba.xp.ndarray:
        """The limited initial state (a projection may leave the admissible set)."""
        if self.limiter is None:
            return dofsl_init
        return _limit_initial_compiled(self, dofsl_init, scimba.xp.asarray(t0))

    def _transform(
        self, position: int, dofsl: scimba.xp.ndarray, t: float, c: float = 0.0
    ) -> scimba.xp.ndarray:
        """The user's transform at ``position``, then the limiter after a stage."""
        dofsl = super()._transform(position, dofsl, t, c)
        if self.limiter is None or position == 0:
            return dofsl
        return self.limiter(dofsl, self._transform_context(position, t, c))

    def _step_operator(
        self, dofsl_n: scimba.xp.ndarray
    ) -> tuple[Callable[[float], AbstractWeakForm], AbstractFlux]:
        """This step's weak form factory and flux, viscosity flagged from u_n."""
        spatial_weak_form_factory = self.spatial_weak_form_factory
        flux = self.flux
        av = self.artificial_viscosity
        if av is not None:
            order = av.basis_order(self.variables)
            if order > 0:
                nu = av.nu_field(self.variables, dofsl_n)
                base_factory = spatial_weak_form_factory

                def spatial_weak_form_factory(t, _base=base_factory, _nu=nu):
                    return WithArtificialViscosity(_base(t), _nu)

                flux = SumFlux([flux, SIPGFlux(sigma=av.sigma_for(order), h=None)])
        return spatial_weak_form_factory, flux

    def _step_context(
        self, dofsl_n: scimba.xp.ndarray
    ) -> tuple[Callable[[float], AbstractWeakForm], AbstractFlux, scimba.xp.ndarray]:
        """Re-flag artificial viscosity from ``dofsl_n`` and assemble ``M(u_n)``."""
        spatial_weak_form_factory, flux = self._step_operator(dofsl_n)
        mass_of_un = EllipticDGschemeMonoSpace._assembly_scheme_pure(
            self._mass_scheme, dofsl_n
        )
        return spatial_weak_form_factory, flux, mass_of_un

    def _stage_data(self, t: float, ctx: tuple) -> EllipticDGschemeMonoSpace:
        """This stage's complete DG operator at time ``t``."""
        spatial_weak_form_factory, flux = ctx[:2]
        return self._build_spatial_scheme(t, spatial_weak_form_factory, flux)

    def _solve_stage(
        self,
        known: list[tuple[float, scimba.xp.ndarray, EllipticDGschemeMonoSpace]],
        dofsl_n: scimba.xp.ndarray,
        a_ii: float,
        t_i: float,
        data_i: EllipticDGschemeMonoSpace,
        ctx: tuple,
        guess: scimba.xp.ndarray | None = None,
        adjoint_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        _, _, mass_of_un = ctx
        initial = dofsl_n if guess is None else guess
        stage_operator = None
        if (
            getattr(self.stage_solver, "preconditioner", None) is not None
            and getattr(self.stage_solver.preconditioner, "wants_operator", False)
            and getattr(data_i, "linearization", None) == "blocks"
        ):
            stage_operator = self._stage_blocks(data_i, a_ii, initial)
        stage = GalerkinStage(
            self._mass_scheme,
            mass_of_un,
            data_i,
            a_ii,
            self.dt,
            known,
            # the preconditioner is built on the spatial scheme's blocks
            preconditioner_scheme=data_i,
            preconditioner_operator=stage_operator,
        )
        # u_n lives in the stage residual; `initial` is only the first iterate.
        return stage.solve(self.stage_solver, initial, adjoint_init)

    def _stage_blocks(
        self,
        spatial: EllipticDGschemeMonoSpace,
        a_ii: float,
        dofsl: scimba.xp.ndarray,
    ) -> BlockMatvec:
        """The blocks of ``M + a_ii dt A_h`` at ``dofsl``: the stage's own operator."""
        mass_cells, mass_couplings = EllipticDGschemeMonoSpace.element_matrices(
            self._mass_scheme, dofsl
        )
        cells, couplings = mass_cells, tuple(mass_couplings)
        if a_ii != 0.0:
            scale = a_ii * self.dt
            spatial_cells, spatial_couplings = type(spatial).element_matrices(
                spatial, dofsl
            )
            cells = cells + scale * spatial_cells
            couplings = couplings + tuple(
                (rows, cols, scale * block) for rows, cols, block in spatial_couplings
            )
        return BlockMatvec(spatial, (cells, couplings), dofsl.shape)


def _solve_cell_masses(
    factors: Any, kind: str, rhs: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``M^-1 rhs`` cell by cell, ``rhs`` laid out as the DOFs ``(c, nb, out_dim)``."""
    rhs_t = scimba.xp.transpose(rhs, (0, 2, 1))
    return scimba.xp.transpose(solve_cell_masses(factors, kind, rhs_t), (0, 2, 1))


class ExplicitTimeDiscreteDGscheme(TimeDiscreteDGscheme):
    """Explicit Runge-Kutta on a DG space, through the inverse of the cell masses.

    Stage ``i`` is ``U_i = u_n - dt M^-1 sum_j a_ij A_h(U_j, t_j)``: ``M`` is
    block-diagonal (one block per cell), so its inverse (or, on an
    ill-conditioned mass, its factors) is stored once and a stage costs one
    residual and one product (or back-substitution) per cell, with no Newton
    or Krylov loop.
    Each ``A_h(U_j)`` is assembled once per step and reused by every later stage.

    Args:
        spatial_weak_form_factory: See :class:`TimeDiscreteGalerkinScheme`.
        variables: The DG space (mesh + basis), shared by every stage.
        flux: The numerical flux.
        butcher_tableau: A purely explicit tableau.
        dt: The fixed time step.
        dirichlet: The Dirichlet datum ``x -> g``, imposed weakly through the flux.
        dirichlet_factory: See :class:`TimeDiscreteGalerkinScheme`.
        scheme_cls: Class of each stage's spatial scheme.
        artificial_viscosity: Shock-capturing term, re-flagged once per step from
            ``dofsl_n``; ``dt`` must also meet its parabolic limit.
        stage_transforms: See :class:`TimeDiscreteGalerkinScheme`.
        mass_weight: Optional callable ``x -> scalar``; the stored cell-mass
            factorisation is then of the field-weighted mass (e.g. with a
            porosity); a constant weight gives the plain scheme.
        limiter: See :class:`TimeDiscreteDGscheme`.
        boundary_conditions: See :class:`TimeDiscreteDGscheme`.

    Raises:
        ValueError: If the tableau has an implicit part.
    """

    def __init__(
        self,
        spatial_weak_form_factory: AbstractWeakForm
        | Callable[[float], AbstractWeakForm],
        variables: VariablesDG,
        flux: AbstractFlux,
        butcher_tableau: ButcherTableau,
        dt: float,
        dirichlet: Callable | None = None,
        dirichlet_factory: Callable[[float], Callable] | None = None,
        scheme_cls: type[EllipticDGschemeMonoSpace] = EllipticDGschemeMonoSpace,
        artificial_viscosity: ArtificialViscosity | None = None,
        stage_transforms: dict | None = None,
        mass_weight: Callable | None = None,
        limiter: AbstractLimiter | None = None,
        boundary_conditions: dict[str, AbstractBoundaryCondition] | None = None,
    ):
        if not butcher_tableau.no_implicit:
            raise ValueError(
                "ExplicitTimeDiscreteDGscheme needs a purely explicit tableau; "
                "use TimeDiscreteDGscheme for an implicit one."
            )
        super().__init__(
            spatial_weak_form_factory,
            variables,
            flux,
            butcher_tableau,
            dt,
            dirichlet=dirichlet,
            dirichlet_factory=dirichlet_factory,
            scheme_cls=scheme_cls,
            artificial_viscosity=artificial_viscosity,
            stage_transforms=stage_transforms,
            limiter=limiter,
            boundary_conditions=boundary_conditions,
        )
        # The cell masses' inverse when they are well conditioned, else their
        # Cholesky (LU for Petrov-Galerkin) factors (`factorise_mass("auto")`):
        # jnp leaves, so pytree children; the kind is a Python string.
        # `mass_weight` (a field, e.g. a porosity) makes it the field-weighted
        # mass; a constant weight gives the plain scheme.
        self.mass_weight = mass_weight
        kind, factors = variables.factorise_mass(weight=mass_weight).mass_factorisation
        self.mass_factor_kind = kind
        self.mass_factors = factors

    def _step_context(self, dofsl_n: scimba.xp.ndarray) -> tuple:
        """The weak form factory, the flux, a cache of ``A_h(U_j)``, ``M^-1``."""
        spatial_weak_form_factory, flux = self._step_operator(dofsl_n)
        return (
            spatial_weak_form_factory,
            flux,
            [],
            self._mass_factors(),
        )

    def _mass_factors(self) -> Any:
        """Factors of the cell masses: stored for a fixed geometry, else recomputed."""
        if learned_geometry(self.variables):
            return factorise_cell_masses(
                _jitted_mass(self.variables, self.mass_weight), self.mass_factor_kind
            )
        return self.mass_factors

    def _solve_stage(
        self,
        known: list[tuple[float, scimba.xp.ndarray, EllipticDGschemeMonoSpace]],
        dofsl_n: scimba.xp.ndarray,
        a_ii: float,
        t_i: float,
        data_i: EllipticDGschemeMonoSpace,
        ctx: tuple,
        guess: scimba.xp.ndarray | None = None,
        adjoint_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        if not known:
            return dofsl_n
        _, _, residuals, mass_factors = ctx
        total = 0.0
        for w, dofsl_j, scheme_j in known:
            # Found by identity of the stage value: every stage of one step is
            # assembled once. A list and `is`, not `id()` as a key: torch's
            # compiled loop body would guard on the id of its input.
            residual = next((r for d, r in residuals if d is dofsl_j), None)
            if residual is None:
                residual = type(scheme_j)._assembly_scheme_pure(scheme_j, dofsl_j)
                residuals.append((dofsl_j, residual))
            total = total + w * residual
        # The residual is laid out as the DOFs, possibly flat.
        total = total.reshape(dofsl_n.shape)
        increment = _solve_cell_masses(mass_factors, self.mass_factor_kind, total)
        return dofsl_n - self.dt * increment
