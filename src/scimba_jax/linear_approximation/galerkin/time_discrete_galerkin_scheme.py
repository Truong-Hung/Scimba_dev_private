"""Galerkin (FEM/DG) specialization of the time-discrete linear solver.

Solves ``(du/dt, v) + a(u, v) = l(v, t)`` with an explicit or diagonally
implicit Butcher tableau; IMEX tableaux are rejected. The stage loop lives in
``AbstractTimeDiscreteLinearSolver``; FEM and DG each supply the stage solve.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.time_discrete.abstract_time_discrete_linear_solver import (
    AbstractTimeDiscreteLinearSolver,
)
from scimba_jax.time_discrete.butcher_tableau import ButcherTableau
from scimba_jax.utils.scimba_pytree import (
    KeyEquality,
    ScimbaPytree,
    StaticRef,
    dynamic,
)


class _ConstantFactory(KeyEquality, ScimbaPytree):
    """A ``t -> value`` factory that always returns ``value``.

    Compares and hashes by ``value``, so two schemes built from equal data
    share their treedef and their compiled executable.

    Args:
        value: The fixed value the factory returns, whatever the input time.
    """

    def __init__(self, value: Any):
        self.value = value

    def __call__(self, t: float) -> Any:
        return self.value

    def _eq_key(self) -> Any:
        """What equality compares."""
        return self.value


def stand_in(tree: Any) -> Any:
    """``tree`` with every traced leaf replaced by numpy ones: its structure only."""

    def concrete(leaf: Any) -> Any:
        if scimba.is_tracing(leaf):
            return np.ones(leaf.shape, str(leaf.dtype).removeprefix("torch."))
        return leaf

    leaves, treedef = scimba.tree_util.tree_flatten(tree)
    return scimba.tree_util.tree_unflatten(treedef, [concrete(x) for x in leaves])


def learned_geometry(variables: Any) -> bool:
    """Whether the space's geometry (mesh mapping or basis) is learned.

    A cache computed once from the geometry (a mass, its inverse, a
    factorisation) is then stale as soon as the optimiser moves it: recompute
    it from the traced space instead.

    Args:
        variables: The FE/DG space.

    Returns:
        True when the mesh mapping or the trial basis declares a trainable leaf.
    """
    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        has_trainable_leaf,
    )

    mesh = getattr(variables, "mesh", None)
    return has_trainable_leaf(getattr(mesh, "mapping", None)) or has_trainable_leaf(
        getattr(variables, "trial_basis", None)
    )


def prepared_now(scheme: Any) -> Any:
    """``scheme`` with its fast-assembly plan built now (a no-op without one)."""
    prepare = getattr(scheme, "prepare", None)
    if prepare is not None:
        with scimba.ensure_compile_time_eval():
            prepare()
    return scheme


def _scheme_linearisation(scheme: Any, dofsl: scimba.xp.ndarray) -> tuple:
    """``(R(U), v -> dR/dU v)`` of one scheme: its linearisation, or its JVP."""
    from scimba_jax.linear_approximation.galerkin.galerkin import (
        differentiates_pre_computation,
    )

    cls = type(scheme)
    if differentiates_pre_computation(scheme):
        return cls._assembly_scheme_pure(scheme, dofsl), (
            lambda v: cls._jacobian_vector_product(scheme, dofsl, v)
        )
    return cls._linearize_scheme(scheme, dofsl)


class GalerkinStage(ScimbaPytree):
    """One implicit Runge-Kutta stage of any Galerkin scheme, a stationary problem.

    ``R(U) = M(U) - M(u_n) + a_ii dt A_i(U) + dt sum_j w_j A_j(U_j)``, every
    operator the assembly of its own spatial scheme (FEM, DG...): the stage is
    then solved by the solver of every stationary Galerkin problem, adjoint
    included (:func:`solve_with_implicit_diff`), so ``scimba.grad`` goes through
    the time loop whatever the spatial method.

    Args:
        mass_scheme: The scheme whose assembly is ``M(U)``.
        mass_of_un: ``M(u_n)``, assembled once per step.
        spatial: This stage's spatial scheme ``A_i`` (unused if ``a_ii == 0``).
        a_ii: The stage's diagonal coefficient.
        dt: The time step.
        known: ``(w_j, U_j, A_j)`` of the stages already solved.
        preconditioner_scheme: What a preconditioner is built on, if not the
            stage itself (a DG preconditioner reads the spatial scheme's blocks).
        preconditioner_operator: The stage operator handed to a preconditioner
            that asks for one (``wants_operator``), or None.
    """

    #: A leaf: another time step runs the same executable.
    dt: Any = dynamic()

    def __init__(
        self,
        mass_scheme: Any,
        mass_of_un: scimba.xp.ndarray,
        spatial: Any,
        a_ii: float,
        dt: float,
        known: list[tuple[float, scimba.xp.ndarray, Any]],
        preconditioner_scheme: Any = None,
        preconditioner_operator: Any = None,
    ):
        self.mass_scheme = mass_scheme
        self.mass_of_un = mass_of_un
        self.spatial = spatial
        self.a_ii = float(a_ii)
        self.dt = dt
        self.known_weights = tuple(float(w) for w, _, _ in known)
        self.known_dofsl = [d for _, d, _ in known]
        self.known_schemes = [k for _, _, k in known]
        self.preconditioner_scheme = preconditioner_scheme
        self.preconditioner_operator = preconditioner_operator

    @staticmethod
    def assembly(stage: GalerkinStage, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``R(U)``.

        Args:
            stage: The stage.
            dofsl: ``U``.

        Returns:
            The stage residual.
        """
        mass = stage.mass_scheme
        total = type(mass)._assembly_scheme_pure(mass, dofsl) - stage.mass_of_un
        if stage.a_ii != 0.0:
            spatial = stage.spatial
            total = total + stage.a_ii * stage.dt * type(spatial)._assembly_scheme_pure(
                spatial, dofsl
            )
        for w, dofsl_j, scheme_j in zip(
            stage.known_weights, stage.known_dofsl, stage.known_schemes
        ):
            total = total + stage.dt * w * type(scheme_j)._assembly_scheme_pure(
                scheme_j, dofsl_j
            )
        return total

    @staticmethod
    def _mass_plus_spatial(stage: GalerkinStage, name: str, *args: Any) -> Any:
        """``M_op + a_ii dt S_op``, ``op`` the schemes' derivative ``name``."""
        mass = stage.mass_scheme
        out = getattr(type(mass), name)(mass, *args)
        if stage.a_ii != 0.0:
            spatial = stage.spatial
            out = out + stage.a_ii * stage.dt * getattr(type(spatial), name)(
                spatial, *args
            )
        return out

    @staticmethod
    def jvp(
        stage: GalerkinStage, dofsl: scimba.xp.ndarray, v: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``dR/dU (U) v``.

        Args:
            stage: The stage.
            dofsl: ``U``.
            v: The direction.

        Returns:
            The product.
        """
        return GalerkinStage._mass_plus_spatial(
            stage, "_jacobian_vector_product", dofsl, v
        )

    @staticmethod
    def linearize(stage: GalerkinStage, dofsl: scimba.xp.ndarray) -> tuple:
        """``(R(U), v -> dR/dU (U) v)``, each operator its scheme's linearisation.

        Args:
            stage: The stage.
            dofsl: ``U``.

        Returns:
            The stage residual and the operator, on arrays shaped like ``U``.
        """
        mass = stage.mass_scheme
        total, mass_op = _scheme_linearisation(mass, dofsl)
        total = total - stage.mass_of_un
        spatial_op, scale = None, stage.a_ii * stage.dt
        if stage.a_ii != 0.0:
            residual, spatial_op = _scheme_linearisation(stage.spatial, dofsl)
            total = total + scale * residual
        for w, dofsl_j, scheme_j in zip(
            stage.known_weights, stage.known_dofsl, stage.known_schemes
        ):
            total = total + stage.dt * w * type(scheme_j)._assembly_scheme_pure(
                scheme_j, dofsl_j
            )

        def operator(v: scimba.xp.ndarray) -> scimba.xp.ndarray:
            out = mass_op(v)
            return out if spatial_op is None else out + scale * spatial_op(v)

        return total, operator

    @staticmethod
    def jacobian(stage: GalerkinStage, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``dR/dU (U)``, assembled.

        Args:
            stage: The stage.
            dofsl: ``U``.

        Returns:
            The dense Jacobian.
        """
        return GalerkinStage._mass_plus_spatial(stage, "_jacobian_scheme", dofsl)

    def solve(
        self,
        solver: Any,
        initial: scimba.xp.ndarray,
        adjoint_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """``U`` with ``R(U) = 0``, differentiable w.r.t. the stage.

        Args:
            solver: A nonlinear solver (``NewtonKrylov``, ``NewtonSolver``...).
            initial: The starting iterate.
            adjoint_init: The start of the adjoint solve, or None (zero); with
                it, the solve's warm-start contract applies (the cotangent of
                ``adjoint_init`` is the adjoint).

        Returns:
            The stage's DOFs.
        """
        from scimba_jax.linear_approximation.solvers.base import (
            solve_with_implicit_diff,
        )

        # The Krylov products through the schemes' linearisations (DG: blocks
        # assembled once per Newton step) instead of the cell-by-cell JVP at
        # every product. A preconditioner that reads the operator keeps the
        # stage's own (`preconditioner_operator`). See NOTES.
        linearize = (
            GalerkinStage.linearize
            if getattr(solver, "needs_linearize", False)
            and not getattr(
                getattr(solver, "preconditioner", None), "wants_operator", False
            )
            else None
        )
        dofsl, _ = solve_with_implicit_diff(
            solver,
            GalerkinStage.assembly,
            GalerkinStage.jacobian if solver.needs_jacobian else None,
            GalerkinStage.jvp if solver.needs_jvp else None,
            linearize,
            self,
            initial,
            adjoint_init,
        )
        return dofsl


class TimeDiscreteGalerkinScheme(AbstractTimeDiscreteLinearSolver, ScimbaPytree):
    """Common constructor and initial projection of the FEM and DG time schemes.

    Each stage is solved by the stationary scheme of the method; the mesh and
    basis of ``variables`` are reused for every stage and step.

    Args:
        spatial_weak_form_factory: The weak form ``a(u, v) = l(v, t)``, or
            ``t -> AbstractWeakForm`` when its data depends on ``t``.
        variables: The FE/DG space (mesh + basis), shared by every stage.
        butcher_tableau: The time integrator, purely explicit or DIRK.
        dt: The fixed time step.
        dirichlet: The Dirichlet datum ``x -> g``; exclusive with ``dirichlet_factory``.
        dirichlet_factory: ``t -> (x -> g)``, or None without Dirichlet condition.
        stage_transforms: ``{position: hook}``, ``hook(dofsl, ctx) -> dofsl``,
            applied inside the time loop (see ``validate_stage_transforms``).
    """

    def __init__(
        self,
        spatial_weak_form_factory: AbstractWeakForm
        | Callable[[float], AbstractWeakForm],
        variables: Any,
        butcher_tableau: ButcherTableau,
        dt: float,
        dirichlet: Callable | None = None,
        dirichlet_factory: Callable[[float], Callable] | None = None,
        stage_transforms: dict | None = None,
    ):
        self._reject_imex_tableau(butcher_tableau)
        assert dirichlet is None or dirichlet_factory is None, (
            "pass either dirichlet (time-independent) or dirichlet_factory "
            "(time-dependent), not both"
        )

        if isinstance(spatial_weak_form_factory, AbstractWeakForm):
            spatial_weak_form_factory = _ConstantFactory(spatial_weak_form_factory)
        if dirichlet is not None:
            dirichlet_factory = _ConstantFactory(dirichlet)

        self.spatial_weak_form_factory = spatial_weak_form_factory
        self.variables = variables
        self.butcher_tableau = butcher_tableau
        # An array: another time step runs the same executable.
        self.dt = scimba.xp.asarray(dt, dtype=float)
        self.dirichlet_factory = dirichlet_factory
        self.is_implicit = not butcher_tableau.no_implicit
        self.stage_transforms = self.validate_stage_transforms(
            stage_transforms, butcher_tableau.n_stages
        )
        # Stage schemes are copies of templates built on these (concrete) spaces
        # and prepared at once (see `_from_template` and the NOTES).
        self._template_spaces = StaticRef(variables)
        self._templates = StaticRef({})

    #: A pytree preconditioner of the stage solves, held apart from the solver.
    _stage_preconditioner: Any = dynamic()

    def _hold_solver(self, solver: Any) -> None:
        """Keep the stage solver; a pytree preconditioner as a child of the scheme.

        Left in the solver (static), its arrays were constants of the compiled
        time loop (17.5 MB for a 64^2 two-level Schwarz).
        """
        held = getattr(solver, "preconditioner", None)
        if isinstance(held, ScimbaPytree) and dataclasses.is_dataclass(solver):
            solver = dataclasses.replace(solver, preconditioner=None)
        else:
            held = None
        self.solver = solver
        self._stage_preconditioner = held

    @property
    def stage_solver(self) -> Any:
        """The stage solver, its pytree preconditioner put back."""
        if self._stage_preconditioner is None:
            return self.solver
        return dataclasses.replace(
            self.solver, preconditioner=self._stage_preconditioner
        )

    def _from_template(self, key: Any, build: Callable, pde: Any) -> Any:
        """A copy of the ``key`` template, reading ``pde``."""
        if learned_geometry(self.variables):
            # A learned geometry: the template's geometric tables (faces, plan)
            # would be the starting ones. Built on the current spaces instead,
            # traced in the solve and in its adjoint alike: never prepared, one
            # structure both ways.
            return build(pde, self.variables)
        templates = self._templates.value
        template = templates.get(key)
        if template is None:
            with scimba.ensure_compile_time_eval():
                template = build(stand_in(pde), self._template_spaces.value)
            templates[key] = prepared_now(template)
        scheme = copy.copy(template)
        scheme.pde = pde
        return scheme

    def _pde_at(self, t: float):
        """The weak form at ``t``."""
        return self.spatial_weak_form_factory(t)

    def initialize(self, u0: Callable) -> scimba.xp.ndarray:
        """Project the initial condition onto the FE/DG space.

        Args:
            u0: The initial condition ``x -> value``, ``x`` of shape ``(dim,)``.

        Returns:
            DOFs of the projection (also left on ``self.variables.dofsl``).
        """
        # Jitted projection: the eager one dispatches op by op.
        self.variables.project_jit(scimba.vmap(lambda x: scimba.xp.atleast_1d(u0(x))))
        return self.variables.dofsl
