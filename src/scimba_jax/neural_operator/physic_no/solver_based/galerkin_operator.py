"""A Galerkin (FEM/DG) solver seen as a neural operator.

Encoder: the PDE becomes a scheme on the space. Propagator: the scheme is
solved (differentiable through the implicit function theorem). Decoder: the
expansion ``sum_i alpha_i phi_i`` is evaluated. Only the space's basis learns.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.galerkin.galerkin import jitted_solve
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.utils.scimba_pytree import StaticRef

NDARRAY_TYPE = scimba.xp.ndarray

#: The default propagator: Newton to a tolerance, one module-level object so
#: every operator built without a solver shares the same `jitted_solve` key.
DEFAULT_SOLVER = NewtonSolver(max_iter=20, tol=1e-10)


class GalerkinSolverOperator(AbstractPhysicNO):
    """A Galerkin scheme whose basis is learned, exposed as a neural operator.

    Args:
        variables: The approximation space, the only field that may carry
            parameters (if its basis declares some).
        scheme_factory: ``(pde, variables) -> Galerkin``, from the subclass or
            the caller.
        solver: The nonlinear strategy; ``None`` gives
            :data:`DEFAULT_SOLVER`, a dense-Jacobian
            :class:`~...solvers.newton.NewtonSolver` iterated to ``||F|| <=
            1e-10`` (one step on a linear scheme). A fixed-step strategy
            (``NewtonSolver(max_iter=k, tol=0.0)``) is passed explicitly.
        out_dim: Number of solution components.
        weak_model_fn: ``AbstractPhysicalModel -> weak form``, or ``None`` if
            the caller already provides what the factory expects.

    Attributes:
        variables: The space.
    """

    variables: Any = None
    #: The propagator is a ``custom_vjp`` solve (implicit differentiation):
    #: no forward-mode rule, the batched projectors take reverse-mode
    #: Jacobians (``batched_projectors.supports_forward_mode``).
    supports_forward_mode = False

    def __init__(
        self,
        variables: Any,
        scheme_factory: Callable | None = None,
        solver: Any = None,
        out_dim: int = 1,
        weak_model_fn: Callable | None = None,
    ):
        AbstractPhysicNO.__init__(
            self, model_type="x", model_size=out_dim, type_model="scalar"
        )
        self.variables = variables
        self.scheme_factory = scheme_factory
        # Residual model -> weak form, written by the user (it is physics).
        self.weak_model_fn = weak_model_fn
        # Built once and kept: the solver is a cache key of `jitted_solve`.
        self.solver = solver if solver is not None else DEFAULT_SOLVER
        self.out_dim = out_dim
        # A pytree field of the operator (not the solver), so it can be refreshed.
        self.preconditioner = None
        # Rebuilds the cycle on the current basis; must be a stable object.
        self.preconditioner_factory = None
        self.krylov_settings = ("bicgstab", 1e-10, 200)

    # ------------------------------------------------------------------
    # The three movements
    # ------------------------------------------------------------------
    def encoder(self, pde: Any) -> Any:
        """The PDE's data becomes a scheme on the current space (read from ``self``).

        Args:
            pde: This PDE's model (a weak model or a weak form, as the factory
                expects).

        Returns:
            The scheme, a pytree.

        Raises:
            ValueError: If no factory was given.
        """
        if self.scheme_factory is None:
            raise ValueError(
                "GalerkinSolverOperator needs a scheme_factory: it is the only "
                "thing that knows how to turn a PDE into a scheme (which flux, "
                "which boundary treatment). Subclasses supply their own."
            )
        if self.weak_model_fn is not None:
            pde = self.weak_model_fn(pde)
        return self.scheme_factory(pde, self.variables)

    def propagator(self, scheme: Any, dofsl_init: NDARRAY_TYPE | None = None):
        """Solve the scheme and return its DOFs (pure, jitted, differentiable).

        Args:
            scheme: What :meth:`encoder` returned.
            dofsl_init: Initial iterate; the scheme's zero DOFs by default.

        Returns:
            The solution's DOFs, in the scheme's shape.
        """
        return self.propagator_with_report(scheme, dofsl_init)[0]

    def propagator_with_report(
        self, scheme: Any, dofsl_init: NDARRAY_TYPE | None = None
    ) -> tuple[NDARRAY_TYPE, Any]:
        """:meth:`propagator`, with the solve's report.

        The report (``n_iter``, ``residual``, ``converged``) is what tells a
        converged root from a capped Newton; the DOFs are NaN only when the
        final residual is not finite (the library's policy). The
        preconditioned paths report nothing (``None``).

        Args:
            scheme: What :meth:`encoder` returned.
            dofsl_init: Initial iterate; the scheme's zero DOFs by default.

        Returns:
            ``(dofs, report)``.
        """
        cls = type(scheme)
        solver = self.solver
        if dofsl_init is None:
            dofsl_init = scheme._initial_dofs()

        # The cycle is rebuilt here, inside the trace, on the current basis.
        if self.preconditioner_factory is not None:
            from scimba_jax.neural_operator.physic_no.solver_based.preconditioned_solve import (  # noqa: E501
                solve_preconditioned,
            )

            krylov, tol, max_iter_linear = self.krylov_settings
            return solve_preconditioned(
                cls._make_assembly_fn(),
                cls._make_jvp_base_fn(),
                tuple(dofsl_init.shape),
                krylov,
                tol,
                max_iter_linear,
                scheme,
                dofsl_init.reshape(-1),
                self.preconditioner_factory(scimba.lax.stop_gradient(self.variables)),
            ).reshape(dofsl_init.shape), None

        # The preconditioned path avoids `jitted_solve`, which hashes the solver.
        if self.preconditioner is not None:
            from scimba_jax.neural_operator.physic_no.solver_based.preconditioned_solve import (  # noqa: E501
                solve_preconditioned,
            )

            krylov, tol, max_iter_linear = self.krylov_settings
            return solve_preconditioned(
                cls._make_assembly_fn(),
                cls._make_jvp_base_fn(),
                tuple(dofsl_init.shape),
                krylov,
                tol,
                max_iter_linear,
                scheme,
                dofsl_init.reshape(-1),
                self.preconditioner,
            ).reshape(dofsl_init.shape), None
        return jitted_solve(
            solver,
            cls._make_assembly_fn(),
            cls._make_jacobian_fn() if solver.needs_jacobian else None,
            cls._make_jvp_base_fn() if solver.needs_jvp else None,
            cls._make_linearize_fn()
            if getattr(solver, "needs_linearize", False)
            else None,
        )(scheme, dofsl_init)

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The expansion ``sum_k beta_k phi_k`` at one point (the loss vmaps).

        Args:
            beta: The DOFs returned by :meth:`propagator`.
            *args: The point, ``(dim,)``, first.

        Returns:
            ``(out_dim,)``.
        """
        variables = self.variables
        evaluate = type(variables)._classical_local_evaluate_pure
        return evaluate(variables, beta, args[0])

    def __call__(self, pde: Any, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Solve ``pde`` and return the solution at the given point."""
        return self.decoder(self.propagator(self.encoder(pde)), *args)

    def evaluate_at(self, beta: NDARRAY_TYPE, points: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The decoder on a batch of points (explicit vmap).

        Args:
            beta: The DOFs.
            points: ``(n, dim)``.

        Returns:
            ``(n, out_dim)``.
        """
        return scimba.vmap(lambda p: self.decoder(beta, p))(points)

    # ------------------------------------------------------------------
    # The batch
    # ------------------------------------------------------------------
    def solve_batch(self, batched_pde: Any) -> NDARRAY_TYPE:
        """Solve a batch of PDEs in one compiled program (vmap over the models).

        Args:
            batched_pde: The models stacked by ``create_batch``.

        Returns:
            ``(B, ...)``, each member's DOFs.
        """
        return scimba.vmap(lambda pde: self.propagator(self.encoder(pde)))(batched_pde)

    def evaluate_batch(self, batched_pde: Any, points: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Solve the batch, then evaluate it at the same points.

        Args:
            batched_pde: The stacked models.
            points: ``(n, dim)``, shared by the batch.

        Returns:
            ``(B, n, out_dim)``.
        """
        return scimba.vmap(
            lambda pde: self.evaluate_at(self.propagator(self.encoder(pde)), points)
        )(batched_pde)

    # ------------------------------------------------------------------
    # The solver, in one line
    # ------------------------------------------------------------------
    def with_solver(self, solver: Any) -> "GalerkinSolverOperator":
        """The same operator, solved another way.

        Args:
            solver: The nonlinear strategy.

        Returns:
            A copy carrying this solver; ``self`` is unchanged.
        """
        clone = copy.copy(self)
        clone.solver = solver
        return clone

    def with_multigrid(
        self,
        coarse_spaces: Any,
        smoother: Any = None,
        nu_pre: int = 2,
        nu_post: int = 2,
        cycle: str = "V",
        krylov: str = "bicgstab",
        tol: float = 1e-10,
        max_iter_linear: int = 200,
        scheme_for_level: Callable | None = None,
    ) -> "GalerkinSolverOperator":
        """The same operator, propagated by a multigrid built on its own basis.

        Cellwise L2 transfer, cycle cut from the gradient, BiCGSTAB.

        Args:
            coarse_spaces: Coarse spaces, coarsest first, without ``self``'s
                (the finest); they must carry the same network.
            smoother: The smoother; a damped block Jacobi by default.
            nu_pre: Pre-smoothing sweeps.
            nu_post: Post-smoothing sweeps.
            cycle: ``"V"`` or ``"W"``.
            krylov: The linear solver of each Newton step.
            tol: Solve tolerance.
            max_iter_linear: Krylov iteration cap (too low costs accuracy).
            scheme_for_level: ``space -> Galerkin`` building a level's scheme.

        Returns:
            A copy of the operator, propagated by this multigrid.

        Raises:
            ValueError: If no coarse space or no scheme factory is given.
        """
        from scimba_jax.linear_approximation.solvers.smoothers import (
            BlockJacobiSmoother,
        )
        from scimba_jax.linear_approximation.transfer.modal import (
            structured_children_nd,
        )

        spaces = list(coarse_spaces)
        if not spaces:
            raise ValueError(
                "with_multigrid needs at least one coarse space. They carry the "
                "SAME learned basis as this operator, on coarser meshes."
            )
        if scheme_for_level is None:
            raise ValueError(
                "with_multigrid needs scheme_for_level: only the caller knows "
                "which PDE the levels discretise (the cycle is a preconditioner, "
                "so one member of the family is enough)."
            )

        # Topology (schemes, children tables) is built here, once, off-trace.
        levels = spaces + [self.variables]
        schemes = [scheme_for_level(space) for space in levels]
        children = [structured_children_nd(space.mesh.n_cells) for space in levels[:-1]]
        factory = _MultigridFactory(
            schemes,
            children,
            smoother if smoother is not None else BlockJacobiSmoother(omega=0.8),
            nu_pre,
            nu_post,
            cycle,
        )
        clone = copy.copy(self)
        clone.preconditioner_factory = factory
        clone.krylov_settings = (krylov, tol, max_iter_linear)
        return clone

    def with_preconditioner(
        self,
        preconditioner: Any,
        krylov: str = "bicgstab",
        tol: float = 1e-10,
        max_iter_linear: int = 200,
    ) -> "GalerkinSolverOperator":
        """The same operator, propagated by a preconditioned solve.

        Args:
            preconditioner: An object with ``cycle(u, b)``, stored frozen.
            krylov: The linear solver.
            tol: Its tolerance.
            max_iter_linear: Its iteration cap.

        Returns:
            A copy of the operator; ``self`` is unchanged.
        """
        from scimba_jax.utils.scimba_pytree import trainable

        clone = copy.copy(self)
        # Frozen as a block: its levels share the operator's network.
        clone.preconditioner = trainable(preconditioner, False)
        clone.krylov_settings = (krylov, tol, max_iter_linear)
        return clone

    # ------------------------------------------------------------------
    # What AbstractPhysicNO asks for
    # ------------------------------------------------------------------
    def ndof(self) -> int:
        """Number of learned parameters (``auto_partition`` of the space).

        Returns:
            The number of optimised reals.
        """
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_partition,
        )

        active, _ = auto_partition(self.variables)
        return int(
            sum(
                scimba.xp.size(leaf)
                for obj in active
                for leaf in scimba.tree_util.tree_leaves(obj)
                if hasattr(leaf, "size")
            )
        )

    def alpha_shape(self) -> tuple[int, ...]:
        """The DOF shape (what the propagator returns; ``alpha`` is a scheme).

        Returns:
            The DOF shape.
        """
        return tuple(self.variables.dofsl.shape)

    def beta_shape(self) -> tuple[int, ...]:
        """The DOF shape, output of the propagator.

        Returns:
            The DOF shape.
        """
        return self.alpha_shape()


class DGSolverOperator(GalerkinSolverOperator):
    """The DG version: one flux more.

    Args:
        variables: A :class:`~...variables.variables_dg.VariablesDG`.
        flux: The numerical flux (SIPG, upwind...).
        solver: See :class:`GalerkinSolverOperator`.
        out_dim: Number of components.
        scheme_class: The DG scheme class; ``EllipticDGscheme`` by default.
        weak_model_fn: See :class:`GalerkinSolverOperator`.
        **scheme_kwargs: Passed to the scheme.
    """

    def __init__(
        self,
        variables: Any,
        flux: Any,
        solver: Any = None,
        out_dim: int = 1,
        scheme_class: Any = None,
        weak_model_fn: Callable | None = None,
        **scheme_kwargs: Any,
    ):
        if scheme_class is None:
            from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
                EllipticDGscheme,
            )

            scheme_class = EllipticDGscheme

        factory = SchemeFactory(scheme_class, scheme_kwargs, flux=flux)

        super().__init__(
            variables,
            scheme_factory=factory,
            solver=solver,
            out_dim=out_dim,
            weak_model_fn=weak_model_fn,
        )
        self.flux = flux


class FEMSolverOperator(GalerkinSolverOperator):
    """The CG-FEM version, without a flux.

    Args:
        variables: A :class:`~...variables.variables_fe.VariablesFE`.
        solver: See :class:`GalerkinSolverOperator`.
        out_dim: Number of components.
        scheme_class: The scheme class; ``EllipticFEscheme`` by default.
        weak_model_fn: See :class:`GalerkinSolverOperator`.
        **scheme_kwargs: Passed to the scheme.
    """

    def __init__(
        self,
        variables: Any,
        solver: Any = None,
        out_dim: int = 1,
        scheme_class: Any = None,
        weak_model_fn: Callable | None = None,
        **scheme_kwargs: Any,
    ):
        if scheme_class is None:
            from scimba_jax.linear_approximation.galerkin.fem import (
                elliptic_fe_scheme as fem_module,
            )

            EllipticFEscheme = fem_module.EllipticFEscheme

            scheme_class = EllipticFEscheme

        factory = SchemeFactory(scheme_class, scheme_kwargs)

        super().__init__(
            variables,
            scheme_factory=factory,
            solver=solver,
            out_dim=out_dim,
            weak_model_fn=weak_model_fn,
        )


__all__ = [
    "DEFAULT_SOLVER",
    "GalerkinSolverOperator",
    "DGSolverOperator",
    "FEMSolverOperator",
    "substitute_network",
]


def _network_of(space: Any) -> Any:
    """The network carried by a space's basis."""
    basis = space.trial_basis
    if hasattr(basis, "patchwise_parametric_function"):
        return basis.patchwise_parametric_function
    if hasattr(basis, "cellwise_parametric_functions"):
        return basis.cellwise_parametric_functions
    raise AttributeError(
        f"{type(basis).__name__} carries no network: a multigrid on the REAL "
        "operator only makes sense for a learned basis."
    )


def _scheme_with_network(scheme: Any, network: Any) -> Any:
    """A shallow copy of the scheme (same domain, model, mesh) with another network."""
    clone = copy.copy(scheme)
    clone.variables = substitute_network(scheme.variables, network)
    return clone


class SchemeFactory:
    """``(pde, variables) -> scheme`` for a scheme class, a flux and options.

    Equal to another factory built from equal parts. A closure per operator
    compared by identity: two operators built alike had two treedefs.

    Args:
        scheme_class: The scheme class.
        scheme_kwargs: Passed to the scheme as they are.
        flux: The numerical flux, passed after the variables; ``None`` for a
            scheme without one (CG-FEM).
    """

    __slots__ = ("scheme_class", "scheme_kwargs", "flux", "_parts")

    def __init__(self, scheme_class: Any, scheme_kwargs: dict, flux: Any = None):
        self.scheme_class = scheme_class
        self.scheme_kwargs = dict(scheme_kwargs)
        self.flux = flux
        self._parts = StaticRef(
            (scheme_class, flux, tuple(sorted(self.scheme_kwargs.items())))
        )

    def __call__(self, pde: Any, variables: Any) -> Any:
        """The scheme of ``pde`` on ``variables``."""
        flux = () if self.flux is None else (self.flux,)
        return self.scheme_class(pde, variables, *flux, **self.scheme_kwargs)

    def __eq__(self, other: object) -> bool:
        """Same scheme class, flux and options."""
        if not isinstance(other, SchemeFactory):
            return NotImplemented
        return self._parts == other._parts

    def __hash__(self) -> int:
        """Hash of the parts."""
        return hash(self._parts)


class _MultigridFactory:
    """A cycle's topology, kept; its values, recomputed at each call (value equality).

    Args:
        schemes: The levels' schemes, coarsest to finest.
        children: The children tables, one per pair of levels.
        smoother: The smoother.
        nu_pre: Pre-smoothing sweeps.
        nu_post: Post-smoothing sweeps.
        cycle: ``"V"`` or ``"W"``.
    """

    __slots__ = ("schemes", "children", "smoother", "nu_pre", "nu_post", "cycle")

    def __init__(
        self,
        schemes: Any,
        children: Any,
        smoother: Any,
        nu_pre: int,
        nu_post: int,
        cycle: str,
    ):
        self.schemes = tuple(schemes)
        self.children = tuple(children)
        self.smoother = smoother
        self.nu_pre = nu_pre
        self.nu_post = nu_post
        self.cycle = cycle

    def __call__(self, variables: Any) -> Any:
        """The cycle, built on the basis ``variables`` carries."""
        from scimba_jax.linear_approximation.solvers.multigrid import MG
        from scimba_jax.linear_approximation.transfer.hierarchy import (
            Hierarchy,
            level_from_scheme,
        )
        from scimba_jax.linear_approximation.transfer.modal import CellwiseL2Transfer

        network = _network_of(variables)
        schemes = [_scheme_with_network(s, network) for s in self.schemes]
        transfers = [
            CellwiseL2Transfer(coarse.variables, fine.variables, table)
            for coarse, fine, table in zip(schemes[:-1], schemes[1:], self.children)
        ]
        hierarchy = Hierarchy([level_from_scheme(s) for s in schemes], transfers)
        return MG(
            hierarchy,
            self.smoother,
            nu_pre=self.nu_pre,
            nu_post=self.nu_post,
            cycle=self.cycle,
        )

    def _identity_key(self) -> tuple:
        """What distinguishes two factories."""
        return (
            tuple(scimba.tree_util.tree_structure(s) for s in self.schemes),
            tuple(tuple(int(n) for n in t.shape) for t in self.children),
            self.smoother,
            self.nu_pre,
            self.nu_post,
            self.cycle,
        )

    def __eq__(self, other: object) -> bool:
        """Value equality."""
        if not isinstance(other, _MultigridFactory):
            return NotImplemented
        return self._identity_key() == other._identity_key()

    def __hash__(self) -> int:
        """Hash consistent with :meth:`__eq__`."""
        return hash(self._identity_key())


def substitute_network(space: Any, network: Any) -> Any:
    """The same space (same mesh, same connectivity) with another network.

    Keeps the mesh object and ``trial_basis is test_basis``.

    Args:
        space: The space, whose basis carries a network
            (:class:`~...basis.general_bases.PatchwiseParametricBasis` or
            :class:`~...basis.general_bases.CellwiseParametricBasis`).
        network: The network to put in.

    Returns:
        A new space sharing the original's mesh.

    Raises:
        AttributeError: If the basis carries no network.
    """
    basis = copy.copy(space.trial_basis)
    if hasattr(basis, "patchwise_parametric_function"):
        basis.patchwise_parametric_function = network
    elif hasattr(basis, "cellwise_parametric_functions"):
        basis.cellwise_parametric_functions = network
    else:
        raise AttributeError(
            f"{type(space.trial_basis).__name__} carries no network to "
            "substitute; only a parametric basis can be refreshed this way."
        )

    # `basis` and (Galerkin) `test_basis` follow `trial_basis`.
    clone = copy.copy(space)
    clone.trial_basis = basis
    return clone
