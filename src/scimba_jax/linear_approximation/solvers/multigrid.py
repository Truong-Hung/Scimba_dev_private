"""The multigrid cycle: smooth, correct on a coarser level, smooth again.

One class for every hierarchy (built in ``transfer/hierarchy.py``). The coarse
factorisation and smoother states are built once at setup.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
from typing import Any

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.solvers.base import (
    AbstractNonlinearSolver,
    make_report,
)
from scimba_jax.linear_approximation.solvers.krylov import linear_solve
from scimba_jax.linear_approximation.solvers.newton import (
    GaugedNewtonSolver,
    NewtonSolver,
)
from scimba_jax.linear_approximation.solvers.preconditioners import (
    AbstractPreconditioner,
    refuse_frozen_in_batch,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    BlockMatvec,
    Hierarchy,
    Level,
    _make_block_columns_fn,
    assemble_level_operator,
    with_model_of,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic


class _SmootherStates:
    """An opaque holder for the per-level smoother states.

    Kept out of the generic pytree classification, which would turn the
    ``SmootherState`` NamedTuples into bare tuples.

    Args:
        states: One state per level, coarsest first, ``None`` on the coarsest.
    """

    __slots__ = ("states",)

    def __init__(self, states: Any):
        self.states = list(states)

    def __getitem__(self, k):
        return self.states[k]

    def __len__(self):
        return len(self.states)

    def __iter__(self):
        return iter(self.states)

    def __eq__(self, other):
        return isinstance(other, _SmootherStates) and other.states == self.states

    def __hash__(self):
        return id(self) // 16


#: Relative reduction and cap of the coarse chord iterations of a FAS cycle.
CHORD_RTOL, CHORD_STEPS = 1e-3, 10


class _LevelResidual:
    """A level's residual with its linearised operator, ``matvec``.

    ``start``: ``b - F(u)`` where a smoothing starts, when the caller knows it.
    """

    def __init__(self, residual: Any, matvec: Any, start: Any = None):
        self.residual = residual
        self.matvec = matvec
        self.start = start

    def __call__(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return self.residual(u)


class MG(ScimbaPytree, AbstractPreconditioner):
    """A multigrid cycle, usable as a preconditioner or as a solver.

    Args:
        hierarchy: A :class:`~..transfer.hierarchy.Hierarchy`, coarse first.
        smoother: An :class:`~.smoothers.AbstractSmoother`, used on every level
            but the coarsest; ``None``: :func:`~.smoothers.default_smoother`
            of the finest scheme.
        nu_pre: Pre-smoothing sweeps.
        nu_post: Post-smoothing sweeps.
        cycle: ``"V"`` or ``"W"``.
        fas: The nonlinear cycle (Full Approximation Scheme); needs a nonlinear
            smoother and rediscretised coarse operators.
        coarse_solver: Nonlinear solver of the coarsest level in FAS (``None``:
            :class:`~.newton.NewtonSolver` with a dense Jacobian); ``"chord"``:
            iterations on the dense LU of the coarse Jacobian, factored with the
            smoother states (no factorisation in the cycle).
        own_operator: Sweep the finest level with the hierarchy's operator
            rather than the solver's (required for the shifted Laplacian).
        precision: ``"float32"`` stores and runs the cycle in single precision
            under a double-precision Krylov; None: the solver's precision.
        setup: Build the smoother states and the coarse factorisation now.
            ``False`` for the template of :func:`~.preconditioners.per_solve`,
            which sets the cycle up in each solve (on the solved scheme) and
            never applies the template itself.
        operator_of: With ``own_operator``: ``solved scheme -> the scheme the
            cycle runs on`` (the shifted operator of that scheme), what
            :meth:`on_scheme` sets the cycle up on, so that a batch of solves
            gets the shifted operator of each member. A module-level function
            or a value-equal callable: it is static.
        shared_in_batch: This cycle, set up once, is knowingly shared by every
            member of a batch whose operator varies (a reference
            preconditioner). Without it, :meth:`build` refuses an operator
            that varies over a ``vmap`` the cycle does not follow (it would
            precondition every member with one member's coarse operators):
            give ``per_solve(MG(..., setup=False))`` instead.
        coarse: How the coarsest level is solved: ``"auto"`` (the default:
            chosen by SIZE, see :func:`auto_coarse`: the dense LU while its
            ``8 n_coarse^2`` bytes stay under :data:`DENSE_COARSE_BYTES`
            (``n_coarse <= 2048``), above it the sparse LU when it is made and
            refreshed in a jit (scimba-native on the CPU, the level gives its
            triplets), else the dense LU up to a set-up peak of
            :data:`DENSE_COARSE_LIMIT` and a ``ValueError`` beyond, which
            gives the memory and the fixes; in a FAS cycle the same rule
            picks the linear solves of the coarse Newton or chord steps, see
            below), ``"lu"`` (a dense LU, exact,
            whatever the size), ``"sparse"`` (a sparse LU, exact, the level's
            CSR: no ``n_coarse^2`` storage; with scimba-native on the CPU a
            ``sparse_direct.SparseLU``, factored in a jit on the analysed
            pattern, refreshed by :meth:`refreshed`, batched and
            differentiable; otherwise scipy's factor applied by a host
            callback: JAX only inside a trace, no batch nor derivative, no
            refresh) or
            ``"smoother"`` (``nu_coarse`` forward then backward
            sweeps of the smoother: no ``n_coarse^2`` storage, for a coarse
            level too large to factorise or many cycles held at once, as the
            frequencies of ``FrequencyMG``; a good solve only when the
            coarse operator is well conditioned, a mass-dominated time step).
            In a FAS cycle ``"sparse"`` replaces the dense LU of the coarse
            nonlinear solve: each Newton step factors the Jacobian's triplets
            at the iterate on the analysed pattern, in the jit
            (``coarse_solver`` a ``NewtonSolver`` without line search, with
            its ``tol`` and ``max_iter``; a ``GaugedNewtonSolver``, whose
            gauge borders the matrix as in its dense step), or the chord's
            matrix is factored once at set-up (``"chord"``, bordered by
            ``coarse_kernel``). Another coarse solver keeps its own solves.
        nu_coarse: Sweeps each way with ``coarse="smoother"``.
        coarse_kernel: ``"constants"``: the operator is singular, the
            constants of each DOF component span its kernel (a pure Neumann
            or periodic problem on a nodal space: the rigid translations of
            periodic elasticity). The coarse LU then factorises
            ``A_0 + s Z Z^T`` (``Z`` those constants, ``s`` the mean
            diagonal over the node count), which on a right-hand side
            orthogonal to ``Z`` (the restricted residual of a consistent
            system) solves ``A_0 x = b`` with ``Z^T x = 0``; the sparse LU
            factorises the bordered ``[[A_0, Z], [Z^T, 0]]`` instead (the
            same ``x``, no dense ``Z Z^T``). ``None``: ``A_0`` is factorised
            as it is.
        coarse_structure: The analysed pattern of the sparse coarse LU of the
            cycle this one is made from (:meth:`relinearise`,
            :meth:`on_scheme`); ``None``: analysed here when built outside a
            trace. A cycle set up inside a trace (``per_solve`` under a
            ``vmap``, a relinearisation in a jit) factors its coarse values on
            it: its analysis lives with the cycle built on the host.

    Raises:
        ValueError: On an unknown cycle or coarse solve, if ``fas`` is
            requested with a linear smoother, a lower ``precision`` or the
            smoother as coarse solve, or with ``coarse="sparse"`` and a coarse
            solver it cannot serve or no sparse LU made in a jit; on an
            unknown ``coarse_kernel``; with
            ``coarse="auto"``, for a coarse level whose dense LU would exceed
            :data:`DENSE_COARSE_LIMIT` where the sparse LU is not available.
    """

    needs_jacobian = False

    hierarchy: Any = None
    smoother: Any = None
    # Children, even empty (a refresh hands the cycle over without them, then
    # fills them in): the smoother states carry data, kept out of the HLO.
    _states: Any = dynamic(None)
    _factors: Any = dynamic(None)
    # the analysed pattern of a sparse coarse LU, made on the host by the
    # cycle built outside a trace and handed to the cycles made from it
    _coarse_structure: Any = dynamic(None)

    def __init__(
        self,
        hierarchy: Any,
        smoother: Any = None,
        nu_pre: int = 2,
        nu_post: int = 2,
        cycle: str = "V",
        fas: bool = False,
        coarse_solver: Any = None,
        own_operator: bool = False,
        precision: str | None = None,
        setup: bool = True,
        operator_of: Any = None,
        shared_in_batch: bool = False,
        coarse: str = "auto",
        nu_coarse: int = 4,
        coarse_kernel: str | None = None,
        coarse_structure: Any = None,
    ):
        if cycle not in ("V", "W"):
            raise ValueError(f"cycle must be 'V' or 'W', got {cycle!r}.")
        if coarse not in ("lu", "sparse", "smoother", "auto"):
            raise ValueError(
                f"coarse must be 'lu', 'sparse', 'smoother' or 'auto', got {coarse!r}."
            )
        if coarse_kernel not in (None, "constants"):
            raise ValueError(
                f"coarse_kernel must be None or 'constants', got {coarse_kernel!r}."
            )
        # what was asked, carried to the cycles made from this one (a
        # relinearised or per-solve cycle chooses again on its own level)
        self.coarse_request = coarse
        # Built here: a solver in `nondiff_argnums` must be hashable and stable.
        if coarse_solver is None:
            coarse_solver = NewtonSolver(max_iter=20, tol=1e-12)
        if coarse == "auto":
            coarse = auto_coarse(
                hierarchy.levels[0],
                coarse_structure is not None,
                coarse_solver if fas else None,
            )
        if fas and coarse == "smoother":
            raise ValueError("A FAS cycle solves its coarse level nonlinearly.")
        if fas and coarse == "sparse" and not _sparse_fas_solver(coarse_solver):
            raise ValueError(
                "coarse='sparse' in a FAS cycle replaces the dense LU of the "
                "coarse Newton steps: coarse_solver must be 'chord', a "
                "NewtonSolver without line search or a GaugedNewtonSolver, "
                f"got {coarse_solver!r}."
            )
        self.coarse = coarse
        self.nu_coarse = int(nu_coarse)
        self.coarse_kernel = coarse_kernel
        level0 = hierarchy.levels[0]
        if coarse == "sparse" and coarse_structure is None and scimba.outside_traces():
            coarse_structure = BorderedSparseLU.structure_of(
                level0, _coarse_border(level0, coarse_kernel, fas, coarse_solver)
            )
        if fas and coarse == "sparse" and coarse_structure is None:
            raise ValueError(
                "coarse='sparse' in a FAS cycle factors each coarse Newton "
                "step in a jit: it needs scimba-native on the CPU, a coarse "
                "level that gives its triplets (linearization='blocks'), and "
                "a cycle built outside a trace (or made from one)."
            )
        self._coarse_structure = coarse_structure if coarse == "sparse" else None
        if smoother is None:
            from scimba_jax.linear_approximation.solvers.smoothers import (
                default_smoother,
            )

            smoother = default_smoother(hierarchy.finest.scheme)
        if fas:
            if not getattr(smoother, "nonlinear", False):
                raise ValueError(
                    "fas=True needs a NONLINEAR smoother: a FAS sweep must "
                    "evaluate F(u), not J v. Build the smoother with "
                    "nonlinear=True."
                )
        # `hierarchy` is a child, so the cycle travels as a `jit` argument.
        self.hierarchy = hierarchy
        self.smoother = smoother
        self.nu_pre = nu_pre
        self.nu_post = nu_post
        self.mu = 1 if cycle == "V" else 2
        self.cycle_name = cycle
        self.fas = fas
        self.wants_operator = not own_operator
        self.operator_of = operator_of
        self.shared_in_batch = bool(shared_in_batch)
        if precision is not None and fas:
            raise ValueError(
                "A lower precision is for a linear preconditioner; a FAS cycle "
                "evaluates the true residual."
            )
        # The dtype's name, the same on both backends ("float32", not "torch.float32").
        self.precision = (
            None
            if precision is None
            else str(scimba.xp.dtype(precision)).removeprefix("torch.")
        )
        self.coarse_solver = coarse_solver
        self._states = None
        self._factors = None
        self.is_set_up = bool(setup)
        if not setup:
            return
        self.setup()
        if self.precision is not None:
            self._round_to_precision()

    def _round_to_precision(self) -> None:
        """Round what the cycle reads to :attr:`precision`, once."""
        low = scimba.xp.dtype(self.precision)

        def cast(leaf):
            if scimba.xp.issubdtype(scimba.xp.result_type(leaf), scimba.xp.floating):
                return scimba.xp.asarray(leaf).astype(low)
            return leaf

        def rounded(level):
            level = copy.copy(level)
            level.blocks = scimba.tree_util.tree_map(cast, level.blocks)
            return level

        hierarchy = self.hierarchy
        self.hierarchy = Hierarchy(
            [rounded(level) for level in hierarchy.levels],
            scimba.tree_util.tree_map(cast, hierarchy.transfers),
            scimba.tree_util.tree_map(cast, hierarchy.projectors),
        )
        self._states = scimba.tree_util.tree_map(cast, self._states)
        self._factors = scimba.tree_util.tree_map(cast, self._factors)

    # ------------------------------------------------------------------
    # Setup: everything expensive, once
    # ------------------------------------------------------------------
    def setup(self) -> None:
        """Build the per-level smoother states and factorise the coarse level."""
        levels = self.hierarchy.levels

        def state(k):
            level = levels[k]
            # `level.dofsl_lin`: the point at which `level.matvec` linearises.
            return self.smoother.setup(
                level.scheme,
                level.dofsl_lin,
                residual_fn=level.residual_fn,
                matvec=level.matvec,
            )

        def coarse():
            chord = isinstance(self.coarse_solver, str)
            if (self.fas and not chord) or self.coarse == "smoother":
                # Nothing to factorise: FAS solves the coarse level
                # nonlinearly, or the smoother sweeps it.
                return None
            if self.coarse == "sparse":
                return _sparse_coarse(
                    levels[0],
                    _coarse_border(
                        levels[0], self.coarse_kernel, self.fas, self.coarse_solver
                    ),
                    self._coarse_structure,
                )
            # Closure-free: `Level.matvec` builds a fresh closure on every access.
            factors = _equilibrated_lu(_coarse_matrix(levels[0], self.coarse_kernel))
            # Wait for the asynchronous factorisation, so setup timings are real.
            scimba.block_until_ready(factors)
            return factors

        first = self._first_smoothed
        jobs = [coarse] + [
            functools.partial(state, k) for k in range(first, len(levels))
        ]
        from scimba_jax.utils.host_workers import SETUP_THREADS

        if SETUP_THREADS and scimba.get_backend() == "jax" and scimba.outside_traces():
            # the levels are independent: their host assembly, compilations
            # and device runs overlap in threads (solvers NOTES, "Levels set
            # up in threads"); traced, the caller's trace is this thread's
            import concurrent.futures

            # the finest first, alone (the largest COO and blocks: with the
            # others beside it, MAST-U's set-up peaked 0.6 GB higher), then
            # the coarse factorisation and the other levels together
            with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
                finest = jobs[-1]()
                futures = [pool.submit(job) for job in jobs[:-1]]
                done = [f.result() for f in futures] + [finest]
        else:
            done = [job() for job in jobs]
        self._factors = done[0]
        self._states = [None] * first + list(done[1:])

    @property
    def _first_smoothed(self) -> int:
        """The coarsest level with a smoother state (0 when it sweeps the coarse)."""
        return 0 if getattr(self, "coarse", "lu") == "smoother" else 1

    def relinearise(
        self,
        dofsl_fine: scimba.xp.ndarray,
        fine_blocks: Any = None,
        fine_residual: Any = None,
        scheme: Any = None,
        coarse_model: Any = None,
    ) -> "MG":
        """Rebuild what depends on the Jacobian; transfers and schemes are reused.

        Returns a new object. Level points are restricted from ``dofsl_fine``; Galerkin
        levels are projected from the finest blocks, rediscretised ones reassembled.

        Args:
            dofsl_fine: The current iterate on the finest level, flat.
            fine_blocks: The finest level's blocks at ``dofsl_fine``, when
                the caller assembled them already; ``None`` reassembles.
            fine_residual: The finest level's residual at ``dofsl_fine``,
                alongside ``fine_blocks``.
            scheme: The finest scheme to linearise, when its parameters moved;
                ``None`` keeps the level's own. Only the finest level takes it.
            coarse_model: A scheme whose model the rediscretised levels take
                (:func:`~..transfer.hierarchy.with_model_of`), so that they
                follow its parameters; ``None`` keeps their own.

        Returns:
            A fresh, relinearised ``MG``.
        """
        return MG(
            self._relinearised_hierarchy(
                dofsl_fine, fine_blocks, fine_residual, scheme, coarse_model
            ),
            self.smoother,
            nu_pre=self.nu_pre,
            nu_post=self.nu_post,
            cycle=self.cycle_name,
            fas=self.fas,
            coarse_solver=self.coarse_solver,
            # Carried over, or a relinearised CSL cycle sweeps the unshifted operator.
            own_operator=not self.wants_operator,
            precision=self.precision,
            operator_of=self.operator_of,
            shared_in_batch=self.shared_in_batch,
            coarse=getattr(self, "coarse_request", self.coarse),
            nu_coarse=self.nu_coarse,
            coarse_kernel=self.coarse_kernel,
            coarse_structure=getattr(self, "_coarse_structure", None),
        )

    def _relinearised_hierarchy(
        self,
        dofsl_fine: scimba.xp.ndarray,
        fine_blocks: Any = None,
        fine_residual: Any = None,
        scheme: Any = None,
        coarse_model: Any = None,
        points: list | None = None,
    ) -> Hierarchy:
        """The hierarchy of :meth:`relinearise`: new levels, the same transfers."""
        hierarchy = self.hierarchy
        if points is None:
            points = [None] * hierarchy.n_levels
            points[-1] = dofsl_fine.reshape(-1)
            for k in reversed(range(hierarchy.n_levels - 1)):
                points[k] = hierarchy.restrict_primal_flat(k, points[k + 1])

        levels = [None] * hierarchy.n_levels
        finest = hierarchy.finest
        if fine_blocks is None:
            levels[-1] = finest.relinearised(
                points[-1].reshape(finest.shape), scheme=scheme
            )
        else:
            levels[-1] = Level(
                space=finest.space,
                scheme=finest.scheme if scheme is None else scheme,
                dofsl_lin=points[-1].reshape(finest.shape),
                shape=finest.shape,
                n_dofs=finest.n_dofs,
                blocks=fine_blocks,
                residual_lin=fine_residual,
            )
        for k in reversed(range(hierarchy.n_levels - 1)):
            level, projector = hierarchy.levels[k], hierarchy.projectors[k]
            point = points[k].reshape(level.shape)
            if projector is None:
                levels[k] = level.relinearised(
                    point,
                    scheme=None
                    if coarse_model is None
                    else with_model_of(level.scheme, coarse_model),
                )
            else:
                levels[k] = level.with_blocks(projector(levels[k + 1].blocks), point)
        return Hierarchy(levels, hierarchy.transfers, hierarchy.projectors)

    def refresh_plan(self) -> "RefreshPlan":
        """The structure a :meth:`refreshed` cycle reuses, read once on the host.

        Per smoothed level, what its smoother's values are made from
        (``smoother.refresh_plan``: for the Schwarz sweep the patches,
        colours, sparsity and the stars' orders, :mod:`.schwarz.refresh`).

        Returns:
            The plan, to give to :meth:`refreshed` at every new operator.

        Raises:
            ValueError: For a FAS cycle, a cycle that is not set up, or a
                rediscretised coarse level (a refresh projects the new finest
                blocks: Galerkin levels only).
        """
        if self.fas or not self.is_set_up:
            raise ValueError("A refresh is for a linear cycle that is set up.")
        if self.coarse == "sparse" and not _refreshable_coarse(self._factors):
            raise ValueError(
                "This sparse coarse LU is factored on the host (callback backend, "
                "a GPU, or a coarse kernel): no refresh in a jit."
            )
        rediscretised = [
            k for k, p in enumerate(self.hierarchy.projectors) if p is None
        ]
        if rediscretised:
            raise ValueError(
                f"Levels {rediscretised} are rediscretised: a refresh needs "
                "Galerkin coarse levels (coarse_blocks='galerkin'), whose "
                "operators are projected from the new finest blocks. A "
                "rediscretised level keeps its own model; use relinearise."
            )
        levels = self.hierarchy.levels
        first = self._first_smoothed
        plans = [None] * first + [
            self.smoother.refresh_plan(
                levels[k].scheme, levels[k].matvec, self._states[k]
            )
            for k in range(first, len(levels))
        ]
        return RefreshPlan(plans)

    def refreshed(
        self,
        plan: "RefreshPlan",
        scheme: Any = None,
        fine_blocks: Any = None,
        in_place: bool = False,
    ) -> "MG":
        """The cycle for new operator values on the same structure, one compiled call.

        The finest level takes ``fine_blocks`` (or assembles ``scheme``'s),
        the Galerkin levels project them; the smoothers' values come from ``plan`` and
        the coarse level is factorised again. Hierarchy, transfers, patches
        and colours are kept, so the result has this cycle's structure: a
        solve that took this cycle runs the refreshed one without
        recompiling, and a refresh with new values does not recompile
        either (solvers NOTES, "Structure and values: the refresh").

        Args:
            plan: What :meth:`refresh_plan` returned.
            scheme: The finest scheme with its new parameters (same class and
                structure: its leaves are read on the cycle's finest scheme);
                ``None`` keeps the level's own.
            fine_blocks: The finest blocks, when already assembled.
            in_place: Donate this cycle's smoother states and coarse factors:
                the refreshed cycle reuses their memory (one cycle's worth
                instead of two), and this cycle is unusable afterwards. For a
                time loop, ``mg = mg.refreshed(plan, scheme, in_place=True)``.

        Returns:
            A refreshed ``MG``, equal to one set up on the new operator to
            rounding.

        Raises:
            ValueError: If ``scheme`` has another number of leaves, or leaves
                of other shapes (a fast-assembly plan read on the geometry:
                ``use_stable_plan``).
        """
        if scheme is not None:
            # the values of `scheme` on the cycle's structure: a scheme built
            # anew can differ in static data its use does not read (a count
            # of the leaves of a mesh whose caches grew), which would
            # recompile the refresh and every solve (NOTES)
            leaves = scimba.tree_util.tree_leaves(scheme)
            own, structure = scimba.tree_util.tree_flatten(self.hierarchy.finest.scheme)
            if len(own) != len(leaves):
                raise ValueError(
                    "The scheme's leaves are not the cycle's finest scheme's: "
                    f"{len(leaves)} against {len(own)} (another structure; set "
                    "a new cycle up)."
                )
            shapes = [tuple(getattr(x, "shape", ())) for x in leaves]
            if shapes != [tuple(getattr(x, "shape", ())) for x in own]:
                # same count, other tables: a fast-assembly plan that follows
                # the geometry (the kept entries of D, read on the maps)
                raise ValueError(
                    "The scheme's tables are not the cycle's finest scheme's "
                    "(same leaves, other shapes): a fast-assembly plan read on "
                    "the geometry; build both schemes with use_stable_plan() "
                    "for new geometries on one structure, or set a new cycle up."
                )
            scheme = scimba.tree_util.tree_unflatten(structure, leaves)
        shell = copy.copy(self)
        shell._states, shell._factors = None, None
        run = _refreshed_in_place if in_place else _refreshed
        blocks, states, factors = run(
            shell, (self._states, self._factors), plan, scheme, fine_blocks
        )
        hierarchy = self.hierarchy
        levels = []
        for k, (level, (new_blocks, residual)) in enumerate(
            zip(hierarchy.levels, blocks)
        ):
            last = k == hierarchy.n_levels - 1
            if last and scheme is not None:
                level = copy.copy(level)
                level.scheme = scheme
            levels.append(level.with_blocks(new_blocks, level.dofsl_lin, residual))
        # the native factors' owners of this cycle (sparse_direct.keep_owners):
        # the jit's outputs carry the owners of its first call
        from scimba_jax.linear_approximation.solvers.sparse_direct import keep_owners

        states, factors = keep_owners((states, factors), (self._states, self._factors))
        out = copy.copy(self)
        out.hierarchy = Hierarchy(levels, hierarchy.transfers, hierarchy.projectors)
        out._states, out._factors = states, factors
        if self.precision is not None:
            out._round_to_precision()
        return out

    def with_matrix_levels(self, finest_only: bool = False) -> "MG":
        """This set-up cycle on its levels' sparse matrices, schemes released.

        The smoother states and coarse factors are kept; every level becomes
        a :class:`~..transfer.sparse.MatrixLevel` (its operator read off its
        blocks once, its constrained DOFs kept). For a cycle applied many
        times on a scheme whose blocks are per-quadrature-point tables (a
        spline container): the tables go, the products are one sorted
        segment sum. No relinearise / refresh afterwards (no scheme).

        Args:
            finest_only: Only the finest level (see
                :func:`~..transfer.sparse.matrix_hierarchy`).

        Returns:
            A new ``MG`` (the same cycle up to the summation order).
        """
        from scimba_jax.linear_approximation.transfer.sparse import matrix_hierarchy

        out = copy.copy(self)
        out.hierarchy = matrix_hierarchy(self.hierarchy, finest_only)
        return out

    def per_solve_refusal(self) -> str | None:
        """Why :func:`~.preconditioners.per_solve` cannot use this cycle, or ``None``.

        Returns:
            The reason: a FAS cycle is a nonlinear solver (:class:`FASSolver`),
            and a cycle on its own operator needs ``operator_of``.
        """
        if self.fas:
            return (
                "A FAS cycle is not a linear preconditioner: per_solve sets up "
                "a linear cycle (fas=False). A batch of nonlinear solves by FAS "
                "takes FASSolver(mg) as its solver, which sets the cycle up on "
                "each solved scheme (on_scheme)."
            )
        if not self.wants_operator and self.operator_of is None:
            return (
                "own_operator=True: the cycle's finest scheme is not the solved "
                "one (a shifted Laplacian). Give MG(..., operator_of=f), f "
                "mapping the solved scheme to the one the cycle runs on, so that "
                "each solve sets the cycle up on its own shifted operator."
            )
        return None

    def on_scheme(
        self,
        scheme: Any,
        dofsl: Any = None,
        operator: Any = None,
        jvp_fn: Any = None,
    ) -> "MG":
        """The cycle of the scheme being solved (``per_solve``), traceable.

        The finest level takes the solver's blocks (or assembles the solved
        scheme's), Galerkin levels project them, rediscretised levels
        reassemble the solved scheme's model on their space; smoothers and
        the coarse factorisation are redone. Transfers, colourings and the
        hierarchy's structure are reused, so every member of a batch runs
        the same program on its own values.

        A cycle on its own operator (``own_operator``) is set up on
        ``operator_of(scheme)``, the shifted operator of the solved scheme; a
        FAS cycle on the solved scheme itself, at ``dofsl`` (its coarse
        levels rediscretise the solved model), for :class:`FASSolver`.

        Args:
            scheme: The scheme being solved.
            dofsl: The linearisation point; zero by default.
            operator: The solver's linearised operator, flat; its blocks are
                the finest level's when it carries them (a linear cycle on
                the solver's operator only).
            jvp_fn: Unused (the finest level linearises the scheme itself
                when the operator has no blocks).

        Returns:
            A relinearised ``MG``.

        Raises:
            ValueError: For a cycle on its own operator without ``operator_of``.
        """
        finest = self.hierarchy.finest
        point = scimba.xp.zeros(finest.n_dofs) if dofsl is None else dofsl.reshape(-1)
        if not self.wants_operator:
            if self.operator_of is None:
                raise ValueError(self.per_solve_refusal())
            target = self.operator_of(scheme)
            return self.relinearise(point, scheme=target, coarse_model=target)
        if self.fas:
            return self.relinearise(point, scheme=scheme, coarse_model=scheme)
        blocks = None
        if isinstance(operator, BlockMatvec) and type(operator.scheme) is type(
            finest.scheme
        ):
            blocks = operator.blocks
        return self.relinearise(
            point, fine_blocks=blocks, scheme=scheme, coarse_model=scheme
        )

    def on_model(self, scheme: Any, dofsl: Any = None) -> "MG":
        """The FAS cycle of another scheme, its smoother states kept.

        Only the residuals move (the finest level takes ``scheme``, the
        rediscretised coarse levels its model): the fixed point is the solution
        of ``scheme``, the frozen patch inverses only set the rate. Nothing is
        factorised; nothing is assembled either without ``dofsl``.

        Args:
            scheme: The scheme being solved.
            dofsl: Relinearise every level's operator there (what a smoother with
                ``linear_updates`` reads); None keeps the template's.

        Returns:
            A copy of this cycle.

        Raises:
            ValueError: For a linear cycle, or one that was not set up.
        """
        if not (self.fas and self.is_set_up):
            raise ValueError("on_model keeps the states of a FAS cycle already set up.")

        if dofsl is not None:
            out = copy.copy(self)
            out.hierarchy = self._relinearised_hierarchy(
                dofsl.reshape(-1), scheme=scheme, coarse_model=scheme
            )
            return out

        def moved(level, model):
            level = copy.copy(level)
            level.scheme = model
            return level

        levels = self.hierarchy.levels
        hierarchy = copy.copy(self.hierarchy)
        hierarchy.levels = [
            moved(level, with_model_of(level.scheme, scheme)) for level in levels[:-1]
        ] + [moved(levels[-1], scheme)]
        out = copy.copy(self)
        out.hierarchy = hierarchy
        return out

    def drift(self, dofsl_fine: scimba.xp.ndarray, scheme: Any = None) -> float:
        """Relative gap between the kept finest operator and ``J(dofsl_fine)``.

        One product, eager (returns a Python float); a lower bound on the matrix
        gap, on one fixed pseudo-random direction.

        Args:
            dofsl_fine: The current finest iterate, flat or shaped.
            scheme: The scheme to probe; ``None`` for the finest level's own.

        Returns:
            ``||(J - J_kept) v|| / ||J v||``.
        """
        finest = self.hierarchy.finest
        scheme = finest.scheme if scheme is None else scheme
        v = scimba.random.normal(scimba.random.key(0), (finest.n_dofs,))

        jvp_fn = type(scheme)._make_jvp_base_fn()
        exact = jvp_fn(
            scheme, dofsl_fine.reshape(finest.shape), v.reshape(finest.shape)
        ).reshape(-1)
        kept = finest.matvec(v)
        return float(scimba.xp.linalg.norm(exact - kept) / scimba.xp.linalg.norm(exact))

    def relinearise_if_drifted(
        self,
        dofsl_fine: scimba.xp.ndarray,
        tol: float,
        scheme: Any = None,
        fine_blocks: Any = None,
        fine_residual: Any = None,
    ) -> tuple["MG", float]:
        """:meth:`relinearise` only when :meth:`drift` exceeds ``tol``.

        For a multigrid held across an outer loop (with ``operator_source="own"``).

        Args:
            dofsl_fine: The current finest iterate.
            tol: Relative drift above which the multigrid is rebuilt.
            scheme: See :meth:`drift` and :meth:`relinearise`.
            fine_blocks: See :meth:`relinearise`.
            fine_residual: See :meth:`relinearise`.

        Returns:
            ``(mg, drift)``: ``self`` when the drift is within ``tol``, a
            relinearised multigrid otherwise; and the measured drift.
        """
        measured = self.drift(dofsl_fine, scheme)
        if measured <= tol:
            return self, measured
        return (
            self.relinearise(dofsl_fine, fine_blocks, fine_residual, scheme=scheme),
            measured,
        )

    # ------------------------------------------------------------------
    # The cycle
    # ------------------------------------------------------------------
    def _coarse_solve(
        self, b: scimba.xp.ndarray, states: Any = None, operator: Any = None
    ) -> scimba.xp.ndarray:
        """One back-substitution with the factors built at setup, or sweeps."""
        if self.coarse == "smoother":
            # forward then backward sweeps from zero: a symmetric solve
            state = (self._states if states is None else states)[0]
            level_op = self._level_operator(0, operator)
            u = self.smoother.smooth_from_zero(state, b, self.nu_coarse, level_op)
            return self.smoother.post_smooth(state, u, b, self.nu_coarse, level_op)
        if self.coarse == "sparse":
            return self._factors(b)
        # In the factors' precision; the factors are of S A S (equilibrated).
        blocks, scale, perm = self._factors
        rhs = (b.astype(blocks[0][1].dtype) * scale)[perm]
        return _blocked_substitution(blocks, rhs) * scale

    def _level_operator(self, k: int, operator: Any = None) -> Any:
        """The operator the sweeps of level ``k`` read, taken from the hierarchy."""
        if operator is not None and k == self.hierarchy.n_levels - 1:
            chosen = operator
        else:
            level = self.hierarchy.levels[k]
            chosen = level.residual_fn if self.smoother.nonlinear else level.matvec
        if getattr(self.smoother, "share_trace", False):
            return scimba.checkpoint(chosen)
        return chosen

    def _admissible(self, k: int, correction: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The correction, zeroed on the dofs the level constrains."""
        constrained = self.hierarchy.levels[k].constrained_static
        if constrained is None:
            return correction
        return scimba.at(correction)[scimba.xp.asarray(constrained)].set(0.0)

    def _cycle(
        self,
        k: int,
        u: scimba.xp.ndarray | None,
        b: scimba.xp.ndarray,
        states: Any = None,
        operator: Any = None,
    ) -> scimba.xp.ndarray:
        """One cycle at level ``k``, on ``A_k u = b`` (``u`` None: from zero)."""
        if k == 0:
            return self._coarse_solve(b, states, operator)

        states = self._states if states is None else states
        state = states[k]

        # Sweeps and residual from one traced operator (see smooth_and_residual).
        level_op = self._level_operator(k, operator)
        if u is None:
            u, residual = self.smoother.smooth_from_zero_and_residual(
                state, b, self.nu_pre, level_op
            )
        else:
            u, residual = self.smoother.smooth_and_residual(
                state, u, b, self.nu_pre, level_op
            )

        # Residual and coarse right-hand side zeroed on the constrained dofs,
        # so the cycle is symmetric: `(Z P)^T = P^T Z`.
        if not self.fas:
            residual = self._admissible(k, residual)
        coarse_rhs = self.hierarchy.restrict_dual_flat(k - 1, residual)
        if not self.fas:
            coarse_rhs = self._admissible(k - 1, coarse_rhs)
        correction = None
        for _ in range(self.mu):
            correction = self._cycle(k - 1, correction, coarse_rhs, states, operator)

        u = u + self._admissible(k, self.hierarchy.prolong_flat(k - 1, correction))
        # The adjoint of the pre-smoothing: a symmetric cycle (multiplicative
        # smoothers sweep their colours in reverse).
        return self.smoother.post_smooth(state, u, b, self.nu_post, level_op)

    # ------------------------------------------------------------------
    # The NONLINEAR cycle
    # ------------------------------------------------------------------
    def _coarse_nonlinear_solve(
        self,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        start: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """``F_0(u) = b`` on the coarsest level, solved to convergence."""
        level = self.hierarchy.levels[0]
        if isinstance(self.coarse_solver, str):
            return self._coarse_chord(u, b, start)
        if self.coarse == "sparse":
            return self._coarse_sparse_newton(u, b)
        scheme = level.scheme
        base_assembly = type(scheme)._make_assembly_fn()

        def shifted_assembly(
            scheme_pytree: Any, dofsl: scimba.xp.ndarray
        ) -> scimba.xp.ndarray:
            """``F_0(u) - b``, flat.

            Args:
                scheme_pytree: The scheme.
                dofsl: The degrees of freedom.

            Returns:
                The shifted residual, flat.
            """
            return base_assembly(scheme_pytree, dofsl).reshape(-1) - b

        # Build only what the solver declares it wants.
        solver = self.coarse_solver
        cls = type(scheme)
        jacobian_fn = cls._make_jacobian_fn() if solver.needs_jacobian else None
        # On a "blocks" scheme the dense Jacobian comes from the element matrices.
        if (
            jacobian_fn is not None
            and getattr(scheme, "linearization", "jvp") == ("blocks")
            and hasattr(cls, "element_matrices")
        ):
            element_matrices = cls._make_element_matrices_fn()
            columns = _make_block_columns_fn(cls)
            both = hasattr(cls, "element_matrices_and_residual")
            n_dofs, shape = level.n_dofs, level.shape

            def jacobian_fn(
                scheme_pytree: Any, dofsl: scimba.xp.ndarray
            ) -> scimba.xp.ndarray:
                out = element_matrices(scheme_pytree, dofsl)
                blocks = out[0] if both else out
                return columns(scheme_pytree, blocks, scimba.xp.eye(n_dofs), shape).T

        solution, _ = solver.forward(
            scheme,
            u.reshape(level.shape),
            shifted_assembly,
            jacobian_fn,
            cls._make_jvp_base_fn() if solver.needs_jvp else None,
            cls._make_linearize_fn()
            if getattr(solver, "needs_linearize", False)
            else None,
        )
        return solution.reshape(-1)

    def _coarse_sparse_newton(
        self, u: scimba.xp.ndarray, b: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``F_0(u) = b`` by Newton, each step a sparse LU refreshed in the jit.

        The coarse solver's ``tol`` and ``max_iter`` (a ``NewtonSolver``
        without line search, or a ``GaugedNewtonSolver`` whose gauge borders
        the factored matrix); the Jacobian's triplets come from the level
        relinearised at the iterate, factored on the analysed pattern of
        :attr:`_coarse_structure` (no compilation per step).
        """
        level = self.hierarchy.levels[0]
        structure = self._coarse_structure
        solver = self.coarse_solver
        residual_fn = level.residual_fn
        norm = scimba.xp.linalg.norm

        def step(state):
            u, f, k = state
            jacobian = level.relinearised(u.reshape(level.shape)).matvec.coo()[0]
            u = u + structure.refreshed(jacobian)(-f)
            return u, residual_fn(u) - b, k + 1

        def unfinished(state):
            _, f, k = state
            return (norm(f) > solver.tol) & (k < solver.max_iter)

        u, _, _ = scimba.lax.while_loop(unfinished, step, (u, residual_fn(u) - b, 0))
        return u

    def _coarse_chord(
        self,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        start: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """``F_0(u) = b`` by ``u <- u + A_0^-1 (b - F_0(u))``, ``A_0`` factored once."""
        residual_fn = self.hierarchy.levels[0].residual_fn
        norm = scimba.xp.linalg.norm
        start = b - residual_fn(u) if start is None else start
        target = CHORD_RTOL * norm(start)
        if self.coarse == "sparse":
            solve = self._factors
        else:
            blocks, scale, perm = self._factors

            def solve(r):
                return _blocked_substitution(blocks, (r * scale)[perm]) * scale

        def step(state):
            u, r, k = state
            u = u + solve(r)
            return u, b - residual_fn(u), k + 1

        def unfinished(state):
            _, r, k = state
            return (norm(r) > target) & (k < CHORD_STEPS)

        u, _, _ = scimba.lax.while_loop(unfinished, step, (u, start, 0))
        return u

    def _fas_cycle(
        self,
        k: int,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        start: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """A FAS cycle at level ``k``, on ``F_k(u) = b`` (``start``: ``b - F_k(u)``)."""
        if k == 0:
            return self._coarse_nonlinear_solve(u, b, start)

        state = self._states[k]
        level = self.hierarchy.levels[k]
        residual_fn = first_fn = level.residual_fn
        if level.blocks is not None:
            first_fn = _LevelResidual(residual_fn, level.matvec, start)
            residual_fn = _LevelResidual(residual_fn, level.matvec)
        u, residual = self.smoother.smooth_and_residual(
            state, u, b, self.nu_pre, first_fn
        )

        u_coarse = self.hierarchy.restrict_primal_flat(k - 1, u)
        coarse_residual_fn = self.hierarchy.levels[k - 1].residual_fn
        # Zeroed on the constrained rows, fine and coarse, as in the linear cycle.
        restricted = self.hierarchy.restrict_dual_flat(
            k - 1, self._admissible(k, residual)
        )
        # `b_coarse - F_H(u_coarse)` is the restricted residual: known at the start.
        coarse_start = self._admissible(k - 1, restricted)
        b_coarse = coarse_start + coarse_residual_fn(u_coarse)

        corrected = u_coarse
        for _ in range(self.mu):
            corrected = self._fas_cycle(k - 1, corrected, b_coarse, coarse_start)
            coarse_start = None

        u = u + self._admissible(
            k, self.hierarchy.prolong_flat(k - 1, corrected - u_coarse)
        )
        return self.smoother.post_smooth(state, u, b, self.nu_post, residual_fn)

    def nested_start(self, b: scimba.xp.ndarray | None = None) -> scimba.xp.ndarray:
        """A starting point from coarse to fine (nested iteration).

        Solves the coarsest level and prolongs the result; needed by FAS with more
        than two levels.

        Args:
            b: Right-hand side on the finest level, flat; zero by default.

        Returns:
            The starting iterate on the finest level, flat.
        """
        b = (
            scimba.xp.zeros(self.hierarchy.finest.n_dofs)
            if b is None
            else b.reshape(-1)
        )
        # Compiled, the multigrid as an argument.
        return _nested_start(self, b)

    def fas_cycle(
        self,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        start: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """A FAS cycle on the finest level.

        Args:
            u: Current iterate, flat.
            b: Right-hand side, flat.
            start: ``b - F(u)`` when the caller has it (read by a smoother with
                ``linear_updates``).

        Returns:
            The improved iterate, flat.
        """
        return self._fas_cycle(self.hierarchy.n_levels - 1, u, b, start)

    def cycle(
        self,
        u: scimba.xp.ndarray | None,
        b: scimba.xp.ndarray,
        states: Any = None,
        operator: Any = None,
    ) -> scimba.xp.ndarray:
        """One cycle on the finest level.

        Args:
            u: Current iterate, flat; None for zero (one product less).
            b: Right-hand side, flat.
            states: Per-level smoother states.
            operator: The solver's own linearised operator, for the finest level.

        Returns:
            The improved iterate, flat.
        """
        return self._cycle(self.hierarchy.n_levels - 1, u, b, states, operator)

    # ------------------------------------------------------------------
    # The two ways to use it
    # ------------------------------------------------------------------
    #: Ask the solver for the operator it linearised (see :meth:`build`).
    wants_operator = True

    def finest_linearisation(self) -> tuple | None:
        """The finest level's residual and operator at its linearisation point.

        Valid at ``finest.dofsl_lin`` only; the caller checks the point.

        Returns:
            ``(residual_flat, matvec)``, or ``None`` if the finest level has no
            blocks or no residual.
        """
        finest = self.hierarchy.finest
        if finest.blocks is None or finest.residual_lin is None:
            return None
        return finest.residual_lin.reshape(-1), finest.matvec

    @property
    def linearisation_point(self) -> Any:
        """Where :meth:`finest_linearisation` holds: the finest level's point."""
        return self.hierarchy.finest.dofsl_lin

    def build(
        self,
        scheme_pytree: Any = None,
        dofsl: Any = None,
        residual_fn: Any = None,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> Any:
        """As a preconditioner: ``r -> one cycle on A e = r`` from zero.

        Nothing is rebuilt; only the finest operator is swapped for the solver's
        when given.

        Args:
            scheme_pytree: Ignored.
            dofsl: Ignored.
            residual_fn: Ignored.
            jvp_fn: Ignored.
            operator: The solver's linearised operator, flat, used for the finest
                level when given.

        Returns:
            ``r -> M^-1 r``.

        Raises:
            ValueError: If the cycle is a FAS one, which is not a linear
                preconditioner, or was not set up (``setup=False``); or
                inside a batch of solves whose operators vary, for a cycle set
                up once and not declared ``shared_in_batch``
                (:func:`~.preconditioners.refuse_frozen_in_batch`: give
                ``per_solve(MG(..., setup=False))``).
        """
        if not self.is_set_up:
            raise ValueError(
                "This multigrid was built with setup=False (a per_solve template): "
                "it has no smoother states nor coarse factors. Give "
                "per_solve(mg) to the solver."
            )
        if self.fas:
            raise ValueError(
                "A FAS cycle is not a linear preconditioner: it transports a "
                "SOLUTION, not a correction, so `r -> M^-1 r` is not a thing it "
                "can answer. Use it through MG.solve, or build a second MG with "
                "fas=False to precondition a Newton step."
            )
        if not self.shared_in_batch:
            refuse_frozen_in_batch(self, operator, "MG")
        # The solver's operator descends into the cycle for the finest level.
        if self.precision is None:
            return lambda r: self.cycle(None, r, None, operator)
        low = scimba.xp.dtype(self.precision)

        def apply(r):
            high = r.dtype
            wrapped = (
                None
                if operator is None
                else (lambda v: operator(v.astype(high)).astype(low))
            )
            return self.cycle(None, r.astype(low), None, wrapped).astype(high)

        return apply

    def solve(
        self,
        b: scimba.xp.ndarray,
        u0: scimba.xp.ndarray | None = None,
        tol: float = 1e-10,
        max_cycles: int = 100,
        relinearise: bool = False,
    ) -> tuple[scimba.xp.ndarray, int, scimba.xp.ndarray]:
        """Cycle until the residual is small.

        In FAS the residual is ``b - F(u)``, otherwise ``b - A u``.

        Args:
            b: Right-hand side on the finest level, flat (``0`` for ``F(u) = 0``).
            u0: Starting iterate; zero by default (see :meth:`nested_start` in FAS).
            tol: Stop on ``||b - F(u)|| <= tol``.
            max_cycles: Ceiling.
            relinearise: Redo, before each cycle, what depends on the Jacobian.

        Returns:
            ``(u, n_cycles, residual_norm)``.
        """
        level = self.hierarchy.finest
        current = self
        operator = level.residual_fn if self.fas else level.matvec
        u = scimba.xp.zeros(level.n_dofs) if u0 is None else u0
        norm = scimba.xp.linalg.norm(b - operator(u))
        count = 0
        # One jitted step per cycle, the multigrid as an argument.
        while count < max_cycles and norm > tol:
            u, norm, current = _solve_step(
                current, u, b, relinearise=relinearise, fas=self.fas
            )
            count += 1
        return u, count, norm


#: Storage of a dense coarse LU (``8 n^2`` bytes in double) up to which
#: ``MG(coarse="auto")`` keeps it dense: ``n <= 2048``. The dense LU is exact,
#: plain arrays (batched, differentiated, rounded to ``precision`` like any
#: leaf) and needs no native library; its set-up grows as ``n^3`` and its
#: storage as ``n^2``. Measured on a 2D Q1 Laplacian coarse level (one core
#: group of an M-series CPU, warm set-up / one apply): n = 2116 dense 0.04 s /
#: 1.7 ms, sparse (SuperLU, FFI) 0.006 s / 0.10 ms; n = 4096 dense 0.45 s /
#: 4.5 ms, sparse 0.015 s / 0.18 ms; n = 8281 dense 3.0 s / 12 ms, 1.6 GB
#: more peak memory, sparse 0.02 s / 0.31 ms; n = 20164 sparse 0.07 s / 1.0
#: ms (dense ~45 s and ~10 GB by the n^3 and n^2 laws). Below the bound both
#: cost milliseconds and the dense one keeps its generality; above it the
#: dense set-up and memory leave the noise (solvers NOTES, "Coarse solve
#: chosen by size").
DENSE_COARSE_BYTES = 32 * 2**20

#: Peak set-up memory of a dense coarse LU that ``coarse="auto"`` allocates
#: without being asked (``coarse="lu"``) when the sparse LU is not available.
DENSE_COARSE_LIMIT = 2 * 2**30

#: Copies of the ``n x n`` matrix a dense coarse set-up holds at its peak
#: (the assembled operator, its equilibrated copy, the packed LU and its row
#: blocks, partly freed): measured 1.6 GB above the sparse set-up at
#: n = 8281, 2.9 copies of 0.55 GB.
DENSE_LU_COPIES = 3


def dense_coarse_bytes(n: int) -> int:
    """Peak set-up memory of the dense LU of an ``n x n`` coarse level (double).

    Args:
        n: The coarse level's size.

    Returns:
        ``DENSE_LU_COPIES * 8 n^2`` bytes.
    """
    return DENSE_LU_COPIES * 8 * int(n) ** 2


def auto_coarse(level: Any, structured: bool = False, fas_solver: Any = None) -> str:
    """``MG(coarse="auto")``: the coarse solve chosen by the level's size.

    Dense while ``8 n^2 <= DENSE_COARSE_BYTES``. Above, the sparse LU when it
    is made and refreshed in a jit (``sparse_direct.refreshable``: the
    scimba-native backend on the CPU and the level gives its triplets; then it
    is batched and differentiable like the dense one): never the host
    callback, which has no batch nor derivative, nor the GPU's set-up-time
    cuDSS factor, which has no refresh in a jit. The pattern is analysed on
    the host: inside a trace, only on the structure of the cycle this one is
    made from (``structured``), whose analysis outlives the trace. Otherwise
    dense, up to a set-up peak of :data:`DENSE_COARSE_LIMIT`. Static: read
    from the level's size, the platform and whether the cycle is built in a
    trace, once per cycle built.

    Args:
        level: The coarsest :class:`~..transfer.hierarchy.Level`.
        structured: An analysed sparse structure is handed to this cycle.
        fas_solver: The coarse solver of a FAS cycle (``None``: a linear
            cycle). The sparse LU replaces the dense one of its Newton steps
            when it is ``"chord"``, a ``NewtonSolver`` without line search or
            a ``GaugedNewtonSolver``; another solver keeps its own linear
            solves (``"lu"``, guarded only if it assembles a dense Jacobian).

    Returns:
        ``"lu"`` or ``"sparse"``; :func:`refuse_large_dense` raises a
        ``ValueError`` when the dense LU would exceed
        :data:`DENSE_COARSE_LIMIT` and the sparse LU is not available.
    """
    from scimba_jax.linear_approximation.solvers import sparse_direct

    n = int(level.n_dofs)
    if 8 * n * n <= DENSE_COARSE_BYTES:
        return "lu"
    if fas_solver is not None and not _sparse_fas_solver(fas_solver):
        if getattr(fas_solver, "needs_jacobian", False):
            refuse_large_dense(n, "the FAS coarse Jacobian")
        return "lu"
    if (structured or scimba.outside_traces()) and sparse_direct.refreshable(
        level.matvec, n
    ):
        return "sparse"
    refuse_large_dense(n, "the coarse level")
    return "lu"


def refuse_large_dense(n: int, what: str) -> None:
    """Raise if the dense LU of an ``n x n`` level exceeds :data:`DENSE_COARSE_LIMIT`.

    Args:
        n: The size.
        what: What is factorised, for the message.

    Raises:
        ValueError: With the estimated memory and the ways out.
    """
    peak = dense_coarse_bytes(n)
    if peak <= DENSE_COARSE_LIMIT:
        return
    raise ValueError(
        f"MG(coarse='auto'): the dense LU of {what} ({n} DOFs) would take about "
        f"{peak / 2**30:.1f} GB at set-up (n^2 doubles x {DENSE_LU_COPIES}) and "
        f"{2 * n**3 / 3:.1e} flops, and the sparse LU is not available here "
        "(it needs scimba-native on the CPU, `pip install scimba[native]`, and "
        "a level that gives its triplets, linearization='blocks'). Fixes: more "
        "multigrid levels (a smaller coarsest level); install scimba-native; "
        "coarse='smoother' for a well-conditioned coarse operator (a "
        "mass-dominated time step); or coarse='lu' to accept the dense LU."
    )


def _sparse_fas_solver(solver: Any) -> bool:
    """Whether the FAS coarse solver's linear steps can be the sparse LU."""
    if isinstance(solver, str):
        return solver == "chord"
    if isinstance(solver, GaugedNewtonSolver):
        return True
    return type(solver) is NewtonSolver and solver.line_search == "none"


def _coarse_border(
    level: Any, kernel: str | None, fas: bool, coarse_solver: Any
) -> tuple | None:
    """The border of the sparse coarse LU: the gauge of a FAS Newton, or the kernel.

    Args:
        level: The coarsest level.
        kernel: ``MG.coarse_kernel``.
        fas: A FAS cycle.
        coarse_solver: ``MG.coarse_solver``.

    Returns:
        ``(rows, columns, values)`` of ``Z`` (host), or ``None``.
    """
    if fas and isinstance(coarse_solver, GaugedNewtonSolver):
        # the bordered Newton step of GaugedNewtonSolver: [[J, k], [k^T, 0]]
        start, stop = coarse_solver.gauge
        rows = np.arange(start, stop)
        return rows, np.zeros_like(rows), np.full(rows.shape, 1.0 / (stop - start))
    return _kernel_border(level, kernel)


def _kernel_border(level: Any, kernel: str | None) -> tuple | None:
    """The border ``Z`` of ``MG.coarse_kernel``: per component, its mean vector.

    Args:
        level: The coarsest level.
        kernel: ``None`` or ``"constants"``.

    Returns:
        ``(rows, columns, values)`` of ``Z`` (host), or ``None``.
    """
    if kernel is None:
        return None
    shape = tuple(level.shape)
    n_components = shape[-1] if len(shape) > 1 else 1
    rows = np.arange(int(level.n_dofs))
    columns = rows % n_components
    counts = np.bincount(columns, minlength=n_components)
    return rows, columns, 1.0 / counts[columns]


def _sparse_coarse(level: Any, border: tuple | None, structure: Any = None) -> Any:
    """The sparse LU of a coarse level, bordered by ``border`` (``Z``).

    Args:
        level: The coarsest level.
        border: :func:`_kernel_border`'s triplets, or ``None``.
        structure: :meth:`BorderedSparseLU.structure_of`, or ``None``.

    Returns:
        A :class:`BorderedSparseLU` where the factor is made and refreshed in
        a jit, else a host :class:`~.mode_solvers.SparseDirect`.
    """
    from scimba_jax.linear_approximation.solvers import sparse_direct
    from scimba_jax.linear_approximation.solvers.mode_solvers import SparseDirect

    if structure is not None:
        factors = _factor_coarse(structure, level.matvec.coo()[0])
        return sparse_direct.keep_owners(factors, structure)
    n = int(level.n_dofs)
    if sparse_direct.refreshable(level.matvec, n):
        return BorderedSparseLU.of_operator(level.matvec, n, border)
    matrix = level.csr()
    if border is None:
        return SparseDirect(matrix)
    rows, columns, values = border
    z = scipy.sparse.csr_matrix((values, (rows, columns)), shape=(n, columns.max() + 1))
    bordered = scipy.sparse.bmat([[matrix, z], [z.T, None]], format="csr")
    return SparseDirect(bordered, keep=n)


class BorderedSparseLU(ScimbaPytree):
    """``b -> x``, ``[[A, Z], [Z^T, 0]] [x, mu] = [b, 0]``, refreshed in a jit.

    A :class:`~.sparse_direct.SparseLU` of the bordered matrix (``A`` alone
    without a border). For a singular ``A`` whose kernel ``Z`` spans and a
    right-hand side orthogonal to ``Z``, ``x`` solves ``A x = b`` with
    ``Z^T x = 0`` (``mu = 0``); for a Newton step of a gauged residual,
    ``Z`` is the gauge. The border's triplets are appended to the operator's,
    so a refresh with the operator's new triplets factors the new bordered
    matrix on the same analysed pattern.

    Args:
        lu: The sparse LU of the bordered matrix.
        border: ``(2 m_z,)`` values of the border's triplets (``Z`` then
            ``Z^T``), appended to each refresh's.
        n: The size of ``A``.
        m: The number of border columns.
    """

    def __init__(self, lu: Any, border: Any, n: int, m: int):
        self.lu, self.border, self.n, self.m = lu, border, int(n), int(m)

    @classmethod
    def structure_of(
        cls, level: Any, border: tuple | None = None
    ) -> "BorderedSparseLU | None":
        """The analysed pattern of a level's (bordered) operator, no factor yet.

        Host work, outside a trace: the triplets' plan, the analysis and a
        slot. :meth:`refreshed` then factors values on it, inside a jit.

        Args:
            level: The coarsest level (its ``matvec.coo()``).
            border: ``(rows, columns, values)`` of ``Z`` (host), or ``None``.

        Returns:
            The structure, or ``None`` where the sparse LU is not made in a
            jit (``sparse_direct.refreshable``).
        """
        from scimba_jax.linear_approximation.solvers import sparse_direct

        n = int(level.n_dofs)
        if not sparse_direct.refreshable(level.matvec, n):
            return None
        _, rows, cols = level.matvec.coo()
        rows, cols, both, m = _bordered(np.asarray(rows), np.asarray(cols), n, border)
        plan = sparse_direct.CsrPlan(rows, cols, (n + m, n + m))
        pattern = sparse_direct.pattern_of(plan).device()
        empty = sparse_direct.SparseLU(plan, pattern, sparse_direct.FactorSlot(), None)
        return cls(empty, scimba.xp.asarray(both), n, m)

    @classmethod
    def of_operator(
        cls, operator: Any, n: int, border: tuple | None = None
    ) -> "BorderedSparseLU":
        """Set up on an operator that gives its triplets, bordered by ``border``.

        Args:
            operator: The operator (``operator.coo()``).
            n: Its size.
            border: ``(rows, columns, values)`` of ``Z`` (host), or ``None``.

        Returns:
            The solve, factored on the operator's values.
        """
        from scimba_jax.linear_approximation.solvers.sparse_direct import SparseLU
        from scimba_jax.linear_approximation.transfer.sparse import CooMatvec

        values, rows, cols = operator.coo()
        rows, cols, both, m = _bordered(np.asarray(rows), np.asarray(cols), n, border)
        both = scimba.xp.asarray(both, dtype=values.dtype)
        bordered = CooMatvec(scimba.xp.concatenate([values, both]), rows, cols, n + m)
        return cls(SparseLU.of_operator(bordered, n + m), both, n, m)

    def refreshed(self, triplet_values: Any) -> "BorderedSparseLU":
        """The factors of the operator's new triplet values (traceable).

        Args:
            triplet_values: ``(n_triplets,)``, the operator's ``coo()[0]``.

        Returns:
            The refreshed solve.
        """
        values = scimba.xp.concatenate(
            [triplet_values, self.border.astype(triplet_values.dtype)]
        )
        return BorderedSparseLU(self.lu.refreshed(values), self.border, self.n, self.m)

    def __call__(self, b: Any) -> Any:
        """``x`` of the bordered system for ``(..., n)`` right-hand sides.

        Args:
            b: The right-hand side.

        Returns:
            ``x``, ``(..., n)``.
        """
        if self.m == 0:
            return self.lu(b)
        padded = scimba.xp.concatenate(
            [b, scimba.xp.zeros((*b.shape[:-1], self.m), dtype=b.dtype)], axis=-1
        )
        return self.lu(padded)[..., : self.n]


def _bordered(rows: Any, cols: Any, n: int, border: tuple | None) -> tuple:
    """The triplet indices with the border's appended (``Z`` then ``Z^T``).

    Args:
        rows: The operator's triplet rows (host).
        cols: Its triplet columns.
        n: Its size.
        border: ``(rows, columns, values)`` of ``Z``, or ``None``.

    Returns:
        ``(rows, cols, border values, m)``: the border's values twice and its
        column count.
    """
    if border is None:
        return rows, cols, np.zeros(0), 0
    z_rows, z_cols, z_values = (np.asarray(x) for x in border)
    m = int(z_cols.max()) + 1
    return (
        np.concatenate([rows, z_rows, n + z_cols]),
        np.concatenate([cols, n + z_cols, z_rows]),
        np.concatenate([z_values, z_values]),
        m,
    )


@scimba.jit
def _factor_coarse(structure: BorderedSparseLU, values: Any) -> BorderedSparseLU:
    """The coarse factors of new triplet values on an analysed structure."""
    return structure.refreshed(values)


def _refreshable_coarse(factors: Any) -> bool:
    return isinstance(factors, BorderedSparseLU)


class RefreshPlan(ScimbaPytree):
    """Per level, the structure its smoother's values are refreshed on.

    Args:
        levels: One plan per level, coarsest first (``None`` on the coarsest,
            and for a smoother set up again from the values alone).
    """

    levels: Any = None

    def __init__(self, levels: list):
        self.levels = list(levels)


def _refresh_body(
    mg: MG, old: tuple, plan: RefreshPlan, scheme: Any, fine_blocks: Any
) -> tuple:
    """The values of :meth:`MG.refreshed`, compiled once per structure."""
    # a linear operator: the levels keep their points (no restriction)
    points = [level.dofsl_lin.reshape(-1) for level in mg.hierarchy.levels]
    hierarchy = mg._relinearised_hierarchy(
        points[-1], fine_blocks, None, scheme, None, points
    )
    levels = hierarchy.levels
    first = mg._first_smoothed
    states = [None] * first + [
        mg.smoother.refresh(
            plan.levels[k],
            old[0][k],
            levels[k].scheme,
            levels[k].dofsl_lin,
            levels[k].matvec,
        )
        for k in range(first, len(levels))
    ]
    before = scimba.tree_util.tree_structure(old[0])
    if scimba.tree_util.tree_structure(states) != before:
        raise ValueError(
            "A refreshed smoother state's structure differs from the set-up's "
            "(a smoother set up again from values changed its layout): every "
            "solve would recompile."
        )
    if mg.coarse == "smoother":
        factors = None
    elif mg.coarse == "sparse":
        # the coarse triplets' new values, summed by the plan and factored on
        # the analysed pattern (SparseLU)
        factors = old[1].refreshed(levels[0].matvec.coo()[0])
    else:
        factors = _equilibrated_lu(_coarse_matrix(levels[0], mg.coarse_kernel))
    return [(level.blocks, level.residual_lin) for level in levels], states, factors


_refreshed = scimba.jit(_refresh_body)
#: The same, the old states and coarse factors donated: kept as arguments
#: although unread (``keep_unused``), each new array is written into the
#: buffer of the old one of its shape (one cycle in memory, not two).
_refreshed_in_place = scimba.jit(_refresh_body, donate_argnums=(1,), keep_unused=True)


def _coarse_matrix(level: Any, kernel: str | None) -> scimba.xp.ndarray:
    """The dense coarse operator, invertible on its kernel (``MG.coarse_kernel``)."""
    matrix = assemble_level_operator(level)
    if kernel is None:
        return matrix
    shape = tuple(level.shape)
    return _lift_constants(matrix, shape[-1] if len(shape) > 1 else 1)


@functools.partial(scimba.jit, static_argnums=1)
def _lift_constants(matrix: scimba.xp.ndarray, n_components: int) -> Any:
    """``A + s Z Z^T``, ``Z`` the constants of each of the interleaved components."""
    n = matrix.shape[0]
    component = scimba.xp.arange(n) % n_components
    scale = scimba.xp.mean(scimba.xp.abs(scimba.xp.diagonal(matrix))) * (
        n_components / n
    )
    lift = (component[:, None] == component[None, :]).astype(matrix.dtype)
    return matrix + scale * lift


@scimba.jit
def _equilibrated_lu(matrix: scimba.xp.ndarray) -> tuple:
    """``lu_factor(S A S)`` and ``S = |diag A|^-1/2`` (1 on a zero diagonal)."""
    d = scimba.xp.abs(scimba.xp.diagonal(matrix))
    scale = scimba.xp.where(
        d > 0, 1.0 / scimba.xp.sqrt(scimba.xp.where(d > 0, d, 1.0)), 1.0
    )
    lu, pivots = scimba.scipy.linalg.lu_factor(matrix * scale[:, None] * scale[None, :])

    def swap(i, perm):
        j = pivots[i]
        a, b = perm[i], perm[j]
        return scimba.at(scimba.at(perm)[i].set(b))[j].set(a)

    # the row swaps as one permutation: (P b) = b[perm]
    perm = scimba.lax.fori_loop(
        0, int(pivots.shape[0]), swap, scimba.xp.arange(matrix.shape[0])
    )
    # stored by blocks of rows (the packed LU is dropped): sliced in the
    # solve, the slices are loop-invariant in a Krylov loop and XLA keeps
    # them as a second copy of the factors (+0.4 GB on MAST-U)
    n, size = int(lu.shape[0]), SUBSTITUTION_BLOCK
    blocks = tuple(
        (
            lu[a : min(a + size, n), :a],
            lu[a : min(a + size, n), a : min(a + size, n)],
            lu[a : min(a + size, n), min(a + size, n) :],
        )
        for a in range(0, n, size)
    )
    return blocks, scale, perm


#: Rows per block of the coarse substitutions (:func:`_blocked_substitution`).
#: Not a size parameter: the triangular solves cost ``n B`` at the slow
#: kernel's rate and the ``n / B`` blocks a call each, so the best ``B`` does
#: not depend on ``n``; the storage is ``n^2`` whatever ``B``. Measured (one
#: core group of an M-series CPU): best at 256-512 for n = 1500, 5436 and
#: 9000 alike (solvers NOTES, "Coarse solve by blocks").
SUBSTITUTION_BLOCK = 256


def _blocked_substitution(blocks: tuple, rhs: scimba.xp.ndarray) -> Any:
    """``U^-1 L^-1 rhs`` from LU factors stored by blocks of rows."""
    solve = scimba.scipy.linalg.solve_triangular
    sizes = [int(d.shape[0]) for _, d, _ in blocks]
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    y = []
    for (left, diagonal, _), a, m in zip(blocks, starts, sizes):
        r = (
            rhs[a : a + m]
            if a == 0
            else rhs[a : a + m] - left @ scimba.xp.concatenate(y)
        )
        y.append(solve(diagonal, r, lower=True, unit_diagonal=True))
    x = []
    for (_, diagonal, right), yi in zip(reversed(blocks), reversed(y)):
        r = yi if not x else yi - right @ scimba.xp.concatenate(x[::-1])
        x.append(solve(diagonal, r, lower=False))
    return scimba.xp.concatenate(x[::-1])


def _nested_start(mg: Any, b: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``MG.nested_start``, compiled once with ``mg`` as an argument."""
    hierarchy = mg.hierarchy
    rhs = b
    for k in reversed(range(hierarchy.n_levels - 1)):
        rhs = hierarchy.restrict_dual_flat(k, rhs)
    u = mg._coarse_nonlinear_solve(scimba.xp.zeros(hierarchy.levels[0].n_dofs), rhs)
    for k in range(hierarchy.n_levels - 1):
        u = hierarchy.prolong_flat(k, u)
    return u


@functools.partial(scimba.jit, static_argnames=("relinearise", "fas"))
def _solve_step(
    mg: Any, u: scimba.xp.ndarray, b: scimba.xp.ndarray, relinearise: bool, fas: bool
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, Any]:
    """One cycle of ``MG.solve``, compiled once, ``mg`` being an argument."""
    if relinearise:
        mg = mg.relinearise(u)
    finest = mg.hierarchy.finest
    u = mg.fas_cycle(u, b) if fas else mg.cycle(u, b)
    operator = finest.residual_fn if fas else finest.matvec
    return u, scimba.xp.linalg.norm(b - operator(u)), mg


# ──────────────────────────────────────────────────────────────────────────────
# FAS as the nonlinear solver of a solve (and of a batch of solves)
# ──────────────────────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class FASSolver(AbstractNonlinearSolver):
    """FAS cycles until ``||F(u)|| <= tol``, set up on the scheme solved.

    The nonlinear solver of ``Galerkin.solve_pure`` and of a batch of
    parametric solves (``solve_pure_batch``, ``ParametricProblem``): each
    solve sets the template cycle up on its own scheme
    (:meth:`MG.on_scheme`: the finest level is the solved scheme, the
    rediscretised coarse levels take its model, the smoother states are
    redone), then cycles in a ``while_loop``. Under ``vmap`` the loop runs
    until every member converges; the report is per member. The gradient
    is the implicit one of the solve layer (a GMRES on ``J^T``).

    Args:
        preconditioner: The FAS template, ``MG(hierarchy, smoother, fas=True,
            setup=False)`` (named so: the solve layer hands a pytree held
            there to the compiled solve as an argument, so new parameter
            values recompile nothing).
        tol: Stop on ``||F(u)|| <= tol``.
        max_cycles: Cap on the cycles.
        nested: Start from the nested iteration (:meth:`MG.nested_start`)
            rather than from the given DOFs (needed with more than two levels
            from a poor start).
        adjoint_tol: Tolerance of the adjoint GMRES.
        max_iter_linear: Cap on the adjoint GMRES iterations.
        freeze: Keep the template's own smoother states (a template set up,
            ``setup=True``, at some reference state) instead of redoing them on
            each solved scheme (:meth:`MG.on_model`): ``True`` keeps everything,
            ``"smoothers"`` the patch inverses and the coarse factors only (the
            levels' operators are relinearised).
    """

    preconditioner: Any = None
    tol: float = 1e-10
    max_cycles: int = 100
    nested: bool = False
    adjoint_tol: float = 1e-12
    max_iter_linear: int | None = None
    freeze: bool | str = False
    needs_jacobian: bool = False
    needs_jvp: bool = True
    needs_linearize: bool = False

    def __post_init__(self):
        """Refuse a linear cycle (a preconditioner, not a nonlinear solver).

        Raises:
            ValueError: If the template is not a FAS cycle.
        """
        mg = self.preconditioner
        if mg is not None and not getattr(mg, "fas", False):
            raise ValueError(
                "FASSolver cycles a FAS multigrid (fas=True); a linear cycle is a "
                "preconditioner: per_solve(mg) in a Krylov solver."
            )

    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Any,
        jacobian_fn: Any = None,
        jvp_fn: Any = None,
        linearize_fn: Any = None,
    ) -> tuple:
        """Set the cycle up on ``scheme_pytree``, then cycle.

        Args:
            scheme_pytree: The scheme solved (traced in a solve).
            dofsl_init: Starting DOFs.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: Unused.
            jvp_fn: Unused.
            linearize_fn: Unused.

        Returns:
            ``(dofsl, report)``, ``report.n_iter`` the cycles.

        Raises:
            ValueError: Without a FAS template.
        """
        if self.preconditioner is None:
            raise ValueError("FASSolver needs its FAS multigrid (preconditioner=).")
        shape = dofsl_init.shape
        template = self.preconditioner
        if self.freeze == "smoothers":
            mg = template.on_model(scheme_pytree, dofsl_init)
        elif self.freeze:
            mg = template.on_model(scheme_pytree)
        else:
            mg = template.on_scheme(scheme_pytree, dofsl_init)
        b = scimba.xp.zeros(mg.hierarchy.finest.n_dofs, dtype=dofsl_init.dtype)
        u0 = _nested_start(mg, b) if self.nested else dofsl_init.reshape(-1)

        def minus_f(u):  # the residual of `F(u) = 0`, what a cycle starts from
            return -assembly_fn(scheme_pytree, u.reshape(shape)).reshape(-1)

        def cond(carry):
            _, r, count = carry
            return (scimba.xp.linalg.norm(r) > self.tol) & (count < self.max_cycles)

        def body(carry):
            u, r, count = carry
            u = mg.fas_cycle(u, b, r)
            return u, minus_f(u), count + 1

        u, r, count = scimba.lax.while_loop(
            cond, body, (u0, minus_f(u0), scimba.xp.asarray(0))
        )
        residual = scimba.xp.linalg.norm(r)
        return u.reshape(shape), make_report(count, residual, self.tol)

    def adjoint_solve(
        self,
        scheme_pytree: Any,
        dofsl_sol: scimba.xp.ndarray,
        rhs: scimba.xp.ndarray,
        assembly_fn: Any,
        jacobian_fn: Any,
        jvp_fn: Any,
        linearize_fn: Any = None,
        lam_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """``J^T lam = rhs`` by an unpreconditioned GMRES (see :class:`NewtonKrylov`).

        Args:
            scheme_pytree: The scheme.
            dofsl_sol: The converged DOFs.
            rhs: Right-hand side, flat.
            assembly_fn: The residual.
            jacobian_fn: Unused.
            jvp_fn: The JVP.
            linearize_fn: Unused.
            lam_init: Starting iterate, or None.

        Returns:
            ``lam``, flat.
        """
        from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov

        adjoint = NewtonKrylov(
            tol=self.adjoint_tol,
            cg_solver="gmres",
            max_iter_linear=self.max_iter_linear,
        )
        return adjoint.adjoint_solve(
            scheme_pytree,
            dofsl_sol,
            rhs,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            lam_init,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Newton whose preconditioner follows the Jacobian
# ──────────────────────────────────────────────────────────────────────────────


@functools.partial(scimba.jit, static_argnames=("treedef",), torch_compile=True)
def _apply_cycle(leaves: list, r: scimba.xp.ndarray, treedef: Any) -> scimba.xp.ndarray:
    """One cycle from zero on ``r``: the preconditioner of :func:`_newton_step`."""
    mg = scimba.tree_util.tree_unflatten(treedef, leaves)
    return mg.cycle(None, r)


@functools.partial(
    scimba.jit,
    static_argnames=(
        "assembly_fn",
        "jvp_fn",
        "shape",
        "cg_solver",
        "max_iter_linear",
        "relinearise",
        "linearise_fn",
        "block_apply",
    ),
)
def _newton_step(
    scheme: Any,
    dofsl_flat: scimba.xp.ndarray,
    mg: Any,
    tol: float,
    assembly_fn: Any,
    jvp_fn: Any,
    shape: Any,
    cg_solver: str,
    max_iter_linear: Any,
    relinearise: bool = False,
    linearise_fn: Any = None,
    block_apply: Any = None,
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray, int, Any]:
    """A Newton step, preconditioned by ``mg``, ``mg`` being a pytree argument."""
    dofsl_shaped = dofsl_flat.reshape(shape)
    if linearise_fn is None:
        residual = assembly_fn(scheme, dofsl_shaped).reshape(-1)

        def operator(v):
            return jvp_fn(scheme, dofsl_shaped, v.reshape(shape)).reshape(-1)

        if relinearise:
            mg = mg.relinearise(dofsl_flat)
    else:
        blocks, residual_shaped = linearise_fn(scheme, dofsl_shaped)
        residual = residual_shaped.reshape(-1)

        def operator(v):
            return block_apply(scheme, blocks, v.reshape(shape)).reshape(-1)

        if relinearise:
            mg = mg.relinearise(
                dofsl_flat, fine_blocks=blocks, fine_residual=residual_shaped
            )
    mg_leaves, mg_treedef = scimba.tree_util.tree_flatten(mg)
    delta, n_krylov, _ = linear_solve(
        cg_solver,
        operator,
        -residual,
        tol,
        functools.partial(_apply_cycle, mg_leaves, treedef=mg_treedef),
        max_iter_linear,
    )
    return dofsl_flat + delta, scimba.xp.linalg.norm(residual), n_krylov, mg


def newton_krylov_relinearised(
    scheme: Any,
    dofsl_init: scimba.xp.ndarray,
    mg: Any,
    tol: float = 1e-10,
    max_iter: int = 20,
    every: int = 1,
    cg_solver: str = "bicgstab",
    max_iter_linear: int | None = None,
) -> tuple[scimba.xp.ndarray, int, int, float]:
    r"""Newton-Krylov whose multigrid follows the Jacobian, without recompiling.

    A Python loop over one jitted step; ``mg`` is relinearised every ``every``
    steps.

    Args:
        scheme: The scheme, a pytree.
        dofsl_init: Starting iterate.
        mg: A linear ``MG`` (``fas=False``) built on the hierarchy.
        tol: Stop on ``||F(u)|| <= tol``; also the Krylov tolerance.
        max_iter: Ceiling of Newton steps.
        every: Relinearise every ``every`` steps.
        cg_solver: Passed to ``linear_solve``.
        max_iter_linear: Ceiling of the Krylov.

    Returns:
        ``(dofsl, n_newton, n_krylov_total, residual_norm)``: the returned
        iterate, the updates applied to reach it, and its own ``||F||``.
    """
    shape = dofsl_init.shape
    cls = type(scheme)
    assembly_fn = cls._make_assembly_fn()
    jvp_fn = cls._make_jvp_base_fn()
    # The one-trace route, when the scheme assembles in blocks (see the step).
    linearise_fn, block_apply = None, None
    if getattr(scheme, "linearization", "jvp") == "blocks" and hasattr(
        cls, "element_matrices_and_residual"
    ):
        linearise_fn = cls._make_linearisation_blocks_fn()
        block_apply = cls._block_apply

    dofsl = dofsl_init.reshape(-1)
    n_krylov = 0
    for step in range(max_iter):
        # The relinearisation runs inside the jitted step, which hands the
        # multigrid back for the steps that do not refresh.
        updated, norm, n_step, mg = _newton_step(
            scheme,
            dofsl,
            mg,
            tol,
            assembly_fn,
            jvp_fn,
            shape,
            cg_solver,
            max_iter_linear,
            relinearise=(step % every == 0),
            linearise_fn=linearise_fn,
            block_apply=block_apply,
        )
        # `norm` is ||F(dofsl)||, before the update: a converged iterate is
        # returned as it is, with its own residual (the update and its Krylov
        # count are discarded: one step fewer than before 2026-10-31).
        if float(norm) <= tol:
            return dofsl.reshape(shape), step, n_krylov, float(norm)
        n_krylov += int(n_step)
        dofsl = updated

    final = scimba.xp.linalg.norm(assembly_fn(scheme, dofsl.reshape(shape)))
    return dofsl.reshape(shape), max_iter, n_krylov, float(final)
