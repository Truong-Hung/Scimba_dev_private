"""Runge-Kutta stage loop shared by the collocation, FEM and DG time-dependent schemes.

Solves ``du/dt + A(u, t) = 0`` with an explicit or diagonally implicit tableau;
subclasses supply :meth:`_step_context`, :meth:`_stage_data` and :meth:`_solve_stage`.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import warnings
from abc import abstractmethod
from typing import Any, Callable

import scimba
from scimba_jax.time_discrete.abstract_time_discrete_solver import (
    AbstractTimeDiscreteSolver,
)
from scimba_jax.time_discrete.butcher_tableau import ButcherTableau
from scimba_jax.time_discrete.time_adjoint import (
    AbstractTimeAdjoint,
    AutodiffTimeAdjoint,
)
from scimba_jax.utils.memo import memo
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree


@dataclasses.dataclass(frozen=True)
class StepTransformContext:
    """What a ``stage_transforms`` hook is handed besides the DOFs.

    Attributes:
        t: The time the transform is applied at.
        dt: The scheme's time step.
        variables: The FE/DG/collocation space carrying the DOF layout.
        pde: The physical model at ``t`` (the weak form for Galerkin), or None.
        stage: The transform's position (0 = before the first stage), or the
            stage being solved for an initial guess.
        c: That stage's node, as a fraction of ``dt`` (the stage sits at
            ``t_n + c*dt``); a whole-step predictor must scale itself by it.
        previous: For an initial-guess hook, the last stage solved in this
            step (``u_n`` before the first one).
        past: For an initial-guess hook with ``needs_past``: the latest known
            states ``(node, dofs)``, in time order, the node as a fraction of
            ``dt`` from ``t_n`` (the previous step's states, ``u_n`` at 0, this
            step's stages); else None.
        algebraic: A boolean mask of the DOFs without a time derivative (a
            pressure), in the layout of the DOFs, or None.
    """

    t: float
    dt: float
    variables: Any
    pde: Any
    stage: int = 0
    c: float = 0.0
    previous: Any = None
    past: Any = None
    algebraic: Any = None


@dataclasses.dataclass(frozen=True)
class StepRecord:
    """One finished step, as an observer of :meth:`solve` reads it.

    Attributes:
        t: The time reached, ``t_{n+1}``.
        dt: The time step.
        scheme: The time scheme (its space, its model at ``t``).
        dofsl_n: DOFs of ``u_n``.
        stages: DOFs of the stages, in order.
        reports: One solve report per implicit stage, for the schemes that keep
            them (FEM); else empty.
    """

    t: Any
    dt: Any
    scheme: Any
    dofsl_n: Any
    stages: list
    reports: list

    @property
    def dofsl(self) -> Any:
        """DOFs of ``u_{n+1}``."""
        return self.stages[-1]

    @property
    def rate(self) -> Any:
        """``d_t u`` at ``t_{n+1}``: the last stage's own (``final_rate_weights``)."""
        weights = self.scheme.butcher_tableau.final_rate_weights()
        return sum(
            (w / self.dt) * (stage - self.dofsl_n)
            for w, stage in zip(weights, self.stages)
        )


class _Observer(KeyEquality, ScimbaPytree):
    """An observer as an argument of the compiled loop.

    Args:
        fn: The function (compared by value, static), or a pytree callable
            (its arrays are then arguments).
    """

    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, record: StepRecord) -> Any:
        return self.fn(record)

    def _eq_key(self) -> Any:
        """What equality compares."""
        return self.fn


def _advance(scheme: Any, carry: Any, t_n: Any) -> tuple:
    """``(u_n, stages, next carry)``; the carry: ``u_n``, the last step's states."""
    dofsl_n, past = carry
    stages = scheme._stages(dofsl_n, t_n, past=past)
    if past is not None:
        past = (dofsl_n, *stages[:-1])
    return dofsl_n, stages, (stages[-1], past)


def _observed_body(
    scheme_pytree: Any, observe: Any, verbose: bool, carry: Any, x: tuple
) -> tuple:
    """One step of the observed scan: the step, and what ``observe`` returns."""
    _, t_n = x
    scheme = copy.copy(scheme_pytree)
    # A list of this trace only: the copy is dropped with the body.
    scheme._stage_reports = reports = []
    t_next = t_n + scheme.dt
    dofsl_n, stages, carry = _advance(scheme, carry, t_n)
    record = StepRecord(t_next, scheme.dt, scheme_pytree, dofsl_n, stages, reports)
    if verbose:
        scimba.debug.print("  t={t:.4g} -> {tn:.4g}", t=t_n, tn=t_next)
    return carry, observe(record)


def _scan_body(
    scheme_pytree: Any, verbose: bool, keep_history: bool, carry: Any, x: tuple
) -> tuple:
    """One step of :meth:`AbstractTimeDiscreteLinearSolver.solve`'s scan."""
    _, t_n = x
    _, stages, carry = _advance(scheme_pytree, carry, t_n)
    dofsl_next = stages[-1]
    if verbose:
        dt = scheme_pytree.dt
        scimba.debug.print("  t={t:.4g} -> {tn:.4g}", t=t_n, tn=t_n + dt)
    return carry, (dofsl_next if keep_history else None)


class AbstractTimeDiscreteLinearSolver(AbstractTimeDiscreteSolver):
    """Common Runge-Kutta skeleton for collocation, FEM and DG time-dependent schemes.

    A subclass is a ``ScimbaPytree`` and sets ``butcher_tableau``, ``dt`` and
    ``is_implicit`` (optionally ``stage_transforms``) in its ``__init__``.
    """

    #: ``{position: hook}``; see :meth:`validate_stage_transforms`. Read-only.
    stage_transforms: dict = {}  # noqa: RUF012
    #: ``(dofsl_n, ctx) -> dofsl``; see :meth:`_initial_guess`. None by default.
    stage_initial_guess: Any = None
    #: Where an observed step collects its stage solves' reports.
    _stage_reports: list | None = None
    #: How :meth:`solve` is differentiated (see ``time_adjoint.py``).
    time_adjoint: AbstractTimeAdjoint = AutodiffTimeAdjoint()

    @classmethod
    def _reject_imex_tableau(cls, butcher_tableau: ButcherTableau) -> None:
        """Check ``butcher_tableau`` is explicit or a DIRK, not IMEX nor fully implicit.

        Args:
            butcher_tableau: The tableau given to the scheme.

        Note:
            An IMEX tableau fails the assertion; a fully implicit one (not lower
            triangular) raises ``ValueError`` in ``require_dirk``.
        """
        msg = (
            f"{cls.__name__} does not support IMEX tableaux: pass a "
            "purely explicit (no A_imp/b_imp/c_imp) or purely implicit "
            "(no A_exp/b_exp/c_exp) ButcherTableau."
        )
        assert butcher_tableau.no_implicit or butcher_tableau.no_explicit, msg
        butcher_tableau.require_dirk(cls.__name__)

    # Hooks: what differs between collocation, FEM and DG.
    def _step_context(self, dofsl_n: scimba.xp.ndarray) -> Any:
        """Per-step data derived from ``dofsl_n``, held fixed across its stages."""
        return None

    @abstractmethod
    def _stage_data(self, t: float, ctx: Any) -> Any:
        """The spatial operator at time ``t``, bound with ``ctx`` for this step."""
        pass

    @abstractmethod
    def _solve_stage(
        self,
        known: list[tuple[float, scimba.xp.ndarray, Any]],
        dofsl_n: scimba.xp.ndarray,
        a_ii: float,
        t_i: float,
        data_i: Any,
        ctx: Any,
        guess: scimba.xp.ndarray,
        adjoint_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """Solve one Runge-Kutta stage's stationary problem for its unknown ``U_i``.

        ``adjoint_init``: the start of the stage solve's adjoint, for a solve that
        has one (see :class:`DiscreteTimeAdjoint`); ignored otherwise.
        """
        pass

    def _before_solve(self, dofsl_init: scimba.xp.ndarray, t0: float) -> None:
        """Hook run once, eagerly, before :meth:`solve`'s ``lax.scan`` starts."""

    def _initial_state(
        self, dofsl_init: scimba.xp.ndarray, t0: float
    ) -> scimba.xp.ndarray:
        """The state the loop starts from (a limited projection); ``dofsl_init``."""
        return dofsl_init

    # User transforms of the discrete state, between stages.
    @staticmethod
    def validate_stage_transforms(transforms: dict | None, n_stages: int) -> dict:
        """Normalise ``{position: hook}`` and reject a position that cannot fire.

        Position ``0`` is before the first stage, ``i`` after stage ``i``;
        negative positions count from the end (``-1`` is after the last stage).

        Args:
            transforms: ``{position: hook}``, or None.
            n_stages: The tableau's stage count.

        Returns:
            The same mapping with every position resolved to ``0..n_stages``.

        Raises:
            ValueError: If a position cannot address any place in the loop.
        """
        if not transforms:
            return {}
        n_slots = n_stages + 1
        resolved = {}
        for position, hook in transforms.items():
            index = int(position)
            if not -n_slots <= index < n_slots:
                raise ValueError(
                    f"stage_transforms position {position} is out of range for a "
                    f"{n_stages}-stage tableau: valid positions are "
                    f"0..{n_stages} (0 = before stage 1, {n_stages} = after the "
                    f"last stage) or -1..-{n_slots} counting from the end."
                )
            resolved[index % n_slots] = hook
        return resolved

    def _pde_at(self, t: float) -> Any:
        """The physical model at time ``t``, for a transform to read (e.g. ``f``)."""
        return None

    def _transform(
        self, position: int, dofsl: scimba.xp.ndarray, t: float, c: float = 0.0
    ) -> scimba.xp.ndarray:
        """Apply the transform sitting at ``position``, if there is one."""
        hook = self.stage_transforms.get(position)
        if hook is None:
            return dofsl
        return hook(dofsl, self._transform_context(position, t, c))

    def _transform_context(
        self, stage: int, t: float, c: float, previous: Any = None, past: Any = None
    ) -> StepTransformContext:
        """The record handed to a transform or an initial-guess hook."""
        return StepTransformContext(
            t=t,
            dt=self.dt,
            variables=self.variables,
            pde=self._pde_at(t),
            stage=stage,
            c=c,
            previous=previous,
            past=past,
            algebraic=self._algebraic_dofs(),
        )

    def _algebraic_dofs(self) -> Any:
        """The mask of the DOFs without a time derivative, or None."""
        return None

    def _known_nodes(self, dofsl_n: Any, past: Any, stages: list) -> tuple | None:
        """The states of the previous step, ``u_n`` and this step's stages, in time."""
        if past is None:
            return None
        bt = self.butcher_tableau
        node = bt.compute_c_imp if self.is_implicit else bt.compute_c_exp
        nodes = [0.0] + [float(node(i)) for i in range(1, bt.n_stages + 1)]
        known = [(nodes[i] - 1.0, dofs) for i, dofs in enumerate(past)]
        known.append((0.0, dofsl_n))
        known += [(nodes[i + 1], dofs) for i, dofs in enumerate(stages)]
        return tuple(sorted(known, key=lambda pair: pair[0]))

    def _initial_guess(
        self,
        dofsl_n: scimba.xp.ndarray,
        t_i: float,
        stage: int,
        c_i: float,
        previous: Any = None,
        past: Any = None,
    ) -> scimba.xp.ndarray:
        """The iterate an implicit stage's solve starts from."""
        hook = self.stage_initial_guess
        if hook is None:
            return dofsl_n
        return hook(dofsl_n, self._transform_context(stage, t_i, c_i, previous, past))

    # Shared stage loop and outer time loop.
    def step(
        self,
        dofsl_n: scimba.xp.ndarray,
        t_n: float,
        adjoint_seeds: list | None = None,
        guess: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """Advance the solution by one time step ``dt``.

        A final combination stage, if any, is one more explicit stage of the loop.

        Args:
            dofsl_n: DOFs of ``u_n``.
            t_n: Current time.
            adjoint_seeds: One adjoint start per stage, or None (zero): what
                :class:`DiscreteTimeAdjoint` hands the stage solves.
            guess: Every implicit stage's first iterate, or None
                (:meth:`_initial_guess`); not differentiated.

        Returns:
            DOFs of ``u_{n+1}``.
        """
        return self._stages(dofsl_n, t_n, adjoint_seeds, guess)[-1]

    def _stages(
        self,
        dofsl_n: scimba.xp.ndarray,
        t_n: float,
        adjoint_seeds: list | None = None,
        guess: scimba.xp.ndarray | None = None,
        past: tuple | None = None,
    ) -> list[scimba.xp.ndarray]:
        """Every stage of one step, in order, the last one ``u_{n+1}``."""
        bt = self.butcher_tableau
        dt = self.dt
        is_implicit = self.is_implicit
        # Position 0 runs before _step_context, which sees the transformed u_n.
        dofsl_n = self._transform(0, dofsl_n, t_n, 0.0)
        ctx = self._step_context(dofsl_n)

        # Slot 0 is always u_n, at t_n (c = 0 for every tableau's first stage).
        known_dofsl = [dofsl_n]
        known_data = [self._stage_data(t_n, ctx)]

        for stage in range(1, bt.n_stages + 1):
            a_ii = float(bt.compute_a_imp_ii(stage)) if is_implicit else 0.0

            # The tableau is purely explicit or implicit: one half is empty.
            exp_terms, imp_terms = bt.stage_terms(stage)
            terms = imp_terms if is_implicit else exp_terms
            known = [
                (w, known_dofsl[j], known_data[j]) for w, j, _ in terms if w != 0.0
            ]

            # Stage time from the tableau, which applies the skipped-row offset.
            c_i = bt.compute_c_imp(stage) if is_implicit else bt.compute_c_exp(stage)
            t_i = t_n + c_i * dt
            data_i = self._stage_data(t_i, ctx)

            first = (
                self._initial_guess(
                    dofsl_n,
                    t_i,
                    stage,
                    c_i,
                    known_dofsl[-1],
                    self._known_nodes(dofsl_n, past, known_dofsl[1:]),
                )
                if guess is None
                else scimba.lax.stop_gradient(guess)
            )
            dofsl_i = self._solve_stage(
                known,
                dofsl_n,
                a_ii,
                t_i,
                data_i,
                ctx,
                first,
                adjoint_init=None
                if adjoint_seeds is None
                else adjoint_seeds[stage - 1],
            )
            dofsl_i = self._transform(stage, dofsl_i, t_i, c_i)

            known_dofsl.append(dofsl_i)
            known_data.append(data_i)

        return known_dofsl[1:]

    @classmethod
    @memo
    def _make_observed_fn(cls, nt: int, verbose: bool, no_tqdm: bool) -> Callable:
        """A jitted ``(scheme, observe, dofsl_init, t0) -> (dofsl, observations)``."""

        @scimba.jit
        def run(scheme_pytree, observe, dofsl_init, t0, past):
            ts = t0 + scheme_pytree.dt * scimba.xp.arange(nt)
            body = functools.partial(_observed_body, scheme_pytree, observe, verbose)
            return cls._scan(body, (dofsl_init, past), ts, nt, no_tqdm)

        return run

    @staticmethod
    def _scan(body: Callable, dofsl_init: Any, ts: Any, nt: int, no_tqdm: bool) -> Any:
        """The scan over the steps, with its progress bar."""
        if not no_tqdm:
            try:
                scan_tqdm = scimba.scan_tqdm

                body = scan_tqdm(nt, print_rate=1, tqdm_type="std")(body)
            except ImportError:
                warnings.warn(
                    "jax_tqdm not installed, cannot display tqdm progress bar. \
                        To display a progress bar, install jax_tqdm."
                )
        return scimba.lax.scan(body, dofsl_init, (scimba.xp.arange(nt), ts))

    @classmethod
    @memo
    def _make_solve_fn(
        cls, nt: int, verbose: bool, no_tqdm: bool, keep_history: bool
    ) -> Callable:
        """A jitted ``(scheme, dofsl_init, t0) -> (dofsl_final, history_tail)``."""

        @scimba.jit
        def run(scheme_pytree, dofsl_init, t0, past=None):
            dt = scheme_pytree.dt
            ts = t0 + dt * scimba.xp.arange(nt)
            # A partial, the scheme an argument (torch backend: a loop compiling
            # its body takes the scheme as scimba.jit does, see `scimba.lax.scan`).
            body = functools.partial(_scan_body, scheme_pytree, verbose, keep_history)
            if past is None:
                past = scheme_pytree._no_past(dofsl_init)
            (dofsl_final, _), history = cls._scan(
                body, (dofsl_init, past), ts, nt, no_tqdm
            )
            return dofsl_final, history

        return run

    def _no_past(self, dofsl_init: Any) -> tuple | None:
        """Copies of the initial state as the last step's, for a guess reading it."""
        if not getattr(self.stage_initial_guess, "needs_past", False):
            return None
        return (dofsl_init,) * self.butcher_tableau.n_stages

    def _past_of(self, dofsl_init: Any) -> tuple | None:
        """The previous step's states at the start of :meth:`solve`.

        What the last :meth:`solve` of this scheme ended on when ``dofsl_init`` is
        the array it returned; else copies of ``dofsl_init`` (no past). None for a
        scheme whose guess does not read them.
        """
        past = self._no_past(dofsl_init)
        kept = self.__dict__.get("_scimba_past")
        if past is not None and kept is not None and kept[0] is dofsl_init:
            return kept[1]
        return past

    def solve(
        self,
        dofsl_init: scimba.xp.ndarray,
        t0: float,
        nt: int,
        verbose: bool = False,
        no_tqdm: bool = False,
        keep_history: bool = True,
        observe: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, Any]:
        """Time-step from ``t0`` for ``nt`` steps of size ``dt``, in one jitted scan.

        Args:
            dofsl_init: DOFs of the initial condition, at ``t0``.
            t0: Initial time.
            nt: Number of time steps.
            verbose: Print progress (via ``scimba.debug.print``) if True.
            no_tqdm: If True, do not use ``jax_tqdm`` to display a progress bar
                (nothing is written on stderr: use it in batch runs, tests and
                logs). If False (default), try to use ``jax_tqdm`` if installed, else
                warn and fall back to ``verbose`` printing.
            keep_history: If True (default), also return every intermediate
                state; set False when only the final state is read.
            observe: ``StepRecord -> pytree``, evaluated after every step inside
                the loop (a functional of the state, a force, the solver's
                iterations); what it returns is stacked over the steps and
                replaces the history. A function of stable identity (module
                level), or a pytree callable carrying arrays.

        Returns:
            ``(dofsl_final, history)``: the DOFs at ``t0 + nt*dt`` and, if
            ``keep_history``, every state ``(nt + 1, *dofsl_init.shape)``, else
            None; with ``observe``, the ``nt`` observations instead.
        """
        self._before_solve(dofsl_init, t0)
        dofsl_init = self._initial_state(dofsl_init, t0)
        if observe is not None:
            run = type(self)._make_observed_fn(nt, verbose, no_tqdm)
            past = self._past_of(dofsl_init)
            (dofsl_final, past), observed = run(
                self, _Observer(observe), dofsl_init, t0, past
            )
            self.variables.dofsl = dofsl_final
            if past is not None and not scimba.is_tracing(
                scimba.tree_util.tree_leaves(dofsl_final)[0]
            ):
                self.__dict__["_scimba_past"] = (dofsl_final, past)
            return dofsl_final, observed

        run = type(self)._make_solve_fn(nt, verbose, no_tqdm, keep_history)
        dofsl_final, history_tail = self.time_adjoint.run(
            self, run, dofsl_init, t0, nt, keep_history
        )

        # The trace left a tracer in self.variables.dofsl; store the concrete one.
        self.variables.dofsl = dofsl_final
        if not keep_history:
            return dofsl_final, None
        # Leafwise: a block-structured state is one array per patch.
        history = scimba.tree.map(
            lambda initial, tail: scimba.xp.concatenate([initial[None], tail], axis=0),
            dofsl_init,
            history_tail,
        )
        return dofsl_final, history


class ExtrapolatedGuess(KeyEquality, ScimbaPytree):
    """``stage_initial_guess`` extrapolating the latest states in time.

    The polynomial through the last ``n_points`` known states (the previous step's
    stages, ``u_n``, this step's stages), at the stage's node: an error of order
    ``dt^n_points`` against ``dt`` for ``u_n``. The very first step has no past: its
    states are copies of ``u_0``, the guess is then ``u_0``. The algebraic DOFs (a
    pressure) are not extrapolated, they start from the latest state: their noise is
    the solver's divided by ``dt`` (NOTES).

    Args:
        n_points: The number of states (2: linear, 3: quadratic).
    """

    needs_past = True

    def __init__(self, n_points: int = 3):
        self.n_points = int(n_points)

    def _eq_key(self) -> Any:
        """What equality compares."""
        return self.n_points

    def __call__(self, dofsl_n: Any, ctx: StepTransformContext) -> Any:
        """The starting iterate of a stage.

        Args:
            dofsl_n: DOFs of ``u_n``.
            ctx: The stage's context (``past``).

        Returns:
            The extrapolated state (``u_n`` without a past).
        """
        if ctx.past is None:
            return dofsl_n
        latest = []
        for node, dofs in reversed(ctx.past):  # two states of one time: the last
            if all(abs(node - other) > 1e-12 for other, _ in latest):
                latest.append((node, dofs))
        latest = latest[: self.n_points]
        out = None
        for i, (node, dofs) in enumerate(latest):
            weight = 1.0
            for j, (other, _) in enumerate(latest):
                if j != i:
                    weight *= (ctx.c - other) / (node - other)
            term = scimba.tree.map(lambda a, w=weight: w * a, dofs)
            out = (
                term if out is None else scimba.tree.map(lambda a, b: a + b, out, term)
            )
        if ctx.algebraic is None:
            return out
        return scimba.xp.where(scimba.xp.asarray(ctx.algebraic), latest[0][1], out)


def previous_stage_guess(dofsl_n: Any, ctx: StepTransformContext) -> Any:
    """``stage_initial_guess`` that starts each stage from the last one solved.

    The first stage starts from ``u_n``; the next ones from the previous
    stage, closer to their solution than ``u_n`` when the stages are close in
    time (an SDIRK's).

    Args:
        dofsl_n: DOFs of ``u_n``.
        ctx: The stage's context (``previous``: the last stage solved).

    Returns:
        The starting iterate.
    """
    return dofsl_n if ctx.previous is None else ctx.previous
