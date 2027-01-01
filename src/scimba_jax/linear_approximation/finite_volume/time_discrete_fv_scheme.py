"""Explicit Runge--Kutta time stepping for cell-centred finite volumes."""

from __future__ import annotations

import functools
from typing import Any, Callable

import scimba
from scimba_jax.time_discrete.abstract_time_discrete_linear_solver import (
    AbstractTimeDiscreteLinearSolver,
)
from scimba_jax.time_discrete.butcher_tableau import ButcherTableau
from scimba_jax.utils.memo import memo
from scimba_jax.utils.scimba_pytree import ScimbaPytree


@functools.partial(scimba.jit, static_argnames="treedef", torch_compile=True)
def _step(leaves: list, treedef: Any, dofsl: Any, t: Any) -> Any:
    """One explicit RK step of the scheme ``treedef.unflatten(leaves)``."""
    return scimba.tree_util.tree_unflatten(treedef, leaves).step(dofsl, t)


class TimeDiscreteFVscheme(AbstractTimeDiscreteLinearSolver, ScimbaPytree):
    """Advance a finite-volume semi-discretisation with an explicit RK method.

    Stages read ``FiniteVolumeScheme.spatial_rhs``; only explicit tableaux.

    Args:
        spatial_scheme: The stationary spatial FV scheme.
        butcher_tableau: The Butcher tableau defining the RK stages.
        dt: Time step size.

    Raises:
        ValueError: If the tableau has implicit stages, which the FV stepper
            does not support.
    """

    def __init__(
        self,
        spatial_scheme: Any,
        butcher_tableau: ButcherTableau,
        dt: float,
    ):
        self._reject_imex_tableau(butcher_tableau)
        if not butcher_tableau.no_implicit:
            raise ValueError(
                "TimeDiscreteFVscheme currently supports purely explicit "
                "Runge--Kutta tableaux only"
            )
        self.spatial_scheme = spatial_scheme
        self.butcher_tableau = butcher_tableau
        self.dt = float(dt)
        self.is_implicit = False

    @property
    def variables(self):
        """The cell variables shared with the stationary spatial scheme."""
        return self.spatial_scheme.variables

    def initialize(self, u0: Callable) -> Any:
        """Project a pointwise initial state to cell values.

        Args:
            u0: Pointwise initial state, evaluated on the cells.

        Returns:
            The projected cell values.
        """
        self.variables.project(scimba.vmap(lambda x: scimba.xp.atleast_1d(u0(x))))
        return self.variables.dofsl

    def _stage_data(self, _t: Any, _ctx: Any) -> None:
        """No time-dependent physical data is bound in this first FV API."""
        return None

    def _step_context(self, dofsl_n: Any) -> list:
        """The stage rates of this step, ``[(state, L(state))]``, filled as read."""
        return []

    def _stage_rate(self, ctx: Any, dofsl: Any) -> Any:
        """``spatial_rhs(dofsl)``, once per stage state of the step.

        The Butcher form reads ``L(U_j)`` again in every later stage (Heun 3
        evaluations for 2 stages, SSPRK3 6 for 3); the step context keeps each
        one, keyed by the identity of the stage state.
        """
        for state, rate in ctx if ctx is not None else ():
            if state is dofsl:
                return rate
        rate = self.spatial_scheme.spatial_rhs(dofsl)
        if ctx is not None:
            ctx.append((dofsl, rate))
        return rate

    def _solve_stage(
        self,
        known: Any,
        dofsl_n: Any,
        _a_ii: Any,
        _t_i: Any,
        _data_i: Any,
        _ctx: Any,
        _guess: scimba.xp.ndarray | None = None,
        adjoint_init: scimba.xp.ndarray | None = None,
    ) -> Any:
        """Apply one explicit RK stage using the conservative cell RHS."""
        del adjoint_init  # explicit: no stage solve, no adjoint to start
        increment = scimba.tree.map(scimba.xp.zeros_like, dofsl_n)
        for weight, dofsl_j, _data_j in known:
            rhs = self._stage_rate(_ctx, dofsl_j)
            increment = scimba.tree.map(
                lambda total, value: total + weight * value, increment, rhs
            )
        return scimba.tree.map(
            lambda initial, value: initial + self.dt * value, dofsl_n, increment
        )

    @classmethod
    @memo
    def _make_final_solve_fn(cls, nt: int) -> Callable:
        """Build the compiled explicit loop when no trajectory is requested."""

        @scimba.jit
        def run(scheme_pytree: Any, dofsl_init: Any, t0: float) -> Any:
            """Advance ``nt`` explicit RK steps and return the final state.

            Args:
                scheme_pytree: The scheme, carrying ``dt``.
                dofsl_init: Initial cell values.
                t0: Initial time.

            Returns:
                The cell values at ``t0 + nt * dt``.
            """
            times = t0 + scheme_pytree.dt * scimba.xp.arange(nt)
            leaves, treedef = scimba.tree_util.tree_flatten(scheme_pytree)

            def body(dofsl_n: Any, t_n: float) -> tuple[Any, None]:
                """One RK step: return the new dofs and a ``None`` output.

                Args:
                    dofsl_n: Current cell values.
                    t_n: Current time.

                Returns:
                    A tuple ``(new dofs, None)``.
                """
                return _step(leaves, treedef, dofsl_n, t_n), None

            return scimba.lax.scan(body, dofsl_init, times)[0]

        return run

    def solve_final(self, dofsl_init: Any, t0: float, nt: int) -> Any:
        """Advance to ``t0 + nt * dt`` without materialising the trajectory.

        Same recurrence as ``solve``, with ``O(n_dofs)`` storage.

        Args:
            dofsl_init: Initial cell values.
            t0: Initial time.
            nt: Number of time steps.

        Returns:
            The final cell values, also stored on ``self.variables``.
        """
        self._before_solve(dofsl_init, t0)
        dofsl_final = type(self)._make_final_solve_fn(nt)(self, dofsl_init, t0)
        self.variables.dofsl = dofsl_final
        return dofsl_final
