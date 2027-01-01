"""Block preconditioners for stationary Navier-Stokes: the objective.

Two flows -- the lid-driven cavity (enclosed, Re 100 -> 400) and the
Schaefer-Turek cylinder (outflow, Re 20) -- the ``Dataset``; one Newton-Krylov
with a block-Schur preconditioner whose Schur approximation, velocity smoother
and sweep vary -- the ``Solver``. The value benchopt tracks is the final
nonlinear residual ``||F||``; the Newton and FGMRES counts, the DOF count and
the gap to the reference (Ghia's centreline, or the relative drag and lift
errors) travel next to it. benchopt's time of the run -- setup, compilation
and solve, from nothing -- is the column where the rows compare. See
``benchmark_utils/navier_stokes.py`` for what each row is and what it gave.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "navier_stokes_preconditioners"
    sampling_strategy = "run_once"

    def set_data(self, case, n_cells, re):
        self.case = case
        self.n_cells = n_cells
        self.re = re

    def get_objective(self):
        return dict(case=self.case, n_cells=self.n_cells, re=self.re)

    def evaluate_result(
        self,
        residual,
        n_newton,
        n_krylov,
        n_dofs,
        converged,
        ghia_gap,
        drag_error,
        lift_error,
    ):
        return dict(
            value=residual,
            n_newton=n_newton,
            n_krylov=n_krylov,
            n_dofs=n_dofs,
            converged=converged,
            ghia_gap=ghia_gap,
            drag_error=drag_error,
            lift_error=lift_error,
        )

    def get_one_result(self):
        return dict(
            residual=1.0,
            n_newton=0,
            n_krylov=0,
            n_dofs=0,
            converged=False,
            ghia_gap=float("nan"),
            drag_error=float("nan"),
            lift_error=float("nan"),
        )
