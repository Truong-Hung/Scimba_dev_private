"""Approximately well-balanced DG with bases enriched by a PINN prior.

The ``Dataset`` is the problem and the experiment (linear advection with a
reaction source, 1D shallow water over a bump, the 2D rotating vortex on a
square or a disk); the ``Solver`` is the enrichment (category, PINN or exact
prior), the enriched basis, the time integrator and the degree. The value
benchopt tracks is the relative L2 error against the exact steady state at the
final time; the initial (projection) error, the discharge error, the observed
order, the solve time, the prior's training time and the sizes travel next to
it. See ``benchmark_utils/well_balanced.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """Error to the steady state at the final time, and the row's diagnostics."""

    name = "dg_enriched_well_balanced"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        """Keep the problem."""
        self.problem = problem

    def get_objective(self):
        """Hand the problem to the solver."""
        return dict(problem=self.problem)

    def evaluate_result(
        self,
        error,
        error_init,
        error_q,
        rate,
        solve_time,
        prior_train_time,
        n_dofs,
        nt,
        n_runs,
    ):
        """One row: ``error`` is the tracked value."""
        return dict(
            value=error,
            error_init=error_init,
            error_q=error_q,
            rate=rate,
            solve_time=solve_time,
            prior_train_time=prior_train_time,
            n_dofs=n_dofs,
            nt=nt,
            n_runs=n_runs,
        )

    def get_one_result(self):
        """A placeholder row."""
        nan = float("nan")
        return dict(
            error=1.0,
            error_init=nan,
            error_q=nan,
            rate=nan,
            solve_time=0.0,
            prior_train_time=0.0,
            n_dofs=0,
            nt=0,
            n_runs=0,
        )
