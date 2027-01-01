"""Runge-Kutta in time, FEM (Lagrange / B-splines) or DG in space, on the heat equation.

The ``Dataset`` is the problem (the 1D or 2D heat equation with its exact
solution, or ``du/dt = -u`` for the local order of a tableau) and the study
(``time`` or ``space``); the ``Solver`` is the tableau, the discretisation
(``fem`` or ``dg``) and the space. The value benchopt tracks is the relative
L2 error against the exact solution; the observed order, the expected one,
the mesh, the step count and whether the run stayed stable travel next to it.
See ``benchmark_utils/heat.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """Relative L2 error of the row, with its order and diagnostics."""

    name = "heat_time_convergence"
    sampling_strategy = "run_once"

    def set_data(self, problem, dim, study):
        """Keep the problem, dimension and study."""
        self.problem = problem
        self.dim = dim
        self.study = study

    def get_objective(self):
        """Hand them to the solver."""
        return dict(problem=self.problem, dim=self.dim, study=self.study)

    def evaluate_result(self, error, rate, expected, n_cells, nt, n_dofs, stable):
        """One row: the error is the tracked value."""
        return dict(
            value=error,
            rate=rate,
            expected=expected,
            n_cells=n_cells,
            nt=nt,
            n_dofs=n_dofs,
            stable=stable,
        )

    def get_one_result(self):
        """A placeholder row."""
        return dict(
            error=1.0, rate=0.0, expected=0, n_cells=0, nt=0, n_dofs=0, stable=False
        )
