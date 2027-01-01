"""Convergence of the conforming elements on small meshes: rate and cost.

The value benchopt tracks is the relative L2 error at the finest mesh of the
row; the observed order (against the mesh half as fine), the DOF count, the
CG iterations and the two solve times travel next to it. The problems are
the datasets, the elements the solvers -- see ``benchmark_utils/elements.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "fem_convergence"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        self.problem = problem

    def get_objective(self):
        return dict(problem=self.problem)

    def evaluate_result(self, l2, rate, n_cells, n_dofs, n_linear, first, second):
        return dict(
            value=l2,
            rate=rate,
            n_cells=n_cells,
            n_dofs=n_dofs,
            n_linear=n_linear,
            time_first_solve=first,
            time_second_solve=second,
        )

    def get_one_result(self):
        return dict(
            l2=1.0, rate=0.0, n_cells=0, n_dofs=0, n_linear=0, first=0.0, second=0.0
        )
