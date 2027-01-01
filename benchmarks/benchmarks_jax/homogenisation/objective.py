"""Periodic homogenisation of the octet truss: C11, C12, C44 against EasyFEA.

The value benchopt tracks is the relative difference of ``C11`` to the EasyFEA
result of its ``Homog5`` example (TETRA4, 11112 elements); the three Mandel
entries and the cost (iterations per strain, set-up and solve times, compiled
programs, peak memory) travel next to it. The cell is the dataset, the element
and its linear solver (``mg`` or ``cg``) the solver.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "homogenisation"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        self.problem = problem

    def get_objective(self):
        return dict(problem=self.problem)

    def evaluate_result(self, rel_c11, **result):
        return dict(value=rel_c11, **result)

    def get_one_result(self):
        return dict(
            c11=0.0,
            c12=0.0,
            c44=0.0,
            rel_c11=1.0,
            n_cells=0,
            n_dofs=0,
            n_coarse=0,
            n_linear=0,
            setup_time=0.0,
            solve_time=0.0,
            total_time=0.0,
            n_compiles=0,
            peak_mb=0.0,
        )
