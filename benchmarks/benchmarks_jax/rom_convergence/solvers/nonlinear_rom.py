"""Nonlinear ROM with ECSW or DEIM: the error against rank and sample size."""

from benchmark_utils import cases
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "NonlinearROM"
    parameters = {
        "rank": [2, 4, 8],
        "hyper": ["ecsw", "deim"],
        "n_entities": [6, 12, 24],
    }

    def skip(self, problem):
        if problem != "nonlinear":
            return True, "the nonlinear problem"
        return False, None

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = cases.nonlinear_rom(self.rank, self.hyper, self.n_entities)

    def get_result(self):
        return self.result
