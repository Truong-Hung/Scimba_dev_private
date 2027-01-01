"""Linear ROM (POD, Galerkin or LSPG): the error against the rank."""

from benchmark_utils import cases
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "LinearROM"
    parameters = {"rank": [1, 2, 4, 8], "projection": ["galerkin", "lspg"]}

    def skip(self, problem):
        if problem not in cases.LINEAR:
            return True, "the linear parametric problems"
        return False, None

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = cases.linear_rom(self.problem, self.rank, self.projection)

    def get_result(self):
        return self.result
