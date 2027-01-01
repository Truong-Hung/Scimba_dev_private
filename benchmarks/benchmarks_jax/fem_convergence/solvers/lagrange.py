"""Nodal Q_p on the H^1 problem: order p+1 in L2 expected."""

from benchmark_utils import elements
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "Lagrange"
    parameters = {"order": [1, 2, 3], "refinement": [0, 1, 2]}

    def skip(self, problem):
        if problem["kind"] != "h1":
            return True, "a nodal scalar element, for the H^1 problem"
        return False, None

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = elements.refinement_study(
            lambda problem, n: elements.lagrange(problem, n, self.order),
            self.problem,
            self.refinement,
        )

    def get_result(self):
        return self.result
