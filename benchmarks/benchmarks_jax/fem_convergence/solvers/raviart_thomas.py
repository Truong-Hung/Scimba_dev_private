"""Raviart-Thomas RT_k on the H(div) problem, 2D and 3D: order k+1 expected."""

from benchmark_utils import elements
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "RaviartThomas"
    parameters = {"order": [0, 1, 2], "refinement": [0, 1, 2]}

    def skip(self, problem):
        if problem["kind"] != "hdiv":
            return True, "RT_k is an H(div) element"
        if problem["dim"] == 3 and self.order > 1:
            return True, "3D above degree 1 is not a small mesh any more"
        return False, None

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = elements.refinement_study(
            lambda problem, n: elements.raviart_thomas(problem, n, self.order),
            self.problem,
            self.refinement,
        )

    def get_result(self):
        return self.result
