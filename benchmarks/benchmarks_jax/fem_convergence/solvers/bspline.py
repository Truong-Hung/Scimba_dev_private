"""B-splines S^{p,r} on the H^1 problem: order p+1 whatever r; r = 0 is Q_p in
another basis, r = p-1 the smallest space of that degree."""

from benchmark_utils import elements
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "BSpline"
    parameters = {"order": [1, 2, 3], "regularity": [0, 1, 2], "refinement": [0, 1, 2]}

    def skip(self, problem):
        if problem["kind"] != "h1":
            return True, "a scalar spline space, for the H^1 problem"
        if self.regularity >= self.order:
            return True, "continuity r must be below the degree p"
        return False, None

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = elements.refinement_study(
            lambda problem, n: elements.bspline(
                problem, n, self.order, self.regularity
            ),
            self.problem,
            self.refinement,
        )

    def get_result(self):
        return self.result
