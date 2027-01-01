"""The isogeometric H(div)/H(curl) spaces of degree p, continuity p-1, in 2D
and 3D: order p expected (the reduced direction caps it), so degree p sits
against RT_{p-1} / Nedelec_{p-1}. No face DOFs, no signs."""

from benchmark_utils import elements
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "BSplineDeRham"
    parameters = {"order": [1, 2, 3], "refinement": [0, 1, 2]}

    def skip(self, problem):
        if problem["kind"] not in ("hdiv", "hcurl"):
            return True, "the de Rham spline spaces, for H(div) and H(curl)"
        if problem["dim"] == 3 and self.order > 2:
            return True, "3D at degree 3 is not a small mesh any more"
        return False, None

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = elements.refinement_study(
            lambda problem, n: elements.bspline_derham(
                problem, n, self.order, self.order - 1
            ),
            self.problem,
            self.refinement,
        )

    def get_result(self):
        return self.result
