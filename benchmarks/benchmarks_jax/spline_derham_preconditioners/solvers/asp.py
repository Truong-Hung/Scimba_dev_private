"""The auxiliary space (Hiptmair-Xu) preconditioner, H1 V-cycles inside."""

from benchmark_utils import spline_derham
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "asp"
    parameters = {
        "combine": ["multiplicative", "additive"],
        "smoother": ["scaled-mass", "jacobi"],
        "slip": [True, False],
        # Chebyshev degree of the V1 smoother (None: the factory's)
        "degree": [None],
    }

    def set_objective(self, layout, p, n_fine, grading, kind, tau=1.0):
        self.case = (layout, kind, p, n_fine, grading)
        self.tau = tau

    def run(self, _stop_val=None):
        self.result = spline_derham.mg_row(
            *self.case,
            "asp",
            self.combine,
            self.smoother,
            self.slip,
            tau=self.tau,
            degree=self.degree,
        )

    def get_result(self):
        return self.result
