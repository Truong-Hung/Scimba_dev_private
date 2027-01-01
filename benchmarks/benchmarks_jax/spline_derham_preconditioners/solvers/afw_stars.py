"""Multigrid, V(2, 2), multiplicative spline AFW stars (``SplineSupportStars``)."""

from benchmark_utils import spline_derham
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "afw-stars"
    parameters = {"max_dofs": [20000]}

    def set_objective(self, layout, p, n_fine, grading, kind, tau=1.0):
        self.case = (layout, kind, p, n_fine, grading)
        self.tau = tau

    def skip(self, layout, p, n_fine, grading, kind, tau=1.0):
        dofs = spline_derham.estimated_dofs(layout, p, n_fine)
        if dofs > self.max_dofs:
            return True, f"stars set-up too large ({dofs} DOFs > {self.max_dofs})"
        return False, None

    def run(self, _stop_val=None):
        self.result = spline_derham.mg_row(*self.case, "stars", tau=self.tau)

    def get_result(self):
        return self.result
