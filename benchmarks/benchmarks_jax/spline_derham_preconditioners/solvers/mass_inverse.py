"""No solve: the conditioning of the spline mass and of its Kronecker inverse."""

from benchmark_utils import spline_derham
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "mass-inverse"
    parameters = {"max_dofs": [4000]}

    def set_objective(self, layout, p, n_fine, grading, kind, tau=1.0):
        self.case = (layout, kind, p, n_fine, grading)
        self.tau = tau

    def skip(self, layout, p, n_fine, grading, kind, tau=1.0):
        dofs = spline_derham.estimated_dofs(layout, p, n_fine)
        if dofs > self.max_dofs:
            return True, f"dense spectrum too large ({dofs} DOFs > {self.max_dofs})"
        return False, None

    def run(self, _stop_val=None):
        self.result = spline_derham.kappa_row(*self.case)

    def get_result(self):
        return self.result
