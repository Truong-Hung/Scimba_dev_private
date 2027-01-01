"""The per-patch mass solves of the CONGA Hodge operators (``spline_hodge.py``)."""

from benchmark_utils import spline_derham
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "hodge"
    # the mass weight: 1, or the axisymmetric R (tokamak poloidal plane)
    parameters = {"weight": ["one", "radius"]}

    def set_objective(self, layout, p, n_fine, grading, kind, tau=1.0):
        self.case = (layout, p, n_fine, grading)
        self.kind = kind

    def skip(self, layout, p, n_fine, grading, kind, tau=1.0):
        if kind != "hcurl" or tau != 1.0:
            return True, "one row per layout (all members at once, no tau)"
        return False, None

    def run(self, _stop_val=None):
        self.result = spline_derham.hodge_row(*self.case, self.weight)

    def get_result(self):
        return self.result
