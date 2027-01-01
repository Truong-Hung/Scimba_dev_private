"""FAS, the nonlinear multigrid, with the relinearised smoother and the nested start."""

from benchmark_utils import nonlinear
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "fas"
    parameters = {
        "space": list(nonlinear.SPACES),
        "order": [2],
        "n_cells": [16, 32],
        "n_levels": [3],
    }

    def skip(self, lam, tol):
        # The nonlinear multigrid is a CG-FEM row: on a broken space it stalls
        # (Lagrange, 30 cycles at 1.5e-2) or gives NaN in one cycle (Taylor),
        # with the point Jacobi and the cell-block smoother alike -- an open
        # problem, not a setting. Measured on the short target.
        if self.space.startswith("dg"):
            return True, "FAS is not run on the DG spaces (does not converge)"
        return False, None

    def set_objective(self, lam, tol):
        self.lam = lam
        self.tol = tol

    def run(self, _stop_val=None):
        self.result = nonlinear.run_strategy(
            "fas",
            self.space,
            self.order,
            self.n_cells,
            self.lam,
            self.n_levels,
            self.tol,
        )

    def get_result(self):
        return self.result
