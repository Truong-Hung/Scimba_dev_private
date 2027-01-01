"""Newton-Krylov (FGMRES) with a block-Schur preconditioner rebuilt at every iterate."""

from benchmark_utils import navier_stokes
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "block-schur"
    parameters = {
        "schur": ["mass", "pcd", "lsc"],
        "smoother": ["schwarz", "jacobi"],
        "sweep": ["triangular", "lu"],
    }

    def set_objective(self, case, n_cells, re):
        self.case = case
        self.n_cells = n_cells
        self.re = re

    def run(self, _stop_val=None):
        self.result = navier_stokes.run_row(
            self.case, self.n_cells, self.re, self.schur, self.smoother, self.sweep
        )

    def get_result(self):
        return self.result
