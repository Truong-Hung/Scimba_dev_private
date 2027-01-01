"""Newton-Krylov with a linear multigrid relinearised every `every` steps."""

from benchmark_utils import nonlinear
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "newton-mg"
    parameters = {
        "space": list(nonlinear.SPACES),
        "order": [2],
        "n_cells": [16, 32],
        "n_levels": [3],
        "every": [1, 2, 4],
        "smoother": ["jacobi", "schwarz"],
    }

    def skip(self, lam, tol):
        # Measured: the damped point Jacobi diverges on DG-Taylor (||F|| 2e20
        # after 30 steps); the Schwarz rows are the DG ones.
        if self.smoother == "jacobi" and self.space.startswith("dg"):
            return True, "point Jacobi diverges on the DG spaces; use schwarz"
        return False, None

    def set_objective(self, lam, tol):
        self.lam = lam
        self.tol = tol

    def run(self, _stop_val=None):
        self.result = nonlinear.run_strategy(
            "newton-mg",
            self.space,
            self.order,
            self.n_cells,
            self.lam,
            self.n_levels,
            self.tol,
            every=self.every,
            smoother=self.smoother,
        )

    def get_result(self):
        return self.result
