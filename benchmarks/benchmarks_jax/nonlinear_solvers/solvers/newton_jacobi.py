"""Newton-BiCGSTAB preconditioned by the coloured point Jacobi probed at u = 0."""

from benchmark_utils import nonlinear
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "newton-jacobi"
    parameters = {
        "space": list(nonlinear.SPACES),
        "order": [2],
        "n_cells": [16, 32],
        "n_levels": [3],
    }

    def set_objective(self, lam, tol):
        self.lam = lam
        self.tol = tol

    def run(self, _stop_val=None):
        self.result = nonlinear.run_strategy(
            "newton-jacobi",
            self.space,
            self.order,
            self.n_cells,
            self.lam,
            self.n_levels,
            self.tol,
        )

    def get_result(self):
        return self.result
