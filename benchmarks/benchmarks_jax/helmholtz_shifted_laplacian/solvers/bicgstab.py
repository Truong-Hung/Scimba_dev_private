"""BiCGSTAB alone: the reference the preconditioner is measured against."""

from benchmark_utils import helmholtz
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "bicgstab"
    parameters = {"max_iter": [300]}

    def set_objective(self, case, n_cells, k, k_inclusion):
        self.case = case
        self.n_cells = n_cells
        self.k = k
        self.k_inclusion = k_inclusion

    def run(self, _stop_val=None):
        self.result = helmholtz.run_row(
            self.case,
            self.n_cells,
            self.k,
            self.k_inclusion,
            self.max_iter,
            preconditioned=False,
        )

    def get_result(self):
        return self.result
