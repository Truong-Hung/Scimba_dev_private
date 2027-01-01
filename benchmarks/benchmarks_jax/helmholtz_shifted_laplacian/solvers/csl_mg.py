"""BiCGSTAB preconditioned by one V-cycle on the complex shifted Laplacian.

``eps = eps_coeff * k(x)``; ``n_sources > 1`` solves that many point sources
at once under ``scimba.vmap``, the preconditioner built once for the batch.
"""

from benchmark_utils import helmholtz
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "csl-mg"
    parameters = {
        "eps_coeff": [2.0],
        "n_levels": [2],
        "omega": [0.5],
        "n_sources": [1, 4],
        "max_iter": [300],
    }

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
            preconditioned=True,
            eps_coeff=self.eps_coeff,
            n_levels=self.n_levels,
            omega=self.omega,
            n_sources=self.n_sources,
        )

    def get_result(self):
        return self.result
