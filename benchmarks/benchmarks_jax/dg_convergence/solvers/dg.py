"""DG-SIPG in a broken Q_p space, Lagrange or Taylor local basis.

Same space in two bases, so the same order p+1 and the same solution to
round-off; what the rows compare is the cost. ``flux`` picks the interior
penalty: ``sipg`` (symmetric, local h), ``nipg``, ``bz`` (Babuska-Zlamal).
"""

from benchmark_utils import dg
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "DG"
    parameters = {
        "basis": ["lagrange", "taylor"],
        "order": [1, 2, 3],
        "flux": ["sipg", "nipg", "bz"],
        "refinement": [0, 1, 2],
    }

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = dg.refinement_study(
            self.problem, self.refinement, self.basis, self.order, self.flux
        )

    def get_result(self):
        return self.result
