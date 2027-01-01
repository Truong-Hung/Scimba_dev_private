"""Newton-Krylov (FGMRES) with a multigrid per Newton Jacobian, per discretisation."""

from benchmark_utils import hyperelastic
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "NewtonMG"
    parameters = {"discretisation": list(hyperelastic.DISCRETISATIONS)}

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        result = hyperelastic.study(
            self.discretisation, self.problem["n_cells"], self.problem["n_steps"]
        )
        self.result = {
            k: float(v) if hasattr(v, "dtype") else v for k, v in result.items()
        }

    def get_result(self):
        return self.result
