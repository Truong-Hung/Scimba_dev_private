"""Q1 on the all-hexahedral mesh, periodic fluctuation, batched CG (mg or cg)."""

from benchmark_utils import octet
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "Lagrange"
    # mg: two-level multigrid (P1 on the split tetrahedra); cg: Jacobi
    parameters = {"solver": ["mg", "cg"]}

    def set_objective(self, problem):
        self.problem = problem

    def run(self, _stop_val=None):
        self.result = octet.study(
            self.problem["strut_radius"],
            self.problem["face_strut_radius"],
            self.problem["mesh_size"],
            self.solver,
        )

    def get_result(self):
        return self.result
