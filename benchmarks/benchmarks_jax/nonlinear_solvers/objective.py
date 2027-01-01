"""Five nonlinear strategies on a quasi-linear elliptic problem: residual and time.

The value benchopt tracks is the final nonlinear residual ``||F(u)||``
recomputed outside the solver; the outer count (Newton steps or FAS cycles,
which are not the same thing), the inner Krylov count and the DOF count
travel next to it. benchopt's own time of the run -- setup, compilation and
solve, from nothing -- is the one column where the strategies compare.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "nonlinear_solvers"
    sampling_strategy = "run_once"

    def set_data(self, lam, tol):
        self.lam = lam
        self.tol = tol

    def get_objective(self):
        return dict(lam=self.lam, tol=self.tol)

    def evaluate_result(self, residual, n_outer, n_inner, n_dofs):
        return dict(value=residual, n_outer=n_outer, n_inner=n_inner, n_dofs=n_dofs)

    def get_one_result(self):
        return dict(residual=1.0, n_outer=0, n_inner=0, n_dofs=0)
