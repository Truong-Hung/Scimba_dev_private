"""What a 3D geometry costs, and what a preconditioner buys back: the objective.

Six meshes of the unit cube (structured, mapped, unstructured turned cells,
tensorised, 8 rotated patches glued weakly, the same glued C0) at a DOF target
-- the ``Dataset`` -- and a space (Lagrange, B-spline, DG, RT, Nedelec, Stokes)
with a preconditioner -- the ``Solver``. The value benchopt tracks is the
relative L2 error; setup, compilation, solve and Krylov iterations travel next
to it. See ``benchmark_utils/geometries3d.py`` for what every row measures.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "geometries_3d"
    sampling_strategy = "run_once"

    def set_data(self, case, kind, target_dofs):
        self.case = case
        self.kind = kind
        self.target_dofs = target_dofs

    def get_objective(self):
        return dict(case=self.case, kind=self.kind, target_dofs=self.target_dofs)

    def evaluate_result(
        self, l2, n_dofs, n_levels, n_iter, residual, capped, setup, compile, solve
    ):
        return dict(
            value=l2,
            n_dofs=n_dofs,
            n_levels=n_levels,
            n_iter=n_iter,
            residual=residual,
            capped=capped,
            setup=setup,
            compile=compile,
            solve=solve,
        )

    def get_one_result(self):
        return dict(
            l2=1.0,
            n_dofs=0,
            n_levels=0,
            n_iter=0,
            residual=1.0,
            capped=False,
            setup=0.0,
            compile=0.0,
            solve=0.0,
        )
