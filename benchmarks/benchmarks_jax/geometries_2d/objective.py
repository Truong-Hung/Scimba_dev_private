"""What a geometry costs, and what a preconditioner buys back: the objective.

A Laplacian with a manufactured solution on seven geometries (a square, a
mapped disk, an unstructured disk, four 5-patch disks) at two sizes -- the
``Dataset`` -- solved by CG-FEM or DG-SIPG on Lagrange or B-spline bases,
under six preconditioners including multigrid -- the ``Solver``. The value
benchopt tracks is the relative L2 error; the times a row is really about
(setup, compilation, solve, Krylov iterations) travel next to it. See
``benchmark_utils/geometries.py`` for what every row measures and why.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "geometries_2d"
    sampling_strategy = "run_once"

    def set_data(self, case, build, target_dofs):
        self.case = case
        self.build = build
        self.target_dofs = target_dofs

    def get_objective(self):
        return dict(case=self.case, build=self.build, target_dofs=self.target_dofs)

    def evaluate_result(
        self, l2, n_dofs, n_levels, n_iter, residual, capped, setup, compile, solve
    ):
        # The value benchopt plots is the error; the columns a row is judged on
        # (iterations flat in h for a multigrid, solve growing like the DOFs)
        # are returned alongside so that the report can read them.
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
