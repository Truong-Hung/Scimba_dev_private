"""The FEniCS 2D hyper-elasticity case: four discretisations, one solver stack.

The value benchopt tracks is the vertical displacement of the top centre
``(2.5, 5)`` at the last load ``t = 3.5e5`` (mm), read off the moved mesh;
the same at ``t = 1e5``, the deformed area, the Newton and FGMRES counts, the
times and the compiled solve programs travel next to it. The block size is
the dataset, the discretisation the solver (see
``benchmark_utils/hyperelastic.py``).
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "hyperelasticity"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        self.problem = problem

    def get_objective(self):
        return dict(problem=self.problem)

    def evaluate_result(self, u_top_mm, **result):
        return dict(value=u_top_mm, **result)

    def get_one_result(self):
        return dict(
            u_top_first_mm=0.0,
            u_top_mm=0.0,
            area=0.0,
            n_dofs=0,
            n_levels=0,
            newton_first=0,
            krylov_first=0,
            newton_steps=0,
            krylov_steps=0,
            setup_time=0.0,
            first_time=0.0,
            steps_time=0.0,
            compiles_first=0,
            compiles_steps=0,
        )
