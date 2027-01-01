"""Reduced-order models: accuracy against the rank and the hyper-reduction.

The problems are the datasets (a Q1 diffusion-reaction, a DG
advection-diffusion, a nonlinear Q1 diffusion), the reduced models the
solvers. The value benchopt tracks is the largest relative error of the
reduced solution against the full-order one on held-out parameters; the
error of the projection of the full solution on the basis (the best the
basis can do), or the distance to the unreduced Galerkin ROM for the
hyper-reductions, the number of offline seconds and of online seconds travel
next to it. Moved out of ``tests/test_jax/rom`` (2026-11-14): the tests keep
the two ends of each range.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "rom_convergence"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        self.problem = problem

    def get_objective(self):
        return dict(problem=self.problem)

    def evaluate_result(self, error, reference, offline, online):
        return dict(
            value=error,
            reference=reference,
            time_offline=offline,
            time_online=online,
        )

    def get_one_result(self):
        return dict(error=1.0, reference=1.0, offline=0.0, online=0.0)
