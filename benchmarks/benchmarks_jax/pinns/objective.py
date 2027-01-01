# import jax
import numpy as np
from benchopt import BaseObjective

# from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector

N_COLLOC = 1000
N_BC_COLLOC = 1000


class Objective(BaseObjective):
    name = "pinn_benchmarks"
    sampling_strategy = "iteration"

    def set_data(self, model, space, sampler, args_for_init, args_for_run):
        self.model, self.space, self.sampler = model, space, sampler
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run

    def get_objective(self):
        return dict(
            model=self.model,
            space=self.space,
            sampler=self.sampler,
            args_for_init=self.args_for_init,
            args_for_run=self.args_for_run,
        )

    def evaluate_result(self, loss: np.ndarray):
        return dict(value=loss)

    def get_one_result(self):
        return dict(loss=1.0)
