import numpy as np
import torch
from benchopt import BaseObjective

N_COLLOC = 1000
N_BC_COLLOC = 1000


class Objective(BaseObjective):
    name = "pinn_benchmarks"
    sampling_strategy = "iteration"

    def set_data(self, pde, space, sampler, args_for_init, args_for_run):
        self.pde, self.space, self.sampler = pde, space, sampler
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run

    def get_objective(self):
        return dict(
            pde=self.pde,
            space=self.space,
            sampler=self.sampler,
            args_for_init=self.args_for_init,
            args_for_run=self.args_for_run,
        )

    def evaluate_result(self, loss: torch.Tensor):
        return dict(value=loss.cpu().numpy())

    def get_one_result(self):
        return dict(loss=1.0)
