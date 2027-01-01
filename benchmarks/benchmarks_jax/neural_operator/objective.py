import numpy as np
from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "neural_operator_benchmarks"
    sampling_strategy = "iteration"

    def set_data(
        self, model, space, sampler, custom_weights, args_for_init, args_for_run
    ):
        self.model, self.space, self.sampler = model, space, sampler
        self.custom_weights = custom_weights
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run

    def get_objective(self):
        return dict(
            model=self.model,
            space=self.space,
            sampler=self.sampler,
            custom_weights=self.custom_weights,
            args_for_init=self.args_for_init,
            args_for_run=self.args_for_run,
        )

    def evaluate_result(self, loss: np.ndarray):
        return dict(value=loss)

    def get_one_result(self):
        return dict(loss=1.0)
