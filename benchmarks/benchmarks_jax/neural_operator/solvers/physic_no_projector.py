import numpy as np
from benchopt import BaseSolver
from benchopt.stopping_criterion import NoCriterion

import scimba
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
)


class Solver(BaseSolver):
    name = "PhysicNOProjector"
    parameters = {
        "optimizer": ["Adam", "SS-BFGS"],
    }
    stopping_criterion = NoCriterion()

    def set_objective(
        self, model, space, sampler, custom_weights, args_for_init, args_for_run
    ):
        self.model, self.space, self.sampler = model, space, sampler
        self.custom_weights = custom_weights
        self.args_for_run = args_for_run
        self.args_for_init = (
            args_for_init[self.optimizer] if self.optimizer in args_for_init else {}
        )

    def get_next(self, stop_val):
        return stop_val * 2 if stop_val else stop_val + 1

    def run(self, stop_val, **kwargs):
        seed = self.get_seed(
            use_objective=False,
            use_dataset=False,
            use_solver=False,
            use_repetition=True,
        )
        key = scimba.random.key(seed)

        # Each stop_val retrains from scratch (space is reset to the
        # original init below), so the projector must be rebuilt too
        projector = ContinuousBatchedProjector(
            self.model,
            self.space,
            self.sampler,
            weights=self.custom_weights,
            optimizer=self.optimizer,
            **self.args_for_init,
        )
        key, self.projector = projector.project(
            key, self.space, stop_val, **self.args_for_run
        )

    def get_result(self):
        key = scimba.random.key(0)

        n = self.args_for_run.get("n_colloc", 1000)
        n_bc = self.args_for_run.get("n_bc_colloc", 1)
        key, sample_dict = self.sampler.sample(key, n, n_bc)
        batched_pdes = self.projector.model_sampler.batched_models
        loss = self.projector.evaluate_loss(
            self.projector.space, batched_pdes, sample_dict
        )
        return dict(loss=np.array(loss))
