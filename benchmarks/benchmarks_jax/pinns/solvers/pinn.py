import numpy as np
from benchopt import BaseSolver
from benchopt.stopping_criterion import NoCriterion

import scimba
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector


class Solver(BaseSolver):
    name = "PINN"
    parameters = {
        "optimizer": ["ENG", "Adam"],
    }
    stopping_criterion = NoCriterion()

    def set_objective(self, model, space, sampler, args_for_init={}, args_for_run={}):
        self.model, self.space, self.sampler = model, space, sampler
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
        # original init below), so the optimizer must be rebuilt too: reusing
        # the previous call's Projector would carry its optimizer state
        # (Adam momentum, BFGS Hessian approx...) across independent points
        # of the curve, even though the weights themselves are reset.
        pinn = Projector(
            self.model,
            self.space,
            self.sampler,
            optimizer=self.optimizer,
            **self.args_for_init,
        )
        key, self.pinn = pinn.project(key, self.space, stop_val, **self.args_for_run)

    def get_result(self):
        key = scimba.random.key(0)

        n = self.args_for_run.get("n_colloc", 1000)
        n_bc = self.args_for_run.get("n_bc_colloc", 1000)
        n_ic = self.args_for_run.get("n_ic_colloc", 1000)
        n_dl = self.args_for_run.get("n_dl_colloc", 1000)
        key, sample_dict = self.sampler.sample(key, n, n_bc, n_ic, n_dl)
        loss = self.pinn.evaluate_loss(self.pinn.space, sample_dict)
        return dict(loss=np.array(loss))
        # return dict(trained_pinn=self.pinn)
