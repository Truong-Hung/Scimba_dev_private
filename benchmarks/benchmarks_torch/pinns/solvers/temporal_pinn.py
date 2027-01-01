import copy

import torch
from benchopt import BaseSolver
from benchopt.stopping_criterion import NoCriterion

from scimba_torch.numerical_solvers.temporal_pde.pinns import (
    NaturalGradientTemporalPinns,
    TemporalPinns,
)


class Solver(BaseSolver):
    # Distinct from solvers/pinn.py's "PINN": both declare the same
    # "optimizer" parameter values, and benchopt requires unique solver
    # names within a benchmark, PDE-elliptic and PDE-temporal object shapes
    # aren't interchangeable (this one needs pde.space_operator/time_operator
    # /init, not pde.rhs/operator).
    name = "TemporalPINN"
    parameters = {
        "optimizer": [
            "Adam",
            "L-BFGS",
            "SS-BFGS",
            "SS-Broyden",
            "ENG",
            "ANaGRAM",
            "SNG",
            "NNG",
        ],
    }
    stopping_criterion = NoCriterion()
    _captured_init = False  # class-level flag: only first solver captures
    _init_state_dict = None  # class-level store of the captured state

    def set_objective(self, pde, space, sampler, args_for_init={}, args_for_run={}):
        self.pde, self.space, self.sampler = pde, space, sampler
        self.args_for_run = args_for_run
        # Snapshot the untrained weights *before any solver has run*:
        # run() reloads them before every stop_val so each curve point is
        # an independent "train N epochs from scratch" measurement, not a
        # continuation of the previous, shorter-budget call.
        # We capture on the first set_objective call only; subsequent
        # solvers reuse the same initial state so they are independent
        # of the weights left behind by earlier solvers.
        if not type(self)._captured_init:
            type(self)._init_state_dict = copy.deepcopy(self.space.network.state_dict())
            type(self)._captured_init = True
        self.args_for_init = (
            args_for_init[self.optimizer] if self.optimizer in args_for_init else {}
        )
        if "all" in args_for_init:
            self.args_for_init.update(args_for_init["all"])

    def get_next(self, stop_val):
        return stop_val * 2 if stop_val else stop_val + 1

    def run(self, stop_val, **kwargs):
        seed = self.get_seed(
            use_objective=False,
            use_dataset=False,
            use_solver=False,
            use_repetition=True,
        )
        # Set random seed for reproducibility
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Restart from the untrained weights: each stop_val is an
        # independent "train N epochs from scratch" measurement, not a
        # continuation of the previous, shorter-budget call.
        self.space.network.load_state_dict(self._init_state_dict)

        if self.optimizer in ["ENG", "ANaGRAM", "SNG", "NNG"]:
            self.args_for_init["ng_algo"] = self.optimizer

            self.pinn = NaturalGradientTemporalPinns(
                self.pde,
                **self.args_for_init,
            )
        else:
            # Set optimizer based on choice
            if self.optimizer == "Adam":
                opt = {
                    "name": "adam",
                    "optimizer_args": {"lr": 1e-3},
                }
            elif self.optimizer == "L-BFGS":
                opt = {
                    "name": "lbfgs",
                    "optimizer_args": {"lr": 1.0, "max_iter": 10},
                }
            elif self.optimizer == "SS-BFGS":
                opt = {
                    "name": "ssbfgs",
                    "optimizer_args": {},
                }
            elif self.optimizer == "SS-Broyden":
                opt = {
                    "name": "ssbroyden",
                    "optimizer_args": {},
                }
            else:
                raise ValueError("optimizer %s in unknown" % self.optimizer)

            # For non-NG optimizers, use base TemporalPinns
            self.pinn = TemporalPinns(
                self.pde,
                optimizers=opt,
                **self.args_for_init,
            )

        # Run the projector with stop_val epochs
        self.pinn.solve(
            epochs=stop_val,
            n_collocation=self.args_for_run.get("n_colloc", 1000),
            n_bc_collocation=self.args_for_run.get("n_bc_colloc", 1000),
            n_ic_collocation=self.args_for_run.get("n_ic_colloc", 1000),
            verbose=False,
            silent=False,
        )

    def get_result(self):
        # Get the current loss from the pinns solver
        # We need to evaluate on fresh samples
        n = self.args_for_run.get("n_colloc", 1000)
        n_bc = self.args_for_run.get("n_bc_colloc", 1000)
        n_ic = self.args_for_run.get("n_ic_colloc", 1000)

        # Assembly the loss
        txmu = self.pinn.sample_all_vars(
            n_collocation=n,
            n_bc_collocation=n_bc,
            n_ic_collocation=n_ic,
        )
        left, right = self.pinn.assembly_post_sampling(txmu)
        self.pinn.losses.compute_all_losses(left, right)
        loss = self.pinn.losses.loss

        return dict(loss=loss.detach())
