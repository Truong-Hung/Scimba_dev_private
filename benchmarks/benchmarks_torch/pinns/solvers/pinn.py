import copy

import numpy as np
import torch
from benchopt import BaseSolver
from benchopt.stopping_criterion import NoCriterion

from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
    PinnsElliptic,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData


class Solver(BaseSolver):
    name = "PINN"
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
    # class-level cache of captured init state_dicts, keyed by id(space): a
    # single global flag would capture once for the whole process, so a
    # sweep testing several dataset variants against the same solver (e.g.
    # run_laplacian_2d_hs, several hidden_layer_sizes in one `benchopt run`)
    # would force-load the *first* variant's (wrong-shaped) weights into
    # every later, differently-shaped network.
    _init_state_dicts = {}

    def set_objective(self, pde, space, sampler, args_for_init={}, args_for_run={}):
        self.pde, self.space, self.sampler = pde, space, sampler
        self.args_for_run = args_for_run
        # Snapshot the untrained weights *before any solver has run*:
        # run() reloads them before every stop_val so each curve point is
        # an independent "train N epochs from scratch" measurement, not a
        # continuation of the previous, shorter-budget call.
        # We capture once per dataset (per distinct `space` object); solvers
        # sharing that same dataset object all reuse this same snapshot, so
        # they are independent of the weights left behind by earlier solvers.
        space_key = id(space)
        if space_key not in type(self)._init_state_dicts:
            type(self)._init_state_dicts[space_key] = copy.deepcopy(
                self.space.network.state_dict()
            )
        self._init_state_dict = type(self)._init_state_dicts[space_key]
        self.args_for_init = (
            args_for_init[self.optimizer] if self.optimizer in args_for_init else {}
        )
        if "all" in args_for_init:
            self.args_for_init.update(args_for_init["all"])

        # Extract common parameters from args_for_run
        # bc_type = args_for_run.get("bc_type", "weak")
        # bc_weight = args_for_run.get("bc_weight", None)
        # bc_weights = args_for_run.get("bc_weights", None)
        # one_loss_by_equation = args_for_run.get("one_loss_by_equation", False)

        # Build kwargs for PinnsElliptic
        # self.pinn_kwargs = {
        #     "bc_type": bc_type,
        # }

        # if bc_weight is not None:
        #     self.pinn_kwargs["bc_weight"] = bc_weight
        # if bc_weights is not None:
        #     self.pinn_kwargs["bc_weights"] = bc_weights
        # if one_loss_by_equation:
        #     self.pinn_kwargs["one_loss_by_equation"] = one_loss_by_equation

        # if self.optimizer in s_args_for_init:
        #     self.pinn_kwargs.update(s_args_for_init[self.optimizer])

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

            # print(self.args_for_init)
            self.pinn = NaturalGradientPinnsElliptic(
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

            # For non-NG optimizers, use base PinnsElliptic
            self.pinn = PinnsElliptic(
                self.pde,
                optimizers=opt,
                **self.args_for_init,
            )

        # Run the projector with stop_val epochs
        self.pinn.solve(
            epochs=stop_val,
            n_collocation=self.args_for_run.get("n_colloc", 1000),
            n_bc_collocation=self.args_for_run.get("n_bc_colloc", 1000),
            verbose=False,
            silent=False,
        )

    def get_result(self):
        # Get the current loss from the pinns solver
        # We need to evaluate on fresh samples
        n = self.args_for_run.get("n_colloc", 1000)
        n_bc = self.args_for_run.get("n_bc_colloc", 1000)

        # Assembly the loss
        xmu = self.pinn.sample_all_vars(
            n_collocation=n,
            n_bc_collocation=n_bc,
        )
        left, right = self.pinn.assembly_post_sampling(xmu)
        self.pinn.losses.compute_all_losses(left, right)
        loss = self.pinn.losses.loss

        return dict(loss=loss.detach())
