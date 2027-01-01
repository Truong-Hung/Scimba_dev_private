import numpy as np
from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "fem_benchmarks"
    sampling_strategy = "run_once"

    def set_data(
        self,
        pde,
        u_exact_fn,
        dirichlet_bc,
        physical_dim,
        out_dim,
        mapping_id,
        args_for_init,
        args_for_run,
    ):
        self.pde = pde
        self.u_exact_fn = u_exact_fn
        self.dirichlet_bc = dirichlet_bc
        self.physical_dim = physical_dim
        self.out_dim = out_dim
        self.mapping_id = mapping_id
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run

    def get_objective(self):
        return dict(
            pde=self.pde,
            u_exact_fn=self.u_exact_fn,
            dirichlet_bc=self.dirichlet_bc,
            physical_dim=self.physical_dim,
            out_dim=self.out_dim,
            mapping_id=self.mapping_id,
            args_for_init=self.args_for_init,
            args_for_run=self.args_for_run,
        )

    def evaluate_result(self, l2, h1, linf):
        # Return only L2 error
        return dict(value=l2)

    def get_one_result(self):
        return dict(value=1.0)
