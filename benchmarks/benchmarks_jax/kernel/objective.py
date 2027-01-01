from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "kernel_benchmarks"
    # Collocation solves are direct (a single Newton step on a linear
    # problem), so there is no convergence curve to sample.
    sampling_strategy = "run_once"

    def set_data(self, pde, u_exact_fn, bounds, args_for_init, args_for_run):
        self.pde = pde
        self.u_exact_fn = u_exact_fn
        self.bounds = bounds
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run

    def get_objective(self):
        return dict(
            pde=self.pde,
            u_exact_fn=self.u_exact_fn,
            bounds=self.bounds,
            args_for_init=self.args_for_init,
            args_for_run=self.args_for_run,
        )

    def evaluate_result(self, l2, linf):
        # The relative L2 error is the headline figure; the Linf one is kept as
        # a second column, since adding it later would invalidate every run
        # already recorded against this objective.
        return dict(value=l2, linf=linf)

    def get_one_result(self):
        return dict(l2=1.0, linf=1.0)
