from benchmark_utils import final_errors, nt_of_level
from benchopt import BaseSolver
from benchopt.stopping_criterion import NoCriterion

import scimba
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_pinns import (
    DiscretePINN,
)

# every scheme offered by at least one dataset; a dataset that does not offer
# a scheme makes benchopt skip the pair (see `skip`)
ALL_SCHEMES = [
    "imex_euler",
    "midpoint",
    "ars222",
    "explicit_euler",
    "rk2",
    "ssprk3",
    "rk4",
    "rk4_38",
    "implicit_euler",
    "crank_nicolson",
    "qin_zhang",
    "pareschi_russo",
    "crouzeix",
    "dirk_3_4",
    "dirk_4_5",
]


class Solver(BaseSolver):
    name = "discrete_pinn"
    parameters = {"scheme": ALL_SCHEMES}
    stopping_criterion = NoCriterion()

    def skip(self, discrete_pinn, **kwargs):
        if discrete_pinn is None:
            return True, "dataset not configured for discrete PINNs"
        if self.scheme not in discrete_pinn:
            return True, f"scheme {self.scheme} not offered by this dataset"
        return False, None

    def set_objective(
        self,
        dom_x,
        dom_t,
        sampler,
        space,
        f_init,
        exact_sol,
        n_epochs_init,
        args_for_init,
        args_for_run,
        discrete_pinn,
        **kwargs,
    ):
        self.dom_x, self.dom_t = dom_x, dom_t
        self.sampler, self.space = sampler, space
        self.f_init, self.exact_sol = f_init, exact_sol
        self.n_epochs_init = n_epochs_init
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run
        self.config = discrete_pinn[self.scheme]
        # a scheme's configuration can bring its own (e.g. periodic) network
        self.space = self.config.get("space", space)

    # stop_val is the refinement level in time: 0, 1, 2, ...
    def get_next(self, stop_val):
        return stop_val + 1

    def run(self, stop_val, **kwargs):
        seed = self.get_seed(
            use_objective=False,
            use_dataset=False,
            use_solver=False,
            use_repetition=True,
        )
        key = scimba.random.key(seed)


        self.nt = nt_of_level(self.config["nt_list"], stop_val)

        discrete_pinn = DiscretePINN(
            self.dom_x,
            self.dom_t,
            self.sampler,
            sum(self.space.size_models),
            self.nt,
            self.config["tableau"],
            self.config["explicit_pde"],
            self.config["implicit_pde"],
        )

        # the initial condition is fitted again at every point, from the
        # dataset's untrained space: for a fixed seed it is the same fit every
        # time, but its cost belongs to the measured time
        key, discrete_pinn = discrete_pinn.initialize(
            key,
            self.space,
            self.f_init,
            self.n_epochs_init,
            **self.args_for_run,
            **self.args_for_init.get("initial_condition", {}),
        )
        _, discrete_pinn = discrete_pinn.solve(
            key,
            discrete_pinn.space,
            self.config["n_epochs"],
            **self.args_for_run,
            **self.args_for_init.get("time_steps", {}),
        )
        # JAX dispatches asynchronously: wait for the result inside the timed run
        self.result_space = scimba.block_until_ready(discrete_pinn.space)

    # outside the timed run
    def get_result(self):
        errors = final_errors(
            self.result_space, self.sampler, self.exact_sol, self.dom_t[1]
        )
        return dict(**errors, nt=self.nt)
