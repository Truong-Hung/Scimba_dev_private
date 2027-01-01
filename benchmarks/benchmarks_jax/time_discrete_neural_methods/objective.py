from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "time_discrete_neural_methods_benchmarks"
    sampling_strategy = "iteration"

    # As in the pinns benchmarks, `args_for_init` configures the Projector's
    # constructor (optimiser settings) and `args_for_run` the training calls
    # (collocation points). Here `args_for_init` holds up to two such sets, one
    # for the fit of the initial condition ("initial_condition") and one for
    # the time steps ("time_steps"); `args_for_run` is shared by both.
    # `discrete_pinn` holds the dataset's configuration for the solver of the
    # same name; a dataset gives only the ones it supports, and each solver
    # skips the datasets without its own.
    def set_data(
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
        discrete_pinn=None,
    ):
        self.dom_x, self.dom_t = dom_x, dom_t
        self.sampler, self.space = sampler, space
        self.f_init, self.exact_sol = f_init, exact_sol
        self.n_epochs_init = n_epochs_init
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run
        self.discrete_pinn = discrete_pinn

    def get_objective(self):
        return dict(
            dom_x=self.dom_x,
            dom_t=self.dom_t,
            sampler=self.sampler,
            space=self.space,
            f_init=self.f_init,
            exact_sol=self.exact_sol,
            n_epochs_init=self.n_epochs_init,
            args_for_init=self.args_for_init,
            args_for_run=self.args_for_run,
            discrete_pinn=self.discrete_pinn,
        )

    # the errors are computed by the solvers' get_result, see
    # benchmark_utils.final_errors for why
    def evaluate_result(self, l2, l1, linf, nt):
        return dict(value=l2, l1=l1, linf=linf, nt=nt)

    def get_one_result(self):
        return dict(l2=1.0, l1=1.0, linf=1.0, nt=1)
