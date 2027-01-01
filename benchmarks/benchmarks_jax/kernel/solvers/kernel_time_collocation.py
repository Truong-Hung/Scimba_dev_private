from benchopt import BaseSolver
from benchopt.stopping_criterion import StoppingCriterion

import scimba
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.time_discrete_collocation_scheme import (  # noqa: E501
    TimeDiscreteCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
)

TABLEAUX = {
    "explicit_Euler": build_explicit_euler_tableau,
    "implicit_Euler": build_implicit_euler_tableau,
    "Pareschi_Russo": build_pareschi_russo_tableau,
}


class SweepCriterion(StoppingCriterion):
    """Evaluate the solver exactly at the values of ``solver.sweep``, then stop.

    The sweeps are those of the examples, chosen there to stay in a
    well-conditioned (and, for explicit Euler, stable) range: benchopt's
    geometric default, starting from 0, would leave it.
    """

    def init_stop_val(self):
        self.progress("initialization")
        return self.solver.sweep[0]

    def check_convergence(self, objective_list):
        sweep = self.solver.sweep
        n_done = sum(1 for v in sweep if v <= objective_list[-1]["stop_val"])
        return n_done >= len(sweep), n_done / len(sweep)


class Solver(BaseSolver):
    name = "KernelTimeCollocation"
    # Which convergence is swept is the dataset's choice, so that each plot
    # compares the schemes on a single kind of sweep.
    parameters = {"scheme": list(TABLEAUX)}
    # Overrides the objective's run_once: here a run is a whole sweep.
    sampling_strategy = "iteration"
    stopping_criterion = SweepCriterion(strategy="iteration")

    def skip(self, pde, u_exact_fn, bounds, args_for_init, args_for_run):
        if "sweeps" not in args_for_init:
            return True, "not a time-dependent dataset"
        return False, None

    def set_objective(self, pde, u_exact_fn, bounds, args_for_init, args_for_run):
        self.spatial_residual_factory = pde
        self.u_exact_fn = u_exact_fn
        self.bounds = bounds
        self.domain = args_for_init["domain"]
        self.u0 = args_for_init["u0"]
        self.dirichlet_factory = args_for_init["dirichlet_factory"]
        self.t_final = args_for_init["t_final"]
        self.n_eval = args_for_init["n_eval"]

        # "time": the iteration is the number of time steps nt, on a fixed grid.
        # "space": the iteration is n_points_per_dim, for a fixed nt.
        self.convergence = args_for_init["convergence"]
        config = args_for_init["sweeps"][self.scheme]
        self.sigma_factor = config["sigma_factor"]
        if self.convergence == "time":
            self.sweep = list(config["nt"])
            self.fixed = config["n_points_per_dim"]
        else:
            self.sweep = list(config["n_points_per_dim"])
            self.fixed = config["nt"]

    def get_next(self, stop_val):
        # Next sweep value; past the end (never reached, SweepCriterion stops
        # first) fall back to benchopt's minimal increment.
        return next((v for v in self.sweep if v > stop_val), stop_val + 1)

    def _grid(self, n_per_dim):
        """Tensor grid over ``bounds`` (boundary included), as in the examples."""
        axes = [scimba.xp.linspace(lo, hi, n_per_dim) for lo, hi in self.bounds]
        mesh = scimba.xp.meshgrid(*axes, indexing="ij")
        points = scimba.xp.stack([m.ravel() for m in mesh], axis=-1)
        return axes, points

    def _build_scheme(self, n_points_per_dim, dt):
        lo, hi = self.bounds[0]
        sigma = self.sigma_factor * (hi - lo) / (n_points_per_dim - 1)
        _, centers = self._grid(n_points_per_dim)
        on_boundary = scimba.xp.zeros(centers.shape[0], dtype=bool)
        for d, (lo_d, hi_d) in enumerate(self.bounds):
            on_boundary |= (centers[:, d] == lo_d) | (centers[:, d] == hi_d)

        basis = KernelBasis(
            dim=len(self.bounds),
            output_dim=1,
            kernel_function=GaussianKernel(sigma=sigma),
            centers=centers,
            basis_type="scalar",
        )
        variables = CollocationVariables(basis=basis, nb_variables=1)
        return TimeDiscreteCollocationScheme(
            spatial_residual_factory=self.spatial_residual_factory,
            variables=variables,
            collocation_points=centers,
            bc_collocation_points=centers[on_boundary],
            main_domain=self.domain,
            butcher_tableau=TABLEAUX[self.scheme](),
            dt=dt,
            dirichlet_factory=self.dirichlet_factory,
        )

    def run(self, stop_val):
        if self.convergence == "time":
            n_points_per_dim, nt = self.fixed, stop_val
        else:
            n_points_per_dim, nt = stop_val, self.fixed
        # As in the stationary solver, the scheme is built inside the timed
        # region; each nt / grid size is a new compilation, timed as well.
        scheme = self._build_scheme(n_points_per_dim, self.t_final / nt)
        dofsl_init = scheme.initialize(self.u0)
        dofsl_final, _ = scheme.solve(dofsl_init, t0=0.0, nt=nt)
        scimba.block_until_ready(dofsl_final)
        scheme.variables.dofsl = dofsl_final
        self.variables = scheme.variables

    def get_result(self):
        # Relative errors at t_final on a tensor evaluation grid, the L2 one
        # by trapezoidal quadrature (the examples' relative_l2_vs_exact).
        axes, xy_eval = self._grid(self.n_eval)
        shape = (self.n_eval,) * len(self.bounds)
        u_h = scimba.vmap(self.variables.evaluate)(xy_eval).reshape(shape)
        u_ex = scimba.vmap(lambda x: self.u_exact_fn(self.t_final, x))(xy_eval)
        u_ex = u_ex.reshape(shape)

        def integral(values):
            for xs in reversed(axes):
                values = scimba.xp.trapezoid(values, xs, axis=-1)
            return values

        err = u_h - u_ex
        l2 = float(scimba.xp.sqrt(integral(err**2) / integral(u_ex**2)))
        linf = float(
            scimba.xp.max(scimba.xp.abs(err)) / scimba.xp.max(scimba.xp.abs(u_ex))
        )
        return dict(l2=l2, linf=linf)
