"""DG for hyperbolic problems: transport, Burgers, Sod; degree, flux, limiter.

The ``Dataset`` is the problem (and its initial condition or mesh); the
``Solver`` is the degree, the face flux, the tableau and the artificial
viscosity. The value benchopt tracks is the L1 error against the exact
solution (the density for Sod); the relative L2 error, the Sod velocity and
pressure L1 errors, the mesh, the step count, whether the run stayed finite
and the time loop's two wall times (with and without compilation) travel
next to it. See
``benchmark_utils/hyperbolic.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """L1 error at the final time, with the row's diagnostics."""

    name = "dg_hyperbolic"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        """Keep the problem."""
        self.problem = problem

    def get_objective(self):
        """Hand the problem to the solver."""
        return dict(problem=self.problem)

    def evaluate_result(
        self,
        l1,
        l2,
        l1_velocity,
        l1_pressure,
        n_cells,
        n_dofs,
        nt,
        stable,
        time_first,
        time_second,
    ):
        """One row: the L1 error is the tracked value."""
        return dict(
            value=l1,
            l2=l2,
            l1_velocity=l1_velocity,
            l1_pressure=l1_pressure,
            n_cells=n_cells,
            n_dofs=n_dofs,
            nt=nt,
            stable=stable,
            time_first=time_first,
            time_second=time_second,
        )

    def get_one_result(self):
        """A placeholder row."""
        return dict(
            l1=1.0,
            l2=1.0,
            l1_velocity=1.0,
            l1_pressure=1.0,
            n_cells=0,
            n_dofs=0,
            nt=0,
            stable=False,
            time_first=0.0,
            time_second=0.0,
        )
