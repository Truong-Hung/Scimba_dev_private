"""1D DG convection-diffusion: face terms, regimes, bases, rate and cost.

The value benchopt tracks is the relative L2 error at the row's mesh; the
observed order (against the mesh half as fine), the overshoot (zero iff the
solution is monotone), the DOF count, the Krylov count, whether the solve
converged and the two solve times travel next to it. See
``benchmark_utils/convection_diffusion.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """Relative L2 error at the row's mesh, with the row's diagnostics."""

    name = "dg_convection_diffusion"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        """Keep the regime."""
        self.problem = problem

    def get_objective(self):
        """Hand the regime to the solver."""
        return dict(problem=self.problem)

    def evaluate_result(
        self, l2, rate, overshoot, n_cells, n_dofs, n_linear, converged, first, second
    ):
        """One row: the error is the tracked value."""
        return dict(
            value=l2,
            rate=rate,
            overshoot=overshoot,
            n_cells=n_cells,
            n_dofs=n_dofs,
            n_linear=n_linear,
            converged=converged,
            time_first_solve=first,
            time_second_solve=second,
        )

    def get_one_result(self):
        """A placeholder row."""
        return dict(
            l2=1.0,
            rate=0.0,
            overshoot=0.0,
            n_cells=0,
            n_dofs=0,
            n_linear=0,
            converged=False,
            first=0.0,
            second=0.0,
        )
