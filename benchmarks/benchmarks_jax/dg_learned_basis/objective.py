"""A learned DG basis against the classical one at the same number of DOFs.

The ``Dataset`` is the problem, the ``Solver`` how the basis is learned
(patchwise, cellwise, patchwise with a learned mesh mapping); only the five
pairs the former examples trained are run. The value benchopt tracks is the
relative L2 error of the trained scheme; the classical error at equal DOFs,
the gain, the former 1D examples' fine reference, the DOF count, ``n_theta``
against the declared network weights, the training time and the final loss
travel next to it. See ``benchmark_utils/learned_basis.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """Error of the learned basis, and the row's diagnostics."""

    name = "dg_learned_basis"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        """Keep the problem."""
        self.problem = problem

    def get_objective(self):
        """Hand the problem to the solver."""
        return dict(problem=self.problem)

    def evaluate_result(
        self,
        l2,
        l2_classical,
        gain,
        l2_classical_fine,
        n_dofs,
        n_theta,
        n_declared,
        train_time,
        final_loss,
    ):
        """One row: the learned error is the tracked value."""
        return dict(
            value=l2,
            l2_classical=l2_classical,
            gain=gain,
            l2_classical_fine=l2_classical_fine,
            n_dofs=n_dofs,
            n_theta=n_theta,
            n_declared=n_declared,
            train_time=train_time,
            final_loss=final_loss,
        )

    def get_one_result(self):
        """A placeholder row."""
        nan = float("nan")
        return dict(
            l2=1.0,
            l2_classical=nan,
            gain=nan,
            l2_classical_fine=nan,
            n_dofs=0,
            n_theta=0,
            n_declared=0,
            train_time=0.0,
            final_loss=nan,
        )
