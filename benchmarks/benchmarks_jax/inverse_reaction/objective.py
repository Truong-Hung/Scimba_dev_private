"""Recovering a reaction coefficient on the disk through four discretisations.

The ``Dataset`` is the inverse problem (the observations of ``u``), the
``Solver`` the discretisation the forward solve is differentiated through. The
value benchopt tracks is the relative error on the recovered ``c``; its
initial value, the best constant's, the data loss, ``n_theta`` against the
declared network weights, the forward error with the true ``c``, the DOF count
and the training time travel next to it. See
``benchmark_utils/inverse_reaction.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """Error on the recovered coefficient, and the row's diagnostics."""

    name = "inverse_reaction"
    sampling_strategy = "run_once"

    def set_data(self, problem):
        """Keep the problem."""
        self.problem = problem

    def get_objective(self):
        """Hand the problem to the solver."""
        return dict(problem=self.problem)

    def evaluate_result(
        self,
        error_c,
        error_c_initial,
        best_constant_error,
        data_loss,
        initial_loss,
        n_theta,
        n_declared,
        forward_error,
        n_dofs,
        train_time,
    ):
        """One row: the error on ``c`` is the tracked value."""
        return dict(
            value=error_c,
            error_c_initial=error_c_initial,
            best_constant_error=best_constant_error,
            data_loss=data_loss,
            initial_loss=initial_loss,
            n_theta=n_theta,
            n_declared=n_declared,
            forward_error=forward_error,
            n_dofs=n_dofs,
            train_time=train_time,
        )

    def get_one_result(self):
        """A placeholder row."""
        nan = float("nan")
        return dict(
            error_c=1.0,
            error_c_initial=nan,
            best_constant_error=nan,
            data_loss=nan,
            initial_loss=nan,
            n_theta=0,
            n_declared=0,
            forward_error=nan,
            n_dofs=0,
            train_time=0.0,
        )
