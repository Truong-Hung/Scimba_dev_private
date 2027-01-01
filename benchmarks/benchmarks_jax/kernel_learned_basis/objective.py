"""Fixed against trained network bases in kernel collocation.

The value benchopt tracks is the relative L2 error; the absolute RMS error (the
figure the former scripts printed), the basis size, ``n_theta`` against the
declared weights, the time and the best loss travel next to it. See
``benchmark_utils/learned_basis.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """Error of the basis, and the row's diagnostics."""

    name = "kernel_learned_basis"
    sampling_strategy = "run_once"

    def set_data(self, study):
        """Keep the study."""
        self.study = study

    def get_objective(self):
        """Hand the study to the solver."""
        return dict(study=self.study)

    def evaluate_result(self, l2, rms, n_basis, n_theta, n_declared, time, final_loss):
        """One row: the relative L2 error is the tracked value."""
        return dict(
            value=l2,
            rms=rms,
            n_basis=n_basis,
            n_theta=n_theta,
            n_declared=n_declared,
            time=time,
            final_loss=final_loss,
        )

    def get_one_result(self):
        """A placeholder row."""
        return dict(
            l2=1.0,
            rms=float("nan"),
            n_basis=0,
            n_theta=0,
            n_declared=0,
            time=0.0,
            final_loss=float("nan"),
        )
