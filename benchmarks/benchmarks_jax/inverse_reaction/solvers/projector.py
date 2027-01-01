"""Learn ``c_theta`` through a differentiable forward solve, with ``Projector`` (ENG).

``discretisation``: ``dg_unstructured`` (one curved O-grid mesh, SIPG),
``fem_unstructured`` (the same mesh, continuous), ``dg_block`` (five patches,
SIPG across the interfaces), ``fem_block`` (five patches, Nitsche). ``n_epochs``
is the former example's 100; ``make run_test`` lowers it.
"""

from benchmark_utils import inverse_reaction
from benchopt import BaseSolver


class Solver(BaseSolver):
    """The discretisation the gradient goes through."""

    name = "inverse-ENG"
    parameters = {
        "discretisation": list(inverse_reaction.DISCRETISATIONS),
        "n_epochs": [inverse_reaction.N_EPOCHS],
    }

    def skip(self, problem):
        """Every discretisation is a recorded row: nothing is skipped."""
        return False, None

    def set_objective(self, problem):
        """Keep the problem."""
        self.problem = problem

    def run(self, _stop_val=None):
        """Forward check, then train and measure one row."""
        self.result = inverse_reaction.run_row(
            self.problem, self.discretisation, self.n_epochs
        )

    def get_result(self):
        """The row."""
        return self.result
