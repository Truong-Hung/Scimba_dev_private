"""SIPG DG on a basis enriched by a network, trained through the DG solve.

``basis``: ``patchwise`` (one network shared by every cell), ``cellwise`` (one
network per cell) or ``patchwise_mapping`` (one shared network and a learned
mesh mapping). Each row trains once with ``Projector`` (ENG) and the former
example's constants; the pairs no former example trained are skipped.
"""

from benchmark_utils import learned_basis
from benchopt import BaseSolver


class Solver(BaseSolver):
    """How the basis is learned."""

    name = "learned-DG"
    parameters = {"basis": list(learned_basis.BASES)}

    def skip(self, problem):
        """Skip the pairs that are not one of the five recorded trainings."""
        reason = learned_basis.skip_reason(problem, self.basis)
        return (reason is not None), reason

    def set_objective(self, problem):
        """Keep the problem."""
        self.problem = problem

    def run(self, _stop_val=None):
        """Build, train and measure one row."""
        self.result = learned_basis.run_row(self.problem, self.basis)

    def get_result(self):
        """The row."""
        return self.result
