"""Kernel collocation on a network basis, fixed at random or trained.

``basis``: ``DeepBasis`` (an MLP with ``n_basis`` outputs), ``RandomFeatures``
or ``RandomFeaturePOU``. ``mode``: ``fixed`` (one collocation solve on the
random basis) or ``trained`` (the basis trained through the solve).
"""

from benchmark_utils import learned_basis
from benchopt import BaseSolver


class Solver(BaseSolver):
    """Which basis, and whether it is trained."""

    name = "learned-kernel"
    parameters = {
        "basis": list(learned_basis.FAMILIES),
        "mode": list(learned_basis.MODES),
    }

    def skip(self, study):
        """Skip the families a study did not have."""
        reason = learned_basis.skip_reason(study, self.basis)
        return (reason is not None), reason

    def set_objective(self, study):
        """Keep the study."""
        self.study = study

    def run(self, _stop_val=None):
        """Build, solve or train, and measure one row."""
        self.result = learned_basis.run_row(self.study, self.basis, self.mode)

    def get_result(self):
        """The row."""
        return self.result
