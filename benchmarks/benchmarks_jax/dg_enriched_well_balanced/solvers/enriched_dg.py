"""A DG basis, enriched (or not) by a steady-state prior, and a time integrator.

``category`` is how the prior enters the basis, ``prior_fit`` where it comes
from (the trained PINN, or the exact steady state: the oracle), ``basis`` the
polynomial basis it enriches, ``integrator`` RK4 or DIRK(4,5), ``order`` the
degree. The prior is trained (or loaded from ``__cache__/priors``) in
``set_objective``, outside the timed ``run``.
"""

from benchmark_utils import well_balanced
from benchopt import BaseSolver


class Solver(BaseSolver):
    """An enrichment, a basis, an integrator and a degree."""

    name = "enriched-DG"
    parameters = {
        "category": list(well_balanced.CATEGORIES),
        "prior_fit": list(well_balanced.PRIOR_FITS),
        "basis": list(well_balanced.BASES),
        "integrator": list(well_balanced.INTEGRATORS),
        "order": [1, 2],
    }

    def skip(self, problem):
        """Skip the rows a problem does not support (see ``skip_reason``)."""
        reason = well_balanced.skip_reason(
            problem,
            self.category,
            self.prior_fit,
            self.basis,
            self.integrator,
            self.order,
        )
        return (reason is not None), reason

    def set_objective(self, problem):
        """Keep the problem; train or load the prior, untimed."""
        self.problem = problem
        self.pinn, self.train_time = well_balanced.prepare(
            problem, self.category, self.prior_fit
        )

    def run(self, _stop_val=None):
        """One row, timed by benchopt."""
        self.result = well_balanced.run_row(
            self.problem,
            self.category,
            self.prior_fit,
            self.basis,
            self.integrator,
            self.order,
            self.pinn,
            self.train_time,
        )

    def get_result(self):
        """The row."""
        return self.result
