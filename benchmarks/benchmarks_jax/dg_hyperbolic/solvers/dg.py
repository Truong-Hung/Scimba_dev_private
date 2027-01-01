"""DG in a broken Taylor ``Q_p`` space, stepped by ``TimeDiscreteDGscheme``.

``flux``: local Lax-Friedrichs (``llf``) on every problem; HLL, HLLC and Roe
(the finite-volume Riemann solvers on the DG traces) on Sod. ``limiter``:
the Persson-Peraire artificial viscosity. Each problem keeps its former
example's tableau and time step rule; other tableaux are skipped.
"""

from benchmark_utils import hyperbolic
from benchopt import BaseSolver


class Solver(BaseSolver):
    """A degree, a face flux, a tableau and the limiter on or off."""

    name = "DG"
    parameters = {
        "order": [0, 1, 2],
        "flux": list(hyperbolic.FLUXES),
        "tableau": list(hyperbolic.TABLEAUX),
        "limiter": [False, True],
    }

    def skip(self, problem):
        """Skip the rows no former example ran, with the reason."""
        reason = hyperbolic.skip_reason(
            problem, self.order, self.flux, self.tableau, self.limiter
        )
        return (reason is not None), reason

    def set_objective(self, problem):
        """Keep the problem."""
        self.problem = problem

    def run(self, _stop_val=None):
        """Initialise, step to the final time, measure."""
        self.result = hyperbolic.run_row(
            self.problem, self.order, self.flux, self.tableau, self.limiter
        )

    def get_result(self):
        """The row."""
        return self.result
