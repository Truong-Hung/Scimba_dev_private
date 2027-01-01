"""A Butcher tableau in time, FEM or DG in space.

FEM: Lagrange ``Q_p`` or B-splines ``S^{p,r}``; DG: broken Taylor ``Q_p`` with
the SIPG flux.
"""

from benchmark_utils import heat
from benchopt import BaseSolver


class Solver(BaseSolver):
    """A tableau, a discretisation, a family, a degree and a regularity."""

    name = "RungeKutta"
    parameters = {
        "discretisation": ["fem", "dg"],
        "tableau": list(heat.TABLEAUX),
        "family": ["lagrange", "bspline", "taylor"],
        "order": [1, 2, 3],
        "regularity": [0, 1, 2],
    }

    def skip(self, problem, dim, study):
        """Skip the rows that make no sense, with the reason."""
        if self.family != "bspline" and self.regularity != 0:
            return True, "the regularity applies to the B-splines only"
        reason = heat.skip_reason(
            problem,
            study,
            self.discretisation,
            self.tableau,
            self.family,
            self.order,
            self.regularity,
        )
        return (reason is not None), reason

    def set_objective(self, problem, dim, study):
        """Keep the problem, dimension and study."""
        self.problem = problem
        self.dim = dim
        self.study = study

    def run(self, _stop_val=None):
        """Run the row's three solves."""
        self.result = heat.run_row(
            self.problem,
            self.dim,
            self.study,
            self.discretisation,
            self.tableau,
            self.family,
            self.order,
            self.regularity,
        )

    def get_result(self):
        """The row."""
        return self.result
