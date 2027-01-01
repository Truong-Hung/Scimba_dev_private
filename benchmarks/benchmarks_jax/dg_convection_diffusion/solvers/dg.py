"""DG in a broken Q_p space: interior penalty for diffusion, a face term for advection.

``flux`` composes the diffusion penalty with the advection face term:
``sipg`` (none), ``sipg_centred`` (the consistency coupling only),
``sipg_upwind`` (coupling + ``1/2 |b.n|`` jump penalty), ``nipg_upwind``.
Every row is one Newton-Krylov solve with flexible GMRES: the system is
non-symmetric as soon as ``b != 0``.
"""

from benchmark_utils import convection_diffusion
from benchopt import BaseSolver


class Solver(BaseSolver):
    """A face term, a local basis, a degree and a refinement level."""

    name = "DG"
    parameters = {
        "flux": list(convection_diffusion.FLUXES),
        "basis": ["lagrange", "taylor"],
        "order": [1, 2, 3],
        "refinement": [0, 1, 2, 3],
    }

    def skip(self, problem):
        """Skip the rows that repeat another one."""
        reason = convection_diffusion.skip_reason(problem["regime"], self.flux)
        return (reason is not None), reason

    def set_objective(self, problem):
        """Keep the regime."""
        self.problem = problem

    def run(self, _stop_val=None):
        """Solve at two mesh sizes."""
        self.result = convection_diffusion.refinement_study(
            self.problem, self.refinement, self.basis, self.order, self.flux
        )

    def get_result(self):
        """The row."""
        return self.result
