"""An SDIRK tableau, each stage one preconditioned CG solve of ``M + a_ii dt K``."""

from benchmark_utils import anisotropic_diffusion
from benchopt import BaseSolver


class Solver(BaseSolver):
    """An SDIRK tableau and a preconditioner of its stage solves."""

    name = "implicit-rk"
    parameters = {
        "tableau": list(anisotropic_diffusion.TABLEAUX),
        "preconditioner": list(anisotropic_diffusion.PRECONDITIONERS),
    }

    def skip(self, case, mesh, resolution, n_cells, anisotropy, order):
        """Skip the rows that make no sense (see ``skip_reason``)."""
        reason = anisotropic_diffusion.skip_reason(
            case, self.tableau, self.preconditioner
        )
        return (reason is not None), reason

    def set_objective(self, case, mesh, resolution, n_cells, anisotropy, order):
        """Keep the problem; prepare the 2D reference, untimed."""
        self.case = case
        self.mesh = mesh
        self.resolution = resolution
        self.n_cells = n_cells
        self.anisotropy = anisotropy
        self.order = order
        # Not timed: the RK4 reference of the 2D rows (loaded from disk when
        # an earlier row has computed it).
        if case == "disk_2d":
            anisotropic_diffusion.rk4_reference(mesh, resolution)

    def run(self, _stop_val=None):
        """One row, timed by benchopt."""
        if self.case == "disk_2d":
            self.result = anisotropic_diffusion.disk_row(
                self.mesh, self.resolution, self.tableau, self.preconditioner
            )
        else:
            self.result = anisotropic_diffusion.circular_field_row(
                self.n_cells, self.anisotropy, self.order
            )

    def get_result(self):
        """The row."""
        return self.result
