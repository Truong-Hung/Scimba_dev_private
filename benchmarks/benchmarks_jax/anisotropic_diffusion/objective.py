"""Anisotropic diffusion along circular field lines, CG-FEM in space, SDIRK in time.

The ``Dataset`` is the problem: the rotational benchmark on the 2D disk
(``disk_2d``, mesh and resolution) or its 3D counterpart with ``D_perp > 0``
(``circular_field_3d``, anisotropy ratio, mesh, degree). The ``Solver`` is
the tableau and the preconditioner of the stage solves. The value benchopt
tracks is ``error``: the L2 gap to an RK4 reference in 2D, the excess of the
radial variance over its free-space law in 3D (the numerical perpendicular
diffusion). The time-stepping solve's own time, the moments of the 3D blob
and the sizes travel next to it. See ``benchmark_utils/anisotropic_diffusion.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    """L2 gap to RK4 (2D) or radial-variance excess (3D), and the rest."""

    name = "anisotropic_diffusion"
    sampling_strategy = "run_once"

    def set_data(self, case, mesh, resolution, n_cells, anisotropy, order):
        """Keep the problem."""
        self.case = case
        self.mesh = mesh
        self.resolution = resolution
        self.n_cells = n_cells
        self.anisotropy = anisotropy
        self.order = order

    def get_objective(self):
        """The problem, as the solver receives it."""
        return dict(
            case=self.case,
            mesh=self.mesh,
            resolution=self.resolution,
            n_cells=self.n_cells,
            anisotropy=self.anisotropy,
            order=self.order,
        )

    def evaluate_result(
        self,
        error,
        solve_time,
        n_dofs,
        n_mesh_cells,
        nt,
        var_z_ratio,
        var_r_ratio,
        coherence,
        mass_loss,
        u_min,
    ):
        """The row, ``error`` as the value benchopt tracks."""
        return dict(
            value=error,
            solve_time=solve_time,
            n_dofs=n_dofs,
            n_mesh_cells=n_mesh_cells,
            nt=nt,
            var_z_ratio=var_z_ratio,
            var_r_ratio=var_r_ratio,
            coherence=coherence,
            mass_loss=mass_loss,
            u_min=u_min,
        )

    def get_one_result(self):
        """A placeholder row, for benchopt's checks."""
        nan = float("nan")
        return dict(
            error=1.0,
            solve_time=0.0,
            n_dofs=0,
            n_mesh_cells=0,
            nt=0,
            var_z_ratio=nan,
            var_r_ratio=nan,
            coherence=nan,
            mass_loss=nan,
            u_min=nan,
        )
