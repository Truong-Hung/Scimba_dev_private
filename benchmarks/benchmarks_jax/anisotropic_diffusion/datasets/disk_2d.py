"""Rotational anisotropic diffusion on the unit disk (case 5.3 of hal-01020955).

Pure parallel diffusion along circles, Q2 on the finest level of a 2-level
nested hierarchy: ``unstructured`` (a Gmsh disk refined once) or ``ogrid``.
``resolution="fine"`` is the former preconditioner sweep's (``h = 0.02``,
``n = 30``), ``"coarse"`` the example's (``h = 0.15``, ``n = 6``). Compared
with an RK4 reference on the same mesh.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    """The disk, one mesh family and one resolution."""

    name = "disk_2d"
    parameters = {"mesh": ["unstructured", "ogrid"], "resolution": ["fine"]}

    def get_data(self):
        """The arguments of ``Objective.set_data``."""
        return dict(
            case="disk_2d",
            mesh=self.mesh,
            resolution=self.resolution,
            n_cells=0,
            anisotropy=0,
            order=2,
        )
