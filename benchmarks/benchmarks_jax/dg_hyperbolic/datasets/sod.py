"""Sod's shock tube at ``t = 0.2``, on a Cartesian or a non-uniform mesh.

The two meshes of ``1d_sod_shock_tube.py``: 64 uniform cells, or 64 cells
three times finer right of ``x0 = 0.5`` (a piecewise-linear mapping). Errors
against the exact Riemann solution. See ``benchmark_utils/hyperbolic.py``.
"""

from benchmark_utils import hyperbolic
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """Sod's shock tube on one mesh."""

    name = "sod"
    parameters = {"mesh": ["cartesian", "nonuniform"]}

    def get_data(self):
        """The problem's data."""
        return dict(problem=hyperbolic.problem("sod", self.mesh))
