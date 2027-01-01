"""The four problems of the former learned-basis examples.

``laplacian_1d_sin2pix``: ``-u'' = f``, ``u = sin(2 pi x)``;
``laplacian_1d_sinpix``: ``-u'' = sin(pi x)``, ``u = sin(pi x) / pi^2``;
``convection_dominated_1d``: ``u' - u''/90 = 1.5`` and its boundary layer;
``disk_2d``: ``-Delta u = f`` on the disk of radius 2, 10 curved quads. See
``benchmark_utils/learned_basis.py``.
"""

from benchmark_utils import learned_basis
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """One problem."""

    name = "learned_basis"
    parameters = {"problem": list(learned_basis.PROBLEMS)}

    def get_data(self):
        """The problem, as ``Objective.set_data`` takes it."""
        return dict(problem=self.problem)
