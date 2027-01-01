"""One of the seven geometries, at a wanted DOF count.

``case`` is the leading digit of the row of ``benchmark_utils.geometries.CASES``
(1 square ... 7 disk with shared-DOF patches); ``target_dofs`` the DOF count
the solver will size its mesh to (see ``size_for``: the count is a quadratic
in the cells per direction, so it lands within a few percent of the target).
"""

from benchmark_utils import geometries
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "geometry"
    parameters = {
        "case": [1, 2, 3, 4, 5, 6, 7],
        "target_dofs": [10_000, 40_000],
    }

    def get_data(self):
        label, build = geometries.CASES[self.case - 1]
        return dict(case=label, build=build, target_dofs=self.target_dofs)
