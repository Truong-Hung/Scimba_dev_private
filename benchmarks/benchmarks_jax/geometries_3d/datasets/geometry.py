"""One of the six 3D geometries, at a wanted DOF count.

``case`` is the leading digit of a row of ``benchmark_utils.geometries3d.CASES``
(1 structured box ... 6 box of 8 patches with shared DOFs, 7 curved
ball C0, 8 curved cylinder Nitsche / DG); ``target_dofs`` the
count the solver sizes its mesh to (a cubic in the cells per direction, rounded
to what a multigrid hierarchy accepts, so it lands within a factor ~1.5).
"""

from benchmark_utils import geometries3d
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "geometry"
    parameters = {
        "case": [1, 2, 3, 4, 5, 6, 7, 8],
        "target_dofs": [2_000, 10_000],
    }

    def get_data(self):
        label, kind = geometries3d.CASES[self.case - 1]
        return dict(case=label, kind=kind, target_dofs=self.target_dofs)
