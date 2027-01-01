"""Schaefer-Turek 2D-1: flow past a cylinder, Re = 20, Q2/Q1 on a curved mesh.

An outflow: the pressure has no free constant, which is what breaks PCD.
Compared with the reference drag and lift. The mesh comes from gmsh (the
``mesh`` extra); ``n_cells`` does not apply and is ``0``.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "cylinder"
    parameters = {"re": [20.0]}

    def get_data(self):
        return dict(case="cylinder", n_cells=0, re=self.re)
