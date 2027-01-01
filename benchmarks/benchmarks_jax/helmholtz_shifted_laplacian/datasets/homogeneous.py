"""Oosterlee et al. Section 4.1: constant ``k``, the pulse at ``(0.5, 1/32)``.

``n_cells = 160`` is pollution-free at ``k = 100`` (``h ~ k^-1.5``, calibrated
on the verified ``k = 40, h = 1/40``) and even, for the two levels.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "homogeneous"
    parameters = {"k": [100.0], "n_cells": [160]}

    def get_data(self):
        return dict(case="homogeneous", n_cells=self.n_cells, k=self.k, k_inclusion=0.0)
