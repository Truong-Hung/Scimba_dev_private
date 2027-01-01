"""Lid-driven cavity, Q2/Q1 on ``n_cells`` x ``n_cells``, continuation 100 -> ``re``.

Enclosed: the pressure constant is free, which PCD and LSC handle by
projecting out the mean. Compared with Ghia et al. at Re = 400.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "cavity"
    parameters = {"n_cells": [32], "re": [400.0]}

    def get_data(self):
        return dict(case="cavity", n_cells=self.n_cells, re=self.re)
