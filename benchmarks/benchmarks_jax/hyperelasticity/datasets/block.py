"""The tutorial's block, ``n_cells`` cells per direction (Q2: ``2 n + 1`` nodes)."""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "block"
    parameters = {"n_cells": [16, 32, 64], "n_steps": [10]}

    def get_data(self):
        return dict(problem=dict(n_cells=self.n_cells, n_steps=self.n_steps))
