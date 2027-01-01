"""``-div((1 + mu_0 u^2) grad u) = 10 mu_1 g`` on Q1, parametric lifting."""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "nonlinear"

    def get_data(self):
        return dict(problem="nonlinear")
