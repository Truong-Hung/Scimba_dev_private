"""``-div((1 + lam u^2) grad u) = 50 sin(pi x) sin(pi y)`` on the unit square."""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "quasilinear"
    parameters = {"lam": [10.0], "tol": [1e-9]}

    def get_data(self):
        return dict(lam=self.lam, tol=self.tol)
