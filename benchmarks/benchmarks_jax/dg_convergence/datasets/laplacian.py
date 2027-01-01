"""``-Delta u = f`` on the unit cube, ``u = prod sin(pi x_d)``, zero on the sides."""

from benchmark_utils import dg
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "laplacian"
    parameters = {"dim": [1, 2]}

    def get_data(self):
        return dict(problem=dg.laplacian_problem(self.dim))
