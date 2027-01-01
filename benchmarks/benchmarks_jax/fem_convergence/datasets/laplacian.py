"""``-Delta u = f`` on the unit cube, ``u = prod sin(pi x_d)``."""

from benchmark_utils import elements
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "laplacian"
    parameters = {"dim": [1, 2]}

    def get_data(self):
        return dict(problem=elements.laplacian_problem(self.dim))
