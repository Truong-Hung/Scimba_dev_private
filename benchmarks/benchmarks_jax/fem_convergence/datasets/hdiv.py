"""``u - grad(div u) = f`` on the unit cube, normal trace zero."""

from benchmark_utils import elements
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "hdiv"
    parameters = {"dim": [2, 3]}

    def get_data(self):
        return dict(problem=elements.hdiv_problem(self.dim))
