"""``u + curl(curl u) = f`` on the unit cube, tangential trace zero."""

from benchmark_utils import elements
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "hcurl"
    parameters = {"dim": [2, 3]}

    def get_data(self):
        return dict(problem=elements.hcurl_problem(self.dim))
