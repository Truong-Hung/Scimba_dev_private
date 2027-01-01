"""The two former comparative studies, one dataset parameter each.

See ``benchmark_utils/learned_basis.py`` for their constants.
"""

from benchmark_utils import learned_basis
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """One study."""

    name = "laplacian_2d_square"
    parameters = {"study": list(learned_basis.STUDIES)}

    def get_data(self):
        """The study, as ``Objective.set_data`` takes it."""
        return dict(study=self.study)
