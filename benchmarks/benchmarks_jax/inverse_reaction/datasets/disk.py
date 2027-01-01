"""``-Delta u + c u = f`` on the unit disk, ``u = 2 - r^2``, ``c = 10 r (1 - r)``.

200 noise-free observations of ``u`` in the disk of radius 0.97, and the best
constant's error on ``c`` (the score to beat). See
``benchmark_utils/inverse_reaction.py``.
"""

from benchmark_utils import inverse_reaction
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """The inverse problem on the disk."""

    name = "inverse_reaction_disk"

    def get_data(self):
        """The problem, as ``Objective.set_data`` takes it."""
        return dict(problem=inverse_reaction.disk_problem())
