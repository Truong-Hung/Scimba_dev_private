"""``du/dt - Delta u = 0`` on ``(0,1)^d``, ``u = exp(-d pi^2 t) prod sin(pi x_k)``.

``study="time"``: fixed mesh, ``N, 2N, 4N`` steps, order by self-convergence;
``study="space"``: ``n, 2n, 4n`` cells at a step count that keeps the time
error below the spatial one.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    """The heat equation, one dimension and one study."""

    name = "heat"
    parameters = {"dim": [1, 2], "study": ["time", "space"]}

    def get_data(self):
        """The problem, its dimension and study."""
        return dict(problem="heat", dim=self.dim, study=self.study)
