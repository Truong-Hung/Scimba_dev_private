"""``du/dt = -u`` from ``u = 1``, one step: the local error of a tableau.

The reaction weak form ``c u v`` has no derivative, so every DOF follows the
same scalar ODE whatever the mesh: this isolates the Runge-Kutta bookkeeping.
Expected local order ``p + 1``.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    """The scalar ODE ``du/dt = -u``."""

    name = "ode"

    def get_data(self):
        """The problem, its dimension and study."""
        return dict(problem="ode", dim=1, study="time")
