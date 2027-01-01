"""``u_t + u_x = a u + b u^2`` on ``(0, 1)``, the former ``1d_linear_advection.py``.

``study="steady"``: 40 cells, from the discrete steady state at ``(a, b, u0) =
(0.75, 0.75, 0.15)`` to ``T = 0.5``. ``study="convergence"``: periodic, an
unsteady exact solution by characteristics, 10 / 20 / 40 / 80 cells. See
``benchmark_utils/linear_advection.py``.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    """The steady drift or the spatial-order check."""

    name = "linear_advection"
    parameters = {"study": ["steady", "convergence"]}

    def get_data(self):
        """The problem, as ``Objective.set_data`` takes it."""
        return dict(
            problem=dict(
                equation="linear_advection", setting=None, experiment=self.study
            )
        )
