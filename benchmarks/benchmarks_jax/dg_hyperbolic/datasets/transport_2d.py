"""``u_t + (1, 1).grad u = 0``, periodic on the unit square, one period.

The two initial conditions of the former ``2d_transport_equation.py``: a
smooth Gaussian pulse and a discontinuous top-hat. See
``benchmark_utils/hyperbolic.py``.
"""

from benchmark_utils import hyperbolic
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """Linear transport in 2D, one initial condition."""

    name = "transport_2d"
    parameters = {"initial_condition": ["gaussian", "top_hat"]}

    def get_data(self):
        """The problem's data."""
        return dict(problem=hyperbolic.problem("transport_2d", self.initial_condition))
