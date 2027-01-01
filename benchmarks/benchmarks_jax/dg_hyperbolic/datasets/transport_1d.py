"""``u_t + u_x = 0``, periodic on ``(0, 1)``, the Shu-Osher profile, one period.

The kept example ``dg/time_dependent/1d_transport_equation.py``'s case. See
``benchmark_utils/hyperbolic.py``.
"""

from benchmark_utils import hyperbolic
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """Linear transport of the Shu-Osher four-feature profile."""

    name = "transport_1d"

    def get_data(self):
        """The problem's data."""
        return dict(problem=hyperbolic.problem("transport_1d"))
