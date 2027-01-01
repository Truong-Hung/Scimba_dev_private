"""``u_t + (u^2/2)_x = 0``, ``u0 = sin(2 pi x)``, ``u = 0`` at both ends.

The former ``1d_burgers_equation.py``, measured at ``t = 0.15``, before the
break time ``1 / (2 pi)``, against the method of characteristics. See
``benchmark_utils/hyperbolic.py``.
"""

from benchmark_utils import hyperbolic
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """Inviscid Burgers before the shock."""

    name = "burgers"

    def get_data(self):
        """The problem's data."""
        return dict(problem=hyperbolic.problem("burgers"))
