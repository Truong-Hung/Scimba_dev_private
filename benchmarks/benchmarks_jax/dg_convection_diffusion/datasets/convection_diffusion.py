"""``-(A u')' + b u' + c u = f`` on ``(0, 1)``, one regime of the former examples.

``diffusion``, ``diffusion_advection``, ``diffusion_advection_reaction``:
``A = 1 + x``, ``u = sin(pi x)``; ``convection_dominated`` (``Pe = 90``) and
``advection_dominated`` (``Pe = 500``): ``u' - u''/Pe = 1.5`` and its boundary
layer at ``x = 1``. See ``benchmark_utils/convection_diffusion.py``.
"""

from benchmark_utils import convection_diffusion
from benchopt import BaseDataset


class Dataset(BaseDataset):
    """One regime of the former examples."""

    name = "convection_diffusion"
    parameters = {"regime": list(convection_diffusion.REGIMES)}

    def get_data(self):
        """The regime's weak form and exact solution."""
        return dict(problem=convection_diffusion.problem(self.regime))
