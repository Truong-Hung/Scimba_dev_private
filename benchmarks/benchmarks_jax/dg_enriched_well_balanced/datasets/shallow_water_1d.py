"""1D shallow water over a Gaussian bump, moving steady state ``q = q0 = 0.3``.

``constants``: ``unit_gravity`` (``g = 1``, 40 cells, ``T = 1``: the former
``1d_shallow_water.py``) or ``earth_gravity`` (``g = 9.81``, 16 cells,
``T = 0.1``: the former ``1d_shallow_water_bases_and_integrators.py``).
``experiment``: ``steady``, ``perturbed`` (a ``1e-3`` pulse on ``h``) or
``parametric`` (50 bumps ``(z_max, sigma)`` drawn in the prior's box). See
``benchmark_utils/shallow_water_1d.py``.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    """One set of constants, one experiment."""

    name = "shallow_water_1d"
    parameters = {
        "constants": ["unit_gravity", "earth_gravity"],
        "experiment": ["steady", "perturbed", "parametric"],
    }

    def get_data(self):
        """The problem, as ``Objective.set_data`` takes it."""
        return dict(
            problem=dict(
                equation="shallow_water_1d",
                setting=self.constants,
                experiment=self.experiment,
            )
        )
