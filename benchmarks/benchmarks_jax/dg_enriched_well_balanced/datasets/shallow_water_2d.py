"""2D shallow water, the closed-form rotating vortex over an axisymmetric bump.

``domain``: ``square`` (24 x 24 Cartesian cells on ``[-3, 3]^2``, ``g = 1``,
``T = 1``: the former ``2d_shallow_water.py``) or ``disk`` (Gmsh's curved quads
of the disk of radius 3, ``g = 9.81``, ``T = 0.45``: the former
``2d_shallow_water_disk.py``). ``experiment``: ``steady``, ``perturbed`` (a
``-0.04`` pulse on ``h`` at the centre) or ``parametric`` (30 vortices, square
only). See ``benchmark_utils/shallow_water_2d.py``.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    """One domain, one experiment."""

    name = "shallow_water_2d"
    parameters = {
        "domain": ["square", "disk"],
        "experiment": ["steady", "perturbed", "parametric"],
    }

    def get_data(self):
        """The problem, as ``Objective.set_data`` takes it."""
        return dict(
            problem=dict(
                equation="shallow_water_2d",
                setting=self.domain,
                experiment=self.experiment,
            )
        )
