"""Anisotropic diffusion along circular field lines in ``[-1, 1]^3``.

``A = D_perp I + (D_par - D_perp) b b^T``, ``b`` azimuthal about the z-axis,
``D_par / D_perp = anisotropy``; Lagrange ``Q_order`` on ``n_cells^3``.
Measured by the moments of the released blob: ``Var_z`` (exact), ``Var_r``
(numerical perpendicular diffusion), azimuthal coherence. ``mesh`` and
``resolution`` do not apply and are ``"cartesian"`` and ``""``.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    """The 3D box, one anisotropy ratio, mesh and degree."""

    name = "circular_field_3d"
    parameters = {"anisotropy": [1000, 50], "n_cells": [12, 18, 24, 32], "order": [1]}

    def get_data(self):
        """The arguments of ``Objective.set_data``."""
        return dict(
            case="circular_field_3d",
            mesh="cartesian",
            resolution="",
            n_cells=self.n_cells,
            anisotropy=self.anisotropy,
            order=self.order,
        )
