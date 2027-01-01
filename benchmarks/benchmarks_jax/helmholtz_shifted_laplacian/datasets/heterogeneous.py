"""A faster inclusion (radius 0.12, centred) in a background medium.

The paper's title case: the wave from the source near the bottom edge has to
cross the inclusion to reach the far side. ``n_cells = 64`` resolves the
inclusion's wavenumber at the ``kh`` verified for the homogeneous ``k = 40``.
"""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "heterogeneous"
    parameters = {"k_bg": [20.0], "k_inclusion": [40.0], "n_cells": [64]}

    def get_data(self):
        return dict(
            case="heterogeneous",
            n_cells=self.n_cells,
            k=self.k_bg,
            k_inclusion=self.k_inclusion,
        )
