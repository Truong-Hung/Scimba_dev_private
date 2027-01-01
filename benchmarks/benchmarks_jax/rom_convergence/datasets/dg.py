"""DG P1 advection-diffusion, parametric velocity (angle, speed)."""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "dg"

    def get_data(self):
        return dict(problem="dg")
