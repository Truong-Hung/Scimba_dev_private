"""Q1 diffusion-reaction, parametric (diffusion slope, source, wall)."""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "fem"

    def get_data(self):
        return dict(problem="fem")
