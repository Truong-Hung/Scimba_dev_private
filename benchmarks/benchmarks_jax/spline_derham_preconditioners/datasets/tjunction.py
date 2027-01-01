"""The unit square in three patches, a T-junction and a turned patch, warped."""

from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "tjunction"
    parameters = {
        "p": [2, 3, 5],
        "n_fine": [8, 16, 32, 64],
        "grading": [1.0, 8.0],
        "kind": ["hcurl", "hdiv"],
        # mass coefficient of curl curl + tau mass (an implicit step 1 / dt)
        "tau": [1.0],
    }

    def get_data(self):
        return dict(
            layout="tjunction",
            p=self.p,
            n_fine=self.n_fine,
            grading=self.grading,
            kind=self.kind,
            tau=self.tau,
        )
