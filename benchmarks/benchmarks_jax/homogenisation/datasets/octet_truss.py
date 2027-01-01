"""Octet-truss cell (unit cube, struts of radius 0.1 and 0.05), refined by the mesh size."""

from benchmark_utils import octet
from benchopt import BaseDataset


class Dataset(BaseDataset):
    name = "octet_truss"
    parameters = {"mesh_size": [0.15, 0.12, 0.1, 0.07]}

    def get_data(self):
        return dict(
            problem=dict(
                strut_radius=octet.STRUT_RADIUS,
                face_strut_radius=octet.FACE_STRUT_RADIUS,
                mesh_size=self.mesh_size,
            )
        )
