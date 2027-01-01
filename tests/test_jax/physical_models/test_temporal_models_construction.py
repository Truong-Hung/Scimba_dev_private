"""Every boundary option of the transient models builds a model.

The boundary residuals of AllenCahnND, KdV1D and GrayScottND were built
without the time domain, so their default ``bc`` raised at construction; the
examples only used ``bc="periodic"`` or ``bc=None``.
"""

import pytest

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.physical_models.temporal_pde.allen_cahn import AllenCahnND
from scimba_jax.physical_models.temporal_pde.gray_scott import GrayScottND
from scimba_jax.physical_models.temporal_pde.kdv import KdV1D


@pytest.mark.parametrize(
    "cls, bc",
    [
        (AllenCahnND, None),
        (AllenCahnND, "default"),
        (GrayScottND, "default"),
        (KdV1D, "default"),
        (GrayScottND, "dirichlet"),
    ],
)
def test_every_boundary_option_builds(cls, bc):
    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    kwargs = {} if bc == "default" else {"bc": bc}
    model = cls(domain, (0.0, 1.0), **kwargs)
    n_boundaries = len(model.boundaries)
    n_bc_residuals = sum(
        label in model.physical_residuals for label in model.boundaries
    )
    assert n_bc_residuals == (0 if bc is None else n_boundaries)
