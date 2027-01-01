"""Example level-set domains (examples_domains.py): sampling and membership.

Their boundary pieces and normals are checked in test_boundary_normals_outward.py.
"""

import scimba
from scimba_jax.domains.meshless_domains.examples_domains import (
    Annulus2D,
    Fish2D,
    Rosette2D,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import DomainSampler

N_SAMPLE = 50
KEY = scimba.random.key(42)


def test_annulus_interior_sample():
    annulus = Annulus2D(r_inner=0.5, r_outer=1.0, is_main_domain=True)
    _, samples = DomainSampler(annulus).sample(KEY, N_SAMPLE)
    pts = samples["interior"][0]
    assert pts.shape == (N_SAMPLE, 2)
    assert not scimba.xp.any(scimba.xp.isnan(pts))
    assert scimba.xp.all(annulus.is_inside(pts))


def test_fish_bc_sample():
    _, samples = DomainSampler(Fish2D(is_main_domain=True)).bc_sample(KEY, N_SAMPLE)
    assert len(samples) > 0
    for label, (pts, normals) in samples.items():
        assert pts.shape == normals.shape == (N_SAMPLE, 2), label
        assert not scimba.xp.any(scimba.xp.isnan(pts)), label


def test_rosette_smooth_is_inside():
    # theta = 0: r_max = R |cos(0)| = 1, so (0.5, 0) is inside
    rosette = Rosette2D(R=1.0, n=3, smooth=True, is_main_domain=True)
    assert bool(rosette.is_inside(scimba.xp.array([[0.5, 0.0]]))[0])
