"""The variable-radius tube and the fusiform aneurysm (``domains_3d.py``)."""

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_3d import (
    TUBE_BOUNDARIES,
    FusiformAneurysm3D,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import DomainSampler


@pytest.fixture(scope="module", params=[0.0, 1.0], ids=["axisymmetric", "offset"])
def sampled(request):
    """A stretched aneurysm, its sampler and one draw (interior and boundary)."""
    domain = FusiformAneurysm3D(stretch=1.2, offset=request.param, is_main_domain=True)
    domain.set_boundaries_dict(TUBE_BOUNDARIES)
    sampler = DomainSampler(domain)
    key, inside = sampler.sample(scimba.random.key(0), 4000)
    _, boundary = sampler.bc_sample(key, 600)
    return domain, np.asarray(inside[domain.get_label()]).reshape(-1, 3), boundary


def _rho(domain, x):
    return np.linalg.norm(x[:, :2] - np.asarray(domain.center(x[:, 2])), axis=1)


def test_interior_points_are_inside_and_uniform_in_volume(sampled):
    """All inside; the share of points in the bulge ``z in (3, 7)`` is its
    share of the volume (0.48; 4000 points: standard deviation 0.008)."""
    domain, x, _ = sampled
    z = x[:, 2]
    assert np.all(_rho(domain, x) < domain.radius(z)) and np.all((z > 0) & (z < 12))
    grid = np.linspace(0.0, domain.length, 100001)
    area = np.pi * domain.radius(grid) ** 2
    bulge = (grid > 3.0) & (grid < 7.0)
    share = np.trapezoid(area * bulge, grid) / np.trapezoid(area, grid)
    assert abs(np.mean((z > 3.0) & (z < 7.0)) - share) < 0.04


def test_boundary_points_lie_on_their_piece_with_outward_normals(sampled):
    """Three groups; wall points on ``rho = R(z)``, inlet on ``z = 0`` and
    outlet on ``z = L`` inside the section; the normal points out
    (``sdf(x + 1e-3 n) > 0 > sdf(x - 1e-3 n)``)."""
    domain, _, boundary = sampled
    assert set(boundary) == {"wall", "inlet", "outlet"}
    for group, pieces in boundary.items():
        points, normals = pieces
        x, n = np.asarray(points), np.asarray(normals)
        z, rho = x[:, 2], _rho(domain, x)
        if group == "wall":
            np.testing.assert_allclose(rho, domain.radius(z), atol=1e-12)
        else:
            end = 0.0 if group == "inlet" else domain.length
            assert np.all(np.abs(z - end) < 1e-14)
            assert np.all(rho <= domain.radius(z) + 1e-12)
        out = np.asarray(domain.sdf(scimba.xp.asarray(x + 1e-3 * n)))
        back = np.asarray(domain.sdf(scimba.xp.asarray(x - 1e-3 * n)))
        assert np.all(out > 0.0) and np.all(back < 0.0), group


def test_the_profile_is_the_same_in_numpy_and_jax():
    """``radius`` and ``center`` are shared by the FEM mesh (numpy) and the
    domain (JAX); stretching widens the bulge and keeps the inlet radius."""
    domain = FusiformAneurysm3D(stretch=1.3, offset=0.5)
    z = np.linspace(0.0, domain.length, 7)
    np.testing.assert_allclose(
        np.asarray(domain.radius(scimba.xp.asarray(z))), domain.radius(z), rtol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(domain.center(scimba.xp.asarray(z))), domain.center(z), atol=1e-15
    )
    reference = FusiformAneurysm3D()
    assert domain.radius(5.0) == reference.radius(5.0) == 1.6
    assert domain.radius(6.0) > reference.radius(6.0)
    assert abs(domain.radius(0.0) - 1.0) < 1e-3
