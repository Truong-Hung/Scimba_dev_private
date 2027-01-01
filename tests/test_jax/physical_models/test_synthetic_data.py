"""Synthetic slices (``synthetic_data.py``) and the component data residual."""

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_3d import FusiformAneurysm3D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.data_sampler import DataSampler
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocComponentsDataResidual
from scimba_jax.physical_models.synthetic_data import noisy_subset, plane_points


def test_plane_points_cover_the_sections_at_the_grid_density():
    """Every point on its plane and inside; the count per plane is the section
    area over ``h^2`` (measured within 1.5 % at ``h = 0.05``)."""
    domain = FusiformAneurysm3D()
    positions = [1.0, 5.0, 9.0]
    h = 0.05
    points, plane = plane_points(domain, positions, h, margin=1e-3)
    for k, z in enumerate(positions):
        x = points[plane == k]
        assert np.all(x[:, 2] == z)
        rho = np.linalg.norm(x[:, :2], axis=1)
        assert np.all(rho < domain.radius(z))
        expected = np.pi * domain.radius(z) ** 2 / h**2
        assert abs(x.shape[0] / expected - 1.0) < 0.05


def test_noisy_subset_keeps_a_share_per_plane_with_the_noise_level():
    """60 % of each plane kept; without noise the values are the clean ones;
    the noise has standard deviation ``noise * max |value|`` (measured 0.1003
    for 0.1 on 30 000 entries)."""
    rng = np.random.default_rng(0)
    points = rng.uniform(size=(10000, 3))
    plane = np.repeat(np.arange(4), 2500)
    values = np.stack([points[:, 0], 2.0 * points[:, 1], 0.0 * points[:, 2]], axis=1)
    kept, clean = noisy_subset(points, values, 0.0, 0.6, seed=1, groups=plane)
    assert kept.shape == (6000, 3)
    np.testing.assert_array_equal(clean[:, 1], 2.0 * kept[:, 1])
    _, noisy = noisy_subset(points, values, 0.1, 1.0, seed=2)
    scale = np.linalg.norm(values, axis=1).max()
    assert abs(np.std(noisy - values) / (0.1 * scale) - 1.0) < 0.03


def test_component_data_fits_only_the_measured_components():
    """A network ``x -> (a, b, c)`` fitted to data on components 0 and 2 only:
    those two are fitted (measured error 4e-4 after 30 ENG epochs), the
    unmeasured one is not constrained."""
    rng = np.random.default_rng(0)
    x = scimba.xp.asarray(rng.uniform(-1.0, 1.0, (64, 2)))
    values = scimba.xp.stack([x[:, 0] + x[:, 1], x[:, 0] * x[:, 1]], axis=1)
    model = AbstractPhysicalModel(time_domain=(0.0, 1.0))
    data = (x, values)
    model.add_data_residual(
        "data",
        CollocComponentsDataResidual((0, 2), "x", data=data, batchable_args=True),
    )
    sampler = TensorizedSampler(
        [UniformParametricSampler([(-1.0, 1.0)] * 2)],
        model_type="x",
        bc=False,
        ic=False,
        domain_vars=[],
        data_samplers={"data": DataSampler(data)},
    )
    network = MLP(in_size=2, out_size=3, hidden_sizes=[8], key=scimba.random.key(0))
    space = ApproximationSpace({"x": 2}, [(network, "vec", 3)], model_type="x")
    projector = Projector(model, space, sampler)
    _, projector = projector.project(
        scimba.random.key(0), space, 30, 0, 0, 0, 64, resample=False
    )
    got = np.asarray(projector.space.evaluate(x))
    error = np.abs(got[:, [0, 2]] - np.asarray(values)).max()
    assert error < 1e-2, error
