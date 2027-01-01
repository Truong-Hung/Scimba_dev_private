"""Unit tests for monte_carlo.py module."""

import numpy as np
import pytest

import scimba
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.base import SurfacicDomain
from scimba_jax.domains.meshless_domains.domains_1d import Point1D, Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import (
    Circle2D,
    Disk2D,
    Polygon2D,
    Segment2D,
    Square2D,
)
from scimba_jax.nonlinear_approximation.integration.data_sampler import (
    BatchedDataSampler,
    DataSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    SurfacicSampler,
    TensorizedSampler,
    VolumetricSampler,
    _build_n_dict,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_box import (
    BoxSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.physical_models.abstract_residuals import DataResidual
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.physical_models.ode.anti_derivative import AntiDerivative1D

N_COLLOC = 100
N_COLLOC_PRE = 133


# Fixtures for test domains
@pytest.fixture
def segment_1d():
    """1D segment from 0 to 1."""
    return Segment1D((0.0, 1.0), is_main_domain=True)


@pytest.fixture
def square_2d():
    """2D square from (0,0) to (1,1)."""
    return Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)


@pytest.fixture
def square_2d_with_subdomains():
    """2D square from (0,0) to (1,1)."""
    big_square = Square2D(
        [(0.0, 1.0), (0.0, 1.0)], is_main_domain=True, label_str="b sq"
    )
    sm_sq_1 = Square2D(
        [(0.1, 0.3), (0.4, 0.6)], is_main_domain=False, label_str="sm sq 1"
    )
    sm_sq_2 = Square2D(
        [(0.7, 0.9), (0.4, 0.6)], is_main_domain=False, label_str="sm sq 2"
    )
    big_square.add_subdomain(sm_sq_1)
    big_square.add_subdomain(sm_sq_2)
    big_square.set_boundaries_dict(
        {
            "bc outer": ["bc south", "bc east", "bc north", "bc west"],
            "bc inner": ["sm sq 1", "sm sq 2"],
        }
    )
    return big_square


@pytest.fixture
def square_2d_covered_with_subdomains():
    """2D square from (0,0) to (1,1)."""
    big_square = Square2D(
        [(0.0, 1.0), (0.0, 1.0)], is_main_domain=True, label_str="b sq"
    )
    sm_sq_1 = Square2D(
        [(0.0, 0.5), (0.0, 1.0)], is_main_domain=False, label_str="sm sq 1"
    )
    sm_sq_2 = Square2D(
        [(0.0, 1.0), (0.0, 1.0)], is_main_domain=False, label_str="sm sq 2"
    )
    big_square.add_subdomain(sm_sq_1)
    big_square.add_subdomain(sm_sq_2)
    for bc in big_square.full_bc_domain():
        big_square.add_bc_domain(bc)
    big_square.set_boundaries_dict(
        {
            "bc outer": ["bc south", "bc east", "bc north", "bc west"],
        }
    )
    return big_square


@pytest.fixture
def square_2d_mapped():
    """2D square with rotation mapping."""
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    domain.set_mapping(
        DomainMapping.rot_2d((scimba.xp.pi / 3)), [(-2.0, 2.0), (-2.0, 2.0)]
    )
    return domain


@pytest.fixture
def disk_2d():
    """2D disk centered at (0,0) with radius 1."""
    return Disk2D(center=[0.0, 0.0], radius=1.0, is_main_domain=True)


@pytest.fixture
def disk_2d_with_holes():
    """2D disk with holes."""
    domain = Disk2D(center=[0.0, 0.0], radius=1.0, is_main_domain=True)
    sub_do1 = Disk2D(
        center=[0.5, 0.0], radius=0.3, is_main_domain=False, label_str="hole 1"
    )
    sub_do2 = Disk2D(
        center=[0.0, 0.5], radius=0.3, is_main_domain=False, label_str="hole 2"
    )
    domain.add_hole(sub_do1)
    domain.add_hole(sub_do2)
    return domain


@pytest.fixture
def polygon_2d():
    """2D polygon with small percentage of interior points."""
    delta = 5e-2
    vertices = [(delta, 0.0), (1.0, 1 - delta), (1 - delta, 1.0), (0.0, delta)]
    domain = Polygon2D(vertices, is_main_domain=True)
    return domain


@pytest.fixture
def polygon_2d_empty():
    """2D polygon with small percentage of interior points."""
    delta = 1e-5
    vertices = [(delta, 0.0), (1.0, 1 - delta), (1 - delta, 1.0), (0.0, delta)]
    domain = Polygon2D(vertices, is_main_domain=True)
    return domain


# Test data
NBPOINTS = [0, 1, 2, 3, 11]


# Tests for VolumetricSampler class
class TestVolumetricSampler:
    """Tests for VolumetricSampler class."""

    def test_initialization(
        self, segment_1d, square_2d, disk_2d, polygon_2d, polygon_2d_empty
    ):
        """Test initialization of VolumetricSampler."""
        # Test 1D segment
        sampler_1d = VolumetricSampler(segment_1d)
        assert sampler_1d.domain is segment_1d
        assert isinstance(sampler_1d.base_sampler, BoxSampler)
        assert 0 <= sampler_1d.percent_in <= 1

        # Test 2D square
        sampler_2d = VolumetricSampler(square_2d)
        assert sampler_2d.domain is square_2d
        assert isinstance(sampler_2d.base_sampler, BoxSampler)

        # Test 2D disk
        sampler_disk = VolumetricSampler(disk_2d)
        assert sampler_disk.domain is disk_2d
        assert isinstance(sampler_disk.base_sampler, BoxSampler)

        with pytest.warns(UserWarning):
            VolumetricSampler(polygon_2d)

        with pytest.raises(ValueError):
            VolumetricSampler(polygon_2d_empty)

    def test_sample(self, segment_1d, square_2d, disk_2d):
        """Test sample method."""
        key = scimba.random.key(0)

        # Test 1D segment
        sampler_1d = VolumetricSampler(segment_1d)
        key, samples = sampler_1d.sample(key, N_COLLOC)
        assert samples.shape == (N_COLLOC, 1)
        assert scimba.xp.all(segment_1d.is_inside_postmap(samples))

        # Test 2D square
        sampler_2d = VolumetricSampler(square_2d)
        key, samples = sampler_2d.sample(key, N_COLLOC)
        assert samples.shape == (N_COLLOC, 2)
        assert scimba.xp.all(square_2d.is_inside_postmap(samples))

        # Test 2D disk
        sampler_disk = VolumetricSampler(disk_2d)
        key, samples = sampler_disk.sample(key, N_COLLOC)
        assert samples.shape == (N_COLLOC, 2)
        assert scimba.xp.all(disk_2d.is_inside_postmap(samples))

    def test_build_sample_func(self, segment_1d):
        """Test build_sample_func method."""
        key = scimba.random.key(0)

        sampler = VolumetricSampler(segment_1d)

        # Test the built function
        sample_func = sampler.build_sample_func(N_COLLOC)
        key, samples = sample_func(key)
        assert samples.shape == (N_COLLOC, 1)
        assert scimba.xp.all(segment_1d.is_inside_postmap(samples))

        # Test jitted version
        jitted_sample_func = scimba.jit(sample_func)
        key, samples = jitted_sample_func(key)
        assert samples.shape == (N_COLLOC, 1)
        assert scimba.xp.all(segment_1d.is_inside_postmap(samples))

    def test_invalid_inputs(self, segment_1d):
        """Test invalid inputs."""
        key = scimba.random.key(0)

        sampler = VolumetricSampler(segment_1d)

        # Test invalid number of points (float)
        with pytest.raises(TypeError):
            sampler.sample(key, 1.0)

        # Test negative number of points
        with pytest.raises(ValueError):
            sampler.sample(key, -1)

    def test_invalid_inputs_sample_postmap(self, square_2d_mapped):
        key = scimba.random.key(0)

        sampler = VolumetricSampler(square_2d_mapped)

        # Test invalid number of points (float)
        with pytest.raises(TypeError):
            sampler.sample(key, 1.0)

        # Test negative number of points
        with pytest.raises(ValueError):
            sampler.sample(key, -1)


# Tests for SurfacicSampler class
class TestSurfacicSampler:
    """Tests for SurfacicSampler class."""

    def test_initialization(self):
        """Test initialization of SurfacicSampler."""
        # Test with Point1D
        point = Point1D(0.0, True)
        sampler = SurfacicSampler(point)
        assert sampler.domain is point
        assert isinstance(sampler.base_sampler, VolumetricSampler)

        # Test with Segment2D
        segment = Segment2D((0.0, 0.0), (1.0, 1.0))
        sampler = SurfacicSampler(segment)
        assert sampler.domain is segment
        assert isinstance(sampler.base_sampler, VolumetricSampler)

    def test_sample(self):
        """Test sample method."""
        key = scimba.random.key(0)

        # Test with Point1D
        point = Point1D(0.0, True)
        sampler = SurfacicSampler(point)
        key, samples, normals = sampler.sample(key, N_COLLOC, compute_normals=True)
        assert samples.shape == (N_COLLOC, 1)
        assert scimba.xp.allclose(samples, scimba.xp.zeros_like(samples), atol=1e-5)
        assert scimba.xp.allclose(normals, -scimba.xp.ones_like(normals), atol=1e-5)

        point = Point1D(0.0, False)
        sampler = SurfacicSampler(point)
        key, samples, normals = sampler.sample(key, N_COLLOC, compute_normals=True)
        assert samples.shape == (N_COLLOC, 1)
        assert scimba.xp.allclose(samples, scimba.xp.zeros_like(samples), atol=1e-5)
        assert scimba.xp.allclose(normals, scimba.xp.ones_like(normals), atol=1e-5)

        # Test with Segment2D
        segment = Segment2D((0.0, 0.0), (1.0, 1.0))
        sampler = SurfacicSampler(segment)
        key, samples, normals = sampler.sample(key, N_COLLOC, compute_normals=True)
        assert samples.shape == (N_COLLOC, 2)
        assert normals.shape == (N_COLLOC, 2)
        direction = samples - scimba.xp.zeros_like(samples)
        direction = direction / scimba.xp.linalg.norm(direction, axis=1, keepdims=True)
        witness = scimba.xp.ones_like(direction) / scimba.xp.sqrt(2)
        assert scimba.xp.allclose(direction, witness)
        witness = scimba.xp.concatenate(
            [scimba.xp.ones((N_COLLOC, 1)), -scimba.xp.ones((N_COLLOC, 1))], axis=-1
        ) / scimba.xp.sqrt(2)
        assert scimba.xp.allclose(normals, witness)

    def test_sample_on_boundary(self):
        """Test that samples are on the boundary."""
        key = scimba.random.key(0)

        circle = Circle2D((0.0, 0.0), 1.0)
        sampler = SurfacicSampler(circle)
        key, samples, _ = sampler.sample(key, 100, compute_normals=False)

        # Check that points are at distance 1 from center
        distances = scimba.xp.linalg.norm(samples - scimba.xp.array([0.0, 0.0]), axis=1)
        assert scimba.xp.allclose(distances, 1.0, atol=1e-6)

    def test_normals(self):
        """Test normal orientation."""
        key = scimba.random.key(0)

        circle = Circle2D((0.0, 0.0), 1.0)
        sampler = SurfacicSampler(circle)
        key, samples, normals = sampler.sample(key, 100, compute_normals=True)

        # Check that normals point outward
        expected_normals = samples - scimba.xp.array([0.0, 0.0])
        expected_normals = expected_normals / scimba.xp.linalg.norm(
            expected_normals, axis=1, keepdims=True
        )
        assert scimba.xp.allclose(normals, expected_normals, atol=1e-6)

    def test_build_sample_func(self):
        """Test build_sample_func method."""
        key = scimba.random.key(0)

        segment = Segment2D((0.0, 0.0), (1.0, 1.0))
        sampler = SurfacicSampler(segment)

        # Test the built function
        sample_func = sampler.build_sample_func(N_COLLOC)
        key, samples, normals = sample_func(key)
        assert samples.shape == (N_COLLOC, 2)
        assert normals.shape == (N_COLLOC, 2)

        # Test jitted version
        jitted_sample_func = scimba.jit(sample_func)
        key, samples, normals = jitted_sample_func(key)
        assert samples.shape == (N_COLLOC, 2)
        assert normals.shape == (N_COLLOC, 2)


# Tests for _build_n_dict function
class TestBuildNDict:
    """Tests for _build_n_dict function."""

    def test_build_n_dict(self):
        """Test _build_n_dict function."""
        # Test with simple dictionary
        circle1 = Circle2D((0.0, 0.0), 1.0)
        circle2 = Circle2D((0.0, 2.0), 1.0)
        circle3 = Circle2D((0.0, 3.0), 1.0)
        samplers = {
            "a": SurfacicSampler(circle1),
            "b": SurfacicSampler(circle2),
            "c": SurfacicSampler(circle3),
        }
        result = _build_n_dict(10, samplers)
        assert isinstance(result, dict)
        assert all(isinstance(k, str) for k in result.keys())
        assert all(isinstance(v, int) for v in result.values())
        assert result == {"a": 4, "b": 3, "c": 3}
        result = _build_n_dict(2, samplers)
        assert result == {"a": 1, "b": 1, "c": 0}


# Tests for DomainSampler class
class TestDomainSampler:
    """Tests for DomainSampler class."""

    def test_initialization_error(self):
        sq = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=False)
        with pytest.raises(ValueError):
            DomainSampler(sq)

    def test_initialization_no_bc(self):
        class MSquare2D(Square2D):
            def full_bc_domain(self):
                raise NotImplementedError

        sq = MSquare2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)

        with pytest.warns(UserWarning):
            DomainSampler(sq)

    def test_initialization(
        self,
        square_2d,
        disk_2d_with_holes,
        square_2d_with_subdomains,
        square_2d_covered_with_subdomains,
    ):
        """Test initialization of DomainSampler."""

        # Test with square
        sampler = DomainSampler(square_2d)
        assert sampler.domain is square_2d
        assert not sampler.main_domain_fully_covered

        assert isinstance(sampler.in_samplers, dict)
        assert all(isinstance(key, str) for key in sampler.in_samplers.keys())
        assert all(
            isinstance(val, VolumetricSampler) for val in sampler.in_samplers.values()
        )

        assert "interior" in sampler.in_samplers.keys()
        assert len(sampler.in_samplers.keys()) == 1

        assert isinstance(sampler.bc_domains, list)
        assert all(isinstance(val, SurfacicDomain) for val in sampler.bc_domains)

        assert len(sampler.bc_domains) == 4

        assert isinstance(sampler.bc_samplers, dict)
        assert all(isinstance(key, str) for key in sampler.bc_samplers.keys())
        assert all(isinstance(val, dict) for val in sampler.bc_samplers.values())
        assert all(
            all(isinstance(key, str) for key in val.keys())
            for val in sampler.bc_samplers.values()
        )
        assert all(
            all(isinstance(vv, SurfacicSampler) for vv in val.values())
            for val in sampler.bc_samplers.values()
        )

        assert "boundary" in sampler.bc_samplers.keys()
        assert len(sampler.bc_samplers.keys()) == 1
        assert len(sampler.bc_samplers["boundary"]) == 4

        assert isinstance(sampler.npoints_pre_sampling, dict)
        assert sampler.npoints_pre_sampling == {"interior": 100000}
        assert isinstance(sampler.bc_npoints_pre_sampling, dict)
        assert sampler.bc_npoints_pre_sampling == {
            "boundary": {
                "bc south": 25000,
                "bc east": 25000,
                "bc north": 25000,
                "bc west": 25000,
            }
        }

        sampler = DomainSampler(disk_2d_with_holes)

        assert "interior" in sampler.in_samplers.keys()
        assert len(sampler.in_samplers.keys()) == 1
        assert len(sampler.bc_domains) == 3
        assert "boundary" in sampler.bc_samplers.keys()
        assert len(sampler.bc_samplers.keys()) == 1
        assert len(sampler.bc_samplers["boundary"]) == 3
        assert sampler.npoints_pre_sampling == {"interior": 100000}
        assert sampler.bc_npoints_pre_sampling == {
            "boundary": {
                "bc circle": 33334,
                "bc hole 1 circle": 33333,
                "bc hole 2 circle": 33333,
            }
        }

        sampler = DomainSampler(square_2d_with_subdomains)

        assert "b sq" in sampler.in_samplers.keys()
        assert "sm sq 1" in sampler.in_samplers.keys()
        assert "sm sq 2" in sampler.in_samplers.keys()
        assert len(sampler.in_samplers.keys()) == 3
        assert len(sampler.bc_domains) == 12
        assert "bc outer" in sampler.bc_samplers.keys()
        assert "bc inner" in sampler.bc_samplers.keys()
        assert len(sampler.bc_samplers.keys()) == 2
        assert len(sampler.bc_samplers["bc outer"]) == 4
        assert len(sampler.bc_samplers["bc inner"]) == 8
        assert sampler.npoints_pre_sampling == {
            "b sq": 33334,
            "sm sq 1": 33333,
            "sm sq 2": 33333,
        }
        assert sampler.bc_npoints_pre_sampling == {
            "bc outer": {
                "bc south": 8334,
                "bc east": 8334,
                "bc north": 8334,
                "bc west": 8334,
            },
            "bc inner": {
                "bc sm sq 1 south": 8333,
                "bc sm sq 1 east": 8333,
                "bc sm sq 1 north": 8333,
                "bc sm sq 1 west": 8333,
                "bc sm sq 2 south": 8333,
                "bc sm sq 2 east": 8333,
                "bc sm sq 2 north": 8333,
                "bc sm sq 2 west": 8333,
            },
        }

        sampler = DomainSampler(
            square_2d_covered_with_subdomains, main_domain_fully_covered=True
        )

        assert sampler.main_domain_fully_covered
        assert "sm sq 1" in sampler.in_samplers.keys()
        assert "sm sq 2" in sampler.in_samplers.keys()
        assert len(sampler.in_samplers.keys()) == 2
        assert len(sampler.bc_domains) == 12
        assert "bc outer" in sampler.bc_samplers.keys()
        assert len(sampler.bc_samplers.keys()) == 1
        assert len(sampler.bc_samplers["bc outer"]) == 4
        assert sampler.npoints_pre_sampling == {
            "sm sq 1": 50000,
            "sm sq 2": 50000,
        }
        assert sampler.bc_npoints_pre_sampling == {
            "bc outer": {
                "bc south": 25000,
                "bc east": 25000,
                "bc north": 25000,
                "bc west": 25000,
            },
        }

    def check_samples(self, samples, shapes_dict, sd_dict):
        assert isinstance(samples, dict)
        assert all(isinstance(k, str) for k in samples.keys())
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 1 for v in samples.values())
        assert all(
            v[0].shape == shapes_dict[k]
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            scimba.xp.all(sd_dict[k].is_inside(v[0]))
            for k, v in zip(samples.keys(), samples.values())
        )

    def test_sample(
        self,
        square_2d,
        disk_2d_with_holes,
        square_2d_with_subdomains,
        square_2d_covered_with_subdomains,
    ):
        """Test sample method."""
        key = scimba.random.key(0)

        # Test with square
        sampler = DomainSampler(square_2d)
        key, samples = sampler.sample(key, N_COLLOC)
        shapes_dict = {"interior": (N_COLLOC, 2)}
        sd_dict = {
            "interior": square_2d,
        }
        self.check_samples(samples, shapes_dict, sd_dict)

        sample_func = sampler.build_sample_func(N_COLLOC)
        key, samples = scimba.jit(sample_func)(key)
        self.check_samples(samples, shapes_dict, sd_dict)

        # Test with disk with holes
        sampler = DomainSampler(disk_2d_with_holes)
        key, samples = sampler.sample(key, N_COLLOC)
        shapes_dict = {"interior": (N_COLLOC, 2)}
        sd_dict = {
            "interior": disk_2d_with_holes,
        }
        self.check_samples(samples, shapes_dict, sd_dict)

        sample_func = sampler.build_sample_func(N_COLLOC)
        key, samples = scimba.jit(sample_func)(key)
        self.check_samples(samples, shapes_dict, sd_dict)

        sampler = DomainSampler(square_2d_with_subdomains)
        key, samples = sampler.sample(key, N_COLLOC)
        shapes_dict = {"b sq": (34, 2), "sm sq 1": (33, 2), "sm sq 2": (33, 2)}
        sd_dict = {
            "b sq": square_2d_with_subdomains,
            "sm sq 1": square_2d_with_subdomains.list_subdomains[0],
            "sm sq 2": square_2d_with_subdomains.list_subdomains[1],
        }
        self.check_samples(samples, shapes_dict, sd_dict)

        sample_func = sampler.build_sample_func(N_COLLOC)
        key, samples = scimba.jit(sample_func)(key)
        self.check_samples(samples, shapes_dict, sd_dict)

        sampler = DomainSampler(
            square_2d_covered_with_subdomains, main_domain_fully_covered=True
        )
        key, samples = sampler.sample(key, N_COLLOC)
        shapes_dict = {"sm sq 1": (50, 2), "sm sq 2": (50, 2)}
        sd_dict = {
            "sm sq 1": square_2d_covered_with_subdomains.list_subdomains[0],
            "sm sq 2": square_2d_covered_with_subdomains.list_subdomains[1],
        }
        self.check_samples(samples, shapes_dict, sd_dict)

        sample_func = sampler.build_sample_func(N_COLLOC)
        key, samples = scimba.jit(sample_func)(key)
        self.check_samples(samples, shapes_dict, sd_dict)

    def check_bc_samples(self, samples, shapes_dict):
        assert isinstance(samples, dict)
        assert all(isinstance(k, str) for k in samples.keys())
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 2 for v in samples.values())
        assert all(
            v[0].shape == shapes_dict[k]
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == shapes_dict[k]
            for k, v in zip(samples.keys(), samples.values())
        )

    def test_bc_sample(
        self,
        square_2d,
        disk_2d_with_holes,
        square_2d_with_subdomains,
        square_2d_covered_with_subdomains,
    ):
        """Test bc_sample method."""
        key = scimba.random.key(0)

        # Test with square
        sampler = DomainSampler(square_2d)
        key, samples = sampler.bc_sample(key, N_COLLOC)
        shapes_dict = {"boundary": (N_COLLOC, 2)}
        self.check_bc_samples(samples, shapes_dict)

        bc_sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = scimba.jit(bc_sample_func)(key)
        self.check_bc_samples(samples, shapes_dict)

        # Test with disk with holes
        sampler = DomainSampler(disk_2d_with_holes)
        key, samples = sampler.bc_sample(key, N_COLLOC)
        shapes_dict = {"boundary": (N_COLLOC, 2)}
        self.check_bc_samples(samples, shapes_dict)

        bc_sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = scimba.jit(bc_sample_func)(key)
        self.check_bc_samples(samples, shapes_dict)

        sampler = DomainSampler(square_2d_with_subdomains)
        key, samples = sampler.bc_sample(key, N_COLLOC)
        # print(samples["bc outer"][0].shape)
        shapes_dict = {
            "bc outer": (36, 2),
            "bc inner": (64, 2),
        }
        self.check_bc_samples(samples, shapes_dict)

        bc_sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = scimba.jit(bc_sample_func)(key)
        self.check_bc_samples(samples, shapes_dict)

        sampler = DomainSampler(
            square_2d_covered_with_subdomains, main_domain_fully_covered=True
        )
        key, samples = sampler.bc_sample(key, N_COLLOC)
        shapes_dict = {"bc outer": (100, 2)}
        self.check_bc_samples(samples, shapes_dict)

        bc_sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = scimba.jit(bc_sample_func)(key)
        self.check_bc_samples(samples, shapes_dict)

    def test_invalid_initialization(self, square_2d):
        """Test invalid initialization."""
        # Test invalid npoint_pre_sampling
        with pytest.raises(ValueError):
            DomainSampler(square_2d, npoint_pre_sampling={"invalid": 1})

        # Test invalid bc_npoint_pre_sampling
        with pytest.raises(ValueError):
            DomainSampler(square_2d, bc_npoint_pre_sampling={"invalid": 1})

    def test_sample_pre_sampled_points(self, square_2d_with_subdomains):
        """Test sample_pre_sampled_points method."""
        key = scimba.random.key(0)

        sampler = DomainSampler(
            square_2d_with_subdomains,
            pre_sampling=True,
            npoint_pre_sampling=N_COLLOC_PRE,
        )
        dict_of_ns = {"b sq": 45, "sm sq 1": 44, "sm sq 2": 44}
        shapes_dict_pre = {
            kk: (vv, 2) for kk, vv in zip(dict_of_ns.keys(), dict_of_ns.values())
        }

        sd_dict = {
            "b sq": square_2d_with_subdomains,
            "sm sq 1": square_2d_with_subdomains.list_subdomains[0],
            "sm sq 2": square_2d_with_subdomains.list_subdomains[1],
        }
        assert sampler.pre_sampling
        assert sampler.npoints_pre_sampling == dict_of_ns
        assert hasattr(sampler, "pts")
        self.check_samples(sampler.pts, shapes_dict_pre, sd_dict)

        key, samples = sampler.sample(key, N_COLLOC)
        shapes_dict = {"b sq": (34, 2), "sm sq 1": (33, 2), "sm sq 2": (33, 2)}
        self.check_samples(samples, shapes_dict, sd_dict)

        # check that all points of samples are in sampler.pts
        for ke, val in zip(sampler.pts.keys(), sampler.pts.values()):
            isin_vmap = scimba.vmap(lambda r: (r == val[0]).all(axis=-1).any())
            assert isin_vmap(samples[ke][0]).all()

        sample_func = sampler.build_sample_func(N_COLLOC)
        key, samples = scimba.jit(sample_func)(key)

        self.check_samples(samples, shapes_dict, sd_dict)

        # check that all points of samples are in sampler.pts
        for ke, val in zip(sampler.pts.keys(), sampler.pts.values()):
            isin_vmap = scimba.vmap(lambda r: (r == val[0]).all(axis=-1).any())
            assert isin_vmap(samples[ke][0]).all()

        # switch N_COLLOC and N_COLLOC_PRE
        sampler = DomainSampler(
            square_2d_with_subdomains,
            pre_sampling=True,
            npoint_pre_sampling=N_COLLOC,
        )
        key, samples = sampler.sample(key, N_COLLOC_PRE)
        shapes_dict = {"b sq": (45, 2), "sm sq 1": (44, 2), "sm sq 2": (44, 2)}
        self.check_samples(samples, shapes_dict, sd_dict)

        # check that all points of samples are in sampler.pts
        for ke, val in zip(sampler.pts.keys(), sampler.pts.values()):
            isin_vmap = scimba.vmap(lambda r: (r == val[0]).all(axis=-1).any())
            assert isin_vmap(samples[ke][0]).all()

    def check_bc_pre_samples(self, samples, shapes_dict):
        assert isinstance(samples, dict)
        assert all(isinstance(k, str) for k in samples.keys())
        assert all(isinstance(v, dict) for v in samples.values())

        for k, v in zip(samples.keys(), samples.values()):
            assert all(isinstance(kk, str) for kk in v.keys())
            assert all(isinstance(vv, tuple) for vv in v.values())
            assert all(len(vv) == 2 for vv in v.values())
            assert all(
                vv[0].shape == shapes_dict[k][kk]
                for vv, kk in zip(v.values(), v.keys())
            )
            assert all(
                vv[1].shape == shapes_dict[k][kk]
                for vv, kk in zip(v.values(), v.keys())
            )

    def test_bc_sample_pre_sampled_points(self, square_2d_with_subdomains):
        """Test sample_pre_sampled_points method."""
        key = scimba.random.key(0)

        sampler = DomainSampler(
            square_2d_with_subdomains,
            bc_pre_sampling=True,
            bc_npoint_pre_sampling=N_COLLOC_PRE,
        )
        dict_of_dicts = {
            "bc outer": {
                "bc south": 12,
                "bc east": 11,
                "bc north": 11,
                "bc west": 11,
            },
            "bc inner": {
                "bc sm sq 1 south": 11,
                "bc sm sq 1 east": 11,
                "bc sm sq 1 north": 11,
                "bc sm sq 1 west": 11,
                "bc sm sq 2 south": 11,
                "bc sm sq 2 east": 11,
                "bc sm sq 2 north": 11,
                "bc sm sq 2 west": 11,
            },
        }
        shapes_dict_pre = {
            k: {kk: (vv, 2) for kk, vv in zip(v.keys(), v.values())}
            for k, v in zip(dict_of_dicts.keys(), dict_of_dicts.values())
        }
        assert sampler.bc_pre_sampling
        # print(sampler.bc_npoints_pre_sampling)
        assert sampler.bc_npoints_pre_sampling == dict_of_dicts
        assert hasattr(sampler, "bc_pts_nrs")
        # print(sampler.bc_pts_nrs)
        self.check_bc_pre_samples(sampler.bc_pts_nrs, shapes_dict_pre)

        key, samples = sampler.bc_sample(key, N_COLLOC)
        shapes_dict = {"bc outer": (36, 2), "bc inner": (64, 2)}
        self.check_bc_samples(samples, shapes_dict)

        # check that all points of samples are in sampler.pts
        for ke, val in zip(sampler.bc_pts_nrs.keys(), sampler.bc_pts_nrs.values()):
            points = scimba.xp.concatenate([v[0] for v in val.values()])
            normals = scimba.xp.concatenate([v[1] for v in val.values()])
            isinpts_vmap = scimba.vmap(lambda r: (r == points).all(axis=-1).any())
            isinnrs_vmap = scimba.vmap(lambda r: (r == normals).all(axis=-1).any())
            assert isinpts_vmap(samples[ke][0]).all()
            assert isinnrs_vmap(samples[ke][1]).all()

        bc_sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = scimba.jit(bc_sample_func)(key)

        self.check_bc_samples(samples, shapes_dict)

        # check that all points of samples are in sampler.pts
        for ke, val in zip(sampler.bc_pts_nrs.keys(), sampler.bc_pts_nrs.values()):
            points = scimba.xp.concatenate([v[0] for v in val.values()])
            normals = scimba.xp.concatenate([v[1] for v in val.values()])
            isinpts_vmap = scimba.vmap(lambda r: (r == points).all(axis=-1).any())
            isinnrs_vmap = scimba.vmap(lambda r: (r == normals).all(axis=-1).any())
            assert isinpts_vmap(samples[ke][0]).all()
            assert isinnrs_vmap(samples[ke][1]).all()

        bc_sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = scimba.jit(bc_sample_func)(key)

        # switch N_COLLOC and N_COLLOC_PRE
        sampler = DomainSampler(
            square_2d_with_subdomains,
            bc_pre_sampling=True,
            bc_npoint_pre_sampling=N_COLLOC,
        )

        key, samples = sampler.bc_sample(key, N_COLLOC_PRE)
        shapes_dict = {"bc outer": (45, 2), "bc inner": (88, 2)}
        self.check_bc_samples(samples, shapes_dict)

        # check that all points of samples are in sampler.pts
        for ke, val in zip(sampler.bc_pts_nrs.keys(), sampler.bc_pts_nrs.values()):
            points = scimba.xp.concatenate([v[0] for v in val.values()])
            normals = scimba.xp.concatenate([v[1] for v in val.values()])
            isinpts_vmap = scimba.vmap(lambda r: (r == points).all(axis=-1).any())
            isinnrs_vmap = scimba.vmap(lambda r: (r == normals).all(axis=-1).any())
            assert isinpts_vmap(samples[ke][0]).all()
            assert isinnrs_vmap(samples[ke][1]).all()

    def test_check_and_format_sample_n_argument(self, square_2d_with_subdomains):
        """Test check_and_format_sample_n_argument method."""
        sampler = DomainSampler(Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True))

        # Test with integer
        result = sampler.check_and_format_sample_n_argument(10)
        assert result == {"interior": 10}

        # Test with dictionary
        with pytest.raises(ValueError):
            result = sampler.check_and_format_sample_n_argument(
                {"interior": 10, "bc 0": 5}
            )

        # Test with invalid type
        with pytest.raises(ValueError):
            sampler.check_and_format_sample_n_argument("invalid")

        sampler = DomainSampler(square_2d_with_subdomains)
        result1 = sampler.check_and_format_sample_n_argument(10)
        result2 = sampler.check_and_format_sample_n_argument(
            {"b sq": 4, "sm sq 1": 3, "sm sq 2": 3}
        )
        assert result1 == result2
        # assert result == {"interior": 10}

    # def test_build_n_dict_of_dict_from_int(self, square_2d):
    #     """Test build_n_dict_of_dict_from_int method."""
    #     sampler = DomainSampler(square_2d)

    #     # Test with integer
    #     result = sampler.build_n_dict_of_dict_from_int(10)
    #     assert isinstance(result, dict)
    #     assert "interior" in result
    #     assert isinstance(result["interior"], int)
    #     assert all(
    #         isinstance(v, dict)
    #         for v in result.values() if isinstance(v, dict)
    #     )
    #     assert all(isinstance(k, str) for v in result.values() for k in v.keys())
    #     assert all(isinstance(v, int) for v in result.values() for v in v.values())

    def test_check_and_format_bc_sample_n_argument(self, square_2d_with_subdomains):
        """Test check_and_format_sample_n_argument method."""
        sampler = DomainSampler(Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True))

        test_dict = {
            "boundary": {"bc south": 3, "bc east": 3, "bc north": 2, "bc west": 2}
        }
        # Test with integer
        result = sampler.check_and_format_bc_sample_n_argument(10)
        print(result)
        assert result == test_dict

        result = sampler.check_and_format_bc_sample_n_argument(test_dict)
        assert result == test_dict

        # Test errors
        with pytest.raises(ValueError):
            result = sampler.check_and_format_bc_sample_n_argument({"bc south": 3})

        # with pytest.raises(ValueError):
        #     test_dict["boundary"] = test_dict["boundary"] | {"bc test": 3}
        #     result = sampler.check_and_format_bc_sample_n_argument(test_dict)

        with pytest.raises(ValueError):
            result = sampler.check_and_format_bc_sample_n_argument(
                {"boundary": {"bc south": 3}}
            )

        # Test with invalid type
        with pytest.raises(ValueError):
            sampler.check_and_format_bc_sample_n_argument("invalid")

        # sampler = DomainSampler(square_2d_with_subdomains)
        # result1 = sampler.check_and_format_sample_n_argument(10)
        # result2 = sampler.check_and_format_sample_n_argument(
        #     {"b sq": 4, "sm sq 1": 3, "sm sq 2": 3}
        # )
        # assert result1 == result2


# Tests for TensorizedSampler class
class TestTensorizedSampler:
    """Tests for TensorizedSampler class."""

    def test_initialization(self, square_2d):
        """Test initialization of TensorizedSampler."""
        time_sampler = UniformTimeSampler((1.0, 2.0))
        domain_sampler = DomainSampler(square_2d)
        param_sampler = UniformParametricSampler([(1.2, 2.3), (0.0, 1.0), (0.0, 1.0)])

        samplers = (time_sampler, domain_sampler, param_sampler)
        sampler = TensorizedSampler(
            (time_sampler, domain_sampler, param_sampler), model_type="t_x_mu"
        )
        assert isinstance(sampler.list_sampler, list)
        assert len(sampler.list_sampler) == len(samplers)
        assert all(ls is ts for ls, ts in zip(sampler.list_sampler, samplers))
        assert sampler.n_sampler == 3
        assert sampler.argnums == {"t": 0, "x": 1, "mu": 2}
        assert sampler.indices_other == [0, 2]
        assert sampler.bc
        assert sampler.ic
        assert sampler.data_samplers == {}
        assert sampler.batched_data_samplers == {}

        sampler = TensorizedSampler((time_sampler, param_sampler), model_type="t_mu")
        assert sampler.argnums == {"t": 0, "mu": 1}
        assert sampler.indices_other == [0, 1]
        assert not sampler.bc
        assert sampler.ic

        sampler = TensorizedSampler((domain_sampler,), model_type="x")
        assert sampler.argnums == {"x": 0}
        assert sampler.indices_other == []
        assert sampler.bc
        assert not sampler.ic

        sampler = TensorizedSampler((time_sampler,), model_type="t")
        assert sampler.argnums == {"t": 0}
        assert sampler.indices_other == [0]
        assert not sampler.bc
        assert sampler.ic

        sampler = TensorizedSampler((domain_sampler, param_sampler), model_type="x_mu")
        assert sampler.argnums == {"x": 0, "mu": 1}
        assert sampler.indices_other == [1]
        assert sampler.bc
        assert not sampler.ic

        sampler = TensorizedSampler((time_sampler, domain_sampler), model_type="t_x")
        assert sampler.argnums == {"t": 0, "x": 1}
        assert sampler.indices_other == [0]
        assert sampler.bc
        assert sampler.ic

        with pytest.raises(ValueError):
            TensorizedSampler((time_sampler, param_sampler), model_type="x_mu")

        with pytest.raises(ValueError):
            TensorizedSampler((domain_sampler, domain_sampler), model_type="t_x")

        sampler = TensorizedSampler(
            (domain_sampler, param_sampler), model_type="x_mu", bc=False
        )
        assert not sampler.bc
        assert not sampler.ic

        sampler = TensorizedSampler(
            (time_sampler, domain_sampler), model_type="t_x", bc=False, ic=False
        )
        assert not sampler.bc
        assert not sampler.ic

        t_data = scimba.xp.zeros((N_COLLOC, 1))
        x_data = scimba.xp.zeros((N_COLLOC, 2))
        mu_data = scimba.xp.zeros((N_COLLOC, 3))
        y_data = scimba.xp.zeros((N_COLLOC, 1))
        data_sampler = DataSampler((t_data, x_data, mu_data, y_data))
        sampler = TensorizedSampler(
            (time_sampler, domain_sampler),
            model_type="t_x",
            bc=False,
            ic=False,
            data_samplers={"data": data_sampler},
        )
        assert sampler.data_samplers == {"data": data_sampler}

        residual = CollocDataResidual(data=(t_data, x_data, mu_data, y_data))
        data_samplers: dict[str, DataSampler | DataResidual] = {"data": residual}
        sampler = TensorizedSampler(
            (time_sampler, domain_sampler),
            model_type="t_x",
            bc=False,
            ic=False,
            data_samplers=data_samplers,
        )
        assert set(data_samplers.keys()) == set(sampler.data_samplers.keys())
        assert all(
            isinstance(val, DataSampler) for val in sampler.data_samplers.values()
        )

        with pytest.raises(ValueError):
            TensorizedSampler(
                (time_sampler, domain_sampler),
                model_type="t_x",
                bc=False,
                ic=False,
                data_samplers={"data": data_sampler, "error": t_data},
            )

        with pytest.raises(ValueError):
            TensorizedSampler(
                (time_sampler, domain_sampler, domain_sampler),
                model_type="t_x_y",
                bc=False,
                ic=False,
                data_samplers={"data": data_sampler, "error": t_data},
                domain_vars=["x", "y"],
            )

    def test_in_sample(self, square_2d_with_subdomains):
        """Test in_sample method."""
        key = scimba.random.key(0)

        time_sampler = UniformTimeSampler((1.0, 2.0))
        domain_sampler = DomainSampler(square_2d_with_subdomains)
        param_sampler = UniformParametricSampler([(1.2, 2.3), (0.0, 1.0), (0.0, 1.0)])

        sampler = TensorizedSampler(
            (time_sampler, domain_sampler, param_sampler), model_type="t_x_mu"
        )

        # witness
        key, witness = domain_sampler.sample(key, N_COLLOC)

        # Test the method
        key, samples = sampler.in_sample(key, N_COLLOC)
        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 3 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 1)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[2].shape == (witness[k][0].shape[0], 3)
            for k, v in zip(samples.keys(), samples.values())
        )

        sample_func = sampler.build_in_sample_func(N_COLLOC)
        key, samples = sample_func(key)

        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 3 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 1)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[2].shape == (witness[k][0].shape[0], 3)
            for k, v in zip(samples.keys(), samples.values())
        )

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

        sampler = TensorizedSampler((domain_sampler,), model_type="x")

        # witness
        key, witness = domain_sampler.sample(key, N_COLLOC)

        # Test the method
        key, samples = sampler.in_sample(key, N_COLLOC)
        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 1 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )

        sample_func = sampler.build_in_sample_func(N_COLLOC)
        key, samples = sample_func(key)

        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 1 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

    def test_in_sample_without_x(self):
        """Test in_sample method."""
        key = scimba.random.key(0)

        time_sampler = UniformTimeSampler((1.0, 2.0))
        param_sampler = UniformParametricSampler([(1.2, 2.3), (0.0, 1.0), (0.0, 1.0)])

        sampler = TensorizedSampler((time_sampler, param_sampler), model_type="t_mu")

        # Test the method
        key, samples = sampler.in_sample(key, N_COLLOC)
        assert isinstance(samples, dict)
        assert "interior" in samples.keys() and len(samples.keys()) == 1
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 2 for v in samples.values())
        assert all(
            v[0].shape == (N_COLLOC, 1)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (N_COLLOC, 3)
            for k, v in zip(samples.keys(), samples.values())
        )

        sample_func = sampler.build_in_sample_func(N_COLLOC)
        key, samples = sample_func(key)

        assert isinstance(samples, dict)
        assert "interior" in samples.keys() and len(samples.keys()) == 1
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 2 for v in samples.values())
        assert all(
            v[0].shape == (N_COLLOC, 1)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (N_COLLOC, 3)
            for k, v in zip(samples.keys(), samples.values())
        )

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

        sampler = TensorizedSampler((time_sampler,), model_type="t")

        # Test the method
        key, samples = sampler.in_sample(key, N_COLLOC)
        assert isinstance(samples, dict)
        assert "interior" in samples.keys() and len(samples.keys()) == 1
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 1 for v in samples.values())
        assert all(
            v[0].shape == (N_COLLOC, 1)
            for k, v in zip(samples.keys(), samples.values())
        )

        sample_func = sampler.build_in_sample_func(N_COLLOC)
        key, samples = sample_func(key)

        assert isinstance(samples, dict)
        assert "interior" in samples.keys() and len(samples.keys()) == 1
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 1 for v in samples.values())
        assert all(
            v[0].shape == (N_COLLOC, 1)
            for k, v in zip(samples.keys(), samples.values())
        )

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

    def test_bc_sample(self, square_2d_with_subdomains):
        """Test bc_sample method."""
        key = scimba.random.key(0)

        time_sampler = UniformTimeSampler((1.0, 2.0))
        domain_sampler = DomainSampler(square_2d_with_subdomains)
        param_sampler = UniformParametricSampler([(1.2, 2.3), (0.0, 1.0), (0.0, 1.0)])

        sampler = TensorizedSampler(
            (time_sampler, domain_sampler, param_sampler), model_type="t_x_mu"
        )

        # witness
        key, witness = domain_sampler.bc_sample(key, N_COLLOC)

        # Test the method
        key, samples = sampler.bc_sample(key, N_COLLOC)
        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 4 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 1)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[2].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[3].shape == (witness[k][0].shape[0], 3)
            for k, v in zip(samples.keys(), samples.values())
        )

        sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = sample_func(key)

        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 4 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 1)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[2].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[3].shape == (witness[k][0].shape[0], 3)
            for k, v in zip(samples.keys(), samples.values())
        )

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

        sampler = TensorizedSampler((domain_sampler,), model_type="x")

        # witness
        key, witness = domain_sampler.bc_sample(key, N_COLLOC)

        # Test the method
        key, samples = sampler.bc_sample(key, N_COLLOC)
        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 2 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )

        sample_func = sampler.build_bc_sample_func(N_COLLOC)
        key, samples = sample_func(key)

        assert isinstance(samples, dict)
        assert witness.keys() == samples.keys()
        assert all(isinstance(v, tuple) for v in samples.values())
        assert all(len(v) == 2 for v in samples.values())
        assert all(
            v[0].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )
        assert all(
            v[1].shape == (witness[k][0].shape[0], 2)
            for k, v in zip(samples.keys(), samples.values())
        )

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

    def test_sample(self, square_2d):
        """Test sample method."""
        key = scimba.random.key(0)

        time_sampler = UniformTimeSampler((1.0, 2.0))
        domain_sampler = DomainSampler(square_2d)
        param_sampler = UniformParametricSampler([(1.2, 2.3), (0.0, 1.0), (0.0, 1.0)])

        t_data = scimba.xp.zeros((N_COLLOC, 1))
        x_data = scimba.xp.zeros((N_COLLOC, 2))
        mu_data = scimba.xp.zeros((N_COLLOC, 3))
        y_data = scimba.xp.zeros((N_COLLOC, 1))
        data_sampler = DataSampler((t_data, x_data, mu_data, y_data))

        sampler = TensorizedSampler(
            (time_sampler, domain_sampler, param_sampler),
            model_type="t_x_mu",
            data_samplers={"data": data_sampler},
        )

        key, samples = sampler.sample(key, 10, 20, 30, 40)
        t, x, mu = samples["interior"]
        assert t.shape == (10, 1)
        assert x.shape == (10, 2)
        assert mu.shape == (10, 3)

        t, x, n, mu = samples["boundary"]
        assert t.shape == (20, 1)
        assert x.shape == (20, 2)
        assert n.shape == (20, 2)
        assert mu.shape == (20, 3)

        x, mu = samples["ic interior"]
        assert x.shape == (30, 2)
        assert mu.shape == (30, 3)

        t, x, mu, y = samples["data"]
        assert t.shape == (40, 1)
        assert x.shape == (40, 2)
        assert mu.shape == (40, 3)
        assert y.shape == (40, 1)

        sample_func = sampler.build_sample_func(10, 20, 30, 40)
        key, samples = sample_func(key)

        t, x, mu = samples["interior"]
        assert t.shape == (10, 1)
        assert x.shape == (10, 2)
        assert mu.shape == (10, 3)

        t, x, n, mu = samples["boundary"]
        assert t.shape == (20, 1)
        assert x.shape == (20, 2)
        assert n.shape == (20, 2)
        assert mu.shape == (20, 3)

        x, mu = samples["ic interior"]
        assert x.shape == (30, 2)
        assert mu.shape == (30, 3)

        t, x, mu, y = samples["data"]
        assert t.shape == (40, 1)
        assert x.shape == (40, 2)
        assert mu.shape == (40, 3)
        assert y.shape == (40, 1)

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

        sampler = TensorizedSampler(
            (time_sampler, param_sampler),
            model_type="t_mu",
        )

        key, samples = sampler.sample(key, n=10, n_ic=30)
        t, mu = samples["interior"]
        assert t.shape == (10, 1)
        assert mu.shape == (10, 3)

        (mu,) = samples["ic interior"]
        assert mu.shape == (30, 3)

        sample_func = sampler.build_sample_func(n=10, n_ic=30)
        key, samples = sample_func(key)

        t, mu = samples["interior"]
        assert t.shape == (10, 1)
        assert mu.shape == (10, 3)

        (mu,) = samples["ic interior"]
        assert mu.shape == (30, 3)

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

        sampler = TensorizedSampler(
            (domain_sampler,),
            model_type="x",
        )

        key, samples = sampler.sample(key, n=10, n_bc=20)
        (x,) = samples["interior"]
        assert x.shape == (10, 2)

        x, n = samples["boundary"]
        assert x.shape == (20, 2)
        assert n.shape == (20, 2)

        sample_func = sampler.build_sample_func(n=10, n_bc=20)
        key, samples = sample_func(key)

        (x,) = samples["interior"]
        assert x.shape == (10, 2)

        x, n = samples["boundary"]
        assert x.shape == (20, 2)
        assert n.shape == (20, 2)

        jitted_sample_func = scimba.jit(sample_func)
        jitted_sample_func(key)

    def test_renew_sampler(self, square_2d):
        """Test renew_sampler method."""
        time_sampler = UniformTimeSampler((1.0, 2.0))
        domain_sampler = DomainSampler(square_2d)
        param_sampler = UniformParametricSampler([(1.2, 2.3), (0.0, 1.0), (0.0, 1.0)])

        sampler = TensorizedSampler(
            (time_sampler, domain_sampler, param_sampler), model_type="t_x_mu"
        )

        new_param_sampler = UniformParametricSampler(
            [(1.2, 2.3), (0.0, 1.0), (0.0, 0.5)]
        )
        with pytest.raises(ValueError):
            sampler.renew_sampler(new_param_sampler, "theta")
        sampler.renew_sampler(new_param_sampler, "mu")
        assert sampler.list_sampler[sampler.argnums["t"]] is time_sampler
        assert sampler.list_sampler[sampler.argnums["x"]] is domain_sampler
        assert sampler.list_sampler[sampler.argnums["mu"]] is new_param_sampler


def test_sample_is_uniform_on_a_domain_with_a_hole():
    """The share of points left of x = 1 is the share of the area there."""
    domain = Square2D([(0.0, 2.0), (0.0, 1.0)], is_main_domain=True)
    domain.add_hole(Disk2D((0.5, 0.5), 0.25, is_main_domain=False))
    n = 20_000
    _, samples = DomainSampler(domain).sample(scimba.random.key(1), n)

    x = samples[domain.get_label()][0]
    hole = scimba.xp.pi * 0.25**2
    expected = (1.0 - hole) / (2.0 - hole)
    # Monte Carlo standard deviation ~ sqrt(p (1 - p) / n) = 3.5e-3.
    assert abs(float(scimba.xp.mean(x[:, 0] < 1.0)) - expected) < 0.015
    assert bool(scimba.xp.all(domain.is_inside(x)))


def test_bc_pre_sampling_with_more_points_than_pre_sampled():
    """Asking for more boundary points than were pre-sampled reuses all of them."""
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    sampler = DomainSampler(domain, bc_pre_sampling=True, bc_npoint_pre_sampling=8)
    _, samples = sampler.bc_sample(scimba.random.key(0), 64)

    points = samples["boundary"][0]
    pre = scimba.xp.concatenate([p[0] for p in sampler.bc_pts_nrs["boundary"].values()])
    assert points.shape == (64, 2)
    # Indices are taken modulo the pre-sample: each point comes back 64 / 8 times.
    counts = scimba.xp.sum(
        scimba.xp.all(points[:, None, :] == pre[None, :, :], axis=-1), axis=0
    )
    assert bool(scimba.xp.all(counts == 8))


B_PDES = 3
N_DATA = 5
N_DL = 4


def _batched_antiderivatives(segment, batchable_args):
    """A batch of `B_PDES` anti-derivative models with data `y_i = (i + 1) x_i`.

    As in the anti-derivative DeepONet examples: with `batchable_args=False` the
    models share one grid, stored as numpy (`data_args`); with `True` each
    model has its own points (`data_args_dyn`).
    """
    grid = scimba.xp.linspace(0.0, 1.0, N_DATA)[:, None]
    pdes = []
    for i in range(B_PDES):
        x = grid + 0.01 * i if batchable_args else grid
        pdes.append(
            AntiDerivative1D(
                main_domain=segment,
                data=(x if batchable_args else np.asarray(x), (i + 1.0) * x),
                batchable_args=batchable_args,
            )
        )
    return AntiDerivative1D.create_batch(pdes)


class TestTensorizedSamplerWithBatchedPdes:
    """`set_batched_data_samplers` and the two `..._with_batched_pdes` methods."""

    @pytest.mark.parametrize("batchable_args", [False, True])
    @pytest.mark.parametrize("n_dl", [N_DL, {"data": N_DL}])
    def test_sample_with_batched_pdes(self, segment_1d, batchable_args, n_dl):
        batched_pdes = _batched_antiderivatives(segment_1d, batchable_args)
        sampler = TensorizedSampler([DomainSampler(segment_1d)], model_type="x")

        assert sampler.batched_data_samplers == {}
        sampler.set_batched_data_samplers(batched_pdes.data_residuals)
        assert set(sampler.batched_data_samplers) == {"data"}
        data_sampler = sampler.batched_data_samplers["data"]
        assert isinstance(data_sampler, BatchedDataSampler)
        assert data_sampler.nb_d == N_DATA
        assert data_sampler.batchable_args is batchable_args

        # shared grid: one (n, 1) array; one grid per model: (B, n, 1)
        x_shape = (B_PDES, N_DL, 1) if batchable_args else (N_DL, 1)
        sample_func = scimba.jit(
            sampler.build_sample_with_batched_pdes_func(n=6, n_bc=2, n_dl=n_dl)
        )
        for key, samples in (
            sampler.sample_with_batched_pdes(
                scimba.random.key(0), batched_pdes, n=6, n_bc=2, n_dl=n_dl
            ),
            sample_func(scimba.random.key(0), batched_pdes),
        ):
            assert key.shape == scimba.random.key(0).shape

            assert set(samples) == {"interior", "boundary", "data"}
            assert samples["interior"][0].shape == (6, 1)
            assert samples["boundary"][0].shape == (2, 1)

            x, y = samples["data"]
            assert x.shape == x_shape
            assert y.shape == (B_PDES, N_DL, 1)
            # the same indices are drawn for the arguments and the values
            factors = scimba.xp.arange(1.0, B_PDES + 1.0)[:, None, None]
            assert scimba.xp.allclose(y, factors * x)
