import numpy as np
import pytest
import torch

from scimba_torch.domain.meshless_domain.base import SurfacicDomain, VolumetricDomain
from scimba_torch.domain.meshless_domain.domain_1d import Point1D
from scimba_torch.domain.meshless_domain.domain_2d import Segment2D
from scimba_torch.domain.sdf import SignedDistance
from scimba_torch.utils import Mapping


class SegmentSDF(SignedDistance):
    def __init__(self, bounds):
        super(SegmentSDF, self).__init__(dim=1, threshold=0.0)
        self.mid_pt = (bounds[0] + bounds[1]) / 2
        self.half_len = (bounds[1] - bounds[0]) / 2

    def __call__(self, x):
        x = x.flatten()
        return (torch.abs(x - self.mid_pt) - self.half_len)[:, None]


class SquareSDF(SignedDistance):
    def __init__(self, bounds):
        super(SquareSDF, self).__init__(2, threshold=0)
        self.mid_pt = torch.mean(bounds, dim=1)
        self.half_len = (bounds[:, 1] - bounds[:, 0]) / 2

    def __call__(self, x):
        x = x - self.mid_pt
        dist_dir = torch.abs(x) - self.half_len
        return (
            torch.norm(torch.clamp(dist_dir, min=0), dim=1)
            + torch.min(dist_dir.max(dim=1).values, torch.tensor(0.0))
        )[:, None]


def segment_1D(bounds, is_main_domain=True):
    return VolumetricDomain(
        "segment_1D", 1, SegmentSDF(bounds), [bounds], is_main_domain=is_main_domain
    )


def square_2D(bounds, is_main_domain=True):
    bounds = torch.tensor(bounds)
    return VolumetricDomain(
        "square_2D", 2, SquareSDF(bounds), bounds, is_main_domain=is_main_domain
    )


def test_init():
    bounds = [0.0, 1.0]
    segment1d = segment_1D(bounds)

    assert segment1d.domain_type == "segment_1D"
    assert segment1d.dim == 1
    assert isinstance(segment1d.sdf, SegmentSDF)
    assert torch.allclose(segment1d.bounds, torch.tensor([bounds]))
    assert segment1d.bounds.shape == (1, 2)
    assert segment1d.list_bc_domains == []
    assert not segment1d.is_mapped
    assert isinstance(segment1d.mapping, Mapping)
    # check segment1d.mapping is Identity
    x = torch.rand((10, 1))
    assert torch.equal(segment1d.mapping(x), x)

    assert segment1d.dim_postmap == segment1d.dim
    assert torch.allclose(segment1d.bounds_postmap, segment1d.bounds)
    assert segment1d.is_main_domain
    assert segment1d.list_subdomains == []
    assert segment1d.list_holes == []

    segment1d = segment_1D(bounds, False)
    assert not segment1d.is_main_domain

    bounds = [(0.0, 1.0), (-1.0, 1.0)]
    square2d = square_2D(bounds)
    assert square2d.domain_type == "square_2D"
    assert isinstance(square2d.sdf, SquareSDF)
    assert torch.allclose(square2d.bounds, torch.tensor(bounds))
    assert square2d.bounds.shape == (2, 2)
    assert square2d.list_bc_domains == []
    assert not square2d.is_mapped
    assert isinstance(square2d.mapping, Mapping)
    # check square2d.mapping is Identity
    x = torch.rand((10, 2))
    assert torch.equal(square2d.mapping(x), x)

    assert square2d.dim_postmap == square2d.dim
    assert torch.allclose(square2d.bounds_postmap, square2d.bounds)
    assert square2d.is_main_domain
    assert square2d.list_subdomains == []
    assert square2d.list_holes == []


def test_set_mapping():
    bounds = [0.0, 1.0]
    segment1d = segment_1D(bounds, False)
    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))

    with pytest.raises(AssertionError):
        segment1d.set_mapping(mapping, [[1.0, 2.0]])

    segment1d = segment_1D(bounds)
    segment1d_h = segment_1D([0.1, 0.2], False)
    segment1d.add_hole(segment1d_h)

    segment1d_h2 = segment_1D([0.4, 0.5], False)
    segment1d.add_subdomain(segment1d_h2)

    point1d = Point1D(0.0, True)
    segment1d.add_bc_domain(point1d)

    segment1d.set_mapping(mapping, [[1.0, 2.0]])

    assert segment1d.is_mapped
    assert segment1d.dim_postmap == 1
    assert segment1d.mapping == mapping
    assert torch.equal(
        segment1d.bounds_postmap,
        torch.tensor([[1.0, 2.0]], dtype=torch.get_default_dtype()),
    )

    assert segment1d.list_bc_domains[0].is_mapped
    assert segment1d.list_subdomains[0].is_mapped
    assert segment1d.list_holes[0].is_mapped


def test_del_mapping():
    bounds = [0.0, 1.0]
    segment1d = segment_1D(bounds, True)

    segment1d_h = segment_1D([0.1, 0.2], False)
    segment1d.add_hole(segment1d_h)

    segment1d_h2 = segment_1D([0.4, 0.5], False)
    segment1d.add_subdomain(segment1d_h2)

    point1d = Point1D(0.0, True)
    segment1d.add_bc_domain(point1d)

    segment1d.del_mapping()

    assert not segment1d.is_mapped
    assert segment1d.dim_postmap == segment1d.dim
    assert isinstance(segment1d.mapping, Mapping)
    # check segment1d.mapping is Identity
    x = torch.rand((10, 1))
    assert torch.equal(segment1d.mapping(x), x)

    assert segment1d.bounds_postmap is segment1d.bounds
    assert not segment1d.list_bc_domains[0].is_mapped
    assert not segment1d.list_subdomains[0].is_mapped
    assert not segment1d.list_holes[0].is_mapped

    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))

    segment1d.set_mapping(mapping, [[1.0, 2.0]])

    segment1d.del_mapping()

    assert not segment1d.is_mapped
    assert segment1d.dim_postmap == segment1d.dim
    assert isinstance(segment1d.mapping, Mapping)
    # check segment1d.mapping is Identity
    x = torch.rand((10, 1))
    assert torch.equal(segment1d.mapping(x), x)
    assert segment1d.bounds_postmap is segment1d.bounds
    assert not segment1d.list_bc_domains[0].is_mapped
    assert not segment1d.list_subdomains[0].is_mapped
    assert not segment1d.list_holes[0].is_mapped


def test_add_bc_domain():
    square2d = square_2D([(0.0, 1.0), (-1.0, 1.0)])

    segment2d = Segment2D(torch.tensor([0.0, -1.0]), torch.tensor([1.0, -1.0]))

    square2d.add_bc_domain(segment2d)
    assert len(square2d.list_bc_domains) == 1
    assert square2d.list_bc_domains[0] is segment2d
    assert not square2d.list_bc_domains[0].is_mapped

    segment2d_2 = Segment2D(torch.tensor([1.0, -1.0]), torch.tensor([1.0, 1.0]))

    square2d.add_bc_domain(segment2d_2)
    assert len(square2d.list_bc_domains) == 2
    assert square2d.list_bc_domains[1] is segment2d_2
    assert not square2d.list_bc_domains[1].is_mapped

    square2d = square_2D([(0.0, 1.0), (-1.0, 1.0)])
    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 3))
    square2d.set_mapping(mapping, [(-3.0, 3.0), (-3.0, 3.0)])

    square2d.add_bc_domain(segment2d)
    assert len(square2d.list_bc_domains) == 1
    assert square2d.list_bc_domains[0] is segment2d
    assert square2d.list_bc_domains[0].is_mapped


def test_add_subdomain():
    segment1d_m = segment_1D([0.0, 1.0], False)
    segment1d_h1 = segment_1D([0.1, 0.2], True)

    with pytest.raises(AssertionError):
        segment1d_m.add_subdomain(segment1d_h1)

    segment1d_m = segment_1D([0.0, 1.0], True)

    with pytest.raises(AssertionError):
        segment1d_m.add_subdomain(segment1d_h1)

    square2d_h2 = square_2D([(0.0, 1.0), (-1.0, 1.0)], False)

    with pytest.raises(AssertionError):
        segment1d_m.add_subdomain(square2d_h2)

    segment1d_h1 = segment_1D([0.1, 0.2], False)

    segment1d_m.add_subdomain(segment1d_h1)
    assert len(segment1d_m.list_subdomains) == 1
    assert not segment1d_m.list_subdomains[0].is_mapped
    assert segment1d_m.list_subdomains[0] is segment1d_h1

    segment1d_h2 = segment_1D([0.4, 0.5], False)

    segment1d_m.add_subdomain(segment1d_h2)
    assert len(segment1d_m.list_subdomains) == 2
    assert segment1d_m.list_subdomains[1] is segment1d_h2

    segment1d_m2 = segment_1D([0.0, 1.0], True)
    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d_m2.set_mapping(mapping, [[1.0, 2.0]])

    segment1d_h1 = segment_1D([0.1, 0.2], False)
    segment1d_m2.add_subdomain(segment1d_h1)
    assert segment1d_m2.list_subdomains[0].is_mapped


def test_add_hole():
    segment1d_m = segment_1D([0.0, 1.0], False)
    segment1d_h1 = segment_1D([0.1, 0.2], True)

    with pytest.raises(AssertionError):
        segment1d_m.add_hole(segment1d_h1)

    segment1d_m = segment_1D([0.0, 1.0], True)

    with pytest.raises(AssertionError):
        segment1d_m.add_hole(segment1d_h1)

    segment1d_h1 = segment_1D([0.1, 0.2], False)

    square2d_h2 = square_2D([(0.0, 1.0), (-1.0, 1.0)], False)

    with pytest.raises(AssertionError):
        segment1d_m.add_hole(square2d_h2)

    segment1d_m.add_hole(segment1d_h1)
    assert len(segment1d_m.list_holes) == 1
    assert not segment1d_m.list_holes[0].is_mapped
    assert segment1d_m.list_holes[0] is segment1d_h1

    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d_m2 = segment_1D([0.0, 1.0], True)
    segment1d_h2 = segment_1D([0.1, 0.2], False)
    segment1d_m2.set_mapping(mapping, [[1.0, 2.0]])
    segment1d_m2.add_hole(segment1d_h2, False)
    assert not segment1d_h2.is_mapped
    assert len(segment1d_m2.list_holes) == 1
    assert segment1d_m2.list_holes[0] is segment1d_h2

    segment1d_h3 = segment_1D([0.1, 0.2], False)
    segment1d_m2.add_hole(segment1d_h3, True)
    assert segment1d_h3.is_mapped
    assert len(segment1d_m2.list_holes) == 2
    assert segment1d_m2.list_holes[1] is segment1d_h3


def test_has_bc_domain():
    segment1d_m = segment_1D([0.0, 1.0], True)
    assert not segment1d_m.has_bc_domain

    point1d = Point1D(0.0, True)
    segment1d_m.add_bc_domain(point1d)
    assert segment1d_m.has_bc_domain


class Segment1D(VolumetricDomain):
    def __init__(
        self,
        low_high,
        is_main_domain=True,
    ):
        bounds = low_high
        if not isinstance(low_high, torch.Tensor):
            bounds = torch.tensor([low_high], dtype=torch.get_default_dtype())

        super(Segment1D, self).__init__(
            domain_type="Segment1D",
            dim=1,
            sdf=SegmentSDF(bounds[0]),
            bounds=bounds,
            is_main_domain=is_main_domain,
        )

    def full_bc_domain(self):
        return [Point1D(self.bounds[0, 0], True), Point1D(self.bounds[0, 1], False)]


def test_full_bc_domain():
    segment1d_m = segment_1D([0.0, 1.0], True)

    with pytest.raises(NotImplementedError):
        segment1d_m.full_bc_domain()

    segment1d_m = Segment1D([0.0, 1.0], True)

    res = segment1d_m.full_bc_domain()
    assert len(res) == 2


def test_get_all_bc_domains():
    # not main domain with bc_domain
    segment1d_m = Segment1D([0.0, 1.0], False)
    point1d = Point1D(0.0, True)
    segment1d_m.add_bc_domain(point1d)
    res = segment1d_m.get_all_bc_domains()
    assert isinstance(res, list)
    assert len(res) == 1
    assert all(isinstance(re, SurfacicDomain) for re in res)
    assert res[0] is point1d

    # not main domain with no bc_domain
    segment1d_m = Segment1D([0.0, 1.0], False)
    res = segment1d_m.get_all_bc_domains()
    assert isinstance(res, list)
    assert len(res) == 2
    assert all(isinstance(re, SurfacicDomain) for re in res)

    # main domain with subdomains and holes
    segment1d_m = Segment1D([0.0, 1.0], True)
    segment1d_h = Segment1D([0.1, 0.2], False)
    segment1d_m.add_hole(segment1d_h)

    segment1d_h2 = Segment1D([0.4, 0.5], False)
    segment1d_m.add_subdomain(segment1d_h2)

    t_res = segment1d_m.get_all_bc_domains()
    assert isinstance(t_res, tuple)
    assert len(t_res) == 3

    for res in t_res:
        assert isinstance(res, list)
        assert len(res) == 2
        assert all(isinstance(re, SurfacicDomain) for re in res)


def test_map_to_pre_map():
    segment1d_m = segment_1D([0.0, 1.0], True)

    x = torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5])

    assert torch.equal(x, segment1d_m._map_to_pre_map(x))

    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d_m.set_mapping(mapping, [[1.0, 2.0]])

    # with pytest.raises(ValueError):
    #     segment1d_m._map_to_pre_map(x)
    x = torch.rand((10, 1))
    y = mapping(x)
    x_recov = segment1d_m._map_to_pre_map(y)
    assert torch.allclose(x, x_recov)

    square2d = square_2D([(0.0, 1.0), (0.0, 1.0)])
    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 2))
    square2d.set_mapping(mapping, [(-3.0, 3.0), (-3.0, 3.0)])

    x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = torch.tensor([[0.0, 0.0], [0.0, -1.0], [1.0, 0.0]])

    assert torch.allclose(square2d._map_to_pre_map(x), y)


def test_get_extended_bounds():
    segment1d_m = segment_1D([0.0, 1.0], True)

    res = segment1d_m.get_extended_bounds()
    assert isinstance(res, np.ndarray)
    assert res.shape == segment1d_m.bounds.shape
    assert np.all(res == np.array([-0.025, 1.025]))

    square2d = square_2D([(0.0, 1.0), (-1.0, 1.0)])
    res = square2d.get_extended_bounds()
    assert isinstance(res, np.ndarray)
    assert res.shape == square2d.bounds.shape
    assert np.all(res == np.array([(-0.05, 1.05), (-1.05, 1.05)]))

    square2d = square_2D([(0.0, 1.0), (-1.0, 1.0)])
    res = square2d.get_extended_bounds(0.1)
    assert isinstance(res, np.ndarray)
    assert res.shape == square2d.bounds.shape
    assert np.all(res == np.array([(-0.1, 1.1), (-1.1, 1.1)]))


def test_get_extended_bounds_postmap():
    segment1d_m = segment_1D([0.0, 1.0], True)
    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d_m.set_mapping(mapping, [[1.0, 2.0]])

    res = segment1d_m.get_extended_bounds_postmap()
    assert isinstance(res, np.ndarray)
    assert res.shape == segment1d_m.bounds.shape
    assert np.all(res == np.array([1.0 - 0.025, 2.025]))


def test_is_inside():
    bounds = [0.0, 1.0]
    segment1d = segment_1D(bounds)

    test_points = torch.tensor([[-0.5], [0.0], [0.5], [1.0], [1.5]])
    test_truth = torch.tensor([False, False, True, False, False])
    test_value = segment1d.is_inside(test_points)

    assert torch.equal(test_value, test_truth)

    segment1d_h = Segment1D([0.25, 0.5], False)
    segment1d.add_hole(segment1d_h)

    test_points = torch.tensor([[0.0], [0.1], [0.25], [0.4], [0.5], [0.6]])
    test_truth = torch.tensor([False, True, False, False, False, True])
    test_value = segment1d.is_inside(test_points)

    assert torch.equal(test_value, test_truth)

    # map the domain
    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d.set_mapping(mapping, [[1.0, 2.0]])

    test_points = torch.tensor([[0.0], [0.1], [0.25], [0.4], [0.5], [0.6]])
    test_truth = torch.tensor([False, True, False, False, False, True])
    test_value = segment1d.is_inside(test_points)

    assert torch.equal(test_value, test_truth)

    segment1d_h2 = Segment1D([1.7, 1.8], False)
    segment1d.add_hole(segment1d_h2, copy_mapping=False)

    test_points = torch.tensor([[0.4], [0.5], [0.6], [0.75], [0.9]])
    test_truth = torch.tensor([False, False, True, False, True])
    test_value = segment1d.is_inside(test_points)

    assert torch.equal(test_value, test_truth)


def test_is_outside_torch_np():
    bounds = [0.0, 1.0]
    segment1d = segment_1D(bounds)

    test_points = torch.tensor([[-0.5], [0.0], [0.5], [1.0], [1.5]])
    test_truth = torch.tensor([True, False, False, False, True])
    test_value = segment1d.is_outside(test_points)

    assert torch.equal(test_value, test_truth)

    test_points_np = test_points.detach().cpu().numpy()
    test_truth_np = test_truth.detach().cpu().numpy()
    test_value_np = segment1d.is_outside_np(test_points_np)

    assert np.all(test_value_np == test_truth_np)

    segment1d_h = Segment1D([0.25, 0.5], False)
    segment1d.add_hole(segment1d_h)

    test_points = torch.tensor([[0.0], [0.1], [0.25], [0.4], [0.5], [0.6]])
    test_truth = torch.tensor([False, False, False, True, False, False])
    test_value = segment1d.is_outside(test_points)

    assert torch.equal(test_value, test_truth)

    # map the domain
    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d.set_mapping(mapping, [[1.0, 2.0]])

    test_points = torch.tensor([[0.0], [0.1], [0.25], [0.4], [0.5], [0.6]])
    test_truth = torch.tensor([False, False, False, True, False, False])
    test_value = segment1d.is_outside(test_points)

    assert torch.equal(test_value, test_truth)

    segment1d_h2 = Segment1D([1.7, 1.8], False)
    segment1d.add_hole(segment1d_h2, copy_mapping=False)

    test_points = torch.tensor([[0.4], [0.5], [0.6], [0.75], [0.9]])
    test_truth = torch.tensor([True, False, False, True, False])
    test_value = segment1d.is_outside(test_points)

    assert torch.equal(test_value, test_truth)


def test_is_on_boundary():
    bounds = [0.0, 1.0]
    segment1d = segment_1D(bounds)

    test_points = torch.tensor([[-0.5], [0.0], [0.5], [1.0], [1.5]])
    test_truth = torch.tensor([False, True, False, True, False])
    test_value = segment1d.is_on_boundary(test_points)

    assert torch.equal(test_value, test_truth)

    test_points = torch.tensor([[-0.001], [-0.0001], [-0.00001], [0.0]])
    test_truth = torch.tensor([False, True, True, True])
    test_value = segment1d.is_on_boundary(test_points, tol=1e-4)

    assert torch.equal(test_value, test_truth)

    test_points = torch.tensor([[-0.001], [-0.0001], [-0.00001], [0.0]])
    test_truth = torch.tensor([False, False, True, True])
    test_value = segment1d.is_on_boundary(test_points, tol=1e-5)

    assert torch.equal(test_value, test_truth)

    # map the domain
    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d.set_mapping(mapping, [[1.0, 2.0]])

    segment1d_h = Segment1D([0.25, 0.5], False)
    segment1d.add_hole(segment1d_h)

    segment1d_h2 = Segment1D([1.7, 1.8], False)
    segment1d.add_hole(segment1d_h2, copy_mapping=False)

    test_points = torch.tensor([[0.0], [0.25], [0.5], [0.7], [0.8], [1.0]])
    test_truth = torch.tensor([True, True, True, True, True, True])
    test_value = segment1d.is_on_boundary(test_points)

    assert torch.equal(test_value, test_truth)


def test_is_inside_postmap_torch_np():
    square2d = square_2D([(0.0, 1.0), (0.0, 1.0)])
    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 2))
    square2d.set_mapping(mapping, [(-1.0, 0.0), (0.0, 1.0)])

    test_points = torch.tensor([[0.0, 0.0], [-0.5, 0.5], [-0.5, 1.5]])
    test_truth = torch.tensor([False, True, False])
    test_value = square2d.is_inside_postmap(test_points)

    assert torch.equal(test_value, test_truth)

    test_points_np = test_points.detach().cpu().numpy()
    test_truth_np = test_truth.detach().cpu().numpy()
    test_value_np = square2d.is_inside_postmap_np(test_points_np)

    assert np.all(test_value_np == test_truth_np)


def test_is_outside_postmap_torch_np():
    square2d = square_2D([(0.0, 1.0), (0.0, 1.0)])
    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 2))
    square2d.set_mapping(mapping, [(-1.0, 0.0), (0.0, 1.0)])

    test_points = torch.tensor([[0.0, 0.0], [-0.5, 0.5], [-0.5, 1.5]])
    test_truth = torch.tensor([False, False, True])
    test_value = square2d.is_outside_postmap(test_points)

    assert torch.equal(test_value, test_truth)

    test_points_np = test_points.detach().cpu().numpy()
    test_truth_np = test_truth.detach().cpu().numpy()
    test_value_np = square2d.is_outside_postmap_np(test_points_np)

    assert np.all(test_value_np == test_truth_np)


def test_is_on_boundary_postmap():
    square2d = square_2D([(0.0, 1.0), (0.0, 1.0)])
    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 2))
    square2d.set_mapping(mapping, [(-1.0, 0.0), (0.0, 1.0)])

    test_points = torch.tensor([[0.0, 0.0], [-0.5, 0.5], [-0.5, 1.5]])
    test_truth = torch.tensor([True, False, False])
    test_value = square2d.is_on_boundary_postmap(test_points)

    assert torch.equal(test_value, test_truth)
