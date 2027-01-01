import numpy as np
import pytest
import torch

from scimba_torch.domain.meshless_domain.base import SurfacicDomain, VolumetricDomain
from scimba_torch.domain.meshless_domain.domain_1d import Point1D, Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D
from scimba_torch.domain.meshless_domain.domain_3d import Sphere3D
from scimba_torch.utils import Mapping


def circle_2D(center, radius):
    center = torch.tensor(center, dtype=torch.get_default_dtype())
    return SurfacicDomain(
        domain_type="Circle2D",
        parametric_domain=Segment1D(low_high=(0.0, 2 * torch.pi)),
        surface=Mapping.circle(center, radius),
    )


def test_init():
    center = [0.0, 0.0]
    circle2D = circle_2D(center, 1.0)

    assert circle2D.domain_type == "Circle2D"
    assert isinstance(circle2D.parametric_domain, VolumetricDomain)
    assert isinstance(circle2D.surface, Mapping)

    assert circle2D.dim_parametric == circle2D.parametric_domain.dim
    assert circle2D.dim == 2

    assert not circle2D.is_mapped
    assert circle2D.dim_postmap == circle2D.dim
    assert isinstance(circle2D.mapping, Mapping)
    # check circle2D.mapping is Identity
    x = torch.rand((10, 1))
    assert torch.equal(circle2D.mapping(x), x)

    assert circle2D.surface_o_mapping is circle2D.surface

    with pytest.raises(AssertionError):
        circle2D = SurfacicDomain(
            domain_type="Circle2D",
            parametric_domain=Segment1D(
                low_high=(0.0, 2 * torch.pi), is_main_domain=True
            ),
            surface=Mapping.circle(torch.tensor(center), 1.0),
        )

    segment1d = Segment1D(low_high=(0.0, 2 * torch.pi), is_main_domain=True)
    mapping = Mapping.segment(torch.tensor([1.0]), torch.tensor([2.0]))
    segment1d.set_mapping(mapping, [[1.0, 1.0 + 2 * torch.pi]])

    with pytest.raises(AssertionError):
        circle2D = SurfacicDomain(
            domain_type="Circle2D",
            parametric_domain=segment1d,
            surface=Mapping.circle(torch.tensor(center), 1.0),
        )


def test_set_mapping():
    center = [1.0, 1.0]
    circle2D = circle_2D(center, 1.0)

    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 2))
    circle2D._set_mapping(mapping)

    assert circle2D.is_mapped
    assert circle2D.dim_postmap == 2
    assert circle2D.mapping is mapping
    assert circle2D.surface_o_mapping is not circle2D.surface

    x = torch.tensor([[0.0]])
    y = torch.tensor([[-1.0, 2.0]])
    assert torch.allclose(circle2D.surface_o_mapping(x), y)


def test_del_mapping():
    center = [1.0, 1.0]
    circle2D = circle_2D(center, 1.0)

    circle2D.del_mapping()

    assert not circle2D.is_mapped
    assert circle2D.dim_postmap == 2
    assert isinstance(circle2D.mapping, Mapping)
    # check circle2D.mapping is Identity ?
    x = torch.rand((10, 1))
    assert torch.equal(circle2D.mapping(x), x)
    assert circle2D.surface_o_mapping is circle2D.surface

    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 2))
    circle2D._set_mapping(mapping)

    circle2D.del_mapping()

    assert not circle2D.is_mapped
    assert circle2D.dim_postmap == 2
    assert isinstance(circle2D.mapping, Mapping)
    # check circle2D.mapping is Identity
    x = torch.rand((10, 1))
    assert torch.equal(circle2D.mapping(x), x)
    assert circle2D.surface_o_mapping is circle2D.surface

    x = torch.tensor([[0.0]])
    y = torch.tensor([[2.0, 1.0]])
    assert torch.allclose(circle2D.surface_o_mapping(x), y)


def test_compute_normals():
    point1D = Point1D(0.0, True)

    test_points = torch.tensor([[0.0]])
    test_values = point1D.compute_normals(test_points)
    test_truth = torch.tensor([[-1.0]])
    assert torch.allclose(test_values, test_truth)

    center = [1.0, 1.0]
    circle2D = circle_2D(center, 1.0)

    test_points = torch.tensor([[0.0], [torch.pi / 2]])
    test_values = circle2D.compute_normals(test_points)
    test_truth = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert torch.allclose(test_values, test_truth)

    center = [1.0, 1.0, 1.0]
    sphere3D = Sphere3D(center, 1.0)

    test_points = torch.tensor([[1.0, 0.0], [0.5, 0.0]])
    test_values = sphere3D.compute_normals(test_points)
    test_truth = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert torch.allclose(test_values, test_truth)

    # test_points = torch.tensor([[0.0, 0.0], [torch.pi/2, 0.0]])
    # test_truth = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_get_sdf():
    center = [1.0, 1.0]
    circle2D = circle_2D(center, 1.0)

    with pytest.raises(NotImplementedError):
        circle2D.get_sdf()

    center = [1.0, 1.0, 1.0]
    sphere3D = Sphere3D(center, 1.0)

    sdf = sphere3D.get_sdf()
    assert sdf(torch.tensor([[2.0, 1.0, 1.0]])) < 1e-5


def test_is_valid_parametric_point_np():
    point = Point1D(1.0, True)  # -> -1
    assert point.is_valid_parametric_point_np([])
    assert point.is_valid_parametric_point_np(-1.0)
    assert not point.is_valid_parametric_point_np(1.0)
    assert point.is_valid_parametric_point_np([-1.0])
    assert not point.is_valid_parametric_point_np([1.0])

    with pytest.raises(ValueError):
        point.is_valid_parametric_point_np([-1.0, -1.0])

    assert point.is_valid_parametric_point_np([[-1.0], [-1.0]])
    assert not point.is_valid_parametric_point_np([[-1.0], [1.0]])

    point = Point1D(1.0, False)  # -> 1
    assert point.is_valid_parametric_point_np(1.0)
    assert not point.is_valid_parametric_point_np(-1.0)
    assert point.is_valid_parametric_point_np([1.0])
    assert not point.is_valid_parametric_point_np([-1.0])

    with pytest.raises(ValueError):
        point.is_valid_parametric_point_np([1.0, 1.0])

    assert point.is_valid_parametric_point_np([[1.0], [1.0]])
    assert not point.is_valid_parametric_point_np([[-1.0], [1.0]])

    circle = Circle2D(torch.tensor([0, 0]), 1.0)
    assert circle.is_valid_parametric_point_np(0.0)
    assert circle.is_valid_parametric_point_np(np.pi)
    assert circle.is_valid_parametric_point_np(2.0 * np.pi)
    assert not circle.is_valid_parametric_point_np(7.0)

    assert circle.is_valid_parametric_point_np([[0.0], [torch.pi]])
    assert not point.is_valid_parametric_point_np([[-1.0], [1.0]])
