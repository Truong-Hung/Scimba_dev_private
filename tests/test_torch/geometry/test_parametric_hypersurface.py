import torch

from scimba_torch.domain.meshless_domain.base import SurfacicDomain
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_nd import HypercubeND
from scimba_torch.geometry.parametric_hypersurface import ParametricHyperSurface
from scimba_torch.integration.monte_carlo import SurfacicSampler
from scimba_torch.utils.mapping import Mapping


def circle_2d_func(
    t: torch.Tensor, center: torch.Tensor = torch.zeros((2,)), radius: float = 1.0
) -> torch.Tensor:
    return center + torch.cat((torch.cos(t), torch.sin(t)), dim=-1)


def sphere_3d_func(
    t: torch.Tensor, center: torch.Tensor = torch.zeros((3,)), radius: float = 1.0
) -> torch.Tensor:
    theta = torch.acos(1 - 2 * t[..., 0])
    return (
        center
        + torch.stack(
            [
                torch.cos(theta),
                torch.sin(theta) * torch.cos(t[..., 1]),
                torch.sin(theta) * torch.sin(t[..., 1]),
            ],
            dim=-1,
        )
        * radius
    )


def test_parametric_hypersurface():
    circle_2d_mapping = Mapping(1, 2, circle_2d_func)
    circle_2d = ParametricHyperSurface([(0.0, 2 * torch.pi)], circle_2d_mapping)

    assert isinstance(circle_2d, SurfacicDomain)
    assert circle_2d.domain_type == "hypersurface"
    assert isinstance(circle_2d.parametric_domain, HypercubeND)
    assert circle_2d.surface is circle_2d_mapping
    assert circle_2d.dim_parametric == 1
    assert circle_2d.dim == 2
    assert not circle_2d.is_mapped
    assert isinstance(circle_2d.sampler, SurfacicSampler)

    param_dom = Segment1D((0.0, 2 * torch.pi))
    circle_2d = ParametricHyperSurface(param_dom, circle_2d_mapping)

    assert isinstance(circle_2d, SurfacicDomain)
    assert circle_2d.domain_type == "hypersurface"
    assert isinstance(circle_2d.parametric_domain, Segment1D)
    assert circle_2d.surface is circle_2d_mapping
    assert circle_2d.dim_parametric == 1
    assert circle_2d.dim == 2
    assert not circle_2d.is_mapped
    assert isinstance(circle_2d.sampler, SurfacicSampler)

    sphere_3d_mapping = Mapping(2, 3, sphere_3d_func)
    sphere_3d = ParametricHyperSurface(
        [(0.0, 1.0), (0.0, 2 * torch.pi)], sphere_3d_mapping
    )

    assert isinstance(sphere_3d, SurfacicDomain)
    assert isinstance(sphere_3d.sampler, SurfacicSampler)


def test_parametric_hypersurface_sample():
    torch.manual_seed(0)
    nbpoints = 10

    # @@@@@@@@@@@@@@@@@@@@@ circle
    circle_2d_mapping = Mapping(1, 2, circle_2d_func)
    circle_2d = ParametricHyperSurface([(0.0, 2 * torch.pi)], circle_2d_mapping)

    pointsnormals = circle_2d.sample(nbpoints)
    assert isinstance(pointsnormals, tuple) and len(pointsnormals) == 2
    assert all(isinstance(pn, torch.Tensor) for pn in pointsnormals)

    points, normals = pointsnormals[0], pointsnormals[1]

    # must hold for any parametric curve
    assert points.shape == (nbpoints, 2)
    assert normals.shape == (nbpoints, 2)
    assert torch.allclose(
        torch.linalg.norm(normals, dim=-1), torch.ones(nbpoints, dtype=torch.float64)
    )

    # holds for circle, shperes ...
    assert torch.allclose(
        torch.linalg.norm(points, dim=-1), torch.ones(nbpoints, dtype=torch.float64)
    )
    assert torch.allclose(points, normals)

    param_dom = Segment1D((0.0, 2 * torch.pi))
    circle_2d = ParametricHyperSurface(param_dom, circle_2d_mapping)

    points, normals = circle_2d.sample(nbpoints)

    # must hold for any parametric curve
    assert points.shape == (nbpoints, 2)
    assert normals.shape == (nbpoints, 2)
    assert torch.allclose(
        torch.linalg.norm(normals, dim=-1), torch.ones(nbpoints, dtype=torch.float64)
    )

    # holds for circle, shperes ...
    assert torch.allclose(
        torch.linalg.norm(points, dim=-1), torch.ones(nbpoints, dtype=torch.float64)
    )
    assert torch.allclose(points, normals)

    # @@@@@@@@@@@@@@@@@@@@@ sphere
    sphere_3d_mapping = Mapping(2, 3, sphere_3d_func)
    sphere_3d = ParametricHyperSurface(
        [(0.0, 1.0), (0.0, 2 * torch.pi)], sphere_3d_mapping
    )

    pointsnormals = sphere_3d.sample(nbpoints)
    assert isinstance(pointsnormals, tuple) and len(pointsnormals) == 2
    assert all(isinstance(pn, torch.Tensor) for pn in pointsnormals)

    points, normals = pointsnormals[0], pointsnormals[1]

    # must hold for any parametric curve
    assert points.shape == (nbpoints, 3)
    assert normals.shape == (nbpoints, 3)
    assert torch.allclose(
        torch.linalg.norm(normals, dim=-1), torch.ones(nbpoints, dtype=torch.float64)
    )

    # holds for circle, shperes ...
    assert torch.allclose(
        torch.linalg.norm(points, dim=-1), torch.ones(nbpoints, dtype=torch.float64)
    )
    assert torch.allclose(points, normals)


def test_parametric_hypersurface_estimate_bounding_box():
    torch.manual_seed(0)

    circle_2d_mapping = Mapping(1, 2, circle_2d_func)
    circle_2d = ParametricHyperSurface([(0.0, 2 * torch.pi)], circle_2d_mapping)

    bb = circle_2d.estimate_bounding_box()
    assert isinstance(bb, torch.Tensor)
    assert bb.shape == (2, 2)
    assert bb.dtype is torch.get_default_dtype()
    assert bb.device == torch.get_default_device()

    sphere_3d_mapping = Mapping(2, 3, sphere_3d_func)
    sphere_3d = ParametricHyperSurface(
        [(0.0, 1.0), (0.0, 2 * torch.pi)], sphere_3d_mapping
    )

    bb = sphere_3d.estimate_bounding_box()
    assert isinstance(bb, torch.Tensor)
    assert bb.shape == (3, 2)
    assert bb.dtype is torch.get_default_dtype()
    assert bb.device == torch.get_default_device()


def test_bean_2d():
    bean_2d = ParametricHyperSurface.bean_2d()

    assert isinstance(bean_2d, ParametricHyperSurface)
    assert isinstance(bean_2d, SurfacicDomain)
    assert bean_2d.domain_type == "hypersurface"
    assert isinstance(bean_2d.parametric_domain, HypercubeND)
    assert isinstance(bean_2d.surface, Mapping)
    assert bean_2d.dim_parametric == 1
    assert bean_2d.dim == 2
    assert not bean_2d.is_mapped
    assert isinstance(bean_2d.sampler, SurfacicSampler)


def test_bean_2d_sample():
    torch.manual_seed(0)
    nbpoints = 10

    bean_2d = ParametricHyperSurface.bean_2d()
    pointsnormals = bean_2d.sample(nbpoints)
    assert isinstance(pointsnormals, tuple) and len(pointsnormals) == 2
    assert all(isinstance(pn, torch.Tensor) for pn in pointsnormals)

    points, normals = pointsnormals[0], pointsnormals[1]

    # must hold for any parametric curve
    assert points.shape == (nbpoints, 2)
    assert normals.shape == (nbpoints, 2)
    assert torch.allclose(
        torch.linalg.norm(normals, dim=-1), torch.ones(nbpoints, dtype=torch.float64)
    )


def test_bean_2d_estimate_bounding_box():
    torch.manual_seed(0)

    bean_2d = ParametricHyperSurface.bean_2d()

    bb = bean_2d.estimate_bounding_box()
    assert isinstance(bb, torch.Tensor)
    assert bb.shape == (2, 2)
    assert bb.dtype is torch.get_default_dtype()
    assert bb.device == torch.get_default_device()
