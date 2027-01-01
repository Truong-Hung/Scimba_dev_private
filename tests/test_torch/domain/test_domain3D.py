import pytest
import torch

from scimba_torch.domain.meshless_domain.domain_3d import (
    Cube3D,
    Cylinder3D,
    Disk3D,
    Sphere3D,
    Square3D,
)
from scimba_torch.utils.mapping import Mapping


def test_Cube3D():
    lim_x = (-1, 1)
    lim_y = (2, 4)
    lim_z = (0, 1)
    domain = Cube3D([lim_x, lim_y, lim_z])

    res1 = domain.is_inside_postmap(torch.tensor([0.0, 2.1, 0.5]).reshape(1, 3))
    res2 = domain.is_outside_postmap(torch.tensor([1.0, 0.4, 0.5]).reshape(1, 3))
    res3 = domain.is_on_boundary(
        torch.tensor([-1.0, 2.0, 0.000001]).reshape(1, 3), tol=1e-3
    )
    assert res1[0]
    assert res2[0]
    assert res3[0]

    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 6

    lim_x = (0.0, 1.0)
    lim_y = (0.0, 1.0)
    lim_z = (0.0, 1.0)
    domain = Cube3D([lim_x, lim_y, lim_z], True)
    mapping = Mapping.rot_3d(
        torch.tensor([0.0, 0.0, 1.0]), torch.pi / 2, torch.tensor([0.0, 0.0, 0.0])
    )
    domain.set_mapping(mapping, torch.tensor([[-1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))

    res1 = domain.is_inside_postmap(torch.tensor([-0.5, 0.5, 0.5]).reshape(1, 3))
    assert res1[0]

    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 6


def test_Disk3D():
    domain = Disk3D([0.0, 0.0, 0.0], 1.0, True)
    res1 = domain.is_inside_postmap(torch.tensor([[0.0, 0.0, 0.0]]))
    assert res1[0]

    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 1

    mapping = Mapping.rot_3d(
        torch.tensor([0.0, 0.0, 1.0]), torch.pi / 2, torch.tensor([0.0, 0.0, 0.0])
    )
    domain.set_mapping(mapping, torch.tensor([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]))

    res1 = domain.is_inside_postmap(torch.tensor([[0.0, 0.0, 0.0]]))
    assert res1[0]

    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 1


def test_Cylinder3D():
    domain = Cylinder3D(1.0, 1.0, True)
    res1 = domain.is_inside_postmap(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]]))
    assert (not res1[0]) and res1[1]

    # TODO : Virgile write some test for cylinder boundary
    # with pytest.raises(NotImplementedError):
    #     domain.full_bc_domain()


def test_Sphere3D():
    domain = Sphere3D([0.1, 2.0, 3.0], 1.42)

    test_points = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
    test_values = domain.surface(test_points)
    test_truth = (
        torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        * domain.radius
        + domain.center
    )
    assert torch.allclose(test_values, test_truth)

    test_values = domain.compute_normals(test_points)
    test_truth = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert torch.allclose(test_values, test_truth)

    test_points = torch.rand((100, 2))  # in [0, 1[
    test_points[:, 1] *= 2.0 * torch.pi  # in [0, 2*pi[
    test_truth = (1.0 / domain.radius) * (domain.surface(test_points) - domain.center)
    test_values = domain.compute_normals(test_points)
    assert torch.allclose(test_values, test_truth)

    sdf = domain.get_sdf()
    assert sdf(torch.tensor([[1.0, 0.0, 0.0]]) * domain.radius + domain.center) < 1e-5


def test_Square3D():
    domain = Square3D([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])

    test_points = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
    test_values = domain.surface(test_points)
    test_truth = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]])

    assert torch.allclose(test_values, test_truth)

    test_values = domain.compute_normals(test_points)
    test_truth = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])

    assert torch.allclose(test_values, test_truth)

    with pytest.raises(NotImplementedError):
        domain.get_sdf()
