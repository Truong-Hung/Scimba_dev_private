import torch

from scimba_torch.domain.meshless_domain.domain_2d import (
    Circle2D,
    Disk2D,
    Polygon2D,
    Segment2D,
    Square2D,
)
from scimba_torch.utils.mapping import Mapping


def test_Square2D():
    domain = Square2D([(-1.0, 1.0), (2.0, 4.0)], True)
    res1 = domain.is_inside(torch.tensor([0.1, 3.0]).reshape(1, 2))
    res2 = domain.is_outside(torch.tensor([0.1, 5.0]).reshape(1, 2))
    res3 = domain.is_on_boundary(torch.tensor([-1.0, 3.0]).reshape(1, 2), tol=1e-4)
    res4 = domain.is_on_boundary(torch.tensor([0.0, 2.0]).reshape(1, 2), tol=1e-4)
    assert res1[0]
    assert res2[0]
    assert res3[0]
    assert res4[0]

    mapping = Mapping.rot_2d(torch.tensor(torch.pi / 2))
    domain.set_mapping(mapping, [(-1.0, 0.0), (0.0, 1.0)])

    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 4
    assert all(isinstance(bc, Segment2D) for bc in bc_domains)


def test_Polygon2D():
    vertices = [(0, 0), (1, 0), (1.5, 0.5), (1, 1), (0, 1)]
    domain = Polygon2D(vertices, is_main_domain=True)

    lim_x = (
        torch.tensor(vertices)[:, 0].min() - 0.1,
        torch.tensor(vertices)[:, 0].max() + 0.1,
    )
    lim_y = (
        torch.tensor(vertices)[:, 1].min() - 0.1,
        torch.tensor(vertices)[:, 1].max() + 0.1,
    )

    bounds = (min(lim_x[0], lim_y[0]), max(lim_x[1], lim_y[1]))
    domain.set_mapping(Mapping.rot_2d(torch.tensor(torch.pi / 3)), [bounds, bounds])

    res1 = domain.is_inside_postmap(torch.tensor([-0.2, 0.8]).reshape(1, 2))
    res2 = domain.is_outside_postmap(torch.tensor([1.0, 0.4]).reshape(1, 2))
    res3 = domain.is_on_boundary(torch.tensor([0.5, 0.0005]).reshape(1, 2), tol=1e-2)
    assert res1[0]
    assert res2[0]
    assert res3[0]

    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 5
    assert all(isinstance(bc, Segment2D) for bc in bc_domains)


def test_Disk2D():
    domain = Disk2D(center=torch.tensor([0.1, 0.1]), radius=0.5, is_main_domain=True)

    res1 = domain.is_inside(torch.tensor([0.2, 0.3]).reshape(1, 2))
    res2 = domain.is_outside(torch.tensor([0.1, 2.0]).reshape(1, 2))
    res3 = domain.is_on_boundary(torch.tensor([-0.4, 0.1]).reshape(1, 2), tol=1e-4)
    assert res1[0]
    assert res2[0]
    assert res3[0]

    domain.set_mapping(
        Mapping.rot_2d(torch.tensor(torch.pi / 3)), [(0.0, 1.0), (0.0, 1.0)]
    )
    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 1
    assert all(isinstance(bc, Circle2D) for bc in bc_domains)


def test_Segment2D():
    domain = Segment2D([0.0, 0.0], [1.0, 0.0])

    test_points = torch.tensor([[0.0], [0.5]])
    test_values = domain.surface(test_points)
    test_truth = torch.tensor([[0.0, 0.0], [0.5, 0.0]])
    assert torch.allclose(test_values, test_truth)

    test_values = domain.compute_normals(test_points)
    test_truth = torch.tensor([[0.0, -1.0], [0.0, -1.0]])
    assert torch.allclose(test_values, test_truth)

    sdf = domain.get_sdf()
    assert sdf(torch.tensor([[0.5, 0.0]])) < 1e-5


def test_Circle2D():
    domain = Circle2D([0.0, 0.0], 1.0)

    test_points = torch.tensor([[0.0], [torch.pi]])
    test_values = domain.surface(test_points)
    test_truth = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    assert torch.allclose(test_values, test_truth)

    test_values = domain.compute_normals(test_points)
    test_truth = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    assert torch.allclose(test_values, test_truth)

    sdf = domain.get_sdf()
    assert sdf(torch.tensor([[1.0, 0.0]])) < 1e-5
