import pytest
import torch

from scimba_torch.domain.meshless_domain.domain_nd import (
    BallND,
    HypercubeND,
    HypersquareND,
)


def test_HypersquareND():
    # facet spanned by e_2, e_3, e_4: tangent to those axes, normal is +-e_1.
    origin = torch.tensor([1.0, 0.0, 0.0, 0.0])
    basis = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    domain = HypersquareND(origin=origin, basis=basis)

    assert domain.dim == 4
    assert domain.dim_parametric == 3

    test_points = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    test_values = domain.surface(test_points)
    test_truth = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.5, 0.5]])
    assert torch.allclose(test_values, test_truth)

    test_values = domain.compute_normals(test_points)
    assert torch.allclose(
        torch.linalg.norm(test_values, dim=-1), torch.tensor([1.0, 1.0])
    )
    # orthogonal to all 3 tangent directions of `basis`, hence parallel to e_1.
    assert torch.allclose(test_values.abs(), torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2))

    with pytest.raises(NotImplementedError):
        domain.get_sdf()


def test_Hypercube_nD():
    h1d = HypercubeND([(0.0, 1.0)])

    test_points = torch.tensor([[0.0], [0.5], [2.0]])
    test_truth = torch.tensor([False, True, False])
    test_values = h1d.is_inside(test_points)

    assert torch.equal(test_values, test_truth)

    bcs = h1d.full_bc_domain()
    assert len(bcs) == 2

    h2d = HypercubeND([(0.0, 1.0), (1.0, 2.0)])

    test_points = torch.tensor([[0.0, 1.0], [0.5, 1.5], [2.0, 2.0]])
    test_truth = torch.tensor([False, True, False])
    test_values = h2d.is_inside(test_points)

    assert torch.equal(test_values, test_truth)

    h3d = HypercubeND([(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])

    test_points = torch.tensor([[0.0, 1.0, 2.0], [0.5, 1.5, 2.5], [2.0, 2.0, 4.0]])
    test_truth = torch.tensor([False, True, False])
    test_values = h3d.is_inside(test_points)

    assert torch.equal(test_values, test_truth)

    # weak BC facets (2 * dim), each with an outward-pointing normal.
    # h4d exercises the general n-D normal formula (dim == 2 and dim == 3
    # have their own closed-form branch, see base.SurfacicDomain.
    # compute_normals), used e.g. by the 4D Laplacian PINN benchmark.
    h4d = HypercubeND([(0.0, 1.0)] * 4)
    for domain in (h2d, h3d, h4d):
        bcs = domain.full_bc_domain()
        assert len(bcs) == 2 * domain.dim
        for bc in bcs:
            t = torch.full((1, bc.dim_parametric), 0.5)
            point = bc.surface_o_mapping(t)
            normal = bc.compute_normals(t)
            assert domain.is_outside(point + 1e-3 * normal).item()
            assert domain.is_inside(point - 1e-3 * normal).item()


def test_Ball_nD():
    # 1D ball (interval centered at 0.5 with radius 0.25)
    b1d = BallND(center=(0.5,), radius=0.25)

    test_points = torch.tensor([[0.5], [0.6], [1.0]])
    test_truth = torch.tensor([True, True, False])
    test_values = b1d.is_inside(test_points)

    assert torch.equal(test_values, test_truth)

    with pytest.raises(NotImplementedError):
        b1d.full_bc_domain()

    # 2D ball (disk)
    b2d = BallND(center=(0.5, 1.5), radius=0.5)

    test_points = torch.tensor(
        [
            [0.5, 1.5],  # center
            [0.5, 1.9],  # inside
            [1.5, 1.5],  # outside
        ]
    )
    test_truth = torch.tensor([True, True, False])
    test_values = b2d.is_inside(test_points)

    assert torch.equal(test_values, test_truth)

    # 3D ball
    b3d = BallND(center=(0.5, 1.5, 2.5), radius=0.5)

    test_points = torch.tensor(
        [
            [0.5, 1.5, 2.5],  # center
            [0.5, 1.5, 2.9],  # inside
            [0.5, 1.5, 3.5],  # outside
        ]
    )
    test_truth = torch.tensor([True, True, False])
    test_values = b3d.is_inside(test_points)

    assert torch.equal(test_values, test_truth)
