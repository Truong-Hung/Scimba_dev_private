import math

import pytest
import torch

from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.domain.meshless_domain.domain_3d import Cube3D

l_bounds = [
    [(0, 1)],
    [(0, 1), (-1, 2)],
    [(0, 1), (-1, 2), (-10, 10)],
    [(0, 1), (-1, 2), (-10, 10), (0, 1)],
]


@pytest.mark.parametrize("bounds", l_bounds)
def test_init(bounds):
    cube = Cuboid(bounds, is_main_domain=True)

    assert isinstance(cube.bounds, torch.Tensor)
    assert cube.dim == len(bounds)
    assert isinstance(cube.lower_bounds, torch.Tensor)
    assert cube.lower_bounds.shape == (cube.dim,)
    assert isinstance(cube.upper_bounds, torch.Tensor)
    assert cube.upper_bounds.shape == (cube.dim,)
    assert cube.domain_type == "MeshBasedCuboid"
    assert cube.is_main_domain


@pytest.mark.parametrize("bounds", l_bounds)
def test_uniform_mesh(bounds):
    dim = len(bounds)
    n = 3**dim
    l_n = list(range(3, dim + 3))

    cube = Cuboid(bounds, is_main_domain=True)
    mesh = cube.uniform_mesh(n)
    # print("mesh: ", mesh)
    assert mesh.shape == (n, dim)

    assert all(torch.all(mesh.x[i] >= cube.lower_bounds) for i in range(n))
    assert all(torch.all(mesh.x[i] <= cube.upper_bounds) for i in range(n))

    mesh = cube.uniform_mesh(l_n)
    n_l_n = math.prod(l_n)
    assert mesh.shape == (n_l_n, dim)

    assert all(torch.all(mesh.x[i] >= cube.lower_bounds) for i in range(n_l_n))
    assert all(torch.all(mesh.x[i] <= cube.upper_bounds) for i in range(n_l_n))


@pytest.mark.parametrize("bounds", l_bounds)
def test_toVolumetricDomain(bounds):
    dim = len(bounds)

    cube = Cuboid(bounds, is_main_domain=True)

    if dim in [1, 2, 3]:
        V_domain = cube.to_volumetric_domain()

        if dim == 1:
            assert isinstance(V_domain, Segment1D)

        if dim == 2:
            assert isinstance(V_domain, Square2D)

        if dim == 3:
            assert isinstance(V_domain, Cube3D)

        assert torch.all(cube.bounds == V_domain.bounds)

    else:
        with pytest.raises(NotImplementedError):
            V_domain = cube.to_volumetric_domain()
