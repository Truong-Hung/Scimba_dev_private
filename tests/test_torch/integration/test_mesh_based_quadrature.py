import pytest
import torch

from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.integration.mesh_based_quadrature import RectangleMethod

domains = [
    Cuboid([(0.0, 1.0)], is_main_domain=True),
    Cuboid([(0.0, 1.0), (2.0, 3.0)], is_main_domain=True),
    Cuboid([(0.0, 1.0), (2.0, 3.0), (3.0, 4.0)], is_main_domain=True),
]


@pytest.mark.parametrize("domain", domains)
def test_RectangleMethod(domain):
    rect = RectangleMethod(domain)

    nbpoints = [1, 2, 3, 11, 111]
    xs = [rect.sample(n) for n in nbpoints]
    # print (xs[-1].shape)
    # assert all( x.shape == (n, domain.dim) for x, n in zip(xs, nbpoints) )
    assert all(
        (
            torch.all(x.x[:, i] >= domain.bounds[0])
            and torch.all(x.x[:, i] <= domain.bounds[1])
            for i in range(0, domain.dim)
        )
        for x in xs
    )

    with pytest.raises(NotImplementedError):
        rect.bc_sample(11)

    assert rect.get_list_of_labels() == [0]

    with pytest.raises(NotImplementedError):
        rect.get_list_of_bc_labels()
