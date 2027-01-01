import torch

from scimba_torch.domain.meshless_domain import (
    Point1D,
    Segment1D,
)


def test_Segment1D():
    domain = Segment1D(low_high=(1.0, 2.0), is_main_domain=False)
    res1 = domain.is_inside(torch.tensor(1.5))
    res2 = domain.is_outside(torch.tensor(1.5))
    assert res1[0]
    assert not res2[0]

    bc_domains = domain.full_bc_domain()
    assert len(bc_domains) == 2
    assert all(isinstance(bc, Point1D) for bc in bc_domains)


def test_Segment1D_hole():
    domain = Segment1D(low_high=(0.0, 2.0), is_main_domain=True)
    domain.add_hole(Segment1D(low_high=(0.2, 0.3)))
    res1 = domain.is_inside(torch.tensor(1.5))
    res2 = domain.is_outside(torch.tensor(0.25))
    res3 = domain.is_on_boundary(torch.tensor(0.200001), tol=1e-4)
    assert res1[0]
    assert res2[0]
    assert res3[0]


if __name__ == "__main__":
    test_Segment1D()
    test_Segment1D_hole()
