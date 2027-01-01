import pytest

import scimba
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.domains_1d import Point1D, Segment1D
from tests.test_jax.helpers.misc import (
    check_membership,
    check_unmapped_volumetric,
    sample_cuboid,
    sample_cuboid_bc,
)

N_COLLOC = 10
TOL = 1e-5
_SEGMENT = DomainMapping.segment(scimba.xp.array([3.0, 3]), scimba.xp.array([6.0, 0.0]))
_BOUNDS_2D = [(3.0, 6.0), (0.0, 3.0)]


def _check_unmapped(domain, pieces):
    assert not domain.is_mapped
    assert domain.dim_postmap == domain.dim
    assert domain.mapping is domain.id_mapping
    assert domain.bounds_postmap is domain.bounds
    assert all(p.mapping is p.id_mapping and not p.is_mapped for p in pieces)


def test_segment_1d():
    with pytest.raises(ValueError):
        Segment1D(low_high=scimba.xp.array([[1]]), is_main_domain=False)
    domain = Segment1D(low_high=(1.0, 2.0), is_main_domain=False)
    check_unmapped_volumetric(domain, "Segment1D", 1, main=False)
    domain = Segment1D(
        low_high=(1.0, 2.0), is_main_domain=False, label_str="test", label_idx=1
    )
    assert (domain.label_str, domain.label_idx) == ("test", 1)

    key = scimba.random.key(0)
    key, x_in = sample_cuboid(key, N_COLLOC, domain.bounds)
    key, x_out = sample_cuboid(key, N_COLLOC, 1.5 + domain.bounds)
    key, x_bc = sample_cuboid_bc(key, N_COLLOC, domain.bounds, TOL)
    assert domain._map_to_pre_map(x_in) is x_in
    check_membership(domain, x_in, x_out, x_bc, TOL)
    check_membership(domain, x_in, x_out, x_bc, TOL, postmap=True)

    domain.list_bc_domains = domain.full_bc_domain()
    assert all(isinstance(bc, Point1D) for bc in domain.list_bc_domains)
    assert [(bc.label_str, bc.label_idx) for bc in domain.list_bc_domains] == [
        ("bc test 1 left", 0),
        ("bc test 1 right", 0),
    ]

    with pytest.raises(ValueError):
        domain.set_mapping(_SEGMENT, scimba.xp.array(_BOUNDS_2D))
    domain._set_mapping(_SEGMENT, scimba.xp.array(_BOUNDS_2D))
    assert domain.is_mapped and domain.dim_postmap == 2 and domain.mapping is _SEGMENT
    assert isinstance(domain.bounds_postmap, scimba.xp.ndarray)
    assert all(bc.mapping is _SEGMENT for bc in domain.list_bc_domains)
    y_in = domain.mapping(x_in)
    assert y_in.shape == (N_COLLOC, 2)
    assert scimba.xp.allclose(domain._map_to_pre_map(y_in), x_in)
    check_membership(
        domain, y_in, domain.mapping(x_out), domain.mapping(x_bc), TOL, postmap=True
    )

    domain.add_bc_domain(Point1D(0.0, True))
    assert all(bc.mapping is _SEGMENT for bc in domain.list_bc_domains)
    domain.del_mapping()
    _check_unmapped(domain, domain.list_bc_domains)

    assert domain.has_bc_domain
    domain.list_bc_domains = []
    assert not domain.has_bc_domain
    domain.list_bc_domains = domain.full_bc_domain()
    assert domain.get_all_bc_domains() is domain.list_bc_domains
    domain.list_bc_domains = []
    bc_domains = domain.get_all_bc_domains()
    assert len(bc_domains) == 2 and all(isinstance(bc, Point1D) for bc in bc_domains)

    assert domain.get_extended_bounds().shape == domain.bounds.shape
    assert domain.get_extended_bounds_postmap().shape == domain.bounds.shape
    domain._set_mapping(_SEGMENT, scimba.xp.array(_BOUNDS_2D))
    assert domain.get_extended_bounds_postmap().shape == (2, 2)


def test_segment_1d_hole():
    domain = Segment1D(low_high=(0.0, 2.0), is_main_domain=True)
    assert domain.is_main_domain and domain.list_holes == []
    domain.add_hole(Segment1D(low_high=(0.2, 0.3), label_str="hole 0"))
    domain.add_hole(Segment1D(low_high=(1.2, 1.3), label_str="hole 1"))
    assert len(domain.list_holes) == 2
    assert all(h.mapping is h.id_mapping for h in domain.list_holes)

    key = scimba.random.key(0)
    key, x_in = sample_cuboid(key, N_COLLOC, [(0.30001, 1.199999)])
    key, x_out = sample_cuboid(key, N_COLLOC, [(0.2, 0.3)])
    key, x_bc = sample_cuboid_bc(key, N_COLLOC, [(1.2, 1.3)], TOL)
    check_membership(domain, x_in, x_out, x_bc, TOL)

    domain.set_mapping(_SEGMENT, _BOUNDS_2D, to_holes=False)
    assert all(h.mapping is h.id_mapping for h in domain.list_holes)
    domain.set_mapping(_SEGMENT, _BOUNDS_2D)
    assert all(h.is_mapped and h.mapping is _SEGMENT for h in domain.list_holes)
    y_in = domain.mapping(x_in)
    assert scimba.xp.allclose(domain._map_to_pre_map(y_in), x_in)
    check_membership(
        domain, y_in, domain.mapping(x_out), domain.mapping(x_bc), TOL, postmap=True
    )

    domain.add_hole(Segment1D(low_high=(0.5, 0.6), label_str="hole 2"))
    assert all(h.mapping is _SEGMENT for h in domain.list_holes)
    with pytest.raises(ValueError):
        domain.add_hole(Segment1D(low_high=(0.7, 0.8)), copy_mapping=False)

    labels = ["bc left", "bc right"] + [
        f"bc hole {i} {side}" for i in range(3) for side in ("left", "right")
    ]
    for mapped in (True, False):
        bc, bc_holes, bc_subdomains = domain.get_all_bc_domains()
        assert [p.label_str for p in bc + bc_holes] == labels
        assert all(isinstance(p, Point1D) for p in bc + bc_holes)
        assert all(p.is_mapped == mapped for p in bc + bc_holes)
        assert bc_subdomains == []
        if mapped:
            assert all(p.mapping is _SEGMENT for p in bc + bc_holes)
            domain.del_mapping()
            _check_unmapped(domain, domain.list_holes)
