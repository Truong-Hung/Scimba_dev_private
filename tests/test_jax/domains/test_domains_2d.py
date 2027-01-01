import pytest

import scimba
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import (
    ArcCircle2D,
    Circle2D,
    Disk2D,
    Polygon2D,
    Segment2D,
    Square2D,
)
from tests.test_jax.helpers.misc import (
    check_membership,
    check_unmapped_surfacic,
    check_unmapped_volumetric,
    sample_cuboid,
    sample_cuboid_bc,
)

N_COLLOC = 10


def test_segment_2d():
    with pytest.raises(ValueError):
        Segment2D((2.0,), (3.0, 4.0))

    with pytest.raises(ValueError):
        Segment2D((2.0, 3.0), (3.0,))

    pt1 = [3.0, 3.0]
    pt2 = [6.0, 0.0]
    segment = Segment2D(scimba.xp.array(pt1), scimba.xp.array(pt2))

    assert isinstance(segment.pt1, scimba.xp.ndarray)
    assert isinstance(segment.pt2, scimba.xp.ndarray)
    assert scimba.xp.all(segment.pt1 == scimba.xp.array([3.0, 3.0]))
    assert scimba.xp.all(segment.pt2 == scimba.xp.array([6.0, 0.0]))

    check_unmapped_surfacic(segment, "Segment2D", 2)

    segment = Segment2D(
        scimba.xp.array(pt1), scimba.xp.array(pt2), label_str="test", label_idx=1
    )
    assert (segment.label_str, segment.label_idx) == ("test", 1)

    #  Test sampling segment
    key = scimba.random.key(0)

    key, x = sample_cuboid(key, N_COLLOC, segment.parametric_domain.bounds)
    y = segment.surface_o_mapping(x)

    assert y.shape == (N_COLLOC, 2)

    #  Test compute normals
    normals = segment.compute_normals(x)
    expected = -scimba.xp.ones((1, 2))
    expected /= scimba.xp.linalg.norm(expected)
    expected = scimba.xp.tile(expected, (N_COLLOC, 1))
    assert scimba.xp.allclose(normals, expected)

    segment = Segment2D(pt1, pt2)

    assert isinstance(segment.pt1, scimba.xp.ndarray)
    assert isinstance(segment.pt2, scimba.xp.ndarray)
    assert scimba.xp.all(segment.pt1 == scimba.xp.array([3.0, 3.0]))
    assert scimba.xp.all(segment.pt2 == scimba.xp.array([6.0, 0.0]))

    segment_2d_sdf = segment.get_sdf()

    assert scimba.xp.allclose(segment_2d_sdf(y), 0.0)


@pytest.mark.parametrize("cls, extra", [(Circle2D, ()), (ArcCircle2D, ((0.0, 1.0),))])
def test_circle_and_arc_2d(cls, extra):
    center = [3.0, 2.0]
    center_t = scimba.xp.array(center)
    radius = 0.5
    circle = cls(center_t, radius, *extra)
    assert scimba.xp.all(circle.center == center_t) and circle.radius == radius
    check_unmapped_surfacic(circle, cls.__name__, 2)
    assert isinstance(circle.parametric_domain, Segment1D)
    circle = cls(center_t, radius, *extra, label_str="test", label_idx=1)
    assert (circle.label_str, circle.label_idx) == ("test", 1)

    _, x = sample_cuboid(
        scimba.random.key(0), N_COLLOC, circle.parametric_domain.bounds
    )
    x = scimba.at(x)[0, :].set(scimba.xp.array([0.0]))
    y = circle.surface_o_mapping(x)
    assert y.shape == (N_COLLOC, 2)
    assert scimba.xp.allclose(scimba.xp.linalg.norm(y - center_t, axis=1), radius)
    normals = circle.compute_normals(x)
    assert scimba.xp.allclose(normals, (y - center_t) / radius)
    assert scimba.xp.all(normals[0] == scimba.xp.array((1.0, 0.0)))

    circle = cls(center, radius, *extra)  # a list is converted
    assert isinstance(circle.center, scimba.xp.ndarray)
    assert scimba.xp.allclose(circle.get_sdf()(y), 0.0)
    with pytest.raises(ValueError):
        cls([1.0, 2.0, 3.0], radius, *extra)


def test_square_2d():
    # test errors
    with pytest.raises(ValueError):
        Square2D([(-1.0, 1.0), (2.0, 4.0), (2.0, 4.0)], is_main_domain=True)

    domain = Square2D([(-1.0, 1.0), (2.0, 4.0)], is_main_domain=True)

    check_unmapped_volumetric(domain, "Square2D", 2, main=True)

    domain = Square2D(
        [(-1.0, 1.0), (2.0, 4.0)], is_main_domain=True, label_str="test", label_idx=1
    )
    assert (domain.label_str, domain.label_idx) == ("test", 1)

    #  test membership functions
    key = scimba.random.key(0)

    key, x_inside = sample_cuboid(key, N_COLLOC, domain.bounds)
    key, x_outside = sample_cuboid(key, N_COLLOC, 3.0 + domain.bounds)

    assert domain.is_inside(x_inside).shape == (N_COLLOC, 1)
    key, x_bc = sample_cuboid_bc(key, N_COLLOC * 4, domain.bounds, 1e-5)
    check_membership(domain, x_inside, x_outside, x_bc)

    #  Test full_bc_domain
    domain.list_bc_domains = domain.full_bc_domain()
    assert len(domain.list_bc_domains) == 4
    assert all(isinstance(bc_domain, Segment2D) for bc_domain in domain.list_bc_domains)
    assert (
        domain.list_bc_domains[0].label_str,
        domain.list_bc_domains[0].label_idx,
    ) == ("bc south", 0)
    assert (
        domain.list_bc_domains[1].label_str,
        domain.list_bc_domains[1].label_idx,
    ) == ("bc east", 0)
    assert (
        domain.list_bc_domains[2].label_str,
        domain.list_bc_domains[2].label_idx,
    ) == ("bc north", 0)
    assert (
        domain.list_bc_domains[3].label_str,
        domain.list_bc_domains[3].label_idx,
    ) == ("bc west", 0)

    # Test full_bc_domain with mapped domain
    m_id = DomainMapping.minus_identity(2)
    domain.set_mapping(m_id, [(-1.0, 1.0), (-4.0, -2.0)])
    domain.list_bc_domains = domain.full_bc_domain()
    assert all(bc_domain.is_mapped for bc_domain in domain.list_bc_domains)
    assert all(bc_domain.mapping is m_id for bc_domain in domain.list_bc_domains)

    # Test full_bc_domain with not main domain
    domain = Square2D([(-1.0, 1.0), (2.0, 4.0)], is_main_domain=False, label_str="test")
    domain.list_bc_domains = domain.full_bc_domain()
    assert len(domain.list_bc_domains) == 4
    assert domain.list_bc_domains[0].label_str == "bc test south"


def test_disk_2d():
    # test initialization Error
    with pytest.raises(ValueError):
        Disk2D([1.0, 2.0, 3.0], 0.5)

    center = scimba.xp.array((-1.0, 1.0))
    radius = 0.5
    domain = Disk2D(center, radius, is_main_domain=True)

    check_unmapped_volumetric(domain, "Disk2D", 2, main=True)

    domain = Disk2D(center, radius, is_main_domain=True, label_str="test", label_idx=1)
    assert (domain.label_str, domain.label_idx) == ("test", 1)

    #  test membership functions
    key = scimba.random.key(0)

    key, r_inside = sample_cuboid(key, N_COLLOC, [(0.0, radius)])
    key, r_outside = sample_cuboid(key, N_COLLOC, [(radius + 0.1, 2.0)])
    key, theta = sample_cuboid(key, N_COLLOC, [(0.0, 2.0 * scimba.xp.pi)])
    unit = scimba.xp.concatenate([scimba.xp.cos(theta), scimba.xp.sin(theta)], axis=-1)
    x_inside, x_outside = center + unit * r_inside, center + unit * r_outside

    assert domain.is_inside(x_inside).shape == (N_COLLOC, 1)
    tol = 1e-5
    key, r_bc = sample_cuboid(key, N_COLLOC, [(radius - tol / 2.0, radius + tol / 2.0)])
    check_membership(domain, x_inside, x_outside, center + unit * r_bc, tol)

    #  Test full_bc_domain
    domain.list_bc_domains = domain.full_bc_domain()
    assert len(domain.list_bc_domains) == 1
    assert isinstance(domain.list_bc_domains[0], Circle2D)
    assert domain.list_bc_domains[0].center is domain.center
    assert domain.list_bc_domains[0].radius == domain.radius

    # Test full_bc_domain with mapped domain
    m_id = DomainMapping.minus_identity(2)
    domain.set_mapping(m_id, [(0.0, 2.0), (-2.0, 0.0)])
    domain.list_bc_domains = domain.full_bc_domain()
    assert all(bc_domain.is_mapped for bc_domain in domain.list_bc_domains)
    assert all(bc_domain.mapping is m_id for bc_domain in domain.list_bc_domains)
    assert (
        domain.list_bc_domains[0].label_str,
        domain.list_bc_domains[0].label_idx,
    ) == ("bc circle", 0)

    # Test full_bc_domain with not main domain
    domain = Disk2D(center, radius, is_main_domain=False, label_str="test")
    domain.list_bc_domains = domain.full_bc_domain()
    assert len(domain.list_bc_domains) == 1
    assert domain.list_bc_domains[0].label_str == "bc test circle"


def test_polygon_2d():
    # test initialization Error
    with pytest.raises(ValueError):
        Polygon2D([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        Polygon2D([[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError):
        Polygon2D([[1.0], [2.0], [3.0]])

    vertices = scimba.xp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    domain = Polygon2D(vertices, treshold=0.0, is_main_domain=True)

    check_unmapped_volumetric(domain, "Polygon2D", 2, main=True)
    assert scimba.xp.all(domain.bounds == scimba.xp.array([[0.0, 1.0], [0.0, 1.0]]))

    domain = Polygon2D(
        vertices, treshold=0.0, is_main_domain=True, label_str="test", label_idx=1
    )
    assert (domain.label_str, domain.label_idx) == ("test", 1)

    #  test membership functions
    key = scimba.random.key(0)

    key, x_inside = sample_cuboid(key, N_COLLOC, domain.bounds)
    key, x_outside = sample_cuboid(key, N_COLLOC, 3.0 + domain.bounds)

    # print(x_inside)

    assert domain.is_inside(x_inside).shape == (N_COLLOC, 1)
    key, x_bc = sample_cuboid_bc(key, N_COLLOC * 4, domain.bounds, 1e-5)
    check_membership(domain, x_inside, x_outside, x_bc)

    #  Test full_bc_domain
    domain.list_bc_domains = domain.full_bc_domain()
    assert len(domain.list_bc_domains) == 4
    assert all(isinstance(bc_domain, Segment2D) for bc_domain in domain.list_bc_domains)

    # Test full_bc_domain with mapped domain
    m_id = DomainMapping.minus_identity(2)
    domain.set_mapping(m_id, [(-1.0, 0.0), (-1.0, 0.0)])
    domain.list_bc_domains = domain.full_bc_domain()
    assert all(bc_domain.is_mapped for bc_domain in domain.list_bc_domains)
    assert all(bc_domain.mapping is m_id for bc_domain in domain.list_bc_domains)

    assert domain.list_bc_domains[0].label_str == "bc edge"
    assert domain.list_bc_domains[0].label_idx == 1
    assert domain.list_bc_domains[1].label_str == "bc edge"
    assert domain.list_bc_domains[1].label_idx == 2
    assert domain.list_bc_domains[2].label_str == "bc edge"
    assert domain.list_bc_domains[2].label_idx == 3
    assert domain.list_bc_domains[3].label_str == "bc edge"
    assert domain.list_bc_domains[3].label_idx == 4

    # Test full_bc_domain with not main domain
    domain = Polygon2D(vertices, treshold=0.0, is_main_domain=False, label_str="test")
    domain.list_bc_domains = domain.full_bc_domain()
    assert len(domain.list_bc_domains) == 4
    assert domain.list_bc_domains[0].label_str == "bc test edge"
