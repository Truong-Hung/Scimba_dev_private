import numpy as np
import pytest

import scimba
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.base import (
    SurfacicDomain,
    VolumetricDomain,
)
from scimba_jax.domains.meshless_domains.domains_1d import (
    Point1D,
)
from scimba_jax.domains.sdf import BoxNDSignedDistance, DiskNDSignedDistance


def get_circle_nd(dim, center=None, radius=None):
    if radius is None:
        radius = 1.0

    if dim == 1:
        if center is None:
            center = 0.0
        domain = Point1D(
            center + radius, False, label_str="DEFAULT_LABEL_STR_SURFACIC", label_idx=0
        )  # -> 1
        domain.domain_type = "circleND"
        domain.radius = radius
        return (
            domain,
            domain.surface,
            domain.parametric_domain,
            0,
            domain.parametric_domain.sdf,
        )

    if center is None:
        center = scimba.xp.zeros(dim)

    if dim == 2:
        param_bounds = [(0.0, 2 * scimba.xp.pi)]
        surface = DomainMapping.circle(center, radius)
    elif dim == 3:
        param_bounds = [(0.0, 2 * scimba.xp.pi), (0.0, scimba.xp.pi)]
        surface = DomainMapping.sphere(center, radius)
    else:
        # raise NotImplementedError
        param_bounds = [(0.0, scimba.xp.pi)] * (dim - 2) + [(0.0, 2 * scimba.xp.pi)]
        surface = DomainMapping.n_sphere(center, radius)

    param_sdf = BoxNDSignedDistance(scimba.xp.array(param_bounds))
    param_domain = VolumetricDomain(
        "boxND", dim - 1, param_sdf, param_bounds, is_main_domain=False
    )

    domain = SurfacicDomain(
        "circleND",
        param_domain,
        surface,
        label_str="DEFAULT_LABEL_STR_SURFACIC",
        label_idx=0,
    )
    domain.radius = radius

    return (
        domain,
        surface,
        param_domain,
        param_bounds,
        param_sdf,
    )


def test_VolumetricDomain_repr():
    dim = 1
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=False)

    assert isinstance(domain.__repr__(), str)

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    assert isinstance(domain.__repr__(), str)

    sdf_hole = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 0.1)
    bounds_hole = [(-0.2, 0.2)] * dim
    sdf_subd = DiskNDSignedDistance(scimba.xp.ones((dim,)) * 0.5, 0.1)
    bounds_subd = [(0.3, 0.7)] * dim
    hole = VolumetricDomain("diskND", dim, sdf_hole, bounds_hole, is_main_domain=False)
    subd = VolumetricDomain("diskND", dim, sdf_subd, bounds_subd, is_main_domain=False)

    domain.add_subdomain(subd)
    domain.add_hole(hole)

    assert isinstance(domain.__repr__(), str)

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    bc_domain, _, _, _, _ = get_circle_nd(dim)
    domain.add_bc_domain(bc_domain)

    assert isinstance(domain.__repr__(), str)


def test_VolumetricDomain_is_on_boundary_postmap(dim=1):
    # not mapped domain, no hole
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    N = 110
    key = scimba.random.key(0)
    x = scimba.random.uniform(
        key,
        shape=(N, dim),
        minval=-scimba.xp.ones((N, dim)),
        maxval=scimba.xp.ones((N, dim)),
    )
    x_inout = x[
        (scimba.xp.sum(x**2, axis=-1) < 0.99**2)
        & (scimba.xp.sum(x**2, axis=-1) > 1.01**2)
    ]

    x_bound = scimba.xp.array([[1.0]])

    assert scimba.xp.all(domain.is_on_boundary(x_bound))
    assert not scimba.xp.any(domain.is_on_boundary(x_inout))

    # hole
    cen_h = 0.1 * scimba.xp.ones((dim,))
    cens_h = 0.1 * scimba.xp.ones((N, dim))
    sdf_h = DiskNDSignedDistance(cen_h, 0.5)
    bounds_h = [(-2.0, 2.0)] * dim
    hole = VolumetricDomain("diskND", dim, sdf_h, bounds_h, is_main_domain=False)
    domain.add_hole(hole)

    # mapped domain, with mapped hole
    m_id = DomainMapping.minus_identity(dim)
    domain.set_mapping(m_id, bounds)

    x_inout = x[
        (scimba.xp.sum(x**2, axis=-1) < 0.99**2)
        & (scimba.xp.sum(x**2, axis=-1) > 1.01**2)
        & (scimba.xp.sum((x + cens_h) ** 2, axis=-1) < 0.49**2)
        & (scimba.xp.sum((x + cens_h) ** 2, axis=-1) > 0.51**2)
    ]

    x_bound = scimba.xp.array([[1.0], [-0.6]])

    assert scimba.xp.all(domain.is_on_boundary_postmap(x_bound))
    assert not scimba.xp.any(domain.is_on_boundary_postmap(x_inout))

    domain.del_mapping()

    # mapped domain, with not mapped hole
    domain.set_mapping(m_id, bounds, to_holes=False)

    x_bound = scimba.xp.array([[1.0], [0.6]])

    assert scimba.xp.all(domain.is_on_boundary_postmap(x_bound))
    assert not scimba.xp.any(domain.is_on_boundary_postmap(x_inout))


def test_VolumetricDomain_add_hole_error():
    dim = 2
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=False)

    sdf_h = DiskNDSignedDistance(scimba.xp.zeros((dim + 1,)), 0.2)
    bounds_h = [(-2.0, 2.0)] * (dim + 1)

    hole = VolumetricDomain("diskND", dim + 1, sdf_h, bounds_h, is_main_domain=False)

    with pytest.raises(ValueError):
        domain.add_hole(hole)

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    hole = VolumetricDomain("diskND", dim + 1, sdf_h, bounds_h, is_main_domain=True)

    with pytest.raises(ValueError):
        domain.add_hole(hole)

    hole = VolumetricDomain("diskND", dim + 1, sdf_h, bounds_h, is_main_domain=False)

    with pytest.raises(ValueError):
        domain.add_hole(hole)

    dim = 1
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    sdf_h = DiskNDSignedDistance(scimba.xp.zeros((dim + 1,)), 0.2)
    bounds_h = [(-2.0, 2.0)] * (dim)
    hole = VolumetricDomain("diskND", dim, sdf_h, bounds_h, is_main_domain=False)
    m_cercle = DomainMapping.circle(scimba.xp.ones((dim + 1,)), 1.0)
    bounds_postmap = [(0, 2.0), (0, 2.0)]
    hole._set_mapping(m_cercle, scimba.xp.array(bounds_postmap), to_holes=False)

    m_id = DomainMapping.minus_identity(dim)
    domain.set_mapping(m_id, bounds)

    with pytest.raises(ValueError):
        domain.add_hole(hole, copy_mapping=False)


def test_VolumetricDomain_set_mapping_errors():
    dim = 2
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=False)

    m_id = DomainMapping.minus_identity(dim)
    with pytest.raises(ValueError):
        domain.set_mapping(m_id, bounds)

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)
    n_bounds = [(-2.0, 2.0)] * (dim + 1)
    with pytest.raises(ValueError):
        domain.set_mapping(m_id, n_bounds)


def test_VolumetricDomain_del_mapping():
    dim = 1
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    sdf_h = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 0.2)
    bounds_h = [(-2.0, 2.0)] * dim
    hole = VolumetricDomain("diskND", dim, sdf_h, bounds_h, is_main_domain=False)
    domain.add_hole(hole)

    bc_domain, _, _, _, _ = get_circle_nd(dim)
    domain.add_bc_domain(bc_domain)

    sdf_subd = DiskNDSignedDistance(scimba.xp.ones((dim,)) * 0.5, 0.1)
    bounds_subd = [(0.3, 0.7)] * dim
    subd = VolumetricDomain("diskND", dim, sdf_subd, bounds_subd, is_main_domain=False)
    bc_subd, _, _, _, _ = get_circle_nd(dim)
    subd.add_bc_domain(bc_subd)
    domain.add_subdomain(subd)

    m_cercle = DomainMapping.circle(scimba.xp.ones((dim + 1,)), 1.0)
    bounds_postmap = [(0, 2.0), (0, 2.0)]
    domain._set_mapping(m_cercle, scimba.xp.array(bounds_postmap), to_holes=True)

    domain.del_mapping()

    assert not domain.is_mapped
    assert domain.dim_postmap == domain.dim
    assert domain.mapping is domain.id_mapping
    assert scimba.xp.all(domain.bounds_postmap == domain.bounds)

    for bc in domain.list_bc_domains:
        assert not bc.is_mapped
        assert bc.dim_postmap == bc.dim
        assert bc.mapping is bc.id_mapping

    for hole in domain.list_holes:
        assert not hole.is_mapped
        assert hole.dim_postmap == hole.dim
        assert hole.mapping is hole.id_mapping


class Disk2D(VolumetricDomain):
    def __init__(
        self,
        center=scimba.xp.zeros((2,)),
        radius=1.0,
        is_main_domain=False,
        label_str="disk2D",
        label_idx=0,
    ):
        self.center = center
        self.radius = radius
        sdf = DiskNDSignedDistance(center, radius)
        bounds = scimba.xp.stack((center - 2.0 * radius, center + 2.0 * radius)).T
        super().__init__(
            "disk2D",
            2,
            sdf,
            bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self):
        circle2d, _, _, _, _ = get_circle_nd(2, self.center, self.radius)
        if self.is_mapped:
            circle2d._set_mapping(self.mapping)
        return [circle2d]


def test_VolumetricDomain__get_all_bc_domains():
    dim = 1
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    with pytest.raises(NotImplementedError):
        domain._get_all_bc_domains()

    dim = 2
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    bc_domain, _, _, _, _ = get_circle_nd(dim)
    domain.add_bc_domain(bc_domain)

    bc_domains = domain._get_all_bc_domains()
    assert len(bc_domains) == 1
    assert bc_domains[0] is bc_domain

    disk2d = Disk2D()
    bc_domains = disk2d._get_all_bc_domains()
    assert len(bc_domains) == 1
    assert bc_domains[0].domain_type == "circleND"


def test_VolumetricDomain__map_to_pre_map():
    dim = 2
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    x = scimba.xp.array([[1.0, 0.0]])
    y = domain._map_to_pre_map(x)
    y_expected = scimba.xp.array([[1.0, 0.0]])
    assert scimba.xp.all(y == y_expected)

    m_id = DomainMapping.minus_identity(dim)
    domain._set_mapping(m_id, scimba.xp.array(bounds), to_holes=True)

    x = scimba.xp.array([[1.0, 0.0]])
    y = domain._map_to_pre_map(x)
    y_expected = scimba.xp.array([[-1.0, 0.0]])
    assert scimba.xp.all(y == y_expected)

    m_id.is_invertible = False
    with pytest.raises(ValueError):
        domain._map_to_pre_map(x)


def test_VolumetricDomain_get_subdomain_from_label():
    dim = 2
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 2.0)
    bounds = [(-3.0, 3.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    # Add subdomain
    sdf_subdomain = DiskNDSignedDistance(scimba.xp.ones((dim,)) * 0.5, 0.5)
    bounds_subdomain = [(0.0, 1.0), (0.0, 1.0)]
    subdomain = VolumetricDomain(
        "diskND", dim, sdf_subdomain, bounds_subdomain, is_main_domain=False
    )
    domain.add_subdomain(subdomain)

    # Test get_subdomain_from_label for the main domain
    retrieved = domain.get_subdomain_from_label("interior")
    assert retrieved is domain

    # Test get_subdomain_from_label for the subdomain
    retrieved = domain.get_subdomain_from_label("interior 1")
    assert retrieved is subdomain
    assert retrieved.label_str == "interior"
    assert retrieved.label_idx == 1

    # Test error when subdomain not found
    with pytest.raises(ValueError):
        domain.get_subdomain_from_label("nonexistent")


def test_VolumetricDomain_get_all_boundaries():
    dim = 2
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds = [(-2.0, 2.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    # Add BC domains
    bc1, _, _, _, _ = get_circle_nd(dim)
    bc1.label_str = "wall"
    domain.add_bc_domain(bc1)

    bc2, _, _, _, _ = get_circle_nd(dim)
    bc2.label_str = "inlet"
    bc2.label_idx = 1
    domain.add_bc_domain(bc2)

    sdf_subd = DiskNDSignedDistance(scimba.xp.ones((dim,)) * 0.5, 0.1)
    bounds_subd = [(0.3, 0.7)] * dim
    subd = VolumetricDomain("diskND", dim, sdf_subd, bounds_subd, is_main_domain=False)
    bc_subd, _, _, _, _ = get_circle_nd(dim)
    subd.add_bc_domain(bc_subd)
    domain.add_subdomain(subd)

    # Set boundaries dict
    boundaries = {"wall": ["wall"], "inlet": ["inlet"]}
    domain.set_boundaries_dict(boundaries)

    # Test get_all_boundaries
    all_boundaries = domain.get_all_boundaries()
    assert "wall" in all_boundaries
    assert "inlet" in all_boundaries
    assert len(all_boundaries["wall"]) == 1
    assert len(all_boundaries["inlet"]) == 1
    assert "wall" in all_boundaries["wall"]
    assert "inlet 1" in all_boundaries["inlet"]

    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=False)
    bc, _, _, _, _ = get_circle_nd(dim)
    domain.add_bc_domain(bc)
    all_boundaries = domain.get_all_boundaries()


def test_VolumetricDomain_add_subdomain():
    dim = 2
    sdf = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 2.0)
    bounds = [(-3.0, 3.0)] * dim
    domain = VolumetricDomain("diskND", dim, sdf, bounds, is_main_domain=True)

    # Add subdomain
    sdf_subdomain = DiskNDSignedDistance(scimba.xp.ones((dim,)) * 0.5, 0.5)
    bounds_subdomain = [(0.0, 1.0), (0.0, 1.0)]
    subdomain = VolumetricDomain(
        "diskND", dim, sdf_subdomain, bounds_subdomain, is_main_domain=False
    )

    domain.add_subdomain(subdomain)
    assert len(domain.list_subdomains) == 1
    assert domain.list_subdomains[0] is subdomain
    assert subdomain.label_str == "interior"
    assert subdomain.label_idx == 1  # Should be auto-incremented

    # Add another subdomain
    sdf_subdomain2 = DiskNDSignedDistance(scimba.xp.ones((dim,)) * 1.5, 0.3)
    bounds_subdomain2 = [(1.0, 2.0), (1.0, 2.0)]
    subdomain2 = VolumetricDomain(
        "diskND", dim, sdf_subdomain2, bounds_subdomain2, is_main_domain=False
    )

    domain.add_subdomain(subdomain2)
    assert len(domain.list_subdomains) == 2
    assert subdomain2.label_idx == 2

    # Test error when adding subdomain to non-main domain
    with pytest.raises(AssertionError):
        subdomain.add_subdomain(subdomain2)

    # Test error when adding main domain as subdomain
    sdf_main = DiskNDSignedDistance(scimba.xp.zeros((dim,)), 1.0)
    bounds_main = [(-2.0, 2.0)] * dim
    main_domain = VolumetricDomain(
        "diskND", dim, sdf_main, bounds_main, is_main_domain=True
    )
    with pytest.raises(AssertionError):
        domain.add_subdomain(main_domain)

    # Test dimension mismatch
    sdf_3d = DiskNDSignedDistance(scimba.xp.zeros((3,)), 1.0)
    bounds_3d = [(-2.0, 2.0)] * 3
    domain_3d = VolumetricDomain("diskND", 3, sdf_3d, bounds_3d, is_main_domain=False)
    with pytest.raises(AssertionError):
        domain.add_subdomain(domain_3d)

    # Test mapping is copied when domain has mapping
    m_id = DomainMapping.minus_identity(dim)
    domain.set_mapping(m_id, bounds)

    sdf_subdomain3 = DiskNDSignedDistance(scimba.xp.ones((dim,)) * 2.5, 0.5)
    bounds_subdomain3 = [(2.0, 3.0), (2.0, 3.0)]
    subdomain3 = VolumetricDomain(
        "diskND", dim, sdf_subdomain3, bounds_subdomain3, is_main_domain=False
    )
    domain.add_subdomain(subdomain3)

    assert subdomain3.is_mapped
    assert subdomain3.mapping is m_id
    assert scimba.xp.all(subdomain3.bounds_postmap == domain.bounds_postmap)


def test_surfacic_domain_errors():
    dim = 2
    param_bounds = [(0.0, 2 * scimba.xp.pi)]
    surface = DomainMapping.circle(scimba.xp.zeros(dim), 1.0)
    param_sdf = BoxNDSignedDistance(scimba.xp.array(param_bounds))
    param_domain = VolumetricDomain(
        "boxND", dim - 1, param_sdf, param_bounds, is_main_domain=True
    )

    with pytest.raises(ValueError):
        SurfacicDomain("circleND", param_domain, surface)

    param_domain = VolumetricDomain(
        "boxND", dim - 1, param_sdf, param_bounds, is_main_domain=False
    )

    m_cercle = DomainMapping.circle(scimba.xp.ones((dim,)), 1.0)
    bounds_postmap = [(0, 2.0), (0, 2.0)]
    param_domain._set_mapping(m_cercle, scimba.xp.array(bounds_postmap))

    with pytest.raises(ValueError):
        SurfacicDomain("circleND", param_domain, surface)

    param_domain.del_mapping()
    m_id = DomainMapping.minus_identity(dim)

    with pytest.raises(ValueError):
        SurfacicDomain("circleND", param_domain, m_id)


def test_surfacic_domain_repr():
    domain, _, _, _, _ = get_circle_nd(1)
    assert isinstance(domain.__repr__(), str)


# def test_surfacic_domain_compute_normals_error():
#     dim = 2
#     domain, _, _, _, _ = get_circle_nd(dim)

#     domain.dim = 4
#     t = scimba.xp.zeros((1, dim - 1))

#     with pytest.raises(ValueError):
#         domain.compute_normals(t)


def test_surfacic_domain_compute_normals(dim=5):
    domain, _, _, _, _ = get_circle_nd(dim)
    N = 11
    key = scimba.random.key(0)
    t = scimba.random.uniform(key, shape=(N, dim - 1))

    x = domain.surface(t)
    n_expected = x / scimba.xp.linalg.norm(x, axis=-1, keepdims=True)
    n = domain.compute_normals(t)
    assert scimba.xp.allclose(n, n_expected)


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

    circle, _, _, _, _ = get_circle_nd(2)
    assert circle.is_valid_parametric_point_np(0.0)
    assert circle.is_valid_parametric_point_np(np.pi)
    assert circle.is_valid_parametric_point_np(2.0 * np.pi)
    assert not circle.is_valid_parametric_point_np(7.0)

    assert circle.is_valid_parametric_point_np([[0.0], [scimba.xp.pi]])
    assert not point.is_valid_parametric_point_np([[-1.0], [1.0]])
