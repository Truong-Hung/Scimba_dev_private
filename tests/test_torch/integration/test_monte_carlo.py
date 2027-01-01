import pytest
import torch

from scimba_torch.domain.meshless_domain import (
    Cube3D,
    Disk2D,
    Polygon2D,
    Segment1D,
    Square2D,
)
from scimba_torch.domain.meshless_domain.domain_1d import Point1D
from scimba_torch.domain.meshless_domain.domain_2d import Segment2D
from scimba_torch.domain.meshless_domain.domain_3d import Sphere3D
from scimba_torch.integration.monte_carlo import (
    DomainSampler,
    SurfacicSampler,
    TensorizedSampler,
    VolumetricSampler,
)
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.utils.mapping import Mapping


def square_2D_mapped():
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    domain.set_mapping(
        Mapping.rot_2d(torch.tensor(torch.pi / 3)), [(-2.0, 2.0), (-2.0, 2.0)]
    )
    return domain


def polygon2D_low_percent_in(delta=5e-2):
    # delta = 5e-2
    vertices = [(delta, 0.0), (1.0, 1 - delta), (1 - delta, 1.0), (0.0, delta)]
    domain = Polygon2D(vertices, is_main_domain=True)
    return domain


def disk2D_holes():
    domain = Disk2D(center=[0.0, 0.0], radius=1.0, is_main_domain=True)
    sub_do1 = Disk2D(center=[0.5, 0.0], radius=0.3, is_main_domain=False)
    sub_do2 = Disk2D(center=[0.0, 0.5], radius=0.3, is_main_domain=False)
    sub_do3 = Disk2D(center=[-0.5, 0.0], radius=0.3, is_main_domain=False)
    sub_do4 = Disk2D(center=[0.0, -0.5], radius=0.3, is_main_domain=False)
    domain.add_hole(sub_do1)
    domain.add_hole(sub_do2)
    domain.add_hole(sub_do3)
    domain.add_hole(sub_do4)
    return domain


volumetric_domains = [
    Segment1D(low_high=(1.0, 2.0), is_main_domain=True),
    Disk2D(center=torch.tensor([0.1, 0.1]), radius=0.5, is_main_domain=True),
    pytest.param(
        square_2D_mapped(),
        marks=pytest.mark.filterwarnings("ignore:.*Sobol sampling:UserWarning"),
    ),
    pytest.param(
        polygon2D_low_percent_in(),
        marks=pytest.mark.filterwarnings(
            "ignore:.*small compared to the bounds:UserWarning"
        ),
    ),
    disk2D_holes(),
    Cube3D([(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)], is_main_domain=True),
]

surfacic_domains = [
    Point1D(-1.0, True),
    Point1D(1.0, False),
    Segment2D((0.0, 0.0), (1.0, 1.0)),
    Sphere3D((0.0, 0.0, 0.0), 0.5),
]


def disk2D_subdomains():
    domain = Disk2D(center=[0.0, 0.0], radius=1.0, is_main_domain=True)
    sub_do1 = Disk2D(center=[0.5, 0.0], radius=0.3, is_main_domain=False)
    sub_do2 = Disk2D(center=[0.0, 0.5], radius=0.3, is_main_domain=False)
    sub_do3 = Disk2D(center=[-0.5, 0.0], radius=0.3, is_main_domain=False)
    sub_do4 = Disk2D(center=[0.0, -0.5], radius=0.3, is_main_domain=False)
    domain.add_subdomain(sub_do1)
    domain.add_subdomain(sub_do2)
    domain.add_subdomain(sub_do3)
    domain.add_subdomain(sub_do4)
    return domain


def disk2D_subdomains_holes():
    domain = Disk2D(center=[0.0, 0.0], radius=1.0, is_main_domain=True)
    sub_do1 = Disk2D(center=[0.5, 0.0], radius=0.4, is_main_domain=False)
    sub_do2 = Disk2D(center=[0.0, 0.5], radius=0.4, is_main_domain=False)
    sub_do3 = Disk2D(center=[-0.5, 0.0], radius=0.4, is_main_domain=False)
    sub_do4 = Disk2D(center=[0.0, -0.5], radius=0.4, is_main_domain=False)
    domain.add_subdomain(sub_do1)
    domain.add_hole(sub_do2)
    domain.add_subdomain(sub_do3)
    domain.add_hole(sub_do4)
    return domain


domain_domains = [
    Segment1D(low_high=(1.0, 2.0), is_main_domain=True),
    pytest.param(
        square_2D_mapped(),
        marks=pytest.mark.filterwarnings("ignore:.*Sobol sampling:UserWarning"),
    ),
    disk2D_subdomains(),
    disk2D_subdomains_holes(),
    Cube3D([(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)], is_main_domain=True),
]


@pytest.mark.parametrize("domain", volumetric_domains)
@pytest.mark.parametrize("sobol", [False, True])
def test_VolumetricSampler(domain, sobol):
    sampler = VolumetricSampler(domain, sobol=sobol)

    sampler_type = (
        torch.quasirandom.SobolEngine if sobol else torch.distributions.uniform.Uniform
    )

    assert sampler.domain is domain
    assert isinstance(sampler.base_sampler, sampler_type)
    assert (0 <= sampler.percent_in) and (sampler.percent_in <= 1)
    # print("sampler.percent_in: ", sampler.percent_in)

    if domain.is_mapped and domain.mapping.is_invertible:
        assert (0 <= sampler.percent_in) and (sampler.percent_in <= 1)
        assert isinstance(sampler.base_sampler_postmap, sampler_type)

    with pytest.raises(ValueError):
        sampler.sample(-1)

    with pytest.raises(TypeError):
        sampler.sample(1.0)

    nbpoints = [0, 1, 2, 3, 11, 111]
    points = [sampler.sample(n) for n in nbpoints]
    # print( tuple( p.shape == (n, domain.dim) for n, p in zip(nbpoints, points) ) )
    assert all(p.shape == (n, domain.dim) for n, p in zip(nbpoints, points))
    if not (domain.is_mapped and sobol):
        assert all(torch.all(domain.is_inside_postmap(p)) for p in points)

    if domain.is_mapped and domain.mapping.is_invertible:
        with pytest.raises(ValueError):
            sampler.sample_postmap(-1)

        with pytest.raises(TypeError):
            sampler.sample_postmap(1.0)

        nbpoints = [0, 1, 2, 3, 11, 111]
        points = [sampler.sample_postmap(n) for n in nbpoints]
        # print( tuple( p.shape == (n, domain.dim) for n, p in zip(nbpoints, points) ) )
        assert all(p.shape == (n, domain.dim) for n, p in zip(nbpoints, points))
        assert all(torch.all(domain.is_inside_postmap(p)) for p in points)


def test_VolumetricSampler_error():
    domain = polygon2D_low_percent_in(delta=1e-10)
    with pytest.raises(ValueError):
        VolumetricSampler(domain)

    with pytest.raises(TypeError):
        VolumetricSampler(1)


def test_SurfacicSampler_error():
    with pytest.raises(TypeError):
        SurfacicSampler(1)


@pytest.mark.parametrize("domain", surfacic_domains)
@pytest.mark.parametrize("sobol", [False, True])
def test_SurfacicSampler(domain, sobol):
    sampler = SurfacicSampler(domain, sobol=sobol)

    assert sampler.domain is domain
    assert isinstance(sampler.base_sampler, VolumetricSampler)

    with pytest.raises(ValueError):
        sampler.sample(-1)

    with pytest.raises(TypeError):
        sampler.sample(1.0)

    nbpoints = [0, 1, 2, 3, 11, 111]
    points = [sampler.sample(n, compute_normals=False) for n in nbpoints]
    # print( tuple( p.shape == (n, domain.dim) for n, p in zip(nbpoints, points) ) )
    assert all(p.shape == (n, domain.dim) for n, p in zip(nbpoints, points))

    if isinstance(domain, Point1D):
        p_value = (
            domain.parametric_domain.bounds[..., 0]
            + domain.parametric_domain.bounds[..., 1]
        ) / 2.0
        m_value = domain.surface_o_mapping(p_value)
        assert all(torch.allclose(p, m_value) for p in points)

    if isinstance(domain, Segment2D):
        SegmentSDF = domain.get_sdf()
        assert all(
            torch.allclose(SegmentSDF(p), torch.zeros(p.shape[0])) for p in points
        )

    if isinstance(domain, Sphere3D):

        def SphereSDF(x):
            return (torch.norm(x - domain.center, dim=1) - domain.radius)[:, None]

        assert all(
            torch.allclose(SphereSDF(p), torch.zeros(p.shape[0])) for p in points
        )

    if (domain.dim > 0) and (domain.dim <= 3):
        points_normals = [sampler.sample(n, compute_normals=True) for n in nbpoints]
        points = [p_n[0] for p_n in points_normals]
        normals = [p_n[1] for p_n in points_normals]
        assert all(p.shape == (n, domain.dim) for n, p in zip(nbpoints, points))
        assert all(p.shape == (n, domain.dim) for n, p in zip(nbpoints, normals))


def test_DomainSampler_error():
    with pytest.raises(TypeError):
        DomainSampler(1)

    with pytest.raises(TypeError):
        DomainSampler(square_2D_mapped(), n_pre_sampled_points=1.0)

    with pytest.raises(ValueError):
        DomainSampler(square_2D_mapped(), n_pre_sampled_points=0)

    with pytest.raises(TypeError):
        DomainSampler(square_2D_mapped(), n_pre_sampled_points_bc=1.0)

    with pytest.raises(ValueError):
        DomainSampler(square_2D_mapped(), n_pre_sampled_points_bc=0)


@pytest.mark.parametrize("domain", domain_domains)
@pytest.mark.parametrize("sobol", [False, True])
def test_DomainSampler(domain, sobol):
    sampler = DomainSampler(domain, sobol=sobol)

    assert sampler.domain is domain
    assert isinstance(sampler.vol_sampler, VolumetricSampler)
    assert all(isinstance(sam, SurfacicSampler) for sam in sampler.bc_sampler)
    assert all(isinstance(sam, SurfacicSampler) for sam in sampler.bc_holes_sampler)
    assert all(
        isinstance(sam, SurfacicSampler) for sam in sampler.bc_subdomains_sampler
    )

    nbpoints = [0, 1, 2, 3, 11, 111]
    points = [sampler.sample_new_points(n) for n in nbpoints]
    assert all(p.x.shape == (n, domain.dim) for n, p in zip(nbpoints, points))

    for i, subdomain in enumerate(domain.list_subdomains):
        conditions = [subdomain.is_inside(p.x) for p in points]
        assert all(
            not torch.any(cond) or all(p.labels[cond] == i + 1)
            for p, cond in zip(points, conditions)
        )

    labelslists = [torch.unique(point.labels).tolist() for point in points]
    list_of_labels = sampler.get_list_of_labels()
    assert len(list_of_labels) == 1 + len(domain.list_subdomains)
    assert all(isinstance(lls, list) for lls in labelslists)
    assert all(all(isinstance(ll, int) for ll in lls) for lls in labelslists)
    assert all(all((ll in list_of_labels) for ll in lls) for lls in labelslists)

    conditions0 = [(p.labels == 0) for p in points]
    points0 = [p.x[cond] for p, cond in zip(points, conditions0)]
    for subdomain in domain.list_subdomains:
        assert not any(torch.any(subdomain.is_inside(p)) for p in points0)

    nbpoints = [0, 1, 2, 3, 11, 111]
    bc_points = [sampler.bc_sample_new_points(n) for n in nbpoints]
    assert all(
        (p[i].x.shape == (n, domain.dim) for i in [0, 1])
        for n, p in zip(nbpoints, bc_points)
    )

    n_bc_main = len(sampler.bc_domains)
    n_bc_holes = len(sampler.bc_holes)
    n_bc_subdomains = len(sampler.bc_subdomains)
    nb_bc_all = n_bc_main + n_bc_holes + n_bc_subdomains

    nnbpoints = [1] * (nb_bc_all - 1)
    with pytest.raises(ValueError):
        sampler.bc_sample_new_points(nnbpoints)

    nbpoints = [0, 1, 2, 3, 11, 111]
    nnbpoints = [[i] * nb_bc_all for i in nbpoints]
    nnnbpoints = [i * nb_bc_all for i in nbpoints]
    bc_points = [sampler.bc_sample_new_points(n) for n in nnbpoints]
    assert all(
        (p[i].x.shape == (n, domain.dim) for i in [0, 1])
        for n, p in zip(nnnbpoints, bc_points)
    )

    labelslists = [torch.unique(point[0].labels).tolist() for point in bc_points]
    list_of_labels = sampler.get_list_of_bc_labels()
    assert len(list_of_labels) == (
        len(sampler.bc_domains) + len(sampler.bc_holes) + len(sampler.bc_subdomains)
    )
    assert all(isinstance(lls, list) for lls in labelslists)
    assert all(all(isinstance(ll, int) for ll in lls) for lls in labelslists)
    assert all(all((ll in list_of_labels) for ll in lls) for lls in labelslists)

    with pytest.raises(ValueError):
        sampler.bc_sample_pre_sampled_points(-1)

    with pytest.raises(TypeError):
        sampler.bc_sample_pre_sampled_points(1.0)

    with pytest.raises(ValueError):
        sampler.sample(-1)

    with pytest.raises(TypeError):
        sampler.sample(1.0)

    with pytest.raises(ValueError):
        sampler.bc_sample(-1)

    with pytest.raises(ValueError):
        sampler.bc_sample([1, -1])

    with pytest.raises(TypeError):
        sampler.bc_sample(1.0)

    with pytest.raises(TypeError):
        sampler.bc_sample([1.0, 1.0])

    sampler = DomainSampler(
        domain,
        pre_sampling=True,
        n_pre_sampled_points=10,
        pre_sampling_bc=True,
        n_pre_sampled_points_bc=10,
        sobol=sobol,
    )
    nbpoints = [0, 1, 2, 3, 11, 111]
    points = [sampler.sample(n) for n in nbpoints]
    assert all(p.x.shape == (n, domain.dim) for n, p in zip(nbpoints, points))
    # print("points[-2]: ", points[-2].x)
    # print("sampler.pts: ", sampler.pts.x)
    assert all(
        torch.all(torch.isin(p.x.contiguous(), sampler.pts.x.contiguous()))
        for p in points
    )

    bc_points = [sampler.bc_sample(n) for n in nbpoints]
    assert all(
        (p[i].x.shape == (n, domain.dim) for i in [0, 1])
        for n, p in zip(nbpoints, bc_points)
    )
    assert all(torch.all(torch.isin(p[0].x, sampler.bc_pts.x)) for p in bc_points)
    assert all(torch.all(torch.isin(p[1].x, sampler.bc_nrs.x)) for p in bc_points)


@pytest.mark.parametrize("sobol", [False, True])
@pytest.mark.filterwarnings("ignore:.*Sobol sampling:UserWarning")
def test_TensorizedSampler(sobol):
    sampler = TensorizedSampler(
        (
            UniformTimeSampler((1.0, 2.0)),
            DomainSampler(square_2D_mapped(), sobol=sobol),
            UniformParametricSampler([(1.2, 2.3), (0.0, 1.0)]),
        )
    )

    n = 11
    t, x, mu = sampler.sample(n)
    assert (t.shape == (n, 1)) and (x.shape == (n, 2)) and (mu.shape == (n, 2))

    t, (x, no), mu = sampler.bc_sample(n, index_bc=1)
    assert (
        (t.shape == (n, 1))
        and (x.shape == (n, 2))
        and (no.shape == (n, 2))
        and (mu.shape == (n, 2))
    )

    with pytest.raises(TypeError):
        sampler.bc_sample(n, index_bc=0)

    with pytest.raises(TypeError):
        sampler.bc_sample(n)

    sampler = TensorizedSampler((DomainSampler(square_2D_mapped(), sobol=sobol),))
    ((x, no),) = sampler.bc_sample(n)
    assert (x.shape == (n, 2)) and (no.shape == (n, 2))


# def test_SamplerSegment1D():
#     domain = Segment1D(low_high=(1.0, 2.0), is_main_domain=False)
#     sampler = VolumetricSampler(domain)
#     x = sampler.sample(1)
#     res = domain.is_inside(x)
#     assert res[0]
#
#
# def test_SamplerSegment1D_hole():
#     domain = Segment1D(low_high=(0.0, 2.0), is_main_domain=True)
#     sampler = VolumetricSampler(domain)
#     x = sampler.sample(2)
#     res = domain.is_inside(x)
#     assert torch.all(res)
#
#
# def test_SamplerSquare2D():
#     domain = Square2D([(-1.0, 1.0), (2.0, 4.0)], is_main_domain=True)
#     sub_domain = Square2D([(-0.2, 0.2), (2.8, 3.1)])
#     # bc_domains = domain.full_bc_domain() #Rémi TODO: test this
#     domain.add_subdomain(sub_domain)
#     sampler = DomainSampler(domain)
#     x = sampler.sample(10)
#     mask = sub_domain.is_inside(x.x)
#     assert torch.all(x[~mask].labels == 0)
#     assert torch.all(x[mask].labels == 1)
#
#
# def test_SamplerDisk2D():
#     domain = Disk2D(center=torch.tensor([0.1, 0.1]), radius=0.5, is_main_domain=True)
#     sampler = DomainSampler(domain)
#     x, n = sampler.bc_sample(10)
#     assert (x.x.shape == (10, 2)) and (x.labels.shape == (10,))
#     assert (n.x.shape == (10, 2)) and (n.labels.shape == (10,))
#
#
# def test_SamplerPolygone2D():
#     vertices = [(0, 0), (1, 0), (1.5, 0.5), (1, 1), (0, 1)]
#     domain = Polygon2D(vertices, is_main_domain=True)
#
#     lim_x = (
#         torch.tensor(vertices)[:, 0].min() - 0.1,
#         torch.tensor(vertices)[:, 0].max() + 0.1,
#     )
#     lim_y = (
#         torch.tensor(vertices)[:, 1].min() - 0.1,
#         torch.tensor(vertices)[:, 1].max() + 0.1,
#     )
#
#     bounds = (min(lim_x[0], lim_y[0]), max(lim_x[1], lim_y[1]))
#     domain.set_mapping(Mapping.Rot2D(torch.tensor(torch.pi / 3)), [bounds, bounds])
#     sampler = DomainSampler(domain)
#     x = sampler.sample(10)
#     xbc, n = sampler.bc_sample(10)
#     assert (x.x.shape == (10, 2)) and (x.labels.shape == (10,))
#     assert (xbc.x.shape == (10, 2)) and (torch.max(xbc.labels) == 4).item()
#
#
# def test_SamplerCube3D():
#     lim_x = (-1, 1)
#     lim_y = (2, 4)
#     lim_z = (0, 1)
#     domain = Cube3D([lim_x, lim_y, lim_z], is_main_domain=True)
#     sampler = DomainSampler(domain)
#     x = sampler.sample(10)
#     xbc, n = sampler.bc_sample(24)
#     assert (x.x.shape == (10, 3)) and (x.labels.shape == (10,))
#     assert (n.x.shape == (24, 3)) and (n.labels.shape == (24,))
#
#
# def test_UniformTimeSampler():
#     sampler = UniformTimeSampler((0.0, 2.0))
#     x = sampler.sample(10)
#     assert (x.x.shape == (10, 1)) and (x.labels.shape == (10,))
#
#
# def test_UniformParametricSampler():
#     sampler = UniformParametricSampler(bounds=[(1.0, 2.0), (0.0, 1.0), (-1.0, 1.0)])
#     x = sampler.sample(10)
#     assert (x.x.shape == (10, 3)) and (x.labels.shape == (10,))
#
#
# if __name__ == "__main__":
#     test_SamplerSegment1D()
#     test_SamplerSegment1D_hole()
#     test_SamplerSquare2D()
#     test_SamplerDisk2D()
#     test_SamplerPolygone2D()
#     test_SamplerCube3D()
#     test_UniformTimeSampler()
#     test_UniformParametricSampler()
#     print("All tests are passed !!!")
