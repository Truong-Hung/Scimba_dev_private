import pytest

import scimba
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.domains_1d import Point1D, Segment1D
from scimba_jax.domains.meshless_domains.domains_nd import (
    BallND,
    CartesianProduct,
    HypercubeND,
    HypersquareND,
    SphereND,
)


class TestHypersquareND:
    def test_get_sdf(self):
        origin = [0.0, 1.0, 1.0]
        basis = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        domain = HypersquareND(origin, basis)

        assert domain.get_sdf() is NotImplemented
        # with pytest.raises(NotImplementedError):
        # domain.get_sdf()


class TestSphereND:
    def test_init_3d(self):
        center = [0.0, 1.0, 1.0]
        radius = 2.0
        domain = SphereND(center, radius)
        assert domain.dim == 3
        assert domain.domain_type == "2_Sphere"
        assert domain.dim_parametric == domain.dim - 1
        assert isinstance(domain.parametric_domain, HypercubeND)
        assert isinstance(domain.surface, DomainMapping)

        domain2 = SphereND(scimba.xp.array(center), radius)
        assert scimba.xp.all(domain.center == domain2.center)

    def test_point_normal_nd(self, dim=3):
        center = scimba.xp.ones(dim)
        radius = 2.0
        domain = SphereND(center, radius)

        mapping = DomainMapping.n_sphere(center, radius)
        param_point = scimba.xp.ones((1, dim - 1))
        point = mapping(param_point)
        assert scimba.xp.all(point == domain.surface(param_point))

        normal = (domain.surface(param_point) - center) / radius
        assert scimba.xp.allclose(normal, domain.compute_normals(param_point))

    def test_get_sdf(self):
        center = scimba.xp.ones(2)
        radius = 2.0
        domain = SphereND(center, radius)

        assert domain.get_sdf() is NotImplemented
        # with pytest.raises(NotImplementedError):
        # domain.get_sdf()


class TestHypercubeND:
    def test_init_0d(self):
        bounds = scimba.xp.zeros((0, 2))
        with pytest.raises(ValueError):
            HypercubeND(bounds)

    def test_invalid_bounds(self):
        with pytest.raises(ValueError):
            HypercubeND(scimba.xp.array([0.0, 1.0]))  # shape (2,) not (n, 2)

    def test_full_bc_nd(self, dim=1):
        # print("dim: ", dim)
        domain = HypercubeND([(0.0, 1.0)] * dim, is_main_domain=True)

        m_id = DomainMapping.minus_identity(dim)
        domain.set_mapping(m_id, [(-2.0, 2.0)] * dim)

        bcs = domain.full_bc_domain()
        assert isinstance(bcs, list)
        if dim == 1:
            assert all(isinstance(bc, Point1D) for bc in bcs)
        else:
            assert isinstance(bcs, list) and all(
                isinstance(bc, HypersquareND) for bc in bcs
            )
        assert all(bc.is_mapped and bc.mapping is m_id for bc in bcs)
        assert len(bcs) == 2 * dim

        # if dim == 2:
        #     domain.full_bc_domain_2d()
        # else:
        #     with pytest.raises(NotImplementedError):
        #         domain.full_bc_domain_2d()

    def test_boundary(self, dim=3):
        # print("dim: ", dim)
        domain = HypercubeND([(1.0, 3.0)] * dim)
        bcs = domain.full_bc_domain()
        # check that the normal points outside domain
        for bc in bcs:
            if dim > 1:
                param_point = scimba.xp.ones((1, dim - 1)) * 0.5
            else:
                param_point = scimba.xp.array([bc.parametric_domain.bounds[0, 0]])
            point = bc.surface_o_mapping(param_point)
            assert domain.is_on_boundary(point[None])


class TestBallND:
    def test_init_0d(self):
        center = scimba.xp.zeros((0))
        with pytest.raises(ValueError):
            BallND(center, 1.0, is_main_domain=True)

    def test_invalid_center(self):
        with pytest.raises(ValueError):
            BallND([[0.0, 0.0], [1.0, 1.0]], 1.0)  # 2D array, not 1D

    def test_full_bc_nd(self, dim=2):
        center = [0.0] * dim
        radius = 2.0
        n_ball = BallND(center, radius, is_main_domain=True)

        m_id = DomainMapping.minus_identity(dim)
        n_ball.set_mapping(m_id, [(-2.0, 2.0)] * dim)

        bcs = n_ball.full_bc_domain()
        assert isinstance(bcs, list)
        if dim == 1:
            assert all(isinstance(bc, Point1D) for bc in bcs)
            assert len(bcs) == 2
        else:
            assert all(isinstance(bc, SphereND) for bc in bcs)
            assert len(bcs) == 1
        assert all(bc.is_mapped and bc.mapping is m_id for bc in bcs)

    def test_boundary(self, dim=1):
        center = scimba.xp.arange(0, dim)
        radius = 2.0
        n_ball = BallND(center, radius)
        bcs = n_ball.full_bc_domain()
        # check that the normal points outside domain
        for bc in bcs:
            if dim > 1:
                param_point = scimba.xp.ones((1, dim - 1)) * 0.5
            else:
                param_point = scimba.xp.array([bc.parametric_domain.bounds[0, 0]])
            point = bc.surface_o_mapping(param_point)
            assert n_ball.is_on_boundary(point)


class TestCartesianProduct:
    def test_two_segments_sdf(self):
        s1 = Segment1D((0.0, 1.0))
        s2 = Segment1D((0.0, 2.0))
        domain = CartesianProduct([s1, s2], is_main_domain=True)
        # print(domain.sdf(scimba.xp.array([[0.5, 1.0]])))
        # print(domain.sdf(scimba.xp.array([[0.5, 1.5]])))
        assert scimba.xp.allclose(
            domain.sdf(scimba.xp.array([[0.5, 1.0]])), scimba.xp.array([[-0.5]])
        )
        assert scimba.xp.allclose(
            domain.sdf(scimba.xp.array([[0.5, 1.5]])), scimba.xp.array([[-0.5]])
        )

    def test_init_error(self):
        s1 = Segment1D((0.0, 1.0))
        s2 = Segment1D((0.0, 2.0), is_main_domain=True)

        m_id = DomainMapping.minus_identity(1)
        s2.set_mapping(m_id, [(-2.0, 2.0)] * 1)
        s2.mapping.is_invertible = False

        with pytest.raises(ValueError):
            CartesianProduct([s1, s2], is_main_domain=True)

    def test_is_inside(self):
        s1 = Segment1D((0.0, 1.0))
        s2 = Segment1D((0.0, 1.0))
        domain = CartesianProduct([s1, s2], is_main_domain=True)
        x_in = scimba.xp.array([[0.5, 0.5]])
        x_out1 = scimba.xp.array([[2.0, 0.5]])  # outside s1
        x_out2 = scimba.xp.array([[0.5, 2.0]])  # outside s2
        assert domain.is_inside(x_in)[0]
        assert not domain.is_inside(x_out1)[0]
        assert not domain.is_inside(x_out2)[0]

    def test_is_outside(self):
        s1 = Segment1D((0.0, 1.0))
        s2 = Segment1D((0.0, 1.0))
        domain = CartesianProduct([s1, s2], is_main_domain=True)
        x_in = scimba.xp.array([[0.5, 0.5]])
        x_out = scimba.xp.array([[2.0, 0.5]])
        assert not domain.is_outside(x_in)[0]
        assert domain.is_outside(x_out)[0]

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            CartesianProduct([])

    def test_full_bc_domain_not_implemented(self):
        s1 = Segment1D((0.0, 1.0))
        domain = CartesianProduct([s1])
        with pytest.raises(NotImplementedError):
            domain.full_bc_domain()
