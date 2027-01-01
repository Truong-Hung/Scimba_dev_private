import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    EllipticPDE,
    RitzFormEllipticPDE,
    StrongFormEllipticPDE,
    WeakFormEllipticPDE,
)


def test_EllipticPDE():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    pde = EllipticPDE(space)

    assert pde.space is space
    assert pde.linear is False

    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)
    dydx1_, dydx2_ = pde.grad(w, x)
    dydx1, dydx2 = space.grad(w, x)
    assert torch.equal(dydx1_, dydx1) and torch.equal(dydx2_, dydx2)


def m_rhs(x, mu):
    return torch.zeros_like(x.x[:, 0:1])


def m_bc_rhs(x, mu):
    return torch.zeros_like(x.x[:, 0:1])


class Laplacian2DDirichletStrongForm(StrongFormEllipticPDE):
    def __init__(self, space, **kwargs):
        super().__init__(space, linear=True, bc_residual_size=1, **kwargs)

    def rhs(self, w, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def operator(self, w, x, mu):
        u = w.get_components()
        alpha = mu.get_components()
        u_x, u_y = self.grad(u, x)
        u_xx, _ = self.grad(u_x, x)
        _, u_yy = self.grad(u_y, x)
        return -alpha * (u_xx + u_yy)

    def bc_rhs(self, w, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    # Dirichlet condition
    def bc_operator(self, w, x, n, mu):
        u = w.get_components()
        return u


def test_StrongFormEllipticPDE():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    pde = Laplacian2DDirichletStrongForm(space)
    assert pde.residual_size == 1
    assert pde.bc_residual_size == 1


class Dummy2DWeakForm(WeakFormEllipticPDE):
    def __init__(self, space, **kwargs):
        super().__init__(space, linear=False)

    def linearform(self, w, v, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bilinearform(self, w, v, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bc_linearform(self, w, v, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bc_bilinearform(self, w, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])


def test_WeakForm_EllipticPDE():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    pde = Dummy2DWeakForm(space)
    assert pde.residual_size == 1


class Dummy2DRitzForm(RitzFormEllipticPDE):
    def __init__(self, space, **kwargs):
        super().__init__(space, linear=False, bc_residual_size=1, **kwargs)

    def linearform(self, w, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def quadraticform(self, w, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bc_rhs(self, w, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bc_operator(self, w, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])


def test_RitzForm_EllipticPDE():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    pde = Dummy2DRitzForm(space)
    assert pde.residual_size == 1
    assert pde.bc_residual_size == 1
    assert not pde.linear
