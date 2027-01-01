import torch

from scimba_torch.approximation_space.nn_space import NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian1DNeumannStrongForm,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import ones as ones_lapl
from scimba_torch.physical_models.elliptic_pde.laplacians import zeros as zeros_lapl
from scimba_torch.physical_models.temporal_pde.abstract_temporal_pde import (
    FirstOrderTemporalPDE,
    GenericFirstOrderTemporalPDE,
    SecondOrderTemporalPDE,
    TemporalPDE,
    zeros_bc_rhs,
    zeros_rhs,
)
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor

N_COLLOC = 11
N_BC_COLLOC = 16


class DummyTemporalPDE(TemporalPDE):
    def __init__(self, space, linear=False):
        super().__init__(space, linear)

    def rhs(self, w, t, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bc_rhs(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def space_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1])

    def time_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1]) * 2.0

    def bc_operator(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def initial_condition(self, x, mu):
        return torch.zeros_like(x.x[:, 0:1])


def test_TemporalPDE():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(1, 1, GenericMLP, domain_x, sampler)

    pde = DummyTemporalPDE(space)

    assert pde.space is space
    assert pde.linear is False

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    dydx1_, dydx2_ = pde.grad(w, x)
    dydx1, dydx2 = space.grad(w, x)
    assert torch.equal(dydx1_, dydx1) and torch.equal(dydx2_, dydx2)

    dydt_ = pde.grad(w, t)
    dydt = space.grad(w, t)
    assert torch.equal(dydt_, dydt)

    r = pde.operator(w, t, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)
    assert torch.equal(r, torch.ones_like(x.x[:, 0:1]) * 3.0)

    pde = DummyTemporalPDE(space, True)
    assert pde.space is space
    assert pde.linear is True


class DummyTemporalPDESystem(TemporalPDE):
    def __init__(self, space, linear=False):
        super().__init__(space, linear)

    def rhs(self, w, t, x, mu):
        return torch.zeros_like(x.x[:, 0:1]), torch.zeros_like(x.x[:, 0:1])

    def bc_rhs(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def space_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1]), torch.ones_like(x.x[:, 0:1])

    def time_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1]) * 2.0, torch.ones_like(x.x[:, 0:1]) * 3.0

    def bc_operator(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def initial_condition(self, x, mu):
        return torch.zeros_like(x.x[:, 0:1]), torch.zeros_like(x.x[:, 0:1])


def test_TemporalPDE_systems():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(2, 1, GenericMLP, domain_x, sampler)

    pde = DummyTemporalPDESystem(space)

    assert pde.space is space
    assert pde.linear is False

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    u1, u2 = w.get_components()
    dydx1_, dydx2_ = pde.grad(u1, x)
    dydx1, dydx2 = space.grad(u1, x)
    assert torch.equal(dydx1_, dydx1) and torch.equal(dydx2_, dydx2)

    dydt_ = pde.grad(u2, t)
    dydt = space.grad(u2, t)
    assert torch.equal(dydt_, dydt)

    r1, r2 = pde.operator(w, t, x, mu)
    assert isinstance(r1, torch.Tensor) and isinstance(r2, torch.Tensor)
    assert r1.shape == (N_COLLOC, 1) and r2.shape == (N_COLLOC, 1)
    assert torch.equal(r1, torch.ones_like(x.x[:, 0:1]) * 3.0) and torch.equal(
        r2, torch.ones_like(x.x[:, 0:1]) * 4.0
    )


class DummyFirstOrderTemporalPDE(FirstOrderTemporalPDE):
    def __init__(self, space, linear=False):
        super().__init__(space, linear)

    def rhs(self, w, t, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bc_rhs(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def space_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1])

    def bc_operator(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def initial_condition(self, x, mu):
        return torch.zeros_like(x.x[:, 0:1])


def test_FirstOrderTemporalPDE():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(t, x, mu, theta):
        physical_vars = torch.concatenate((t, x, mu), dim=-1)
        return torch.func.functional_call(space, theta, physical_vars)

    pde = DummyFirstOrderTemporalPDE(space)

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)

    dydt = space.grad(w, t)

    r = pde.time_operator(w, t, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)
    assert torch.equal(r, dydt)

    theta = {k: v for k, v in space.named_parameters()}
    r_func = torch.cat(
        [
            pde.functional_time_operator(func_evaluate, t.x[i], x.x[i], mu.x[i], theta)[
                None, :
            ]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert r_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r, r_func)


class DummyFirstOrderTemporalPDESystem(FirstOrderTemporalPDE):
    def __init__(self, space, linear=False):
        super().__init__(space, linear)

    def rhs(self, w, t, x, mu):
        return torch.zeros_like(x.x[:, 0:1]), torch.zeros_like(x.x[:, 0:1])

    def bc_rhs(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def space_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1]), torch.ones_like(x.x[:, 0:1])

    def bc_operator(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def initial_condition(self, x, mu):
        return torch.zeros_like(x.x[:, 0:1]), torch.zeros_like(x.x[:, 0:1])


def test_FirstOrderTemporalPDE_systems():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(2, 1, GenericMLP, domain_x, sampler)

    pde = DummyFirstOrderTemporalPDESystem(space)

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)

    u1, u2 = w.get_components()
    dydt = space.grad(u1, t)

    r1, r2 = pde.time_operator(w, t, x, mu)
    assert isinstance(r1, torch.Tensor) and isinstance(r2, torch.Tensor)
    assert r1.shape == (N_COLLOC, 1) and r2.shape == (N_COLLOC, 1)
    assert torch.equal(r1, dydt)


class DummySecondOrderTemporalPDE(SecondOrderTemporalPDE):
    def __init__(self, space, linear=False):
        super().__init__(space, linear)

    def rhs(self, w, t, x, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def bc_rhs(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def space_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1])

    def bc_operator(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def initial_condition(self, x, mu):
        return torch.zeros_like(x.x[:, 0:1])


def test_SecondOrderTemporalPDE():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(1, 1, GenericMLP, domain_x, sampler)

    pde = DummySecondOrderTemporalPDE(space)

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)

    dydt = space.grad(w, t)
    d2yd2t = space.grad(dydt, t)
    r = pde.time_operator(w, t, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)
    assert torch.equal(r, d2yd2t)


class DummySecondOrderTemporalPDESystem(SecondOrderTemporalPDE):
    def __init__(self, space, linear=False):
        super().__init__(space, linear)

    def rhs(self, w, t, x, mu):
        return torch.zeros_like(x.x[:, 0:1]), torch.zeros_like(x.x[:, 0:1])

    def bc_rhs(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def space_operator(self, w, t, x, mu):
        return torch.ones_like(x.x[:, 0:1]), torch.ones_like(x.x[:, 0:1])

    def bc_operator(self, w, t, x, n, mu):
        return torch.zeros_like(x.x[:, 0:1])

    def initial_condition(self, x, mu):
        return torch.zeros_like(x.x[:, 0:1]), torch.zeros_like(x.x[:, 0:1])


def test_SecondOrderTemporalPDE_systems():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(2, 1, GenericMLP, domain_x, sampler)

    pde = DummySecondOrderTemporalPDESystem(space)

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    r = pde.time_operator(w, t, x, mu)
    assert isinstance(r, tuple)
    assert len(r) == 2
    assert all(ri.shape == (N_COLLOC, 1) for ri in r)


def test_zeros_rhs():
    t = LabelTensor(torch.rand(N_COLLOC, 1))
    x = LabelTensor(torch.rand(N_COLLOC, 2))
    mu = LabelTensor(torch.rand(N_COLLOC, 1))
    w = MultiLabelTensor(torch.rand(N_COLLOC, 1))
    assert torch.allclose(zeros_rhs(w, t, x, mu), torch.zeros(N_COLLOC, 1))

    assert torch.allclose(zeros_rhs(w, t, x, mu, 2), torch.zeros(N_COLLOC, 2))


def test_zeros_bc_rhs():
    t = LabelTensor(torch.rand(N_COLLOC, 1))
    x = LabelTensor(torch.rand(N_COLLOC, 2))
    n = LabelTensor(torch.rand(N_COLLOC, 2))
    mu = LabelTensor(torch.rand(N_COLLOC, 1))
    w = MultiLabelTensor(torch.rand(N_COLLOC, 1))
    assert torch.allclose(zeros_bc_rhs(w, t, x, n, mu), torch.zeros(N_COLLOC, 1))

    assert torch.allclose(zeros_bc_rhs(w, t, x, n, mu, 2), torch.zeros(N_COLLOC, 2))


def f_rhs_1D(w, t, x, mu):
    x1 = x.get_components()
    t = t.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1 * t)


def f_bc_1D(
    w,
    t,
    x,
    n,
    mu,
):
    x1 = x.get_components()
    return 0 * x1


def init_1D(x, mu):
    x1 = x.get_components()
    return torch.sin(2.0 * torch.pi * x1)


class HeatEquation1DStrongForm(GenericFirstOrderTemporalPDE):
    def __init__(
        self,
        space,
        init,
        f,
        g,
        **kwargs,
    ):
        space_component = Laplacian1DNeumannStrongForm(space)
        super().__init__(space, space_component, init, f, g, **kwargs)


def test_GenericFirstOrderTemporalPDE():
    domain_x = Segment1D((-1, 1), is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(t, x, mu, theta):
        physical_vars = torch.concatenate((t, x, mu), dim=-1)
        return torch.func.functional_call(space, theta, physical_vars)

    pde = HeatEquation1DStrongForm(space, init_1D, f_rhs_1D, f_bc_1D)

    assert pde.space is space
    assert pde.linear is True
    assert isinstance(pde.space_component, Laplacian1DNeumannStrongForm)
    assert pde.space_component.f is ones_lapl
    assert pde.space_component.g is zeros_lapl
    assert pde.init is init_1D
    assert pde.f is f_rhs_1D
    assert pde.g is f_bc_1D

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    r = pde.operator(w, t, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    theta = {k: v for k, v in space.named_parameters()}
    r_func = torch.cat(
        [
            pde.functional_operator(func_evaluate, t.x[i], x.x[i], mu.x[i], theta)[
                None, :
            ]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert r_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r, r_func)

    source = pde.rhs(w, t, x, mu)
    assert isinstance(source, torch.Tensor)
    assert source.shape == (N_COLLOC, 1)

    ic_source = pde.initial_condition(x, mu)
    assert isinstance(ic_source, torch.Tensor)
    assert ic_source.shape == (N_COLLOC, 1)

    r_ic = space.evaluate(LabelTensor(torch.zeros_like(t.x)), x, mu).get_components()
    r_ic_func = torch.cat(
        [
            pde.functional_operator_ic(func_evaluate, x.x[i], mu.x[i], theta)[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert r_ic_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r_ic, r_ic_func)

    t, xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=1)  ## bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(t, x, mu)
    bc_r = pde.bc_operator(w, t, x, n, mu)
    assert isinstance(bc_r, torch.Tensor)
    assert bc_r.shape == (N_BC_COLLOC, 1)

    bc_r_func = torch.cat(
        [
            pde.functional_operator_bc(
                func_evaluate, t.x[i], x.x[i], n.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )
    assert bc_r_func.shape == (N_BC_COLLOC, 1)
    assert torch.allclose(bc_r, bc_r_func)

    bc_source = pde.bc_rhs(w, t, x, n, mu)
    assert isinstance(bc_source, torch.Tensor)
    assert bc_source.shape == (N_BC_COLLOC, 1)
