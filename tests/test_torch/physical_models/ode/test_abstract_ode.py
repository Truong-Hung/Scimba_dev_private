import torch

from scimba_torch.approximation_space.nn_space import NNtSpace
from scimba_torch.integration.monte_carlo import TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.ode.abstract_ode import (
    AbstractODE,
)

N_COLLOC = 11


class DummyODE(AbstractODE):
    def time_operator(self, w, t, mu):
        u = w.get_components()
        alpha = mu.get_components()
        return self.grad(u, t) - alpha * u


def f_ini(mu):
    return torch.exp(mu)


def test_ode():
    sampler = TensorizedSampler(
        [UniformTimeSampler((0.0, 1.0)), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNtSpace(1, 1, GenericMLP, sampler)

    ode = DummyODE(space, f_ini)

    assert ode.space is space
    assert ode.linear

    t, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, mu)

    dwdt_ = ode.grad(w, t)
    dwdt = space.grad(w, t)
    assert torch.equal(dwdt_, dwdt)

    dwdmu_ = ode.grad(w, mu)
    dwdmu = space.grad(w, mu)
    assert torch.equal(dwdmu_, dwdmu)

    r = ode.operator(w, t, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)
    assert torch.equal(r, dwdt_ - mu.x * w.w)


class DummyTemporalODESystem(AbstractODE):
    def __init__(self, space, f_ini):
        super().__init__(space, f_ini, n_equations=2)

    def time_operator(self, w, t, mu):
        x, y = w.get_components()
        mu = mu.get_components()
        dx_dt = self.grad(x, t)
        dy_dt = self.grad(y, t)
        return dx_dt + mu * x + y, dy_dt - x + mu * y


def f_ini_system(mu):
    return torch.cat([torch.exp(mu), torch.exp(mu) * 2.0], dim=-1)


def test_ode_system():
    sampler = TensorizedSampler(
        [UniformTimeSampler((0.0, 1.0)), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNtSpace(2, 1, GenericMLP, sampler)

    ode = DummyTemporalODESystem(space, f_ini_system)

    assert ode.space is space
    assert ode.linear is True

    t, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, mu)
    x, y = w.get_components()

    dxdt_, dydt_ = ode.grad(x, t), ode.grad(y, t)
    dxdt, dydt = space.grad(x, t), space.grad(y, t)
    assert torch.equal(dxdt_, dxdt) and torch.equal(dydt_, dydt)

    dxdmu_, dydmu_ = ode.grad(x, mu), ode.grad(y, mu)
    dxdmu, dydmu = space.grad(x, mu), space.grad(y, mu)
    assert torch.equal(dxdmu_, dxdmu) and torch.equal(dydmu_, dydmu)

    r1, r2 = ode.operator(w, t, mu)
    assert isinstance(r1, torch.Tensor) and isinstance(r2, torch.Tensor)
    assert r1.shape == (N_COLLOC, 1) and r2.shape == (N_COLLOC, 1)
    assert torch.equal(r1, dxdt + mu.x * x + y)
    assert torch.equal(r2, dydt - x + mu.x * y)
