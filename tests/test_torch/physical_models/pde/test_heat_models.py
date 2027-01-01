import torch

from scimba_torch.approximation_space.nn_space import NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation1DDirichletStrongForm,
    HeatEquation1DStrongForm,
    HeatEquation2DStrongForm,
    HeatEquation2DStrongFormImplicit,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 11
N_BC_COLLOC = 11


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


def test_HeatEquation1D_StrongForm():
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


def test_HeatEquation1DDirichlet_StrongForm():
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

    pde = HeatEquation1DDirichletStrongForm(space, init_1D, f_rhs_1D, f_bc_1D)

    assert pde.space is space
    assert pde.linear is True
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
    assert torch.equal(bc_r, w.get_components())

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


def f_rhs(w, t, x, mu):
    x1, x2 = x.get_components()
    t = t.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1 * t) * torch.sin(2.0 * torch.pi * x2 * t)


def f_bc(w, t, x, n, mu):
    x1, _ = x.get_components()
    return 0 * x1


def init(x, mu):
    x1, _ = x.get_components()
    return torch.sin(2.0 * torch.pi * x1)


def test_HeatEquation2D_StrongForm():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0, 1e-2)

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

    pde = HeatEquation2DStrongForm(space, init=init, f=f_rhs, g=f_bc)

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    space_part = pde.space_operator(w, t, x, mu)
    time_part = pde.time_operator(w, t, x, mu)
    r = pde.operator(w, t, x, mu)
    source = pde.rhs(w, t, x, mu)

    assert space_part.shape == (N_COLLOC, 1)
    assert time_part.shape == (N_COLLOC, 1)
    assert r.shape == (N_COLLOC, 1)
    assert source.shape == (N_COLLOC, 1)
    assert torch.allclose(r, space_part + time_part)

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

    t, xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=1)  # bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(t, x, mu)
    bc_r = pde.bc_operator(w, t, x, n, mu)
    bc_source = pde.bc_rhs(w, t, x, n, mu)

    assert bc_r.shape == (N_BC_COLLOC, 1)
    assert bc_source.shape == (N_BC_COLLOC, 1)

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


def f_ini(x, mu):
    x1, _ = x.get_components()
    return torch.sin(2.0 * torch.pi * x1)


def test_HeatEquation2DStrongFormImplicit():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0, 1e-2)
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

    dt = 1e-4
    alpha = 0.5
    pde = HeatEquation2DStrongFormImplicit(
        space, init=f_ini, f=f_rhs, g=f_bc, dt=dt, alpha=alpha
    )

    assert pde.dt == dt
    assert pde.alpha == alpha

    dt = 1e-3
    alpha = 1.0
    pde = HeatEquation2DStrongFormImplicit(space, init=f_ini, f=f_rhs, g=f_bc)

    assert pde.dt == dt
    assert pde.alpha == alpha

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    space_part = pde.space_operator(w, t, x, mu)
    r = w.w - alpha * dt * space_part

    assert space_part.shape[0] == N_COLLOC

    theta = {k: v for k, v in space.named_parameters()}
    r_func = torch.cat(
        [
            pde.functional_operator(
                lambda x, mu, theta: func_evaluate(t.x[i], x, mu, theta),
                x.x[i],
                mu.x[i],
                theta,
            )[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )

    assert r_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r, r_func)

    source = pde.rhs(w, t, x, mu)
    ic_source = pde.initial_condition(x, mu)

    assert source.shape[0] == N_COLLOC
    assert ic_source.shape[0] == N_COLLOC

    r_ic = space.evaluate(t, x, mu).get_components()
    r_ic_func = torch.cat(
        [
            pde.functional_operator_ic(
                lambda x, mu, theta: func_evaluate(t.x[i], x, mu, theta),
                x.x[i],
                mu.x[i],
                theta,
            )[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert r_ic_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r_ic, r_ic_func)

    t, xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=1)
    x, n = xn[0], xn[1]
    w = space.evaluate(t, x, mu)
    bc_r = pde.bc_operator(w, t, x, n, mu)

    bc_r_func = torch.cat(
        [
            pde.functional_operator_bc(
                lambda x, mu, theta: func_evaluate(t.x[i], x, mu, theta),
                t.x[i],
                x.x[i],
                n.x[i],
                mu.x[i],
                theta,
            )[None, :]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )
    assert bc_r_func.shape == (N_BC_COLLOC, 1)
    assert torch.allclose(bc_r, bc_r_func)

    bc_source = pde.bc_rhs(w, t, x, n, mu)
    assert bc_r.shape[0] == N_BC_COLLOC
    assert bc_source.shape[0] == N_BC_COLLOC
