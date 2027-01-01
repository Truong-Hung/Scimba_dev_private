import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian1DDirichletStrongForm,
    Laplacian1DDirichletStrongFormNoParam,
    Laplacian1DNeumannStrongForm,
    Laplacian2DDirichletRitzForm,
    Laplacian2DDirichletStrongForm,
    ones,
    zeros,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 11
N_BC_COLLOC = 16


def test_zeros():
    x = LabelTensor(torch.rand(N_COLLOC, 2))
    mu = LabelTensor(torch.rand(N_COLLOC, 1))
    assert torch.allclose(zeros(x, mu), torch.zeros(N_COLLOC, 1))

    assert torch.allclose(zeros(x, mu, 2), torch.zeros(N_COLLOC, 2))


def test_ones():
    x = LabelTensor(torch.rand(N_COLLOC, 2))
    mu = LabelTensor(torch.rand(N_COLLOC, 1))
    assert torch.allclose(ones(x, mu), torch.ones(N_COLLOC, 1))

    assert torch.allclose(ones(x, mu, 2), torch.ones(N_COLLOC, 2))


def f_rhs_1D(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1)


def f_bc_1D(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    return torch.ones_like(x1)


def test_Laplacian1DNeumann_StrongForm():
    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    sampler = TensorizedSampler(
        (DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)]))
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space, theta, physical_vars)

    pde = Laplacian1DNeumannStrongForm(space, f=f_rhs_1D, g=f_bc_1D)

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    r = pde.operator(w, x, mu)
    source = pde.rhs(w, x, mu)

    assert r.shape == (N_COLLOC, 1)
    assert source.shape == (N_COLLOC, 1)

    theta = {k: v for k, v in space.named_parameters()}
    r_func = torch.cat(
        [
            pde.functional_operator(func_evaluate, x.x[i], mu.x[i], theta)[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )

    assert r_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r, r_func)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)  ## bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(x, mu)
    bc_r = pde.bc_operator(w, x, n, mu)
    bc_source = pde.bc_rhs(w, x, n, mu)

    assert bc_r.shape == (N_BC_COLLOC, 1)
    assert bc_source.shape == (N_BC_COLLOC, 1)

    bc_r_func = torch.cat(
        [
            pde.functional_operator_bc(func_evaluate, x.x[i], n.x[i], mu.x[i], theta)[
                None, :
            ]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )

    assert bc_r_func.shape == (N_BC_COLLOC, 1)
    assert torch.allclose(bc_r, bc_r_func)


def test_Laplacian1DDirichlet_StrongForm():
    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    sampler = TensorizedSampler(
        (DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)]))
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space, theta, physical_vars)

    pde = Laplacian1DDirichletStrongForm(space, f=f_rhs_1D, g=f_bc_1D)

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    r = pde.operator(w, x, mu)
    source = pde.rhs(w, x, mu)

    assert r.shape == (N_COLLOC, 1)
    assert source.shape == (N_COLLOC, 1)

    theta = {k: v for k, v in space.named_parameters()}
    r_func = torch.cat(
        [
            pde.functional_operator(func_evaluate, x.x[i], mu.x[i], theta)[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )

    assert r_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r, r_func)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)  ## bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(x, mu)
    bc_r = pde.bc_operator(w, x, n, mu)
    bc_source = pde.bc_rhs(w, x, n, mu)

    assert bc_r.shape == (N_BC_COLLOC, 1)
    assert bc_source.shape == (N_BC_COLLOC, 1)

    bc_r_func = torch.cat(
        [
            pde.functional_operator_bc(func_evaluate, x.x[i], n.x[i], mu.x[i], theta)[
                None, :
            ]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )

    assert bc_r_func.shape == (N_BC_COLLOC, 1)
    assert torch.allclose(bc_r, bc_r_func)


def f_rhs_1D_noparam(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    return torch.sin(2.0 * torch.pi * x1)


def f_bc_1D_noparam(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    return torch.ones_like(x1)


def test_Laplacian1DDirichlet_StrongForm_NoParam():
    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    sampler = TensorizedSampler((DomainSampler(domain_x), UniformParametricSampler([])))
    space = NNxSpace(1, 0, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space, theta, physical_vars)

    pde = Laplacian1DDirichletStrongFormNoParam(
        space, f=f_rhs_1D_noparam, g=f_bc_1D_noparam
    )

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    r = pde.operator(w, x, mu)
    source = pde.rhs(w, x, mu)

    assert r.shape == (N_COLLOC, 1)
    assert source.shape == (N_COLLOC, 1)

    theta = {k: v for k, v in space.named_parameters()}
    r_func = torch.cat(
        [
            pde.functional_operator(func_evaluate, x.x[i], mu.x[i], theta)[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )

    assert r_func.shape == (N_COLLOC, 1)
    assert torch.allclose(r, r_func)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)  ## bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(x, mu)
    bc_r = pde.bc_operator(w, x, n, mu)
    bc_source = pde.bc_rhs(w, x, n, mu)

    assert bc_r.shape == (N_BC_COLLOC, 1)
    assert bc_source.shape == (N_BC_COLLOC, 1)

    bc_r_func = torch.cat(
        [
            pde.functional_operator_bc(func_evaluate, x.x[i], n.x[i], mu.x[i], theta)[
                None, :
            ]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )

    assert bc_r_func.shape == (N_BC_COLLOC, 1)
    assert torch.allclose(bc_r, bc_r_func)


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1) * torch.sin(2.0 * torch.pi * x2)


def f_bc(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def test_Laplacian2DDirichlet_StrongForm():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        (DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)]))
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)
    pde = Laplacian2DDirichletStrongForm(space, f=f_rhs, g=f_bc)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space, theta, physical_vars)

    n_colloc = 10
    x, mu = sampler.sample(n_colloc)
    w = space.evaluate(x, mu)
    r = pde.operator(w, x, mu)
    source = pde.rhs(w, x, mu)

    assert r.shape == (n_colloc, 1)
    assert source.shape == (n_colloc, 1)

    theta = {k: v for k, v in space.named_parameters()}
    r_func = torch.cat(
        [
            pde.functional_operator(func_evaluate, x.x[i], mu.x[i], theta)[None, :]
            for i in range(n_colloc)
        ],
        dim=0,
    )
    assert torch.allclose(r, r_func)

    n_bc_colloc = 16
    xn, mu = sampler.bc_sample(n_bc_colloc, index_bc=0)  ## bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(x, mu)
    bc_r = pde.bc_operator(w, x, n, mu)
    bc_source = pde.bc_rhs(w, x, n, mu)

    assert bc_r.shape == (n_bc_colloc, 1)
    assert bc_source.shape == (n_bc_colloc, 1)

    bc_r_func = torch.cat(
        [
            pde.functional_operator_bc(func_evaluate, x.x[i], n.x[i], mu.x[i], theta)[
                None, :
            ]
            for i in range(n_bc_colloc)
        ],
        dim=0,
    )
    assert torch.allclose(bc_r, bc_r_func)


def test_Laplacian2DDirichlet_RitzForm():
    def mjactheta(func, *args, theta_pos=-1) -> torch.Tensor:
        js = torch.func.jacrev(func, theta_pos)(*args).values()
        fshape = func(*args).shape
        reshape_arg = fshape + (-1,)
        res = torch.cat([j.reshape(reshape_arg) for j in js], dim=-1)

        return res

    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler(
        (DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)]))
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)
    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs, g=f_bc)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space, theta, physical_vars)

    n_colloc = 10
    x, mu = sampler.sample(n_colloc)
    w = space.evaluate(x, mu)
    r1 = pde.linearform(w, x, mu)
    r2 = pde.quadraticform(w, x, mu)

    assert r1.shape == (n_colloc, 1) and r2.shape == (n_colloc, 1)

    theta = {k: v for k, v in space.named_parameters()}

    Phi = torch.cat(
        [
            mjactheta(
                torch.func.jacrev(func_evaluate, 0), x.x[i], mu.x[i], theta
            ).transpose(-1, -2)
            for i in range(n_colloc)
        ],
        dim=0,
    )

    # print(Phi.shape)
    dPhi = {"eval_and_gradx_and_gradtheta": Phi}
    M = pde.energy_matrix(dPhi, x.x, mu.x)
    # print(M.shape)
    assert Phi.shape == (n_colloc, space.ndof, 2)
    assert M.shape == (Phi.shape[1], Phi.shape[1])

    n_bc_colloc = 16
    xn, mu = sampler.bc_sample(n_bc_colloc, index_bc=0)  ## bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(x, mu)
    bc_r = pde.bc_operator(w, x, n, mu)
    bc_source = pde.bc_rhs(w, x, n, mu)

    assert bc_r.shape == (n_bc_colloc, 1)
    assert bc_source.shape == (n_bc_colloc, 1)

    bc_r_func = torch.cat(
        [
            pde.functional_operator_bc(func_evaluate, x.x[i], n.x[i], mu.x[i], theta)[
                None, :
            ]
            for i in range(n_bc_colloc)
        ],
        dim=0,
    )
    assert torch.allclose(bc_r, bc_r_func)
