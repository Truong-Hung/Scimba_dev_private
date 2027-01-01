from typing import Generator

import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.domain.meshless_domain.domain_3d import Cube3D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian1DDirichletStrongForm,
    Laplacian1DNeumannStrongForm,
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.physical_models.elliptic_pde.linear_order_2 import (
    DivAGradUPDE,
    LinearOrder2PDE,
    a_laplacian,
    b_laplacian,
    c_laplacian,
    d_dirichlet,
    e_dirichlet,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 11
N_BC_COLLOC = 13

dims = [1, 2, 3]


@pytest.mark.parametrize("spatial_dim", dims)
def test_A_laplacian(spatial_dim):
    A_func = a_laplacian(spatial_dim)
    arg = torch.rand((N_COLLOC, spatial_dim))
    res = A_func(arg)
    eye = torch.eye(spatial_dim, dtype=torch.get_default_dtype())
    assert res.shape == (N_COLLOC, spatial_dim, spatial_dim)
    assert all(torch.equal(res[i, :, :], eye) for i in range(N_COLLOC))


@pytest.mark.parametrize("spatial_dim", dims)
def test_b_laplacian(spatial_dim):
    b_func = b_laplacian(spatial_dim)
    arg = torch.rand((N_COLLOC, spatial_dim))
    res = b_func(arg)
    zer = torch.zeros((spatial_dim,), dtype=torch.get_default_dtype())
    assert res.shape == (N_COLLOC, spatial_dim)
    assert all(torch.equal(res[i, :], zer) for i in range(N_COLLOC))


@pytest.mark.parametrize("spatial_dim", [1, 2])
def test_c_laplacian(spatial_dim):
    c_func = c_laplacian()
    arg = torch.rand((N_COLLOC, spatial_dim))
    res = c_func(arg)
    zer = torch.tensor(0.0, dtype=torch.get_default_dtype())
    assert res.shape == (N_COLLOC, 1)
    assert all(torch.equal(res[i, 0], zer) for i in range(N_COLLOC))


@pytest.mark.parametrize("spatial_dim", [1, 2])
def test_d_Dirichlet(spatial_dim):
    d_func = d_dirichlet()
    arg = torch.rand((N_COLLOC, spatial_dim))
    res = d_func(arg)
    one = torch.tensor(1.0, dtype=torch.get_default_dtype())
    assert res.shape == (N_COLLOC, 1)
    assert all(torch.equal(res[i, 0], one) for i in range(N_COLLOC))


@pytest.mark.parametrize("spatial_dim", [1, 2])
def test_e_Dirichlet(spatial_dim):
    e_func = e_dirichlet()
    arg = torch.rand((N_COLLOC, spatial_dim))
    res = e_func(arg)
    zer = torch.tensor(0.0, dtype=torch.get_default_dtype())
    assert res.shape == (N_COLLOC, 1)
    assert all(torch.equal(res[i, 0], zer) for i in range(N_COLLOC))


def f_rhs_1D(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1)


def f_bc_1D(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    return torch.ones_like(x1)


def d_Neumann():
    return lambda var: (
        torch.tensor(
            0.0, dtype=torch.get_default_dtype(), device=torch.get_default_device()
        )[None]
    ).repeat([var.shape[0], 1])


def e_Neumann():
    return lambda var: (
        torch.tensor(
            1.0, dtype=torch.get_default_dtype(), device=torch.get_default_device()
        )[None]
    ).repeat([var.shape[0], 1])


def test_linear_order_2PDE_1D():
    # laplacian 1D Dirichlet
    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space1 = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space1, theta, physical_vars)

    pde_linear_order_2 = LinearOrder2PDE(space1, 1, f_rhs_1D, f_bc_1D)
    pde_truth = Laplacian1DDirichletStrongForm(space1, f=f_rhs_1D, g=f_bc_1D)

    assert pde_linear_order_2.space is space1
    assert pde_linear_order_2.spatial_dim == 1
    assert pde_linear_order_2.f is f_rhs_1D
    assert pde_linear_order_2.g is f_bc_1D
    assert pde_linear_order_2.linear
    assert pde_linear_order_2.residual_size == 1
    assert pde_linear_order_2.bc_residual_size == 1

    x, mu = sampler.sample(N_COLLOC)
    w = space1.evaluate(x, mu)
    w_x = pde_linear_order_2.grad(w, x)
    assert isinstance(w_x, torch.Tensor)
    assert w_x.shape == (N_COLLOC, 1)
    assert torch.equal(pde_linear_order_2.rhs(w, x, mu), f_rhs_1D(x, mu))

    r = pde_linear_order_2.operator(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    r_truth = pde_truth.operator(w, x, mu)
    assert torch.allclose(r, r_truth)

    theta = {k: v for k, v in space1.named_parameters()}
    r_func = torch.cat(
        [
            pde_linear_order_2.functional_operator(
                func_evaluate, x.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r, r_func)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)
    x, n = xn[0], xn[1]
    w = space1.evaluate(x, mu)
    assert torch.equal(pde_linear_order_2.bc_rhs(w, x, n, mu), f_bc_1D(x, mu))

    r_bc = pde_linear_order_2.bc_operator(w, x, n, mu)
    assert isinstance(r_bc, torch.Tensor)
    assert r_bc.shape == (N_BC_COLLOC, 1)

    r_bc_truth = pde_truth.bc_operator(w, x, n, mu)
    assert torch.allclose(r_bc, r_bc_truth)

    r_bc_func = torch.cat(
        [
            pde_linear_order_2.functional_operator_bc(
                func_evaluate, x.x[i], n.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r_bc, r_bc_func)

    # laplacian 1D Neuman
    pde_linear_order_2 = LinearOrder2PDE(
        space1, 1, f_rhs_1D, f_bc_1D, d=d_Neumann(), e=e_Neumann()
    )
    pde_truth = Laplacian1DNeumannStrongForm(space1, f=f_rhs_1D, g=f_bc_1D)

    r_bc = pde_linear_order_2.bc_operator(w, x, n, mu)
    assert isinstance(r_bc, torch.Tensor)
    assert r_bc.shape == (N_BC_COLLOC, 1)

    r_bc_truth = pde_truth.bc_operator(w, x, n, mu)
    assert torch.allclose(r_bc, r_bc_truth)

    r_bc_func = torch.cat(
        [
            pde_linear_order_2.functional_operator_bc(
                func_evaluate, x.x[i], n.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r_bc, r_bc_func)


def f_rhs_2D(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1) * torch.sin(2.0 * torch.pi * x2)


def f_bc_2D(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def A_test(spatial_dim):
    return lambda var: (
        torch.zeros(
            (spatial_dim, spatial_dim),
            dtype=torch.get_default_dtype(),
            device=torch.get_default_device(),
        )[None, :, :]
    ).repeat([var.shape[0], 1, 1])


def b_test(spatial_dim):
    return lambda var: (
        torch.ones(
            (spatial_dim),
            dtype=torch.get_default_dtype(),
            device=torch.get_default_device(),
        )[None, :]
    ).repeat([var.shape[0], 1])


def c_test():
    return lambda var: (
        torch.tensor(
            1.0, dtype=torch.get_default_dtype(), device=torch.get_default_device()
        )[None]
    ).repeat([var.shape[0], 1])


def test_linear_order_2PDE_2D():
    d = 2
    # laplacian 2D Dirichlet
    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space1 = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space1, theta, physical_vars)

    pde_linear_order_2 = LinearOrder2PDE(space1, d, f_rhs_2D, f_bc_2D)
    pde_truth = Laplacian2DDirichletStrongForm(space1, f=f_rhs_2D, g=f_bc_2D)

    assert pde_linear_order_2.space is space1
    assert pde_linear_order_2.spatial_dim == d
    assert pde_linear_order_2.f is f_rhs_2D
    assert pde_linear_order_2.g is f_bc_2D
    assert pde_linear_order_2.linear
    assert pde_linear_order_2.residual_size == 1
    assert pde_linear_order_2.bc_residual_size == 1

    x, mu = sampler.sample(N_COLLOC)
    w = space1.evaluate(x, mu)
    w_x = pde_linear_order_2.grad(w, x)
    assert isinstance(w_x, Generator)
    w_x = tuple(w_x)
    assert all(isinstance(w_x_i, torch.Tensor) for w_x_i in w_x)
    assert all(w_x_i.shape == (N_COLLOC, 1) for w_x_i in w_x)

    assert torch.equal(pde_linear_order_2.rhs(w, x, mu), f_rhs_2D(x, mu))

    r = pde_linear_order_2.operator(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    r_truth = pde_truth.operator(w, x, mu)
    assert torch.allclose(r, r_truth)

    theta = {k: v for k, v in space1.named_parameters()}
    r_func = torch.cat(
        [
            pde_linear_order_2.functional_operator(
                func_evaluate, x.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r, r_func)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)
    x, n = xn[0], xn[1]
    w = space1.evaluate(x, mu)
    assert torch.equal(pde_linear_order_2.bc_rhs(w, x, n, mu), f_bc_2D(x, mu))

    r_bc = pde_linear_order_2.bc_operator(w, x, n, mu)
    assert isinstance(r_bc, torch.Tensor)
    assert r_bc.shape == (N_BC_COLLOC, 1)

    r_bc_truth = pde_truth.bc_operator(w, x, n, mu)
    assert torch.allclose(r_bc, r_bc_truth)

    r_bc_func = torch.cat(
        [
            pde_linear_order_2.functional_operator_bc(
                func_evaluate, x.x[i], n.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r_bc, r_bc_func)

    # pde test
    pde_linear_order_2 = LinearOrder2PDE(
        space1, d, f_rhs_2D, f_bc_2D, A=A_test(d), b=b_test(d), c=c_test()
    )

    assert pde_linear_order_2.space is space1
    assert pde_linear_order_2.spatial_dim == d
    assert pde_linear_order_2.f is f_rhs_2D
    assert pde_linear_order_2.g is f_bc_2D
    assert pde_linear_order_2.linear
    assert pde_linear_order_2.residual_size == 1
    assert pde_linear_order_2.bc_residual_size == 1

    x, mu = sampler.sample(N_COLLOC)
    w = space1.evaluate(x, mu)
    u = w.get_components()
    alpha = mu.get_components()
    w_x, w_y = pde_linear_order_2.grad(w, x)
    r_truth = alpha * (w_x + w_y + u)

    r = pde_linear_order_2.operator(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    assert torch.allclose(r, r_truth)

    theta = {k: v for k, v in space1.named_parameters()}
    r_func = torch.cat(
        [
            pde_linear_order_2.functional_operator(
                func_evaluate, x.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r, r_func)


def f_rhs_3D(x: LabelTensor, mu: LabelTensor):
    x1, x2, x3 = x.get_components()
    mu1 = mu.get_components()
    return (
        mu1
        * torch.sin(2.0 * torch.pi * x1)
        * torch.sin(2.0 * torch.pi * x2)
        * torch.sin(2.0 * torch.pi * x3)
    )


def f_bc_3D(x: LabelTensor, mu: LabelTensor):
    x1, _, _ = x.get_components()
    return x1 * 0.0


def test_linear_order_2PDE_3D():
    d = 3
    # laplacian 3D Dirichlet
    domain_x = Cube3D([(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space1 = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space1, theta, physical_vars)

    pde_linear_order_2 = LinearOrder2PDE(space1, d, f_rhs_3D, f_bc_3D)

    assert pde_linear_order_2.space is space1
    assert pde_linear_order_2.spatial_dim == d
    assert pde_linear_order_2.f is f_rhs_3D
    assert pde_linear_order_2.g is f_bc_3D
    assert pde_linear_order_2.linear
    assert pde_linear_order_2.residual_size == 1
    assert pde_linear_order_2.bc_residual_size == 1

    x, mu = sampler.sample(N_COLLOC)
    w = space1.evaluate(x, mu)
    w_x = pde_linear_order_2.grad(w, x)
    assert isinstance(w_x, Generator)
    w_x = tuple(w_x)
    assert all(isinstance(w_x_i, torch.Tensor) for w_x_i in w_x)
    assert all(w_x_i.shape == (N_COLLOC, 1) for w_x_i in w_x)

    assert torch.equal(pde_linear_order_2.rhs(w, x, mu), f_rhs_3D(x, mu))

    r = pde_linear_order_2.operator(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    alpha = mu.get_components()
    w_x, w_y, w_z = pde_linear_order_2.grad(w, x)
    w_xx, _, _ = pde_linear_order_2.grad(w_x, x)
    _, w_yy, _ = pde_linear_order_2.grad(w_y, x)
    _, _, w_zz = pde_linear_order_2.grad(w_z, x)
    r_truth = -alpha * (w_xx + w_yy + w_zz)

    assert torch.allclose(r, r_truth)

    theta = {k: v for k, v in space1.named_parameters()}
    r_func = torch.cat(
        [
            pde_linear_order_2.functional_operator(
                func_evaluate, x.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r, r_func)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)
    x, n = xn[0], xn[1]
    w = space1.evaluate(x, mu)
    assert torch.equal(pde_linear_order_2.bc_rhs(w, x, n, mu), f_bc_3D(x, mu))

    r_bc = pde_linear_order_2.bc_operator(w, x, n, mu)
    assert isinstance(r_bc, torch.Tensor)
    assert r_bc.shape == (N_BC_COLLOC, 1)

    r_bc_truth = w.get_components()
    assert torch.allclose(r_bc, r_bc_truth)

    r_bc_func = torch.cat(
        [
            pde_linear_order_2.functional_operator_bc(
                func_evaluate, x.x[i], n.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_BC_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r_bc, r_bc_func)

    # pde test
    pde_linear_order_2 = LinearOrder2PDE(
        space1, d, f_rhs_3D, f_bc_3D, A=A_test(d), b=b_test(d), c=c_test()
    )

    assert pde_linear_order_2.space is space1
    assert pde_linear_order_2.spatial_dim == d
    assert pde_linear_order_2.f is f_rhs_3D
    assert pde_linear_order_2.g is f_bc_3D
    assert pde_linear_order_2.linear
    assert pde_linear_order_2.residual_size == 1
    assert pde_linear_order_2.bc_residual_size == 1

    x, mu = sampler.sample(N_COLLOC)
    w = space1.evaluate(x, mu)
    u = w.get_components()
    alpha = mu.get_components()
    w_x, w_y, w_z = pde_linear_order_2.grad(w, x)
    r_truth = alpha * (w_x + w_y + w_z + u)

    r = pde_linear_order_2.operator(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    assert torch.allclose(r, r_truth)

    theta = {k: v for k, v in space1.named_parameters()}
    r_func = torch.cat(
        [
            pde_linear_order_2.functional_operator(
                func_evaluate, x.x[i], mu.x[i], theta
            )[None, :]
            for i in range(N_COLLOC)
        ],
        dim=0,
    )
    assert torch.allclose(r, r_func)


def A_test_1D(var: torch.Tensor):
    A = torch.tensor([[2.0]])
    return A.repeat([var.shape[0], 1, 1])


def mjactheta(func, *args, theta_pos=-1) -> torch.Tensor:
    js = torch.func.jacrev(func, theta_pos)(*args).values()
    fshape = func(*args).shape
    reshape_arg = fshape + (-1,)
    res = torch.cat([j.reshape(reshape_arg) for j in js], dim=-1)

    return res


def test_DivAGradUPDE_1D():
    d = 1
    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space1 = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space1, theta, physical_vars)

    with pytest.raises(KeyError):
        DivAGradUPDE(space1, d, f=f_rhs_1D, g=f_bc_1D, b=b_test(d))

    with pytest.raises(KeyError):
        DivAGradUPDE(space1, d, f=f_rhs_1D, g=f_bc_1D, c=c_test())

    pde_divAGradU = DivAGradUPDE(space1, d, f=f_rhs_1D, g=f_bc_1D)
    assert pde_divAGradU.space is space1
    assert pde_divAGradU.spatial_dim == d
    assert pde_divAGradU.f is f_rhs_1D
    assert pde_divAGradU.g is f_bc_1D
    assert pde_divAGradU.linear
    assert pde_divAGradU.residual_size == 1
    assert pde_divAGradU.bc_residual_size == 1

    x, mu = sampler.sample(N_COLLOC)
    w = space1.evaluate(x, mu)
    w_x = pde_divAGradU.grad(w, x)

    r = pde_divAGradU.linearform(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    r_truth = f_rhs_1D(x, mu) * w.get_components()
    assert torch.allclose(r, r_truth)

    r = pde_divAGradU.quadraticform(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    alpha = mu.get_components()
    r_truth = 0.5 * alpha * w_x * w_x
    assert torch.allclose(r, r_truth)

    theta = {k: v for k, v in space1.named_parameters()}

    Phi = torch.cat(
        [
            mjactheta(
                torch.func.jacrev(func_evaluate, 0), x.x[i], mu.x[i], theta
            ).transpose(-1, -2)
            for i in range(N_COLLOC)
        ],
        dim=0,
    )

    dPhi = {"eval_and_gradx_and_gradtheta": Phi}
    M = pde_divAGradU.energy_matrix(dPhi, x.x, mu.x)
    assert Phi.shape == (N_COLLOC, space1.ndof, d)
    assert M.shape == (Phi.shape[1], Phi.shape[1])

    pde_divAGradU = DivAGradUPDE(space1, d, f=f_rhs_1D, g=f_bc_1D, A=A_test_1D)

    r = pde_divAGradU.quadraticform(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    alpha = mu.get_components()
    r_truth = 0.5 * alpha * 2 * w_x * w_x
    assert torch.allclose(r, r_truth)


def A_test_2D(var: torch.Tensor):
    A = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    return A.repeat([var.shape[0], 1, 1])


def test_DivAGradUPDE_2D():
    d = 2
    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space1 = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    def func_evaluate(x, mu, theta):
        physical_vars = torch.concatenate((x, mu), dim=-1)
        return torch.func.functional_call(space1, theta, physical_vars)

    pde_divAGradU = DivAGradUPDE(space1, d, f=f_rhs_2D, g=f_bc_2D)
    assert pde_divAGradU.space is space1
    assert pde_divAGradU.spatial_dim == d
    assert pde_divAGradU.f is f_rhs_2D
    assert pde_divAGradU.g is f_bc_2D
    assert pde_divAGradU.linear
    assert pde_divAGradU.residual_size == 1
    assert pde_divAGradU.bc_residual_size == 1

    x, mu = sampler.sample(N_COLLOC)
    w = space1.evaluate(x, mu)
    w_x, w_y = pde_divAGradU.grad(w, x)

    r = pde_divAGradU.linearform(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    r_truth = f_rhs_2D(x, mu) * w.get_components()
    assert torch.allclose(r, r_truth)

    r = pde_divAGradU.quadraticform(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    alpha = mu.get_components()
    r_truth = 0.5 * alpha * (w_x * w_x + w_y * w_y)
    assert torch.allclose(r, r_truth)

    theta = {k: v for k, v in space1.named_parameters()}

    Phi = torch.cat(
        [
            mjactheta(
                torch.func.jacrev(func_evaluate, 0), x.x[i], mu.x[i], theta
            ).transpose(-1, -2)
            for i in range(N_COLLOC)
        ],
        dim=0,
    )

    dPhi = {"eval_and_gradx_and_gradtheta": Phi}
    M = pde_divAGradU.energy_matrix(dPhi, x.x, mu.x)
    assert Phi.shape == (N_COLLOC, space1.ndof, d)
    assert M.shape == (Phi.shape[1], Phi.shape[1])

    pde_divAGradU = DivAGradUPDE(space1, d, f=f_rhs_1D, g=f_bc_1D, A=A_test_2D)

    r = pde_divAGradU.quadraticform(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    alpha = mu.get_components()
    r_truth = 0.5 * alpha * (1.0 * w_x * w_x + 2.0 * w_y * w_y)
    assert torch.allclose(r, r_truth)
