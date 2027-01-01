import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.advection_diffusion import (
    AdvectionReactionDiffusion1DDirichletStrongForm,
    AdvectionReactionDiffusion2DDirichletStrongForm,
    matrix_zero,
    scalar_ones,
    scalar_zero,
    vector_ones,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 11
N_BC_COLLOC = 13


def test_scalar_zero():
    x = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    mu = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    y = scalar_zero(x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 1)
    assert torch.all(y == 0.0)


def test_scalar_ones():
    x = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    mu = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    y = scalar_ones(x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 1)
    assert torch.all(y == 1.0)


def test_vector_ones():
    x = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    mu = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    y = vector_ones(x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 2)
    assert torch.all(y == 1.0)


def test_matrix_zero():
    x = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    mu = torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype())
    y = matrix_zero(x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 2, 2)
    assert torch.all(y == 0.0)


def f_rhs_1D(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1)


def f_bc_1D(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    return torch.ones_like(x1)


@pytest.mark.parametrize("zero_diffusion", [True, False])
def test_AdvectionReactionDiffusion1DDirichlet_StrongForm(zero_diffusion):
    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)

    pde = AdvectionReactionDiffusion1DDirichletStrongForm(
        space, f=f_rhs_1D, g=f_bc_1D, zero_diffusion=zero_diffusion
    )

    assert pde.space is space
    assert pde.linear
    assert pde.residual_size == 1
    assert pde.bc_residual_size == 1
    assert pde.f is f_rhs_1D
    assert pde.g is f_bc_1D

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert torch.equal(pde.rhs(w, x, mu), f_rhs_1D(x, mu))
    r = pde.operator(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)
    x, n = xn[0], xn[1]
    w = space.evaluate(x, mu)
    assert torch.equal(pde.bc_rhs(w, x, n, mu), f_bc_1D(x, mu))
    r_bc = pde.bc_operator(w, x, n, mu)
    assert isinstance(r_bc, torch.Tensor)
    assert r_bc.shape == (N_BC_COLLOC, 1)


def f_rhs_2D(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1) * torch.sin(2.0 * torch.pi * x2)


def f_bc_2D(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


@pytest.mark.parametrize("zero_diffusion", [True, False])
def test_AdvectionReactionDiffusion2DDirichlet_StrongForm(zero_diffusion):
    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)
    pde = AdvectionReactionDiffusion2DDirichletStrongForm(
        space, f=f_rhs_2D, g=f_bc_2D, zero_diffusion=zero_diffusion
    )

    assert pde.space is space
    assert pde.linear
    assert pde.residual_size == 1
    assert pde.bc_residual_size == 1
    assert pde.f is f_rhs_2D
    assert pde.g is f_bc_2D

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert torch.equal(pde.rhs(w, x, mu), f_rhs_2D(x, mu))
    r = pde.operator(w, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=0)
    x, n = xn[0], xn[1]
    w = space.evaluate(x, mu)
    assert torch.equal(pde.bc_rhs(w, x, n, mu), f_bc_2D(x, mu))
    r_bc = pde.bc_operator(w, x, n, mu)
    assert isinstance(r_bc, torch.Tensor)
    assert r_bc.shape == (N_BC_COLLOC, 1)
