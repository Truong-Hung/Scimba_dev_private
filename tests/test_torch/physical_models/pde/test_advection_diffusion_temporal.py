import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.temporal_pde.advection_diffusion_equation import (
    AdvectionReactionDiffusionDirichletStrongForm,
    init_ones,
    matrix_zeros,
    scalar_zeros,
    vector_ones,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 11
N_BC_COLLOC = 13


def test_scalar_zeros():
    t = LabelTensor(torch.rand((N_COLLOC, 1), dtype=torch.get_default_dtype()))
    x = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    mu = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    y = scalar_zeros(t, x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 1)
    assert torch.all(y == 0.0)


def test_init_ones():
    x = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    mu = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    y = init_ones(x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 1)
    assert torch.all(y == 1.0)


def test_vector_ones():
    t = LabelTensor(torch.rand((N_COLLOC, 1), dtype=torch.get_default_dtype()))
    x = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    mu = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    y = vector_ones(t, x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 2)
    assert torch.all(y == 1.0)


def test_matrix_zero():
    t = LabelTensor(torch.rand((N_COLLOC, 1), dtype=torch.get_default_dtype()))
    x = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    mu = LabelTensor(torch.rand((N_COLLOC, 2), dtype=torch.get_default_dtype()))
    y = matrix_zeros(t, x, mu)
    assert isinstance(y, torch.Tensor)
    assert y.shape == (N_COLLOC, 2, 2)
    assert torch.all(y == 0.0)


def f_rhs_1D(t, x, mu):
    x1 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1)


def f_bc_1D(w, t, x, n, mu):
    x1 = x.get_components()
    return torch.ones_like(x1)


def advection(t, x, mu):
    return 2 * torch.ones((x.shape[0], x.shape[1]))


def diffusion(t, x, mu):
    return 2 * torch.ones((x.shape[0], x.shape[1], x.shape[1]))


def test_AdvectionReactionDiffusion1DDirichlet_StrongForm():
    domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxtSpace(1, 1, GenericMLP, domain_x, sampler)

    with pytest.raises(AssertionError):
        pde = AdvectionReactionDiffusionDirichletStrongForm(
            space, f=f_rhs_1D, g=f_bc_1D, a=advection
        )

        pde = AdvectionReactionDiffusionDirichletStrongForm(
            space, f=f_rhs_1D, g=f_bc_1D, a=advection, d=diffusion
        )

    pde = AdvectionReactionDiffusionDirichletStrongForm(
        space, f=f_rhs_1D, g=f_bc_1D, constant_advection=True, zero_diffusion=True
    )

    assert pde.space is space
    assert pde.linear
    # assert pde.residual_size == 1
    # assert pde.bc_residual_size == 1
    assert pde.f is f_rhs_1D
    assert pde.g is f_bc_1D

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    assert torch.equal(pde.rhs(w, t, x, mu), f_rhs_1D(t, x, mu))
    r = pde.operator(w, t, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)

    ic = pde.initial_condition(x, mu)
    assert isinstance(ic, torch.Tensor)
    assert ic.shape == (N_COLLOC, 1)

    t, xn, mu = sampler.bc_sample(N_BC_COLLOC, index_bc=1)
    x, n = xn[0], xn[1]
    w = space.evaluate(t, x, mu)
    assert torch.equal(pde.bc_rhs(w, t, x, n, mu), f_bc_1D(w, t, x, n, mu))
    r_bc = pde.bc_operator(w, t, x, n, mu)
    assert isinstance(r_bc, torch.Tensor)
    assert r_bc.shape == (N_BC_COLLOC, 1)

    pde = AdvectionReactionDiffusionDirichletStrongForm(
        space,
        f=f_rhs_1D,
        g=f_bc_1D,
        a=advection,
        d=diffusion,
        constant_advection=False,
        zero_diffusion=False,
    )

    assert pde.a is advection
    assert pde.d is diffusion

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    assert torch.equal(pde.rhs(w, t, x, mu), f_rhs_1D(t, x, mu))
    r = pde.operator(w, t, x, mu)
    assert isinstance(r, torch.Tensor)
    assert r.shape == (N_COLLOC, 1)
