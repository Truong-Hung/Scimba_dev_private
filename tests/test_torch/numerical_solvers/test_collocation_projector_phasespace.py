import torch

from scimba_torch.approximation_space.nn_space import (
    NNxvSpace,
)
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
)
from scimba_torch.utils.scimba_tensors import LabelTensor


def func_test(x: LabelTensor, v: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    v1, v2 = v.get_components()
    mu1 = mu.get_components()
    return torch.sin(x1) * mu1 * x2 * v1 * v2


def test_alloc_CollocationProjectorPhaseSpace():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxvSpace(1, 1, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[5, 5])
    x, v, mu = sampler.sample(10)
    p = CollocationProjector(space, func_test)
    u, f = p.assembly(n_collocation=10)
    assert u[0].shape == (10, 1)
    assert f[0].shape == (10, 1)


def test_project_CollocationProjectorPhaseSpace():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxvSpace(1, 1, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[5, 5])
    p = CollocationProjector(space, func_test)
    p.solve(epochs=20, verbose=False)
    loss0 = p.losses.loss_history[1]
    lossend = p.losses.loss_history[-1]
    assert loss0 > lossend
    assert len(p.losses.loss_history) == 20


def test_project_CollocationProjectorPhaseSpaceL1():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxvSpace(1, 1, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[5, 5])
    p = CollocationProjector(space, func_test, type_projection="L1")
    p.solve(epochs=20, n_collocation=50, verbose=True)
    loss0 = p.losses.loss_history[1]
    lossend = p.losses.loss_history[-1]
    assert torch.abs(torch.tensor(loss0 - lossend)) > 0.0001
    assert len(p.losses.loss_history) == 20


def test_project_preconditionnerCollocationProjectorPhaseSpace():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxvSpace(1, 1, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[5, 5])
    p1 = CollocationProjector(space, func_test, bool_preconditioner=False)
    p1.solve(epochs=10, n_collocation=20, verbose=False)
    p2 = CollocationProjector(space, func_test, bool_preconditioner=True)
    p2.solve(epochs=2, n_collocation=20, verbose=False)
    assert len(p1.losses.loss_history) == 10
    assert len(p2.losses.loss_history) == 2


def test_metric_matrix_CollocationProjectorPhaseSpace():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxvSpace(1, 1, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[5, 5])
    x, v, mu = sampler.sample(10)
    p1 = CollocationProjector(space, func_test, bool_preconditioner=False)
    M = p1.metric_matrix(x, mu, v=v)
    # M2 = p1.preconditioner(epoch=None, data=None, grads=(x, mu), res_l=None,
    #                       res_r=None)
    assert M.shape == (space.ndof, space.ndof)
