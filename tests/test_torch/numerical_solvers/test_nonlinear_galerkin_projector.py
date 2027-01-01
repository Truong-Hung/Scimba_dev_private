import torch

from scimba_torch.approximation_space.nn_space import (
    NNxSpace,
    NNxSpaceSplit,
)
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
    LinearProjector,
    NaturalGradientProjector,
)
from scimba_torch.utils.scimba_tensors import LabelTensor


def func_test(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return torch.sin(x1) * mu1 * x2


def test_alloc_CollocationProjector():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5, 5])
    x, mu = sampler.sample(10)
    p = CollocationProjector(space, func_test)
    u, f = p.assembly(n_collocation=10)
    assert u[0].shape == (10, 1)
    assert f[0].shape == (10, 1)


def test_project_CollocationProjector():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5, 5])
    p = CollocationProjector(space, func_test)
    p.solve(epochs=20, verbose=False)
    loss0 = p.losses.loss_history[1]
    lossend = p.losses.loss_history[-1]
    assert loss0 > lossend - 1e-1
    assert len(p.losses.loss_history) == 20


def test_project_CollocationProjectorL1():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[10])
    p = CollocationProjector(space, func_test, type_projection="L1")
    p.solve(epochs=20, n_collocation=50, verbose=True)
    loss0 = p.losses.loss_history[1]
    lossend = p.losses.loss_history[-1]
    assert torch.abs(torch.tensor(loss0 - lossend)) > 0.0001
    assert len(p.losses.loss_history) == 20


def test_project_preconditionnerCollocationProjector():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5, 5])
    p1 = CollocationProjector(space, func_test, bool_preconditioner=False)
    p1.solve(epochs=10, n_collocation=20, verbose=False)
    p2 = CollocationProjector(space, func_test, bool_preconditioner=True)
    p2.solve(epochs=2, n_collocation=20, verbose=False)
    assert len(p1.losses.loss_history) == 10
    assert len(p2.losses.loss_history) == 2


def test_metric_matrix_CollocationProjector():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5, 5])
    x, mu = sampler.sample(10)
    p1 = CollocationProjector(space, func_test, bool_preconditioner=False)
    M = p1.metric_matrix(x, mu)
    # M2 = p1.preconditioner(epoch=None, data=None, grads=(x, mu), res_l=None,
    #                       res_r=None)
    assert M.shape == (space.ndof, space.ndof)


def test_project_CollocationProjector_splitnn():
    torch.manual_seed(1)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpaceSplit(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5, 5])
    p = CollocationProjector(space, func_test)
    p.solve(epochs=4, n_collocation=20, verbose=False)
    loss0 = p.losses.loss_history[1]
    lossend = p.losses.loss_history[-1]
    assert torch.abs(torch.tensor(loss0 - lossend)) > 0.0001
    assert len(p.losses.loss_history) == 4


def test_NaturalGradientProjector():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[10])
    p1 = NaturalGradientProjector(
        space, func_test, data_linesearch={"M": 5, "interval": [0.0, 2.0]}
    )
    p1.solve(epochs=4, n_collocation=25, verbose=False)
    loss0 = p1.losses.loss_history[1]
    lossend = p1.losses.loss_history[-1]
    assert torch.abs(torch.tensor(loss0 - lossend)) > 0.0001
    assert len(p1.losses.loss_history) == 4


def test_LinearProjector():
    torch.manual_seed(0)
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[10])
    p1 = LinearProjector(space, func_test)
    p1.solve(n_collocation=25, verbose=False)
    x, mu = sampler.sample(10)
    w = p1.space.evaluate(x, mu)
    assert w.shape == (10, 1)


if __name__ == "__main__":
    test_alloc_CollocationProjector()
    test_project_CollocationProjector()
    test_project_CollocationProjectorL1()
    test_project_preconditionnerCollocationProjector()
    test_metric_matrix_CollocationProjector()
    test_project_CollocationProjector_splitnn()
    test_NaturalGradientProjector()
    test_LinearProjector()
    print("all tests passed!!!")
