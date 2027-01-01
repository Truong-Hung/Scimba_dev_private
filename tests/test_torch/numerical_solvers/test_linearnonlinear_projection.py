import torch

from scimba_torch.approximation_space.nn_space import (
    NNxSpace,
)
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.utils.scimba_tensors import LabelTensor


def test_nonlinearlinear_projector():
    torch.manual_seed(10)

    def func_test(x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        mu1 = mu.get_components()
        return torch.sin(2 * x1 - x2) * mu1 * torch.cos(x2)

    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[10, 10])
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 2.5e-3},
    }
    default_opt = OptimizerData(opt_1)
    projection_data = {
        "nonlinear": True,
        "linear": True,
        "nb_step": 2,
    }
    ridge_for_linear = 1e-6
    p1 = CollocationProjector(
        space,
        func_test,
        optimizers=default_opt,
        bool_preconditioner=False,
        projection_data=projection_data,
        ridge_for_linear=ridge_for_linear,
    )
    p1.solve(epochs=5, n_collocation=200, verbose=True)

    # x, mu = sampler.sample(20)
    # w = p1.space.evaluate(x, mu)
    # assert w.shape == (20, 1)


if __name__ == "__main__":
    test_nonlinearlinear_projector()
    print("all the test are ok !!!")
