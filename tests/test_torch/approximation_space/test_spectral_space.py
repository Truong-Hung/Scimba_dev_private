import pytest
import torch

from scimba_torch.approximation_space.spectral_space import (
    SeparatedSpectralxSpace,
    SpectralxSpace,
)
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
    LinearProjector,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.utils.scimba_tensors import LabelTensor

DTYPES = [torch.float, torch.double]

# TODO: better parameterization
RANKS_AND_STRUCTURES = [
    [1, [[1, 1]], 70],
    [1, [[2]], 211],
    [5, [[1, 1]] * 5, 350],
    [5, [[1, 1], [2], [1, 1], [2], [1, 1]], 632],
]


def func_test(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    # mu1 = mu.get_components()
    return torch.sin(2 * torch.pi * x1) * torch.sin(4 * torch.pi * x2)


def func_test2(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    # mu1 = mu.get_components()
    return torch.sin(2.5 * torch.pi * x1) * torch.sin(4.2 * torch.pi * x2)


def test_spectral_space_alloc():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = SpectralxSpace(
        3, "sine", 8, bounds=[(-1, 1), (-1, 1), (1.0, 2.0)], integrator=sampler
    )
    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)
    w1 = w.get_components(index=0)
    _, _, w31 = w.get_components()
    assert w.shape == (10, 3)
    assert w1.shape == (10, 1)
    assert w31.shape == (10, 1)


@pytest.mark.parametrize("rank_and_structure", RANKS_AND_STRUCTURES)
def test_separated_spectral_space_alloc(rank_and_structure):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = SeparatedSpectralxSpace(
        3,
        "sine",
        8,
        bounds=[(-1, 1), (-1, 1), (1.0, 2.0)],
        integrator=sampler,
        rank=rank_and_structure[0],
        tensor_structure=rank_and_structure[1],
    )
    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)
    w1 = w.get_components(index=0)
    _, _, w31 = w.get_components()
    assert w.shape == (10, 3)
    assert w1.shape == (10, 1)
    assert w31.shape == (10, 1)


def test_spectral_get_dof():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = SpectralxSpace(
        3, "sine", 8, bounds=[(-1, 1), (-1, 1), (1.0, 2.0)], integrator=sampler
    )
    ndof = space.ndof
    assert ndof == (((8**3) + 1) * 3 + 7 * 3)


@pytest.mark.parametrize("rank_and_structure", RANKS_AND_STRUCTURES)
def test_separated_spectral_get_dof(rank_and_structure):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = SeparatedSpectralxSpace(
        3,
        "sine",
        8,
        bounds=[(-1, 1), (-1, 1), (1.0, 2.0)],
        integrator=sampler,
        rank=rank_and_structure[0],
        tensor_structure=rank_and_structure[1],
        last_layer_has_bias=True,
    )
    # REMI TODO: find better tests!!!
    assert space.ndof == rank_and_structure[2]


@pytest.mark.parametrize("dtype", DTYPES)
def test_LinearProjector_spectral(dtype):
    # The default dtype is process-wide: set back to double (scimba_torch's
    # default), or it leaks into every later test of the same xdist worker.
    try:
        torch.set_default_dtype(dtype)

        torch.manual_seed(10)

        domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
        sampler = TensorizedSampler(
            [DomainSampler(domain_x), UniformParametricSampler([])]
        )

        space = SpectralxSpace(
            1, "sine", 4, bounds=[(0.0, 1.0), (0.0, 1.0)], integrator=sampler
        )

        p = LinearProjector(space, func_test)

        print("before: ", p.space.output_layer.weight)
        print("sum: ", torch.sum(torch.abs(p.space.output_layer.weight)))

        p.solve(epochs=20, n_collocation=20, verbose=True)

        print("after: ", p.space.output_layer.weight)
        print("sum: ", torch.sum(torch.abs(p.space.output_layer.weight)))
    finally:
        torch.set_default_dtype(torch.double)

    # tol = 1e-4
    # if torch.get_default_dtype() == torch.double:
    #     tol = 1e-6
    # assert torch.sum(torch.abs(p.space.output_layer.weight)) - 1.0 < tol


def test_CollocationProjector_spectral():
    torch.manual_seed(0)
    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])
    space = SpectralxSpace(
        1, "sine", 3, bounds=[(0.0, 1.0), (0.0, 1.0)], integrator=sampler
    )
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 3.9e-2},
    }
    default_opt = OptimizerData(opt_1)
    p = CollocationProjector(space, func_test2, optimizers=default_opt)
    p.solve(epochs=10, n_collocation=10, verbose=False)
    loss0 = p.losses.loss_history[1]
    loss_min = min(p.losses.loss_history)
    assert loss0 > loss_min


@pytest.mark.parametrize("rank_and_structure", RANKS_AND_STRUCTURES)
def test_CollocationProjector_separated_spectral(rank_and_structure):
    torch.manual_seed(0)
    domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])
    space = SeparatedSpectralxSpace(
        1,
        "sine",
        3,
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        integrator=sampler,
        rank=rank_and_structure[0],
        tensor_structure=rank_and_structure[1],
    )
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 3.9e-2},
    }
    default_opt = OptimizerData(opt_1)
    p = CollocationProjector(space, func_test2, optimizers=default_opt)
    p.solve(epochs=10, n_collocation=10, verbose=False)
    loss0 = p.losses.loss_history[1]
    loss_min = min(p.losses.loss_history)
    assert loss0 > loss_min


if __name__ == "__main__":
    test_spectral_space_alloc()
    test_spectral_get_dof()
    test_LinearProjector_spectral(torch.float)
    test_CollocationProjector_spectral()
    print("all the tests are ok !!")
