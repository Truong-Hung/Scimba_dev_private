import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Segment1D, Square2D
from scimba_torch.domain.meshless_domain.domain_3d import Cube3D
from scimba_torch.geometry.regularized_eikonal_pde import RegEikonalPDE
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP

N = 11
dims = [1, 2, 3]


def space_for_test(d: int):
    if d == 1:
        x_domain = Segment1D((-0.4, 1.2), is_main_domain=True)
    elif d == 2:
        x_domain = Square2D([(-0.4, 1.2), (-1.2, 0.4)], is_main_domain=True)
    elif d == 3:
        x_domain = Cube3D([(-0.4, 1.2), (-1.2, 0.4), (0.5, 1.5)], is_main_domain=True)
    else:
        return NotImplemented

    sampler = TensorizedSampler([DomainSampler(x_domain), UniformParametricSampler([])])

    space = NNxSpace(
        1,
        0,
        GenericMLP,
        x_domain,
        sampler,
        layer_sizes=[8],
    )

    return sampler, space


def test_regularized_eikonal_pde_init():
    _, space = space_for_test(2)

    pde = RegEikonalPDE(space)

    assert callable(pde.f)
    assert callable(pde.g)


@pytest.mark.parametrize("dim", dims)
def test_regularized_eikonal_pde_rhs(dim):
    sampler, space = space_for_test(dim)

    pde = RegEikonalPDE(space)

    xy, mu = sampler.sample(N)
    w = space.evaluate(xy, mu)

    right = pde.rhs(w, xy, mu)

    assert isinstance(right, tuple) and len(right) == 2
    assert all(isinstance(r, torch.Tensor) for r in right)

    assert torch.all(right[0] == torch.ones((N, 1)))
    assert torch.all(right[1] == torch.zeros((N, 1)))


@pytest.mark.parametrize("dim", dims)
def test_regularized_eikonal_pde_bc_rhs(dim):
    sampler, space = space_for_test(dim)

    pde = RegEikonalPDE(space)

    (xy, no), mu = sampler.bc_sample(N, index_bc=0)
    w = space.evaluate(xy, mu)

    right = pde.bc_rhs(w, xy, no, mu)

    assert isinstance(right, tuple) and len(right) == 2
    assert all(isinstance(r, torch.Tensor) for r in right)

    assert torch.all(right[0] == torch.zeros((N, 1)))
    assert torch.all(right[1] == torch.zeros((N, 1)))


@pytest.mark.parametrize("dim", dims)
def test_regularized_eikonal_pde_operator(dim):
    sampler, space = space_for_test(dim)
    pde = RegEikonalPDE(space)

    xy, mu = sampler.sample(N)
    w = space.evaluate(xy, mu)

    left = pde.operator(w, xy, mu)

    assert isinstance(left, tuple) and len(left) == 2
    assert all(isinstance(le, torch.Tensor) for le in left)
    assert all(le.shape == (N, 1) for le in left)


@pytest.mark.parametrize("dim", dims)
def test_regularized_eikonal_pde_bc_operator(dim):
    sampler, space = space_for_test(dim)

    pde = RegEikonalPDE(space)

    (xy, no), mu = sampler.bc_sample(N, index_bc=0)
    w = space.evaluate(xy, mu)

    left = pde.bc_operator(w, xy, no, mu)

    assert isinstance(left, tuple) and len(left) == 2
    assert all(isinstance(le, torch.Tensor) for le in left)
    assert all(le.shape == (N, 1) for le in left)

    u = w.get_components()
    assert torch.all(left[0] == u)


@pytest.mark.parametrize("dim", dims)
def test_regularized_eikonal_pde_functional_operator(dim):
    sampler, space = space_for_test(dim)
    pde = RegEikonalPDE(space)

    xy, mu = sampler.sample(N)

    # evaluate operator for comparisons
    w = space.evaluate(xy, mu)
    left = pde.operator(w, xy, mu)

    # create functional operator evaluation function
    def eval_func(*args):
        physical_vars = torch.cat(args[:-1], -1)
        return torch.func.functional_call(space, args[-1], physical_vars)

    def eval_func_operator(*args):
        return pde.functional_operator(eval_func, *args)

    vectorized_func = torch.func.vmap(eval_func_operator, (0, 0, None))

    # get current theta
    theta = {k: v for k, v in space.named_parameters()}

    # evaluate functional operator
    fleft = vectorized_func(xy.x, mu.x, theta)
    assert isinstance(fleft, torch.Tensor)
    assert fleft.shape == (N, 2)
    assert torch.allclose(fleft[:, 0:1], left[0])
    assert torch.allclose(fleft[:, 1:2], left[1])


@pytest.mark.parametrize("dim", dims)
def test_regularized_eikonal_pde_functional_operator_bc(dim):
    sampler, space = space_for_test(dim)
    pde = RegEikonalPDE(space)

    (xy, no), mu = sampler.bc_sample(N, index_bc=0)

    # evaluate operator for comparisons
    w = space.evaluate(xy, mu)
    left = pde.bc_operator(w, xy, no, mu)

    # create functional operator evaluation function
    def eval_func(*args):
        physical_vars = torch.cat(args[:-1], -1)
        return torch.func.functional_call(space, args[-1], physical_vars)

    def eval_func_operator_bc(*args):
        return pde.functional_operator_bc(eval_func, *args)

    vectorized_func = torch.func.vmap(eval_func_operator_bc, (0, 0, 0, None))

    # get current theta
    theta = {k: v for k, v in space.named_parameters()}

    # evaluate functional operator
    fleft = vectorized_func(xy.x, no.x, mu.x, theta)
    assert isinstance(fleft, torch.Tensor)
    assert fleft.shape == (N, 2)
    assert torch.allclose(fleft[:, 0:1], left[0])
    assert torch.allclose(fleft[:, 1:2], left[1])
