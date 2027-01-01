import torch

from scimba_torch.approximation_space.nn_space import NNxvSpace
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.kinetic_pde.radiative_transfer import (
    RadiativeTransfer,
)
from scimba_torch.physical_models.temporal_pde.abstract_temporal_pde import TemporalPDE
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor


def f_rhs(
    w: MultiLabelTensor, t: LabelTensor, x: LabelTensor, v: LabelTensor, mu: LabelTensor
):
    x1, x2 = x.get_components()
    v1, v2 = v.get_components()
    mu1 = mu.get_components()
    w = w.get_components()
    return -mu1 * w


def f_bc(
    w: MultiLabelTensor,
    t: LabelTensor,
    x: LabelTensor,
    v: LabelTensor,
    n: LabelTensor,
    mu: LabelTensor,
):
    x1, _ = x.get_components()
    return 0 * x1  # TODO A CHANGER


def init(x: LabelTensor, v: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    v1, v2 = v.get_components()
    return torch.sin(2.0 * torch.pi * x1)  # TODO A CHANGER


def test_alloc_RadiativeTransfer():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)

    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxvSpace(1, 1, GenericMLP, domain_x, domain_v, sampler)
    pde = RadiativeTransfer(space, TemporalPDE, init=init, f=f_rhs, g=f_bc)

    x, v, mu = sampler.sample(10)
    w = space.evaluate(x, v, mu)
    t = LabelTensor(torch.zeros((10, 1)))
    space_part = pde.space_operator(w, t, x, v, mu)
    source = pde.rhs(w, t, x, v, mu)

    assert space_part.shape == (10, 1)
    assert source.shape == (10, 1)

    xn, v, mu = sampler.bc_sample(16, index_bc=0)  # bc only for x
    x, n = xn[0], xn[1]
    w = space.evaluate(x, v, mu)
    bc_r = pde.bc_operator(w, t, x, v, n, mu)
    bc_source = pde.bc_rhs(w, t, x, v, n, mu)

    assert bc_r.shape == (16, 1)
    assert bc_source.shape == (16, 1)


if __name__ == "__main__":
    test_alloc_RadiativeTransfer()
    print("all tests passed!!!")
