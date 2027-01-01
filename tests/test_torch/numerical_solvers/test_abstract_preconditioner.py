import pytest
import torch

from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.abstract_preconditioner import (
    AbstractPreconditioner,
    IdPreconditioner,
)
from scimba_torch.numerical_solvers.collocation_projector import CollocationProjector
from scimba_torch.utils.scimba_tensors import LabelTensor


class DummyPreconditioner(AbstractPreconditioner):
    def __init__(self, space: AbstractApproxSpace, **kwargs):
        super().__init__(space, **kwargs)

    def __call__(
        self,
        epoch: int,
        data: tuple,
        grads: torch.Tensor,
        res_l: tuple,
        res_r: tuple,
        **kwargs,
    ) -> torch.Tensor:
        return grads


def get_domain_sampler_space_xmu(layer_sizes=[8, 9]):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    return domain_x, sampler, space


def test_AbstractPreconditioner():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    dPrec = DummyPreconditioner(space)

    assert dPrec.space is space
    assert dPrec.in_weight == 1.0
    assert dPrec.bc_weight == 10.0
    assert dPrec.ic_weight == 10.0

    assert dPrec.in_weights == 1.0
    assert dPrec.bc_weights == 1.0
    assert dPrec.ic_weights == 1.0

    assert not dPrec.has_bc
    assert not dPrec.has_ic

    dPrec = DummyPreconditioner(
        space,
        has_bc=True,
        in_weight=9.0,
        bc_weight=8.0,
        ic_weight=7.0,
        in_weights=6.0,
        bc_weights=5.0,
        ic_weights=4.0,
    )

    assert dPrec.has_bc
    assert dPrec.in_weight == 9.0
    assert dPrec.bc_weight == 8.0
    assert dPrec.ic_weight == 7.0
    assert dPrec.in_weights == 6.0
    assert dPrec.bc_weights == 5.0
    assert dPrec.ic_weights == 4.0

    dPrec = DummyPreconditioner(space, has_ic=True, ic_weight=9.0)
    assert dPrec.has_ic
    assert dPrec.ic_weight == 9.0


def func_xmu(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return torch.sin(x1) * mu1 * x2


N_COLLOC = 10


@pytest.mark.parametrize("has_bc", [True, False])
def test_IdPreconditioner(has_bc):
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    IdPrec = IdPreconditioner(space)
    proj = CollocationProjector(space, func_xmu, has_bc=has_bc)

    assert IdPrec.space is space

    epoch = 0
    data = proj.sample_all_vars(n_collocation=N_COLLOC)
    left, right = proj.assembly_post_sampling(data)
    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = IdPrec(epoch, data, grads, left, right)
    assert torch.all(grads == preconditioned_grads)
