import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.deep_ritz import (
    NaturalGradientDeepRitzElliptic,
)
from scimba_torch.physical_models.elliptic_pde.linear_order_2 import (
    DivAGradUPDE,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

from .test_preconditioner_deep_ritz import (
    pde_x_mu as pde_x_mu_2d,
)

N_COLLOC = 15
N_BC_COLLOC = 10


def post_processing_1d(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    # mu1 = mu.get_components()
    return inputs * x1 * (1.0 - x1)


def functional_post_processing_1d(
    func, x: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    phi = x[0] * (1.0 - x[0])
    return func(x, mu, theta) * phi


def f_rhs_1d(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    mu1 = mu.get_components()
    return ((2.0 * mu1 * torch.pi) ** 2) * torch.sin(2.0 * torch.pi * x1)


def f_bc_1d(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    # mu1 = mu.get_components()
    return torch.zeros_like(x1)


def pde_x_mu_1d(a, b, post_processing=None):
    domain_x = Segment1D((0, 1), is_main_domain=True)
    domain_mu = [[a, b]]
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )

    if post_processing is None:
        space1d = NNxSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=[32],
        )
    else:
        space1d = NNxSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=[32],
            post_processing=post_processing,
        )

    pde = DivAGradUPDE(space1d, 1, f=f_rhs_1d, g=f_bc_1d)

    return space1d, pde


@pytest.mark.parametrize("adaptive_matrix_regularization", [False, True])
def test_NaturalGradientDeepRitz(adaptive_matrix_regularization: bool):
    space, pde = pde_x_mu_1d(1.0, 1 + 1e-5)
    ritz = NaturalGradientDeepRitzElliptic(
        pde,
        "weak",
        bc_weight=40.0,
        adaptive_matrix_regularization=adaptive_matrix_regularization,
    )

    assert (
        ritz.preconditioner.adaptive_matrix_regularization
        == adaptive_matrix_regularization
    )
    assert ritz.preconditioner.bc_weight == 40.0
    assert ritz.preconditioner.has_bc

    ritz.solve(epochs=2, n_collocation=N_COLLOC, n_bc_collocation=N_BC_COLLOC)

    space, pde = pde_x_mu_2d(1.0, 1 + 1e-5)
    ritz = NaturalGradientDeepRitzElliptic(pde, "weak", bc_weight=40.0)

    assert not ritz.preconditioner.adaptive_matrix_regularization
    assert ritz.preconditioner.bc_weight == 40.0
    assert ritz.preconditioner.has_bc

    ritz.solve(epochs=2, n_collocation=N_COLLOC, n_bc_collocation=N_BC_COLLOC)


@pytest.mark.parametrize("adaptive_matrix_regularization", [False, True])
def test_NaturalGradientDeepRitzStrong(adaptive_matrix_regularization: bool):
    space, pde = pde_x_mu_1d(1.0, 1 + 1e-5, post_processing_1d)
    ritz = NaturalGradientDeepRitzElliptic(
        pde,
        "strong",
        functional_post_processing=functional_post_processing_1d,
        adaptive_matrix_regularization=adaptive_matrix_regularization,
    )

    assert (
        ritz.preconditioner.adaptive_matrix_regularization
        == adaptive_matrix_regularization
    )
    assert not ritz.preconditioner.has_bc

    ritz.solve(epochs=2, n_collocation=N_COLLOC)

    def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        return inputs * x1 * (1.0 - x1) * x2 * (1.0 - x2)

    def functional_post_processing(func, x, mu, theta) -> torch.Tensor:
        return func(x, mu, theta) * x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1])

    space, pde = pde_x_mu_2d(1.0, 1 + 1e-5, post_processing)

    ritz = NaturalGradientDeepRitzElliptic(
        pde, "strong", functional_post_processing=functional_post_processing
    )
    assert not ritz.preconditioner.adaptive_matrix_regularization
    assert not ritz.preconditioner.has_bc

    ritz.solve(epochs=2, n_collocation=N_COLLOC)
