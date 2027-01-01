"""Tests for NNxSpaceModulation approximation space."""

import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpaceModulation
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler


def test_alloc_nnxspace_modulation():
    """Test allocation and basic evaluation of NNxSpaceModulation."""
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )

    # Create a modulation space with 3 unknowns and 1 parameter
    space = NNxSpaceModulation(
        nb_unknowns=3,
        nb_parameters=1,
        spatial_domain=domain_x,
        integrator=sampler,
        layer_sizes=[16, 16],
        modulation_layer_sizes=[8],
    )

    # Test sampling and evaluation
    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)

    # Check output shape and type
    assert w.shape == (10, 3), f"Expected shape (10, 3), got {w.shape}"


def test_nnxspace_modulation_gradient_flow():
    """Test that gradients flow through both spatial and parameter inputs."""
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )

    space = NNxSpaceModulation(
        nb_unknowns=1,
        nb_parameters=2,
        spatial_domain=domain_x,
        integrator=sampler,
        layer_sizes=[16, 16],
        modulation_layer_sizes=[8],
    )

    x = torch.randn(10, 2, requires_grad=True)
    mu = torch.randn(10, 2, requires_grad=True)

    output = space.forward(torch.cat([x, mu], dim=1))
    loss = output.sum()
    loss.backward()

    # Check that gradients exist for both inputs
    assert x.grad is not None, "Gradients should flow through spatial input x"
    assert mu.grad is not None, "Gradients should flow through parameter input mu"
    assert not torch.all(x.grad == 0), "Gradients for x should be non-zero"
    assert not torch.all(mu.grad == 0), "Gradients for mu should be non-zero"


def test_nnxspace_modulation_effect():
    """Test that different parameter values produce different outputs."""
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )

    space = NNxSpaceModulation(
        nb_unknowns=1,
        nb_parameters=2,
        spatial_domain=domain_x,
        integrator=sampler,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[16],
    )

    x = torch.randn(15, 2)
    mu1 = torch.randn(15, 2)
    mu2 = torch.randn(15, 2)

    with torch.no_grad():
        output1 = space.forward(torch.cat([x, mu1], dim=1))
        output2 = space.forward(torch.cat([x, mu2], dim=1))

    # Different parameters should produce different outputs for the same x
    assert not torch.allclose(output1, output2, atol=1e-5), (
        "Different modulation parameters should produce different outputs"
    )


@pytest.mark.parametrize("nb_unknowns,nb_parameters", [(1, 1), (2, 2)])
def test_nnxspace_modulation_various_sizes(nb_unknowns, nb_parameters):
    """Test with various numbers of unknowns and parameters."""
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformParametricSampler([(1.0, 2.0)] * nb_parameters),
        ]
    )

    space = NNxSpaceModulation(
        nb_unknowns=nb_unknowns,
        nb_parameters=nb_parameters,
        spatial_domain=domain_x,
        integrator=sampler,
        layer_sizes=[16, 16],
        modulation_layer_sizes=[8],
    )

    batch_size = 12
    x = torch.randn(batch_size, 2)
    mu = torch.randn(batch_size, nb_parameters)

    output = space.forward(torch.cat([x, mu], dim=1))
    assert output.shape == (
        batch_size,
        nb_unknowns,
    ), f"Expected shape ({batch_size}, {nb_unknowns}), got {output.shape}"


def test_nnxspace_modulation_requires_parameters():
    """Test that NNxSpaceModulation requires nb_parameters > 0."""
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )

    # Should raise ValueError when nb_parameters is 0
    with pytest.raises(
        ValueError, match="NNxSpaceModulation requires nb_parameters > 0"
    ):
        NNxSpaceModulation(
            nb_unknowns=1,
            nb_parameters=0,  # Invalid
            spatial_domain=domain_x,
            integrator=sampler,
        )
