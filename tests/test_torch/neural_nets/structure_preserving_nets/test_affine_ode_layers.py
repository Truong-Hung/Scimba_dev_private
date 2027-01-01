"""Unit tests for ConstantFlowLayer and AffineFlowLayer classes."""

import pytest
import torch

from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.neural_nets.structure_preserving_nets.affine_ode_layers import (
    AffineFlowLayer,
    ConstantFlowLayer,
)


@pytest.fixture
def setup_constant_flow_layer():
    """Fixture to create a ConstantFlowLayer instance with standard parameters."""
    size = 3
    conditional_size = 2
    split_sizes = [3, 4, 5]
    split_index = 0
    other_indices = [1, 2]
    layer = ConstantFlowLayer(
        size=size,
        conditional_size=conditional_size,
        split_sizes=split_sizes,
        split_index=split_index,
        other_indices=other_indices,
        net_type=GenericMLP,
        layer_sizes=[8],
        activation_type="relu",
    )
    return layer, size, conditional_size, split_sizes, split_index, other_indices


@pytest.fixture
def setup_affine_flow_layer():
    """Fixture to create an AffineFlowLayer instance with standard parameters."""
    size = 3
    conditional_size = 2
    split_sizes = [3, 4, 5]
    split_index = 0
    other_indices = [1, 2]
    layer = AffineFlowLayer(
        size=size,
        conditional_size=conditional_size,
        split_sizes=split_sizes,
        split_index=split_index,
        other_indices=other_indices,
        net_type=GenericMLP,
        layer_sizes=[8],
        activation_type="relu",
    )
    return layer, size, conditional_size, split_sizes, split_index, other_indices


class TestConstantFlowLayer:
    """Test suite for ConstantFlowLayer class."""

    def test_initialization(self, setup_constant_flow_layer):
        """Test that ConstantFlowLayer initializes with correct number of networks."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        # Check that len(other_indices) networks are created
        assert len(layer.networks) == len(other_indices)
        assert layer.split_sizes == split_sizes

    def test_forward_output_shape(self, setup_constant_flow_layer):
        """Test that forward pass maintains correct shapes."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        output = layer.forward(y, mu, other_parts)

        # Output should be the full recombined vector
        total_size = sum(split_sizes)
        assert output.shape == (batch_size, total_size)

    def test_forward_unchanged_y(self, setup_constant_flow_layer):
        """Test that forward pass keeps y part unchanged in the output."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        y_original = y.clone()
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        output = layer.forward(y, mu, other_parts)

        # Extract y part from output (at split_index position)
        output_parts = torch.split(output, split_sizes, dim=-1)
        y_part = output_parts[split_index]

        # y_a part should remain exactly the same
        assert torch.allclose(y_part, y_original)

    def test_forward_modifies_other_parts(self, setup_constant_flow_layer):
        """Test that forward pass modifies other_parts."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]
        other_parts_original = [part.clone() for part in other_parts]

        layer.forward(y, mu, other_parts)

        # other_parts should be modified (at least some of them)
        # We test that at least one part has changed
        any_changed = any(
            not torch.allclose(other_parts[i], other_parts_original[i])
            for i in range(len(other_parts))
        )
        assert any_changed

    def test_backward_output_shape(self, setup_constant_flow_layer):
        """Test that backward pass maintains correct shapes."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        output = layer.backward(y, mu, other_parts)

        # Output should be the full recombined vector
        total_size = sum(split_sizes)
        assert output.shape == (batch_size, total_size)

    def test_forward_backward_invertibility(self, setup_constant_flow_layer):
        """Test that forward and backward are inverse operations."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts_original = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        # Combine into full input vector
        all_parts_original = [None] * len(split_sizes)
        all_parts_original[split_index] = y
        for i, idx in enumerate(other_indices):
            all_parts_original[idx] = other_parts_original[i]
        x_original = torch.cat(all_parts_original, dim=-1)

        # Forward pass
        other_parts = [part.clone() for part in other_parts_original]
        y_transformed = layer.forward(y, mu, other_parts)

        # Split the transformed output
        y_transformed_parts = torch.split(y_transformed, split_sizes, dim=-1)
        y_new = y_transformed_parts[split_index]
        other_parts_new = [y_transformed_parts[idx] for idx in other_indices]

        # Backward pass
        x_reconstructed = layer.backward(y_new, mu, other_parts_new)

        # Should reconstruct the original input
        assert torch.allclose(x_reconstructed, x_original, atol=1e-6, rtol=1e-5)

    def test_log_abs_det_jacobian(self, setup_constant_flow_layer):
        """Test that log determinant is zero for constant flow (NICE-style)."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        log_det = layer.log_abs_det_jacobian(y, mu, other_parts)

        # For NICE-style flow, log|det| = 0
        assert log_det.shape == (batch_size,)
        assert torch.allclose(log_det, torch.zeros(batch_size))

    def test_abs_det_jacobian(self, setup_constant_flow_layer):
        """Test that determinant is one for constant flow."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_constant_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        det = layer.abs_det_jacobian(y, mu, other_parts)

        # For constant flow, det = 1
        assert det.shape == (batch_size,)
        assert torch.allclose(det, torch.ones(batch_size))


class TestAffineFlowLayer:
    """Test suite for AffineFlowLayer class."""

    def test_initialization(self, setup_affine_flow_layer):
        """Test that AffineFlowLayer initializes with correct number of networks."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        # Check that len(other_indices) pairs of networks are created
        assert len(layer.t_networks) == len(other_indices)
        assert len(layer.s_networks) == len(other_indices)
        assert layer.split_sizes == split_sizes

    def test_forward_output_shape(self, setup_affine_flow_layer):
        """Test that forward pass maintains correct shapes."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        output = layer.forward(y, mu, other_parts)

        # Output should be the full recombined vector
        total_size = sum(split_sizes)
        assert output.shape == (batch_size, total_size)

    def test_forward_unchanged_y(self, setup_affine_flow_layer):
        """Test that forward pass keeps y part unchanged in the output."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        y_original = y.clone()
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        output = layer.forward(y, mu, other_parts)

        # Extract y part from output (at split_index position)
        output_parts = torch.split(output, split_sizes, dim=-1)
        y_part = output_parts[split_index]

        # y_a part should remain exactly the same
        assert torch.allclose(y_part, y_original)

    def test_forward_modifies_other_parts(self, setup_affine_flow_layer):
        """Test that forward pass modifies other_parts."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]
        other_parts_original = [part.clone() for part in other_parts]

        layer.forward(y, mu, other_parts)

        # other_parts should be modified (at least some of them)
        any_changed = any(
            not torch.allclose(other_parts[i], other_parts_original[i])
            for i in range(len(other_parts))
        )
        assert any_changed

    def test_backward_output_shape(self, setup_affine_flow_layer):
        """Test that backward pass maintains correct shapes."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        output = layer.backward(y, mu, other_parts)

        # Output should be the full recombined vector
        total_size = sum(split_sizes)
        assert output.shape == (batch_size, total_size)

    def test_forward_backward_invertibility(self, setup_affine_flow_layer):
        """Test that forward and backward are inverse operations."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts_original = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        # Combine into full input vector
        all_parts_original = [None] * len(split_sizes)
        all_parts_original[split_index] = y
        for i, idx in enumerate(other_indices):
            all_parts_original[idx] = other_parts_original[i]
        x_original = torch.cat(all_parts_original, dim=-1)

        # Forward pass
        other_parts = [part.clone() for part in other_parts_original]
        y_transformed = layer.forward(y, mu, other_parts)

        # Split the transformed output
        y_transformed_parts = torch.split(y_transformed, split_sizes, dim=-1)
        y_new = y_transformed_parts[split_index]
        other_parts_new = [y_transformed_parts[idx] for idx in other_indices]

        # Backward pass
        x_reconstructed = layer.backward(y_new, mu, other_parts_new)

        # Should reconstruct the original input
        assert torch.allclose(x_reconstructed, x_original, atol=1e-5, rtol=1e-4)

    def test_log_abs_det_jacobian_shape(self, setup_affine_flow_layer):
        """Test that log determinant has correct shape."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        log_det = layer.log_abs_det_jacobian(y, mu, other_parts)

        # Check shape
        assert log_det.shape == (batch_size,)

    def test_abs_det_jacobian_shape(self, setup_affine_flow_layer):
        """Test that determinant has correct shape."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        det = layer.abs_det_jacobian(y, mu, other_parts)

        # Check shape
        assert det.shape == (batch_size,)

    def test_abs_det_jacobian_consistency(self, setup_affine_flow_layer):
        """Test consistency between abs_det_jacobian and log_abs_det_jacobian."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        log_det = layer.log_abs_det_jacobian(y, mu, other_parts)
        det = layer.abs_det_jacobian(y, mu, other_parts)

        # det should equal exp(log_det)
        assert torch.allclose(det, torch.exp(log_det), atol=1e-5, rtol=1e-4)

    def test_affine_transformation_properties(self, setup_affine_flow_layer):
        """Test that affine transformation has expected properties."""
        layer, size, conditional_size, split_sizes, split_index, other_indices = (
            setup_affine_flow_layer
        )

        batch_size = 10
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        other_parts = [
            torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
        ]

        # Forward pass
        y_out = layer.forward(y.clone(), mu, [part.clone() for part in other_parts])

        # Extract y part from output
        output_parts = torch.split(y_out, split_sizes, dim=-1)
        y_part = output_parts[split_index]

        # y part should remain unchanged
        assert torch.allclose(y, y_part)


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_constant_flow_different_batch_sizes(batch_size):
    """Test ConstantFlowLayer with different batch sizes."""
    size = 3
    conditional_size = 2
    split_sizes = [3, 4, 5]
    split_index = 0
    other_indices = [1, 2]

    layer = ConstantFlowLayer(
        size=size,
        conditional_size=conditional_size,
        split_sizes=split_sizes,
        split_index=split_index,
        other_indices=other_indices,
        net_type=GenericMLP,
        layer_sizes=[8],
    )

    y = torch.randn(batch_size, size)
    mu = torch.randn(batch_size, conditional_size)
    other_parts = [torch.randn(batch_size, split_sizes[idx]) for idx in other_indices]

    output = layer.forward(y, mu, other_parts)
    total_size = sum(split_sizes)
    assert output.shape == (batch_size, total_size)


@pytest.mark.parametrize("batch_size", [1, 5, 10])
def test_affine_flow_different_batch_sizes(batch_size):
    """Test AffineFlowLayer with different batch sizes."""
    size = 3
    conditional_size = 2
    split_sizes = [3, 4, 5]
    split_index = 0
    other_indices = [1, 2]

    layer = AffineFlowLayer(
        size=size,
        conditional_size=conditional_size,
        split_sizes=split_sizes,
        split_index=split_index,
        other_indices=other_indices,
        net_type=GenericMLP,
        layer_sizes=[8],
    )

    y = torch.randn(batch_size, size)
    mu = torch.randn(batch_size, conditional_size)
    other_parts = [torch.randn(batch_size, split_sizes[idx]) for idx in other_indices]

    output = layer.forward(y, mu, other_parts)
    total_size = sum(split_sizes)
    assert output.shape == (batch_size, total_size)


@pytest.mark.parametrize(
    "split_sizes,split_index,other_indices",
    [
        ([2, 3], 0, [1]),
        ([4, 5, 6], 0, [1, 2]),
        ([3, 3, 3, 3], 0, [1, 2, 3]),
    ],
)
def test_constant_flow_different_configurations(
    split_sizes, split_index, other_indices
):
    """Test ConstantFlowLayer with different split configurations."""
    size = split_sizes[split_index]
    conditional_size = 2
    batch_size = 5

    layer = ConstantFlowLayer(
        size=size,
        conditional_size=conditional_size,
        split_sizes=split_sizes,
        split_index=split_index,
        other_indices=other_indices,
        net_type=GenericMLP,
        layer_sizes=[8],
    )

    y = torch.randn(batch_size, size)
    mu = torch.randn(batch_size, conditional_size)
    other_parts_original = [
        torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
    ]

    # Combine into full input vector
    all_parts_original = [None] * len(split_sizes)
    all_parts_original[split_index] = y
    for i, idx in enumerate(other_indices):
        all_parts_original[idx] = other_parts_original[i]
    x_original = torch.cat(all_parts_original, dim=-1)

    # Test forward-backward invertibility
    other_parts = [part.clone() for part in other_parts_original]
    y_transformed = layer.forward(y, mu, other_parts)

    # Split and backward
    y_transformed_parts = torch.split(y_transformed, split_sizes, dim=-1)
    y_new = y_transformed_parts[split_index]
    other_parts_new = [y_transformed_parts[idx] for idx in other_indices]

    x_reconstructed = layer.backward(y_new, mu, other_parts_new)

    assert torch.allclose(x_reconstructed, x_original, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "split_sizes,split_index,other_indices",
    [
        ([2, 3], 0, [1]),
        ([4, 5, 6], 0, [1, 2]),
        ([3, 3, 3, 3], 0, [1, 2, 3]),
    ],
)
def test_affine_flow_different_configurations(split_sizes, split_index, other_indices):
    """Test AffineFlowLayer with different split configurations."""
    size = split_sizes[split_index]
    conditional_size = 2
    batch_size = 5

    layer = AffineFlowLayer(
        size=size,
        conditional_size=conditional_size,
        split_sizes=split_sizes,
        split_index=split_index,
        other_indices=other_indices,
        net_type=GenericMLP,
        layer_sizes=[8],
    )

    y = torch.randn(batch_size, size)
    mu = torch.randn(batch_size, conditional_size)
    other_parts_original = [
        torch.randn(batch_size, split_sizes[idx]) for idx in other_indices
    ]

    # Combine into full input vector
    all_parts_original = [None] * len(split_sizes)
    all_parts_original[split_index] = y
    for i, idx in enumerate(other_indices):
        all_parts_original[idx] = other_parts_original[i]
    x_original = torch.cat(all_parts_original, dim=-1)

    # Test forward-backward invertibility
    other_parts = [part.clone() for part in other_parts_original]
    y_transformed = layer.forward(y, mu, other_parts)

    # Split and backward
    y_transformed_parts = torch.split(y_transformed, split_sizes, dim=-1)
    y_new = y_transformed_parts[split_index]
    other_parts_new = [y_transformed_parts[idx] for idx in other_indices]

    x_reconstructed = layer.backward(y_new, mu, other_parts_new)

    assert torch.allclose(x_reconstructed, x_original, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
