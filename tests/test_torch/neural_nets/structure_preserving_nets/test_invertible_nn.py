"""Unit tests for InvertibleNet class."""

import pytest
import torch

from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.neural_nets.structure_preserving_nets.affine_ode_layers import (
    ConstantFlowLayer,
)
from scimba_torch.neural_nets.structure_preserving_nets.coupling_layers import (
    CouplingLayer,
)
from scimba_torch.neural_nets.structure_preserving_nets.invertible_nn import (
    InvertibleNet,
)


@pytest.fixture
def setup_invertible_net():
    """Fixture to create an InvertibleNet with CouplingLayers."""
    size = 12
    conditional_size = 3
    num_splits = 3

    # Create a list of coupling layer factories
    def create_coupling_layer(size, conditional_size, net_type, **kwargs):
        return CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=num_splits,
            ode_layer_type=ConstantFlowLayer,
            ode_layer_kwargs={
                "net_type": net_type,
                "layer_sizes": [16],
                "activation_type": "relu",
            },
            seed=42,
        )

    # Create network with 2 coupling layers
    layers_list = [
        create_coupling_layer(size, conditional_size, GenericMLP),
        create_coupling_layer(size, conditional_size, GenericMLP),
    ]

    net = InvertibleNet(
        size=size,
        conditional_size=conditional_size,
        layers_list=layers_list,
        net_type=GenericMLP,
    )

    return net, size, conditional_size


class TestInvertibleNet:
    """Test suite for InvertibleNet class."""

    def test_initialization(self, setup_invertible_net):
        """Test that InvertibleNet initializes correctly."""
        net, size, conditional_size = setup_invertible_net

        assert net.size == size
        assert net.conditional_size == conditional_size
        assert net.nb_layers == 2
        assert len(net.layers) == 2

    def test_forward_output_shape(self, setup_invertible_net):
        """Test that forward pass maintains correct shape."""
        net, size, conditional_size = setup_invertible_net

        batch_size = 5
        inputs = torch.randn(batch_size, size + conditional_size)

        output = net.forward(inputs)

        assert output.shape == (batch_size, size)

    def test_backward_output_shape(self, setup_invertible_net):
        """Test that backward pass maintains correct shape."""
        net, size, conditional_size = setup_invertible_net

        batch_size = 5
        inputs = torch.randn(batch_size, size + conditional_size)

        output = net.backward(inputs)

        assert output.shape == (batch_size, size)

    def test_forward_backward_invertibility(self, setup_invertible_net):
        """Test that forward and backward are inverse operations."""
        net, size, conditional_size = setup_invertible_net

        batch_size = 5
        inputs = torch.randn(batch_size, size + conditional_size)

        # Forward pass
        y_transformed = net.forward(inputs)

        # Reconstruct input for backward
        y, mu = inputs.tensor_split((size,), dim=-1)
        backward_input = torch.cat([y_transformed, mu], dim=-1)

        # Backward pass
        y_reconstructed = net.backward(backward_input)

        # Should reconstruct the original y
        assert torch.allclose(y, y_reconstructed, atol=1e-6, rtol=1e-5)

    def test_log_abs_det_jacobian_shape(self, setup_invertible_net):
        """Test that log determinant has correct shape."""
        net, size, conditional_size = setup_invertible_net

        batch_size = 5
        inputs = torch.randn(batch_size, size + conditional_size)

        log_det = net.log_abs_det_jacobian(inputs)

        assert log_det.shape == (batch_size,)

    def test_abs_det_jacobian_shape(self, setup_invertible_net):
        """Test that determinant has correct shape."""
        net, size, conditional_size = setup_invertible_net

        batch_size = 5
        inputs = torch.randn(batch_size, size + conditional_size)

        det = net.abs_det_jacobian(inputs)

        assert det.shape == (batch_size,)

    def test_determinants_consistency(self, setup_invertible_net):
        """Test consistency between abs_det and log_abs_det."""
        net, size, conditional_size = setup_invertible_net

        batch_size = 5
        inputs = torch.randn(batch_size, size + conditional_size)

        log_det = net.log_abs_det_jacobian(inputs)
        det = net.abs_det_jacobian(inputs)

        # det should equal exp(log_det)
        assert torch.allclose(det, torch.exp(log_det), atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("batch_size", [1, 5, 10])
    def test_different_batch_sizes(self, batch_size):
        """Test InvertibleNet with different batch sizes."""
        size = 12
        conditional_size = 3

        def create_coupling_layer(size, conditional_size, net_type, **kwargs):
            return CouplingLayer(
                size=size,
                conditional_size=conditional_size,
                num_splits=3,
                ode_layer_type=ConstantFlowLayer,
                ode_layer_kwargs={
                    "net_type": net_type,
                    "layer_sizes": [16],
                },
                seed=42,
            )

        layers_list = [
            create_coupling_layer(size, conditional_size, GenericMLP),
            create_coupling_layer(size, conditional_size, GenericMLP),
        ]

        net = InvertibleNet(
            size=size,
            conditional_size=conditional_size,
            layers_list=layers_list,
            net_type=GenericMLP,
        )

        inputs = torch.randn(batch_size, size + conditional_size)

        # Test forward-backward invertibility
        y_transformed = net.forward(inputs)
        y, mu = inputs.tensor_split((size,), dim=-1)
        backward_input = torch.cat([y_transformed, mu], dim=-1)
        y_reconstructed = net.backward(backward_input)

        assert y_transformed.shape == (batch_size, size)
        assert torch.allclose(y, y_reconstructed, atol=1e-5, rtol=1e-4)

    def test_multiple_layers(self):
        """Test InvertibleNet with multiple coupling layers."""
        size = 12
        conditional_size = 3
        num_layers = 4

        def create_coupling_layer(size, conditional_size, net_type, **kwargs):
            return CouplingLayer(
                size=size,
                conditional_size=conditional_size,
                num_splits=3,
                ode_layer_type=ConstantFlowLayer,
                ode_layer_kwargs={
                    "net_type": net_type,
                    "layer_sizes": [8],
                },
                seed=None,  # Different random seeds for each layer
            )

        layers_list = [
            create_coupling_layer(size, conditional_size, GenericMLP)
            for _ in range(num_layers)
        ]

        net = InvertibleNet(
            size=size,
            conditional_size=conditional_size,
            layers_list=layers_list,
            net_type=GenericMLP,
        )

        assert net.nb_layers == num_layers
        assert len(net.layers) == num_layers

        batch_size = 5
        inputs = torch.randn(batch_size, size + conditional_size)

        # Test forward-backward invertibility
        y_transformed = net.forward(inputs)
        y, mu = inputs.tensor_split((size,), dim=-1)
        backward_input = torch.cat([y_transformed, mu], dim=-1)
        y_reconstructed = net.backward(backward_input)

        assert torch.allclose(y, y_reconstructed, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
