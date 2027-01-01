"""Unit tests for CouplingLayer class."""

import pytest
import torch

from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.neural_nets.structure_preserving_nets.affine_ode_layers import (
    ConstantFlowLayer,
)
from scimba_torch.neural_nets.structure_preserving_nets.coupling_layers import (
    CouplingLayer,
)


@pytest.fixture
def setup_coupling_layer_2():
    """Fixture for CouplingLayer with 2 splits."""
    size = 10
    conditional_size = 3
    num_splits = 2
    layer = CouplingLayer(
        size=size,
        conditional_size=conditional_size,
        num_splits=num_splits,
        ode_layer_type=ConstantFlowLayer,
        ode_layer_kwargs={
            "net_type": GenericMLP,
            "layer_sizes": [8],
            "activation_type": "relu",
        },
        seed=42,  # For reproducibility
    )
    return layer, size, conditional_size, num_splits


@pytest.fixture
def setup_coupling_layer_3():
    """Fixture for CouplingLayer with 3 splits."""
    size = 12
    conditional_size = 4
    num_splits = 3
    layer = CouplingLayer(
        size=size,
        conditional_size=conditional_size,
        num_splits=num_splits,
        ode_layer_type=ConstantFlowLayer,
        ode_layer_kwargs={
            "net_type": GenericMLP,
            "layer_sizes": [16],
            "activation_type": "tanh",
        },
        seed=42,
    )
    return layer, size, conditional_size, num_splits


class TestCouplingLayer:
    """Test suite for CouplingLayer class."""

    def test_initialization(self, setup_coupling_layer_2):
        """Test CouplingLayer initialization."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        assert layer.num_splits == num_splits
        assert len(layer.ode_layers) == num_splits
        assert len(layer.permutation) == num_splits
        assert layer.split_layer is not None

    def test_invalid_num_splits(self):
        """Test that invalid num_splits raises ValueError."""
        with pytest.raises(ValueError, match="num_splits must be 2, 3, or 4"):
            CouplingLayer(
                size=10,
                conditional_size=3,
                num_splits=5,
                ode_layer_type=ConstantFlowLayer,
            )

    def test_forward_output_shape(self, setup_coupling_layer_2):
        """Test that forward pass maintains correct shape."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.forward(y, mu)

        assert output.shape == (batch_size, size)

    def test_backward_output_shape(self, setup_coupling_layer_2):
        """Test that backward pass maintains correct shape."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.backward(y, mu)

        assert output.shape == (batch_size, size)

    def test_forward_backward_invertibility(self, setup_coupling_layer_2):
        """Test that forward and backward are inverse operations."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Forward then backward
        y_transformed = layer.forward(y, mu)
        y_reconstructed = layer.backward(y_transformed, mu)

        assert torch.allclose(y, y_reconstructed, atol=1e-5, rtol=1e-4)

    def test_forward_backward_invertibility_3_splits(self, setup_coupling_layer_3):
        """Test invertibility with 3 splits."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_3

        batch_size = 8
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Forward then backward
        y_transformed = layer.forward(y, mu)
        y_reconstructed = layer.backward(y_transformed, mu)

        assert torch.allclose(y, y_reconstructed, atol=1e-5, rtol=1e-4)

    def test_log_abs_det_jacobian_shape(self, setup_coupling_layer_2):
        """Test that log determinant has correct shape."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = layer.log_abs_det_jacobian(y, mu)

        assert log_det.shape == (batch_size,)

    def test_abs_det_jacobian_shape(self, setup_coupling_layer_2):
        """Test that determinant has correct shape."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        det = layer.abs_det_jacobian(y, mu)

        assert det.shape == (batch_size,)

    def test_determinants_consistency(self, setup_coupling_layer_2):
        """Test consistency between abs_det and log_abs_det."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = layer.log_abs_det_jacobian(y, mu)
        det = layer.abs_det_jacobian(y, mu)

        # det should equal exp(log_det)
        assert torch.allclose(det, torch.exp(log_det), atol=1e-5, rtol=1e-4)

    def test_permutation_reproducibility(self):
        """Test that same seed produces same permutation."""
        size = 10
        conditional_size = 3
        num_splits = 3

        layer1 = CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=num_splits,
            ode_layer_type=ConstantFlowLayer,
            seed=123,
        )

        layer2 = CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=num_splits,
            ode_layer_type=ConstantFlowLayer,
            seed=123,
        )

        assert layer1.permutation == layer2.permutation

    def test_different_seeds_different_permutations(self):
        """Test that different seeds produce different permutations."""
        size = 10
        conditional_size = 3
        num_splits = 3

        layer1 = CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=num_splits,
            ode_layer_type=ConstantFlowLayer,
            seed=123,
        )

        layer2 = CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=num_splits,
            ode_layer_type=ConstantFlowLayer,
            seed=456,
        )

        # With high probability, permutations will be different
        # This test might occasionally fail due to randomness
        assert layer1.permutation != layer2.permutation or num_splits == 2

    @pytest.mark.parametrize("batch_size", [1, 5, 10])
    def test_different_batch_sizes(self, batch_size):
        """Test CouplingLayer with different batch sizes."""
        size = 12
        conditional_size = 4
        num_splits = 3

        layer = CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=num_splits,
            ode_layer_type=ConstantFlowLayer,
            ode_layer_kwargs={"net_type": GenericMLP, "layer_sizes": [8]},
            seed=42,
        )

        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Test forward-backward invertibility
        y_transformed = layer.forward(y, mu)
        y_reconstructed = layer.backward(y_transformed, mu)

        assert y_transformed.shape == (batch_size, size)
        assert torch.allclose(y, y_reconstructed, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("num_splits", [2, 3, 4])
    def test_different_num_splits(self, num_splits):
        """Test CouplingLayer with different numbers of splits."""
        size = 12
        conditional_size = 3
        batch_size = 5

        layer = CouplingLayer(
            size=size,
            conditional_size=conditional_size,
            num_splits=num_splits,
            ode_layer_type=ConstantFlowLayer,
            ode_layer_kwargs={"net_type": GenericMLP, "layer_sizes": [8]},
            seed=42,
        )

        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Test forward-backward invertibility
        y_transformed = layer.forward(y, mu)
        y_reconstructed = layer.backward(y_transformed, mu)

        assert torch.allclose(y, y_reconstructed, atol=1e-5, rtol=1e-4)

    def test_forward_modifies_input(self, setup_coupling_layer_2):
        """Test that forward pass modifies the input."""
        layer, size, conditional_size, num_splits = setup_coupling_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)
        y_original = y.clone()
        mu = torch.randn(batch_size, conditional_size)

        output = layer.forward(y, mu)

        # Output should be different from input (unless by chance)
        assert not torch.allclose(output, y_original)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
