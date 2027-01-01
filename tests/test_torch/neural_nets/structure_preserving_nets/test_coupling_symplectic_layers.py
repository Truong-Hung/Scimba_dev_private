"""Unit tests for coupling symplectic layers."""

import pytest
import torch

from scimba_torch.neural_nets.structure_preserving_nets.coupling_symplectic_layers import (  # noqa: E501
    GSymplecticLayer,
)


@pytest.fixture
def setup_g_symplectic_coupling():
    """Fixture for GSymplecticLayer (coupling version)."""
    size = 8
    conditional_size = 3
    width = 16
    layer = GSymplecticLayer(
        size=size, conditional_size=conditional_size, width=width, activation="tanh"
    )
    return layer, size, conditional_size


class TestGSymplecticCouplingLayer:
    """Test suite for GSymplecticLayer (coupling) class."""

    def test_initialization(self, setup_g_symplectic_coupling):
        """Test that GSymplecticLayer initializes correctly."""
        layer, size, conditional_size = setup_g_symplectic_coupling

        assert layer.size == size
        assert layer.conditional_size == conditional_size
        assert layer.n == size // 2
        assert layer.G1layer is not None
        assert layer.G2layer is not None
        assert layer.split_layer is not None

    def test_forward_output_shape(self, setup_g_symplectic_coupling):
        """Test that forward pass maintains correct shape."""
        layer, size, conditional_size = setup_g_symplectic_coupling

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.forward(y, mu)

        assert output.shape == (batch_size, size)

    def test_backward_output_shape(self, setup_g_symplectic_coupling):
        """Test that backward pass maintains correct shape."""
        layer, size, conditional_size = setup_g_symplectic_coupling

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.backward(y, mu)

        assert output.shape == (batch_size, size)

    def test_forward_backward_inverse(self, setup_g_symplectic_coupling):
        """Test that backward is the inverse of forward."""
        layer, size, conditional_size = setup_g_symplectic_coupling

        batch_size = 3
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Forward then backward
        y_forward = layer.forward(y, mu)
        y_backward = layer.backward(y_forward, mu)

        # Should recover original input
        assert torch.allclose(y_backward, y, atol=1e-5)

    def test_jacobian_determinant(self, setup_g_symplectic_coupling):
        """Test that Jacobian determinant is 1 (symplectic)."""
        layer, size, conditional_size = setup_g_symplectic_coupling

        batch_size = 4
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = layer.log_abs_det_jacobian(y, mu)
        abs_det = layer.abs_det_jacobian(y, mu)

        assert log_det.shape == (batch_size,)
        assert abs_det.shape == (batch_size,)
        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))

    def test_multiple_forward_passes(self, setup_g_symplectic_coupling):
        """Test that multiple forward passes with same input give same output."""
        layer, size, conditional_size = setup_g_symplectic_coupling

        batch_size = 3
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        output1 = layer.forward(y, mu)
        output2 = layer.forward(y, mu)

        assert torch.allclose(output1, output2)

    def test_batch_independence(self, setup_g_symplectic_coupling):
        """Test that different batch elements are processed independently."""
        layer, size, conditional_size = setup_g_symplectic_coupling

        batch_size = 4
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Process batch
        output_batch = layer.forward(y, mu)

        # Process individually
        outputs_individual = [
            layer.forward(y[i : i + 1], mu[i : i + 1]) for i in range(batch_size)
        ]
        output_stacked = torch.cat(outputs_individual, dim=0)

        assert torch.allclose(output_batch, output_stacked, atol=1e-5)


class TestLASymplecticLayer:
    """Test suite for LASymplecticLayer class."""

    def test_placeholder(self):
        """Placeholder test for LASymplecticLayer (not yet implemented)."""
        # TODO: Implement tests when LASymplecticLayer is implemented
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
