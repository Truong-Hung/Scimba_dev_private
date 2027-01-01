"""Unit tests for separated symplectic layers."""

import pytest
import torch

from scimba_torch.neural_nets.structure_preserving_nets.separated_symplectic_layers import (  # noqa: E501
    ActivationSymplecticLayer,
    GradPotentialSymplecticLayer,
    LinearSymplecticLayer,
)


@pytest.fixture
def setup_linear_symplectic():
    """Fixture for LinearSymplecticLayer."""
    size = 4
    conditional_size = 2
    layer = LinearSymplecticLayer(size=size, conditional_size=conditional_size)
    return layer, size, conditional_size


@pytest.fixture
def setup_activation_symplectic():
    """Fixture for ActivationSymplecticLayer."""
    size = 6
    conditional_size = 3
    layer = ActivationSymplecticLayer(
        size=size, conditional_size=conditional_size, activation_type="tanh"
    )
    return layer, size, conditional_size


@pytest.fixture
def setup_grad_potential_symplectic():
    """Fixture for GradPotentialSymplecticLayer."""
    size = 8  # Size should be the full dimension, not divided
    conditional_size = 2
    width = 8
    layer = GradPotentialSymplecticLayer(
        size=size, conditional_size=conditional_size, width=width
    )
    return layer, size, conditional_size


class TestLinearSymplecticLayer:
    """Test suite for LinearSymplecticLayer class."""

    def test_initialization(self, setup_linear_symplectic):
        """Test that LinearSymplecticLayer initializes correctly."""
        layer, size, conditional_size = setup_linear_symplectic

        assert layer.size == size
        assert layer.conditional_size == conditional_size
        assert layer.n == size // 2
        assert layer.linear_q is not None
        assert layer.linear_mu is not None

    def test_forward_output_shape(self, setup_linear_symplectic):
        """Test that forward pass maintains correct shape."""
        layer, size, conditional_size = setup_linear_symplectic

        batch_size = 5
        p = torch.randn(batch_size, size // 2)
        q = torch.randn(batch_size, size // 2)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.forward(p, q, mu)

        assert output.shape == (batch_size, size)

    def test_backward_output_shape(self, setup_linear_symplectic):
        """Test that backward pass maintains correct shape."""
        layer, size, conditional_size = setup_linear_symplectic

        batch_size = 5
        p = torch.randn(batch_size, size // 2)
        q = torch.randn(batch_size, size // 2)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.backward(p, q, mu)

        assert output.shape == (batch_size, size)

    def test_forward_backward_inverse(self, setup_linear_symplectic):
        """Test that backward is the inverse of forward."""
        layer, size, conditional_size = setup_linear_symplectic

        batch_size = 3
        p = torch.randn(batch_size, size // 2)
        q = torch.randn(batch_size, size // 2)
        mu = torch.randn(batch_size, conditional_size)

        # Forward then backward
        y_forward = layer.forward(p, q, mu)
        p_new, q_new = y_forward.tensor_split(2, dim=-1)
        y_backward = layer.backward(p_new, q_new, mu)

        # Should recover original input
        original = torch.cat((p, q), dim=-1)
        assert torch.allclose(y_backward, original, atol=1e-5)

    def test_jacobian_determinant(self, setup_linear_symplectic):
        """Test that Jacobian determinant is 1 (symplectic)."""
        layer, size, conditional_size = setup_linear_symplectic

        batch_size = 4
        p = torch.randn(batch_size, size // 2)
        q = torch.randn(batch_size, size // 2)
        mu = torch.randn(batch_size, conditional_size)

        log_det = layer.log_abs_det_jacobian(p, q, mu)
        abs_det = layer.abs_det_jacobian(p, q, mu)

        assert log_det.shape == (batch_size,)
        assert abs_det.shape == (batch_size,)
        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))


class TestActivationSymplecticLayer:
    """Test suite for ActivationSymplecticLayer class."""

    def test_initialization(self, setup_activation_symplectic):
        """Test that ActivationSymplecticLayer initializes correctly."""
        layer, size, conditional_size = setup_activation_symplectic

        assert layer.size == size
        assert layer.n == size // 2
        assert layer.linear_a is not None
        assert layer.act is not None

    def test_forward_output_shape(self, setup_activation_symplectic):
        """Test that forward pass maintains correct shape."""
        layer, size, conditional_size = setup_activation_symplectic

        batch_size = 5
        p = torch.randn(batch_size, size // 2)
        q = torch.randn(batch_size, size // 2)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.forward(p, q, mu)

        assert output.shape == (batch_size, size)

    def test_forward_backward_inverse(self, setup_activation_symplectic):
        """Test that backward is the inverse of forward."""
        layer, size, conditional_size = setup_activation_symplectic

        batch_size = 3
        p = torch.randn(batch_size, size // 2)
        q = torch.randn(batch_size, size // 2)
        mu = torch.randn(batch_size, conditional_size)

        # Forward then backward
        y_forward = layer.forward(p, q, mu)
        p_new, q_new = y_forward.tensor_split(2, dim=-1)
        y_backward = layer.backward(p_new, q_new, mu)

        # Should recover original input
        original = torch.cat((p, q), dim=-1)
        assert torch.allclose(y_backward, original, atol=1e-5)

    def test_jacobian_determinant(self, setup_activation_symplectic):
        """Test that Jacobian determinant is 1 (symplectic)."""
        layer, size, conditional_size = setup_activation_symplectic

        batch_size = 4
        p = torch.randn(batch_size, size // 2)
        q = torch.randn(batch_size, size // 2)
        mu = torch.randn(batch_size, conditional_size)

        log_det = layer.log_abs_det_jacobian(p, q, mu)
        abs_det = layer.abs_det_jacobian(p, q, mu)

        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))


class TestGradPotentialSymplecticLayer:
    """Test suite for GradPotentialSymplecticLayer class."""

    def test_initialization(self, setup_grad_potential_symplectic):
        """Test that GradPotentialSymplecticLayer initializes correctly."""
        layer, size, conditional_size = setup_grad_potential_symplectic

        assert layer.size == size
        assert layer.width > 0
        assert layer.linear_q is not None
        assert layer.linear_mu is not None
        assert layer.scaling is not None
        assert layer.activation is not None

    def test_forward_output_shape(self, setup_grad_potential_symplectic):
        """Test that forward pass maintains correct shape."""
        layer, size, conditional_size = setup_grad_potential_symplectic

        batch_size = 5
        q = torch.randn(batch_size, size)  # q has dimension size
        p = torch.randn(batch_size, size)  # p has dimension size
        mu = torch.randn(batch_size, conditional_size)

        q_out, p_out = layer.forward(q, p, mu)

        assert q_out.shape == (batch_size, size)
        assert p_out.shape == (batch_size, size)

    def test_forward_backward_inverse(self, setup_grad_potential_symplectic):
        """Test that backward is the inverse of forward."""
        layer, size, conditional_size = setup_grad_potential_symplectic

        batch_size = 3
        q = torch.randn(batch_size, size)
        p = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Forward then backward
        q_new, p_new = layer.forward(q, p, mu)
        q_back, p_back = layer.backward(q_new, p_new, mu)

        # Should recover original input
        assert torch.allclose(q_back, q, atol=1e-5)
        assert torch.allclose(p_back, p, atol=1e-5)

    def test_jacobian_determinant(self, setup_grad_potential_symplectic):
        """Test that Jacobian determinant is 1 (symplectic)."""
        layer, size, conditional_size = setup_grad_potential_symplectic

        batch_size = 4
        p = torch.randn(batch_size, size)
        q = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = layer.log_abs_det_jacobian(p, q, mu)
        abs_det = layer.abs_det_jacobian(p, q, mu)

        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
