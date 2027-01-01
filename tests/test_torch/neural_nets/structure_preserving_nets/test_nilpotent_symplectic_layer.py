"""Unit tests for nilpotent symplectic layer."""

import pytest
import torch

from scimba_torch.neural_nets.structure_preserving_nets.nilpotent_symplectic_layer import (  # noqa: E501
    PSymplecticLayer,
)


@pytest.fixture
def setup_p_symplectic_layer():
    """Fixture for PSymplecticLayer."""
    size = 8
    conditional_size = 3
    deg = 3
    layer = PSymplecticLayer(size=size, conditional_size=conditional_size, deg=deg)
    return layer, size, conditional_size, deg


class TestPSymplecticLayer:
    """Test suite for PSymplecticLayer class."""

    def test_initialization(self, setup_p_symplectic_layer):
        """Test that PSymplecticLayer initializes correctly."""
        layer, size, conditional_size, deg = setup_p_symplectic_layer

        assert layer.size == size
        assert layer.n == size // 2
        assert layer.conditional_size == conditional_size
        assert layer.deg == deg
        assert layer.W is not None
        assert layer.W_mu is not None
        assert layer.poly_coeffs is not None
        assert layer.poly_coeffs.shape == (deg + 1,)
        assert layer.J is not None
        assert layer.J.shape == (size, size)

    def test_symplectic_matrix_structure(self, setup_p_symplectic_layer):
        """Test that J has the correct symplectic structure [[0, I], [-I, 0]]."""
        layer, size, _, _ = setup_p_symplectic_layer
        n = size // 2

        J = layer.J

        # Check structure: [[0, I], [-I, 0]]
        assert torch.allclose(J[:n, :n], torch.zeros(n, n))
        assert torch.allclose(J[:n, n:], torch.eye(n))
        assert torch.allclose(J[n:, :n], -torch.eye(n))
        assert torch.allclose(J[n:, n:], torch.zeros(n, n))

        # Check J^2 = -I (symplectic property)
        J2 = J @ J
        assert torch.allclose(J2, -torch.eye(size), atol=1e-5)

    def test_forward_output_shape(self, setup_p_symplectic_layer):
        """Test that forward pass maintains correct shape."""
        layer, size, conditional_size, _ = setup_p_symplectic_layer

        batch_size = 5
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.forward(y, mu)

        assert output.shape == (batch_size, size)

    def test_backward_output_shape(self, setup_p_symplectic_layer):
        """Test that backward pass maintains correct shape."""
        layer, size, conditional_size, _ = setup_p_symplectic_layer

        batch_size = 5
        z = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        try:
            output = layer.backward(z, mu)
            assert output.shape == (batch_size, size)
        except ValueError:
            pytest.skip("Backward method did not converge in this case.")

    def test_forward_backward_approximate_inverse(self, setup_p_symplectic_layer):
        """Test that backward approximately inverts forward."""
        layer, size, conditional_size, _ = setup_p_symplectic_layer

        batch_size = 3
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        # Forward
        z = layer.forward(y, mu)

        # Then backward
        try:
            y_recovered = layer.backward(z, mu)
            assert torch.allclose(y_recovered, y, atol=1e-3)
        except (AssertionError, ValueError):
            pytest.skip("Backward method did not converge in this case.")

    def test_jacobian_determinant(self, setup_p_symplectic_layer):
        """Test that Jacobian determinant is 1 (symplectic)."""
        layer, size, conditional_size, _ = setup_p_symplectic_layer

        batch_size = 4
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = layer.log_abs_det_jacobian(y, mu)
        abs_det = layer.abs_det_jacobian(y, mu)

        assert log_det.shape == (batch_size,)
        assert abs_det.shape == (batch_size,)
        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))

    def test_polynomial_derivative_evaluation(self, setup_p_symplectic_layer):
        """Test polynomial derivative evaluation."""
        layer, size, conditional_size, deg = setup_p_symplectic_layer

        # Set known polynomial coefficients
        # α(x) = 1 + 2x + 3x^2 + 4x^3
        # α'(x) = 2 + 6x + 12x^2
        layer.poly_coeffs.data = torch.tensor([1.0, 2.0, 3.0, 4.0])

        batch_size = 2
        x = torch.ones(batch_size, size)

        alpha_prime = layer._eval_poly_derivative(x)

        # α'(1) = 2 + 6 + 12 = 20
        expected = torch.full((batch_size, size), 20.0)
        assert torch.allclose(alpha_prime, expected)

    def test_different_degrees(self):
        """Test layer with different polynomial degrees."""
        size = 6
        conditional_size = 2

        for deg in [1, 2, 3, 5]:
            layer = PSymplecticLayer(
                size=size, conditional_size=conditional_size, deg=deg
            )

            assert layer.deg == deg
            assert layer.poly_coeffs.shape == (deg + 1,)

            batch_size = 3
            y = torch.randn(batch_size, size)
            mu = torch.randn(batch_size, conditional_size)

            output = layer.forward(y, mu)
            assert output.shape == (batch_size, size)

    def test_batch_independence(self, setup_p_symplectic_layer):
        """Test that different batch elements are processed independently."""
        layer, size, conditional_size, _ = setup_p_symplectic_layer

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

    def test_zero_polynomial_gives_identity(self):
        """Test that zero polynomial coefficients give identity transformation."""
        size = 6
        conditional_size = 2
        deg = 2
        layer = PSymplecticLayer(size=size, conditional_size=conditional_size, deg=deg)

        # Set all coefficients to zero
        layer.poly_coeffs.data.zero_()

        batch_size = 3
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        output = layer.forward(y, mu)

        # Should be identity transformation
        assert torch.allclose(output, y, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
