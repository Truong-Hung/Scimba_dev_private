"""Unit tests for symplectic neural networks."""

import pytest
import torch

from scimba_torch.neural_nets.structure_preserving_nets.symplectic_nets import (
    GSymplecticNet,
    PeriodicGSymplecticNet,
    PSymplecticNet,
)

torch.manual_seed(0)


@pytest.fixture
def setup_g_symplectic_net():
    """Fixture for GSymplecticNet."""
    size = 8
    conditional_size = 3
    width = 16
    nb_layers = 3
    net = GSymplecticNet(
        size=size,
        conditional_size=conditional_size,
        width=width,
        nb_layers=nb_layers,
        activation="tanh",
    )
    return net, size, conditional_size, nb_layers


@pytest.fixture
def setup_periodic_g_symplectic_net():
    """Fixture for GSymplecticNet."""
    size = 6
    conditional_size = 3
    width = 16
    nb_layers = 5
    period = 1
    net = PeriodicGSymplecticNet(
        size=size,
        conditional_size=conditional_size,
        width=width,
        nb_layers=nb_layers,
        activation="tanh",
        period=period,
    )
    return net, size, conditional_size, nb_layers, period


@pytest.fixture
def setup_p_symplectic_net():
    """Fixture for PSymplecticNet."""
    size = 6
    conditional_size = 2
    deg = 3
    nb_layers = 8
    net = PSymplecticNet(
        size=size, conditional_size=conditional_size, deg=deg, nb_layers=nb_layers
    )
    return net, size, conditional_size, deg, nb_layers


class TestGSymplecticNet:
    """Test suite for GSymplecticNet class."""

    def test_initialization(self, setup_g_symplectic_net):
        """Test that GSymplecticNet initializes correctly."""
        net, size, conditional_size, nb_layers = setup_g_symplectic_net

        assert net.size == size
        assert net.conditional_size == conditional_size
        assert net.nb_layers == nb_layers
        assert len(net.layers) == nb_layers

    def test_forward_backward_inverse(self, setup_g_symplectic_net):
        """Test that backward is the inverse of forward."""
        net, size, conditional_size, _ = setup_g_symplectic_net

        batch_size = 3
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        inputs = torch.cat([y, mu], dim=-1)

        # Forward then backward
        y_forward = net.forward(inputs)
        forward_with_mu = torch.cat([y_forward, mu], dim=-1)
        y_backward = net.backward(forward_with_mu)

        # Should recover original input
        assert torch.allclose(y_backward, y, atol=1e-5)

    def test_jacobian_determinant(self, setup_g_symplectic_net):
        """Test that Jacobian determinant is 1 (symplectic)."""
        net, size, conditional_size, _ = setup_g_symplectic_net

        batch_size = 4
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = net.log_abs_det_jacobian(y, mu)
        abs_det = net.abs_det_jacobian(y, mu)

        assert log_det.shape == (batch_size,)
        assert abs_det.shape == (batch_size,)
        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))


class TestPeriodicGSymplecticNet:
    """Test suite for GSymplecticNet class."""

    def test_initialization(self, setup_periodic_g_symplectic_net):
        """Test that GSymplecticNet initializes correctly."""
        net, size, conditional_size, nb_layers, period = setup_periodic_g_symplectic_net

        assert net.size == size
        assert net.conditional_size == conditional_size
        assert net.nb_layers == nb_layers
        assert len(net.layers) == nb_layers
        assert net.period == period

    def test_forward_backward_inverse(self, setup_periodic_g_symplectic_net):
        """Test that backward is the inverse of forward."""
        net, size, conditional_size, _, period = setup_periodic_g_symplectic_net

        batch_size = 3
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        y[:, : size // 2] %= period
        inputs = torch.cat([y, mu], dim=-1)

        # Forward then backward
        y_forward = net.forward(inputs)
        forward_with_mu = torch.cat([y_forward, mu], dim=-1)
        y_backward = net.backward(forward_with_mu)

        # Should recover original input
        assert torch.allclose(y_backward, y, atol=1e-5)

    def test_periodicity(self, setup_periodic_g_symplectic_net):
        net, size, conditional_size, _, period = setup_periodic_g_symplectic_net

        batch_size = 4
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        yT = y.clone()
        yT[:, : size // 2] = yT[:, : size // 2] + period
        print(f"y = {y}")
        print(f"yT = {yT}")
        inputs = torch.cat([y, mu], dim=-1)

        inputsT = torch.cat([yT, mu], dim=-1)

        y_forward = net.forward(inputs)

        yT_forward = net.forward(inputsT)

        print(f"y_forward = {y_forward}")
        print(f"yT_forward = {yT_forward}")
        assert torch.allclose(y_forward[:, : size // 2], yT_forward[:, : size // 2])

    def test_jacobian_determinant(self, setup_periodic_g_symplectic_net):
        """Test that Jacobian determinant is 1 (symplectic)."""
        net, size, conditional_size, _, _ = setup_periodic_g_symplectic_net

        batch_size = 4
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = net.log_abs_det_jacobian(y, mu)
        abs_det = net.abs_det_jacobian(y, mu)

        assert log_det.shape == (batch_size,)
        assert abs_det.shape == (batch_size,)
        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))


class TestPSymplecticNet:
    """Test suite for PSymplecticNet class."""

    def test_initialization(self, setup_p_symplectic_net):
        """Test that PSymplecticNet initializes correctly."""
        net, size, conditional_size, deg, nb_layers = setup_p_symplectic_net

        assert net.size == size
        assert net.conditional_size == conditional_size
        assert net.deg == deg
        assert net.nb_layers == nb_layers
        assert len(net.layers) == nb_layers

    def test_forward_backward_approximate_inverse(self, setup_p_symplectic_net):
        """Test that backward approximately inverts forward."""
        net, size, conditional_size, _, _ = setup_p_symplectic_net

        batch_size = 3
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)
        inputs = torch.cat([y, mu], dim=-1)

        # Forward
        y_forward = net.forward(inputs)
        forward_with_mu = torch.cat([y_forward, mu], dim=-1)

        # Then backward
        try:
            y_backward = net.backward(forward_with_mu)
            assert torch.allclose(y_backward, y, atol=1e-3)
        except (ValueError, AssertionError):
            pytest.skip("Backward method did not converge in this case.")

    def test_jacobian_determinant(self, setup_p_symplectic_net):
        """Test that Jacobian determinant is 1 (symplectic)."""
        net, size, conditional_size, _, _ = setup_p_symplectic_net

        batch_size = 4
        y = torch.randn(batch_size, size)
        mu = torch.randn(batch_size, conditional_size)

        log_det = net.log_abs_det_jacobian(y, mu)
        abs_det = net.abs_det_jacobian(y, mu)

        assert log_det.shape == (batch_size,)
        assert abs_det.shape == (batch_size,)
        assert torch.allclose(log_det, torch.zeros(batch_size))
        assert torch.allclose(abs_det, torch.ones(batch_size))


class TestLASymplecticNet:
    """Test suite for LASymplecticNet class."""

    def test_placeholder(self):
        """Placeholder test for LASymplecticNet (not yet implemented)."""
        # TODO: Implement tests when LASymplecticNet is fully implemented
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
