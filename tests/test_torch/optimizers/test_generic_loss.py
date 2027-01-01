import pytest
import torch
from torch import nn

from scimba_torch.optimizers.losses import GenericLoss


# A simple test loss function for demonstration
def simple_loss_function(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mean((a - b) ** 2)


@pytest.fixture
def generic_loss():
    """Fixture to create a GenericLoss instance."""
    return GenericLoss(loss_function=simple_loss_function, coeff=0.5)


@pytest.fixture
def mse_generic_loss():
    """Fixture to create a GenericLoss instance with torch.nn.MSELoss."""
    mse_loss = nn.MSELoss()
    return GenericLoss(loss_function=mse_loss, coeff=0.5)


def test_initialization(generic_loss):
    """Test the initialization of the GenericLoss class."""
    assert generic_loss.coeff == 0.5
    assert generic_loss.get_coeff_history() == [0.5]
    assert torch.isinf(generic_loss.get_loss())
    assert torch.isinf(generic_loss.get_weighted_loss())
    assert generic_loss.get_loss_history() == []


def test_update_loss(generic_loss):
    """Test updating the loss."""
    new_loss = torch.tensor(3.0)
    generic_loss.update_loss(new_loss)
    assert generic_loss.get_loss() == new_loss
    assert generic_loss.get_weighted_loss() == new_loss * generic_loss.get_coeff()


def test_update_coeff(generic_loss):
    """Test updating the coefficient."""
    generic_loss.update_coeff(1.0)
    assert generic_loss.get_coeff() == 1.0
    assert generic_loss.get_coeff_history() == [0.5, 1.0]
    assert generic_loss.get_weighted_loss() == generic_loss.get_loss() * 1.0


def test_update_history(generic_loss):
    """Test updating the loss history."""
    generic_loss.update_loss(torch.tensor(3.0))
    generic_loss.update_history()
    assert generic_loss.get_loss_history() == [3.0]
    generic_loss.update_history(loss_factor=2.0)
    assert generic_loss.get_loss_history() == [3.0, 6.0]


def test_set_history(generic_loss):
    """Test setting the loss history."""
    new_history = [1.0, 2.0, 3.0]
    generic_loss.set_history(new_history)
    assert generic_loss.get_loss_history() == new_history


def test_init_loss(generic_loss):
    """Test initializing/resetting the loss."""
    generic_loss.update_loss(torch.tensor(3.0))
    generic_loss.init_loss()
    assert torch.isinf(generic_loss.get_loss())
    assert torch.isinf(generic_loss.get_weighted_loss())


def test_call(generic_loss):
    """Test calling the loss function."""
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([1.0, 2.0, 4.0])
    result = generic_loss(a, b)
    expected = simple_loss_function(a, b)
    assert torch.allclose(result, expected)


def test_call_and_update(generic_loss):
    """Test calling the loss function and updating the loss."""
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([1.0, 2.0, 4.0])
    result = generic_loss.call_and_update(a, b)
    expected = simple_loss_function(a, b)
    assert torch.allclose(result, expected)
    assert generic_loss.get_loss() == result
    assert generic_loss.get_weighted_loss() == result * generic_loss.get_coeff()


def test_repr_and_str(generic_loss):
    """Test the string representations."""
    repr_output = repr(generic_loss)
    str_output = str(generic_loss)
    assert repr_output.startswith("GenericLoss")
    assert "simple_loss_function" in repr_output
    assert str_output.startswith("func:")


def test_mse_loss_function(mse_generic_loss):
    """Test GenericLoss with torch.nn.MSELoss."""
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([1.0, 2.0, 4.0])
    mse_loss = nn.MSELoss()(a, b)
    result = mse_generic_loss.call_and_update(a, b)
    assert torch.allclose(result, mse_loss)
    assert mse_generic_loss.get_loss() == mse_loss
    assert (
        mse_generic_loss.get_weighted_loss() == mse_loss * mse_generic_loss.get_coeff()
    )
