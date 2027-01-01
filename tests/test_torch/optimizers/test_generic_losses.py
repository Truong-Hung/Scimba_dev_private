import pytest
import torch
import torch.nn as nn

from scimba_torch.optimizers.losses import GenericLoss, GenericLosses
from scimba_torch.optimizers.optimizers_data import OptimizerData


# Define the custom loss function
def mloss(a, b):
    return torch.sum(torch.abs(b - a))


@pytest.fixture
def generic_losses():
    losses = [
        ("mse", nn.MSELoss(), 1.0),
        ("mae", nn.L1Loss(), 0.5),
        ("custom", mloss, 0.7),  # Add the custom loss function
    ]
    return GenericLosses(losses)


@pytest.fixture
def generic_losses_annealing():
    losses = [
        ("mse", nn.MSELoss(), 1.0),
        ("mae", nn.L1Loss(), 0.5),
        ("custom", mloss, 0.7),  # Add the custom loss function
    ]
    return GenericLosses(losses, adaptive_weights="annealing")


@pytest.fixture
def generic_losses_notannealing():
    losses = [
        ("mse", nn.MSELoss(), 1.0),
        ("mae", nn.L1Loss(), 0.5),
        ("custom", mloss, 0.7),  # Add the custom loss function
    ]
    return GenericLosses(losses, adaptive_weights="notannealing")


@pytest.fixture
def mse_loss():
    return GenericLoss(nn.MSELoss(), 1.0)


@pytest.fixture
def mae_loss():
    return GenericLoss(nn.L1Loss(), 0.5)


@pytest.fixture
def custom_loss():
    return GenericLoss(mloss, 0.7)


class SimpleNN(torch.nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = torch.nn.Linear(10, 10)
        self.fc2 = torch.nn.Linear(10, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


@pytest.fixture
def simple_network():
    return SimpleNN()


@pytest.fixture
def optimizer_data():
    return OptimizerData()


@pytest.fixture
def optimizer_data_annealing(simple_network):
    optimizer = OptimizerData()
    optimizer.activate_first_optimizer(list(simple_network.parameters()))
    return optimizer


def test_empty_initialization():
    generic_losses = GenericLosses()
    assert "residual" in generic_losses.losses_dict
    assert isinstance(generic_losses.losses_dict["residual"], GenericLoss)
    assert generic_losses.losses_dict["residual"].coeff == 1.0
    assert isinstance(generic_losses.losses_dict["residual"].func, torch.nn.MSELoss)


def test_error_initialization():
    with pytest.raises(ValueError):
        GenericLosses([])

    with pytest.raises(TypeError):
        GenericLosses([("residual")])


def test_initialization(generic_losses):
    assert isinstance(generic_losses.losses_dict, dict)
    assert len(generic_losses.losses_dict) == 3
    assert all(
        name in generic_losses.losses_dict for name in generic_losses.losses_names
    )

    assert "mse" in generic_losses.losses_dict
    assert "mae" in generic_losses.losses_dict
    assert "custom" in generic_losses.losses_dict
    assert isinstance(generic_losses.losses_dict["mse"], GenericLoss)
    assert isinstance(generic_losses.losses_dict["mae"], GenericLoss)
    assert isinstance(generic_losses.losses_dict["custom"], GenericLoss)
    assert generic_losses.principal_weights == "mse"
    assert generic_losses.epochs_adapt == 10
    assert generic_losses.alpha_lr_annealing == 0.9

    # test ordering of generic_losses.losses_names:
    assert isinstance(generic_losses.losses_names, list)
    assert len(generic_losses.losses_names) == len(generic_losses.losses_dict)
    assert generic_losses.losses_names[0] == "mse"
    assert generic_losses.losses_names[1] == "mae"
    assert generic_losses.losses_names[2] == "custom"

    GL = GenericLosses([("mse", nn.MSELoss(), 1)])
    assert isinstance(GL.losses_dict["mse"].coeff, float)
    assert GL.losses_dict["mse"].coeff == 1


def test_get_full_loss(generic_losses):
    assert torch.isinf(generic_losses.get_full_loss()).item()


def test_get_loss(generic_losses):
    assert torch.isinf(generic_losses.get_loss("mse")).item()
    assert torch.isinf(generic_losses.get_loss("mae")).item()
    assert torch.isinf(generic_losses.get_loss("custom")).item()


def test_get_loss_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.get_loss("non_existent_loss")


def test_get_history(generic_losses):
    assert generic_losses.get_history("mse") == []
    assert generic_losses.get_history("mae") == []
    assert generic_losses.get_history("custom") == []


def test_get_history_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.get_history("non_existent_loss")


def test_get_coeff(generic_losses):
    assert generic_losses.get_coeff("mse") == 1.0
    assert generic_losses.get_coeff("mae") == 0.5
    assert generic_losses.get_coeff("custom") == 0.7


def test_get_coeff_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.get_coeff("non_existent_loss")


def test_get_coeff_history(generic_losses):
    assert generic_losses.get_coeff_history("mse") == [1.0]
    assert generic_losses.get_coeff_history("mae") == [0.5]
    assert generic_losses.get_coeff_history("custom") == [0.7]


def test_get_coeff_history_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.get_coeff_history("non_existent_loss")


def test_init_losses(generic_losses):
    generic_losses.init_losses()
    assert torch.isinf(generic_losses.get_loss("mse")).item()
    assert torch.isinf(generic_losses.get_loss("mae")).item()
    assert torch.isinf(generic_losses.get_loss("custom")).item()
    assert torch.isinf(generic_losses.get_full_loss()).item()


def test_init_loss(generic_losses):
    generic_losses.init_loss("mse")
    assert torch.isinf(generic_losses.get_loss("mse")).item()


def test_init_loss_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.init_loss("non_existent_loss")


def test_update_loss(generic_losses):
    generic_losses.update_loss("mse", torch.tensor(0.5))
    assert generic_losses.get_loss("mse").item() == 0.5
    assert generic_losses.losses_dict["mse"].weighted_loss.item() == pytest.approx(0.5)


def test_update_loss_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.update_loss("non_existent_loss", torch.tensor(0.5))


def test_update_histories(generic_losses):
    generic_losses.update_loss("mse", torch.tensor(0.5))
    generic_losses.update_loss("mae", torch.tensor(0.3))
    generic_losses.update_loss("custom", torch.tensor(0.2))
    generic_losses.update_histories()
    assert generic_losses.get_history("mse") == pytest.approx([0.5])
    assert generic_losses.get_history("mae") == pytest.approx([0.3])
    assert generic_losses.get_history("custom") == pytest.approx([0.2])
    assert generic_losses.loss_history == pytest.approx([float("inf")])


def test_update_coeff(generic_losses):
    generic_losses.update_coeff("mse", 2.0)
    assert generic_losses.get_coeff("mse") == 2.0
    assert generic_losses.get_coeff_history("mse") == [1.0, 2.0]


def test_update_coeff_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.update_coeff("non_existent_loss", 2.0)


def test_call(generic_losses):
    input = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([1.0, 2.0, 3.0])
    loss_value = generic_losses("mse", input, target)
    assert loss_value.item() == 0.0


def test_call_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses("non_existent_loss", torch.tensor([1.0]), torch.tensor([1.0]))


def test_call_and_update(generic_losses):
    input = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([1.0, 2.0, 3.0])
    loss_value = generic_losses.call_and_update("mse", input, target)
    assert loss_value.item() == 0.0
    assert generic_losses.get_loss("mse").item() == 0.0


def test_call_and_update_not_found(generic_losses):
    with pytest.raises(KeyError):
        generic_losses.call_and_update(
            "non_existent_loss", torch.tensor([1.0]), torch.tensor([1.0])
        )


def test_compute_full_loss(generic_losses, mse_loss, mae_loss, custom_loss):
    optimizers = OptimizerData()  # Assuming OptimizerData is defined elsewhere
    generic_losses.update_loss("mse", torch.tensor(0.5))
    generic_losses.update_loss("mae", torch.tensor(0.3))
    generic_losses.update_loss("custom", torch.tensor(0.2))
    mse_loss.update_loss(torch.tensor(0.5))
    mae_loss.update_loss(torch.tensor(0.3))
    custom_loss.update_loss(torch.tensor(0.2))
    full_loss = generic_losses.compute_full_loss(optimizers, epoch=0)
    expected_full_loss = (
        mse_loss.get_weighted_loss()
        + mae_loss.get_weighted_loss()
        + custom_loss.get_weighted_loss()
    )
    assert torch.allclose(full_loss, expected_full_loss)


def test_compute_full_loss_without_updating(
    generic_losses, mse_loss, mae_loss, custom_loss
):
    generic_losses.update_loss("mse", torch.tensor(0.5))
    generic_losses.update_loss("mae", torch.tensor(0.3))
    generic_losses.update_loss("custom", torch.tensor(0.2))
    generic_losses.update_histories()
    mse_loss.update_loss(torch.tensor(0.5))
    mae_loss.update_loss(torch.tensor(0.3))
    custom_loss.update_loss(torch.tensor(0.2))

    msehis = generic_losses.get_history("mse").copy()
    maehis = generic_losses.get_history("mae").copy()
    customhis = generic_losses.get_history("custom").copy()
    fullhis = generic_losses.loss_history.copy()

    left = (2.0 * torch.ones((10, 10)), 3.0 * torch.ones((10, 10)))
    right = 2.0 * torch.ones((10, 10))
    with pytest.raises(ValueError):
        generic_losses.compute_full_loss_without_updating(left, right)

    right = (4.0 * torch.ones((10, 10)), 5.0 * torch.ones((10, 10)))
    with pytest.raises(ValueError):
        generic_losses.compute_full_loss_without_updating(left, right)

    left = (
        2.0 * torch.ones((10, 10)),
        3.0 * torch.ones((10, 10)),
        4.0 * torch.ones((10, 10)),
    )
    right = (
        5.0 * torch.ones((10, 10)),
        6.0 * torch.ones((10, 10)),
        7.0 * torch.ones((10, 10)),
    )
    full_loss = generic_losses.compute_full_loss_without_updating(left, right)

    expected_full_loss = (
        mse_loss.func(left[0], right[0]) * mse_loss.coeff
        + mae_loss.func(left[1], right[1]) * mae_loss.coeff
        + custom_loss.func(left[2], right[2]) * custom_loss.coeff
    )
    assert torch.allclose(full_loss, expected_full_loss)

    assert torch.equal(generic_losses.get_loss("mse"), torch.tensor(0.5))
    assert torch.equal(generic_losses.get_loss("mae"), torch.tensor(0.3))
    assert torch.equal(generic_losses.get_loss("custom"), torch.tensor(0.2))
    assert generic_losses.get_history("mse") == msehis
    assert generic_losses.get_history("mae") == maehis
    assert generic_losses.get_history("custom") == customhis
    assert generic_losses.loss_history == fullhis


def test_compute_full_loss_with_notannealing(
    generic_losses_notannealing, optimizer_data_annealing, simple_network
):
    # Create dummy input and target tensors
    input_tensor = torch.randn(5, 10)  # Batch of 5 samples, each of size 10
    target_tensor = torch.randn(5, 1)  # Target tensor with batch size 5

    # Forward pass
    output_tensor = simple_network(input_tensor)

    # Update losses
    generic_losses_notannealing.call_and_update("mse", output_tensor, target_tensor)
    generic_losses_notannealing.call_and_update("mae", output_tensor, target_tensor)
    generic_losses_notannealing.call_and_update("custom", output_tensor, target_tensor)

    # Compute full loss with notannealing: should fail
    with pytest.raises(ValueError):
        generic_losses_notannealing.compute_full_loss(
            optimizer_data_annealing, epoch=10
        )


def test_compute_full_loss_with_annealing(
    generic_losses_annealing, optimizer_data_annealing, simple_network
):
    # Create dummy input and target tensors
    input_tensor = torch.randn(5, 10)  # Batch of 5 samples, each of size 10
    target_tensor = torch.randn(5, 1)  # Target tensor with batch size 5

    # Forward pass
    output_tensor = simple_network(input_tensor)

    # Update losses
    generic_losses_annealing.call_and_update("mse", output_tensor, target_tensor)
    generic_losses_annealing.call_and_update("mae", output_tensor, target_tensor)
    generic_losses_annealing.call_and_update("custom", output_tensor, target_tensor)

    # Compute full loss with annealing
    full_loss = generic_losses_annealing.compute_full_loss(
        optimizer_data_annealing, epoch=10
    )

    # Verify that the coefficients have been updated
    assert generic_losses_annealing.get_coeff("mse") == pytest.approx(1.0)
    assert (
        generic_losses_annealing.get_coeff("mae") != 0.5
    )  # Coefficient should have been updated
    assert (
        generic_losses_annealing.get_coeff("custom") != 0.7
    )  # Coefficient should have been updated

    # Verify the full loss
    expected_full_loss = (
        generic_losses_annealing.get_loss("mse")
        * generic_losses_annealing.get_coeff("mse")
        + generic_losses_annealing.get_loss("mae")
        * generic_losses_annealing.get_coeff("mae")
        + generic_losses_annealing.get_loss("custom")
        * generic_losses_annealing.get_coeff("custom")
    )
    assert torch.allclose(full_loss, expected_full_loss)


def test_dict_for_save(generic_losses):
    # best_loss = torch.tensor(0.1)
    # saved_dict = generic_losses.dict_for_save(best_loss)
    saved_dict = generic_losses.dict_for_save()
    # assert saved_dict["loss"].item() == pytest.approx(0.1)
    assert saved_dict["loss"].item() == float("+Inf")
    assert saved_dict["loss_history"] == []
    assert saved_dict["mse_loss_history"] == []
    assert saved_dict["mae_loss_history"] == []
    assert saved_dict["custom_loss_history"] == []


def test_load_from_dict(generic_losses):
    checkpoint = {
        "loss": torch.tensor(0.1),
        "loss_history": [0.1, 0.2],
        "mse_loss_history": [0.5, 0.4],
        "mae_loss_history": [0.3, 0.2],
        "custom_loss_history": [0.2, 0.1],
    }
    generic_losses.load_from_dict(checkpoint)
    assert generic_losses.get_full_loss().item() == pytest.approx(0.1)
    assert generic_losses.loss_history == [0.1, 0.2]
    assert generic_losses.get_history("mse") == [0.5, 0.4]
    assert generic_losses.get_history("mae") == [0.3, 0.2]
    assert generic_losses.get_history("custom") == [0.2, 0.1]


def test_str():
    losses = GenericLosses()
    lstr = losses.__str__()
    tstr = "losses: [\n         residual: func: MSELoss(), coeff: 1.0\n        ]"
    assert lstr == tstr


# Add more tests as needed
