import pytest
import torch

from scimba_torch.optimizers.losses import DataLoss, MassLoss
from scimba_torch.utils.scimba_tensors import LabelTensor

InputTarget = [
    ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]),
    ([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 5.0]]),
]


def test_mass_loss_initialization():
    loss_fn = MassLoss(reduction="mean")
    assert loss_fn.reduction == "mean"

    loss_fn = MassLoss(reduction="sum")
    assert loss_fn.reduction == "sum"


@pytest.mark.parametrize("InputTarget", InputTarget)
def test_mass_loss_forward_mean(InputTarget):
    loss_fn = MassLoss(reduction="mean")
    i, t = InputTarget
    input = torch.tensor(i, requires_grad=True)
    target = torch.tensor(t)
    loss = loss_fn.forward(input, target)
    expected_loss = torch.mean(input - target)
    assert torch.allclose(loss, expected_loss)


@pytest.mark.parametrize("InputTarget", InputTarget)
def test_mass_loss_forward_sum(InputTarget):
    loss_fn = MassLoss(reduction="sum")
    i, t = InputTarget
    input = torch.tensor(i, requires_grad=True)
    target = torch.tensor(t)
    loss = loss_fn.forward(input, target)
    expected_loss = torch.sum(input - target)
    assert torch.allclose(loss, expected_loss)


def test_data_loss():
    args = (torch.rand((11, 2)), torch.rand((11, 3)))
    vals = torch.rand((11, 3))
    dl = DataLoss(args, vals, torch.nn.MSELoss())

    assert isinstance(dl.args, list) and all(
        isinstance(arg, LabelTensor) for arg in dl.args
    )
    assert all(torch.equal(arg, dlarg.x) for arg, dlarg in zip(args, dl.args))

    assert dl.vals is vals

    dl = DataLoss(args, vals)
    assert isinstance(dl.loss_function, torch.nn.MSELoss)
