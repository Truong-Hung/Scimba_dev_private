import os
import warnings

import pytest
import torch

from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.optimizers.scimba_optimizers import (
    ScimbaAdam,
    ScimbaLBFGS,
    ScimbaMomentum,
)


class SimpleNN(torch.nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = torch.nn.Linear(10, 1)

    def forward(self, x):
        return self.fc1(x)


def nested_dictionary_equals(dict1, dict2):
    if not isinstance(dict1, dict) or not isinstance(dict2, dict):
        return False

    if dict1.keys() != dict2.keys():
        return False

    for key in dict1:
        if isinstance(dict1[key], dict) and isinstance(dict2[key], dict):
            if not nested_dictionary_equals(dict1[key], dict2[key]):
                return False
        elif isinstance(dict1[key], list) and isinstance(dict2[key], list):
            if len(dict1[key]) != len(dict2[key]):
                return False
            for item1, item2 in zip(dict1[key], dict2[key]):
                if isinstance(item1, dict) and isinstance(item2, dict):
                    if not nested_dictionary_equals(item1, item2):
                        return False
                elif isinstance(item1, torch.Tensor) and isinstance(
                    item2, torch.Tensor
                ):
                    if not torch.equal(item1, item2):
                        return False
                else:
                    if item1 != item2:
                        return False
        elif isinstance(dict1[key], torch.Tensor) and isinstance(
            dict2[key], torch.Tensor
        ):
            if not torch.equal(dict1[key], dict2[key]):
                return False
        else:
            if dict1[key] != dict2[key]:
                return False

    return True


# Fixture to create a simple neural network
@pytest.fixture
def simple_nn():
    return SimpleNN()


# Fixture to create input and target tensors
@pytest.fixture
def input_target_tensors():
    input_tensor = torch.randn(200, 10)
    target_tensor = torch.sum(input_tensor, dim=1)[:, None]
    return input_tensor, target_tensor


# define the closure
def get_closure(optimizers, nn, loss_func, input_tensor, target_tensor):
    def closure():
        optimizers.zero_grad()
        output_tensor = nn(input_tensor)
        loss = loss_func(output_tensor, target_tensor)
        loss.backward(retain_graph=True)
        return loss.item()

    return closure


# Test for OptimizerData initialization
def test_optimizer_data_initialization():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
        opt_2 = {
            "name": "lbfgs",
            "switch_at_epoch_ratio": 0.7,
            "switch_at_plateau": [500, 20],
            "switch_at_plateau_ratio": 3.0,
        }
        optimizers = OptimizerData(opt_1, opt_2)
        assert len(optimizers.optimizers) == 2
        assert optimizers.optimizers[0]["name"] == "adam"
        assert optimizers.optimizers[1]["name"] == "lbfgs"

        optimizers = OptimizerData()
        assert optimizers.optimizers[0]["name"] == "adam"
        assert optimizers.optimizers[1]["name"] == "lbfgs"

    with pytest.warns(UserWarning):
        opt_2 = {
            "name": "lbfgs",
            "switch_at_epoch_ratio_TEST": 0.7,
            "switch_at_plateau": [500, 20],
            "switch_at_plateau_ratio": 3.0,
        }
        optimizers = OptimizerData(opt_1, opt_2)


# Test for error management in OptimizerData
def test_optimizer_data_error_management():
    with pytest.raises(KeyError):
        opt = {"name": "adam", "class": ScimbaAdam}
        OptimizerData(opt)

    with pytest.raises(KeyError):
        opt = {"optimizer_args": "not_a_dict"}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "unknown"}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"class": SimpleNN}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "adam", "optimizer_args": "not_a_dict"}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "adam", "scheduler": SimpleNN}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "adam", "scheduler_args": "not_a_dict"}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "adam", "switch_at_epoch": "not_a_bool_or_int"}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "adam", "switch_at_epoch_ratio": "not_a_bool_or_float"}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "adam", "switch_at_plateau": "not_a_bool_or_tuple"}
        OptimizerData(opt)

    with pytest.raises(ValueError):
        opt = {"name": "adam", "switch_at_plateau_ratio": "not_a_float"}
        OptimizerData(opt)


# Test for OptimizerData step method
def test_optimizer_data_step(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": 0.7,
        "switch_at_plateau": [500, 20],
        "switch_at_plateau_ratio": 3.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    closure = get_closure(optimizers, simple_nn, loss_func, input_tensor, target_tensor)

    initial_loss = closure()
    optimizers.step(closure)
    final_loss = closure()
    assert final_loss < initial_loss


def test_optimizer_data_activate_first(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": 0.7,
        "switch_at_plateau": [500, 20],
        "switch_at_plateau_ratio": 3.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)

    assert optimizers.next_optimizer == 0
    assert len(optimizers.activated_optimizer) == 0

    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert isinstance(optimizers.activated_optimizer[0], ScimbaAdam)

    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert isinstance(optimizers.activated_optimizer[0], ScimbaAdam)

    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": 0.7,
        "switch_at_plateau": [500, 20],
        "switch_at_plateau_ratio": 3.0,
    }
    opt_3 = {
        "name": "adam",
        "optimizer_args": {"lrTEST": 1e-3, "betasTEST": (0.9, 0.999)},
    }  # wrong list of arguments

    optimizers2 = OptimizerData(opt_3)
    with pytest.raises(TypeError):
        optimizers2.activate_first_optimizer(list(simple_nn.parameters()))

    optimizers3 = OptimizerData(opt_1, opt_3)
    with pytest.raises(TypeError):
        optimizers3.activate_first_optimizer(list(simple_nn.parameters()))

    optimizers4 = OptimizerData(opt_1, opt_2, opt_3)
    optimizers4.next_optimizer == 1
    with pytest.raises(TypeError):
        optimizers4.activate_first_optimizer(list(simple_nn.parameters()))

    opt_1 = {
        "name": "adam",
        "scheduler": torch.optim.lr_scheduler.StepLR,
        "scheduler_args": {"gamma": 0.95},
    }
    optimizers = OptimizerData(opt_1)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert isinstance(optimizers.activated_optimizer[0], ScimbaAdam)
    assert isinstance(
        optimizers.activated_optimizer[0].scheduler[0], torch.optim.lr_scheduler.StepLR
    )


def test_optimizer_data_activate_next(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
    optimizers = OptimizerData(opt_1)
    optimizers.activate_next_optimizer(list(simple_nn.parameters()))
    with pytest.warns(RuntimeWarning):
        optimizers.activate_next_optimizer(list(simple_nn.parameters()))
    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaAdam

    opt_2 = {"class": ScimbaMomentum}

    optimizers = OptimizerData(opt_2)
    optimizers.activate_next_optimizer(list(simple_nn.parameters()))
    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaMomentum

    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": 0.7,
        "switch_at_plateau": [500, 20],
        "switch_at_plateau_ratio": 3.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)

    assert optimizers.next_optimizer == 0
    assert len(optimizers.activated_optimizer) == 0

    optimizers.activate_next_optimizer(list(simple_nn.parameters()))

    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaAdam

    optimizers.activate_next_optimizer(list(simple_nn.parameters()))

    assert optimizers.next_optimizer == 2
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaLBFGS

    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 5000, 10000)

    assert optimizers.next_optimizer == 2
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaLBFGS


def test_optimizer_data_test_activate_next(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
    optimizers = OptimizerData(opt_1)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 5000, 10000)

    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaAdam

    opt_2 = {"name": "lbfgs"}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 5000, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch": False}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 5000, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch": True}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 4999, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch": True}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert optimizers.test_activate_next_optimizer([], 0.499, 1.0, 5000, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch": 100}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert optimizers.test_activate_next_optimizer([], 0.499, 1.0, 100, 10000)

    opt_2 = {"name": "lbfgs"}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert optimizers.test_activate_next_optimizer([], 0.499, 1.0, 7001, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch_ratio": False}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 7001, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch_ratio": True}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 7000, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch_ratio": True}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert optimizers.test_activate_next_optimizer([], 0.499, 1.0, 7001, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch_ratio": 0.5}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer([], 0.499, 1.0, 5000, 10000)

    opt_2 = {"name": "lbfgs", "switch_at_epoch_ratio": 0.5}
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert optimizers.test_activate_next_optimizer([], 0.499, 1.0, 5001, 10000)

    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": False,
        "switch_at_plateau": [2, 2],
        "switch_at_plateau_ratio": 100.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer(
        [2.0, 0.5, 0.499, 0.498, 0.499, 0.7, 0.7], 0.7, 2.0, 5001, 10000
    )

    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": False,
        "switch_at_plateau": False,
        "switch_at_plateau_ratio": 2.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert not optimizers.test_activate_next_optimizer(
        [2.0, 0.5, 0.499, 0.498, 0.499, 0.7, 0.7], 0.7, 2.0, 5001, 10000
    )

    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": False,
        "switch_at_plateau": [2, 2],
        "switch_at_plateau_ratio": 2.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))
    assert optimizers.test_activate_next_optimizer(
        [2.0, 0.5, 0.499, 0.498, 0.499, 0.7, 0.7], 0.7, 2.0, 5001, 10000
    )


def test_optimizer_data_test_and_activate_next(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}

    opt_2 = {"name": "lbfgs", "switch_at_epoch": True}
    optimizers = OptimizerData(opt_1, opt_2)

    assert optimizers.next_optimizer == 0
    assert len(optimizers.activated_optimizer) == 0

    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaAdam

    optimizers.test_and_activate_next_optimizer(
        list(simple_nn.parameters()), [], 0.499, 1.0, 4999, 10000
    )

    assert optimizers.next_optimizer == 1
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaAdam

    optimizers.test_and_activate_next_optimizer(
        list(simple_nn.parameters()), [], 0.499, 1.0, 5000, 10000
    )

    assert optimizers.next_optimizer == 2
    assert len(optimizers.activated_optimizer) == 1
    assert optimizers.activated_optimizer[0].__class__ == ScimbaLBFGS


# Test for OptimizerData loading and saving
def test_optimizer_data_get_opt_gradients(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": 0.7,
        "switch_at_plateau": [500, 20],
        "switch_at_plateau_ratio": 3.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    closure = get_closure(optimizers, simple_nn, loss_func, input_tensor, target_tensor)

    optimizers.step(closure)

    grads = torch.tensor([])
    for p in optimizers.activated_optimizer[0].param_groups[0]["params"]:
        if p.grad is not None:
            grads = torch.cat((grads, p.grad.flatten()[:, None]), 0)

    grads_2 = optimizers.get_opt_gradients()

    assert torch.all(grads == grads_2)


# Test for OptimizerData loading and saving
def test_optimizer_data_load_save(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    opt_1 = {"name": "adam", "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)}}
    opt_2 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": 0.7,
        "switch_at_plateau": [500, 20],
        "switch_at_plateau_ratio": 3.0,
    }
    optimizers = OptimizerData(opt_1, opt_2)
    optimizers.activate_first_optimizer(list(simple_nn.parameters()))

    closure = get_closure(optimizers, simple_nn, loss_func, input_tensor, target_tensor)

    optimizers.step(closure)
    optimizers.update_best_optimizer()
    checkpoint = optimizers.dict_for_save()

    # Save the checkpoint to a file
    checkpoint_path = "optimizer_checkpoint.pth"
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint from the file
    loaded_checkpoint = torch.load(checkpoint_path, weights_only=True)

    # Create a new OptimizerData instance and load the checkpoint
    new_optimizers = OptimizerData(opt_1, opt_2)
    new_optimizers.load_from_dict(list(simple_nn.parameters()), loaded_checkpoint)

    # Check that the loaded optimizer is equal to the saved one
    assert nested_dictionary_equals(
        new_optimizers.activated_optimizer[0].state_dict(),
        optimizers.activated_optimizer[0].state_dict(),
    )
    assert nested_dictionary_equals(
        new_optimizers.activated_optimizer[0].scheduler[0].state_dict(),
        optimizers.activated_optimizer[0].scheduler[0].state_dict(),
    )
    assert new_optimizers.next_optimizer == optimizers.next_optimizer

    # Clean up the checkpoint file
    os.remove(checkpoint_path)

    # Test the case where the second optimizer is active
    optimizers.activate_next_optimizer(list(simple_nn.parameters()))
    optimizers.update_best_optimizer()
    checkpoint = optimizers.dict_for_save()

    # Save the checkpoint to a file
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint from the file
    loaded_checkpoint = torch.load(checkpoint_path, weights_only=True)

    # Create a new OptimizerData instance and load the checkpoint
    new_optimizers = OptimizerData(opt_1, opt_2)
    new_optimizers.load_from_dict(list(simple_nn.parameters()), loaded_checkpoint)

    # Check that the loaded optimizer is equal to the saved one
    assert nested_dictionary_equals(
        new_optimizers.activated_optimizer[0].state_dict(),
        optimizers.activated_optimizer[0].state_dict(),
    )
    assert new_optimizers.next_optimizer == optimizers.next_optimizer

    # Clean up the checkpoint file
    os.remove(checkpoint_path)


def test_optimizer_data_str():
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 1e-3, "betas": (0.9, 0.999)},
    }

    opt_2 = {"class": ScimbaMomentum, "switch_at_epoch": 500}

    opt_3 = {
        "name": "lbfgs",
        "switch_at_epoch_ratio": 0.7,
        "switch_at_plateau": [500, 20],
        "switch_at_plateau_ratio": 3.0,
    }

    optimizers = OptimizerData(opt_1, opt_2, opt_3)

    assert optimizers.__str__() == "optimizers: [adam, ScimbaMomentum, lbfgs, ]"
