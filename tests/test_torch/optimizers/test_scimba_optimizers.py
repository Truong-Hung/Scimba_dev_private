import copy

import pytest
import torch

from scimba_torch.optimizers.scimba_optimizers import (
    ScimbaAdam,
    ScimbaLBFGS,
    ScimbaMomentum,
    ScimbaSGD,
    ScimbaSSBFGS,
    ScimbaSSBroyden,
)
from scimba_torch.optimizers.ssbroyden import SSBroyden


# Fixture to create a simple neural network
@pytest.fixture
def simple_nn():
    class SimpleNN(torch.nn.Module):
        def __init__(self):
            super(SimpleNN, self).__init__()
            self.fc1 = torch.nn.Linear(10, 1)

        def forward(self, x):
            return self.fc1(x)

    return SimpleNN()


# Fixture to create input and target tensors
@pytest.fixture
def input_target_tensors():
    input_tensor = torch.randn(200, 10)
    target_tensor = torch.sum(input_tensor, dim=1)[:, None]
    return input_tensor, target_tensor


def get_closure_function(input_tensor, target_tensor, network, loss_func, optimizer):
    def closure():
        optimizer.zero_grad()
        output_tensor = network(input_tensor)
        loss = loss_func(output_tensor, target_tensor)
        loss.backward(retain_graph=True)
        return loss.item()

    return closure


# Test for ScimbaAdam
def test_scimba_adam_initialization(simple_nn):
    optimizer = ScimbaAdam(simple_nn.parameters())
    assert optimizer.scheduler_exists
    assert len(optimizer.scheduler) == 1
    assert isinstance(optimizer.scheduler[0], torch.optim.lr_scheduler.StepLR)


def test_scimba_adam_initialization_error(simple_nn):
    class DummyScheduler:
        pass

    with pytest.raises(ValueError):
        ScimbaAdam(simple_nn.parameters(), scheduler=DummyScheduler)


def test_scimba_adam_step(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaAdam(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    initial_loss = closure()
    optimizer.optimizer_step(closure)
    final_loss = closure()
    assert final_loss < initial_loss


def test_scimba_adam_scheduler(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaAdam(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    optimizer.optimizer_step(closure)
    lr_before = optimizer.param_groups[0]["lr"]

    epochs = 100
    for epoch in range(epochs):
        optimizer.optimizer_step(closure)

    lr_after = optimizer.param_groups[0]["lr"]

    assert lr_before != lr_after


def test_scimba_adam_update_best_optimizer(simple_nn):
    optimizer = ScimbaAdam(simple_nn.parameters())
    initial_state = optimizer.state_dict()
    optimizer.update_best_optimizer()
    best_state = optimizer.best_optimizer
    assert best_state == initial_state


def test_scimba_adam_dict_for_save(simple_nn):
    optimizer = ScimbaAdam(simple_nn.parameters())
    save_dict = optimizer.dict_for_save()
    assert "optimizer_state_dict" in save_dict
    assert "scheduler_state_dict" in save_dict


def test_scimba_adam_load(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaAdam(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )
    for i in range(10):
        optimizer.optimizer_step(closure)
    optimizer.update_best_optimizer()

    current_state1 = optimizer.best_optimizer
    current_state1_sched = optimizer.best_scheduler[0]
    save_dict = optimizer.dict_for_save()

    optimizer2 = ScimbaAdam(simple_nn.parameters())
    optimizer2.load(save_dict)
    current_state2 = optimizer2.state_dict()
    current_state2_sched = optimizer2.scheduler[0].state_dict()

    assert (
        current_state2 == current_state1
        and current_state2_sched == current_state1_sched
    )

    save_dict.pop("optimizer_state_dict", None)
    optimizer3 = ScimbaAdam(simple_nn.parameters())
    current_state3 = copy.deepcopy(optimizer3.state_dict())
    current_state3_sched = copy.deepcopy(optimizer3.scheduler[0].state_dict())
    optimizer3.load(save_dict)
    current_state4 = optimizer3.state_dict()
    current_state4_sched = optimizer3.scheduler[0].state_dict()
    assert (
        current_state3 == current_state4
        and current_state3_sched == current_state4_sched
    )


# Test for ScimbaLBFGS
def test_scimba_lbfgs_initialization(simple_nn):
    optimizer = ScimbaLBFGS(simple_nn.parameters())
    assert not optimizer.scheduler_exists
    assert len(optimizer.scheduler) == 0


def test_scimba_lbfgs_step(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaLBFGS(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    initial_loss = closure()
    optimizer.optimizer_step(closure)
    final_loss = closure()
    assert final_loss < initial_loss


def test_scimba_lbfgs_update_best_optimizer(simple_nn):
    optimizer = ScimbaLBFGS(simple_nn.parameters())
    initial_state = optimizer.state_dict()
    optimizer.update_best_optimizer()
    best_state = optimizer.best_optimizer
    assert best_state == initial_state


def test_scimba_lbfgs_dict_for_save(simple_nn):
    optimizer = ScimbaLBFGS(simple_nn.parameters())
    save_dict = optimizer.dict_for_save()
    assert "optimizer_state_dict" in save_dict
    assert "scheduler_state_dict" not in save_dict


def test_scimba_lbfgs_load(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaLBFGS(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )
    for i in range(10):
        optimizer.optimizer_step(closure)
    optimizer.update_best_optimizer()

    current_state1 = optimizer.best_optimizer
    save_dict = optimizer.dict_for_save()

    optimizer2 = ScimbaLBFGS(simple_nn.parameters())
    optimizer2.load(save_dict)
    current_state2 = optimizer2.state_dict()

    assert current_state2 == current_state1

    save_dict.pop("optimizer_state_dict", None)
    optimizer3 = ScimbaLBFGS(simple_nn.parameters())
    current_state3 = copy.deepcopy(optimizer3.state_dict())
    optimizer3.load(save_dict)
    current_state4 = optimizer3.state_dict()
    assert current_state3 == current_state4


# Test for ScimbaSGD
def test_scimba_SGD_initialization(simple_nn):
    optimizer = ScimbaSGD(simple_nn.parameters())
    assert optimizer.scheduler_exists
    assert len(optimizer.scheduler) == 1
    assert isinstance(optimizer.scheduler[0], torch.optim.lr_scheduler.StepLR)


def test_scimba_SGD_step(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaSGD(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    initial_loss = closure()
    optimizer.optimizer_step(closure)
    final_loss = closure()
    assert final_loss < initial_loss


# Test for ScimbaSSBFGS
def eq_dict(d1: dict, d2: dict):
    res = True
    res = res and all(key in d2 for key in d1)
    res = res and all(key in d1 for key in d2)
    for key in d1:
        res = res and (type(d1[key]) is type(d2[key]))
        if isinstance(d1[key], torch.Tensor):
            res = res and torch.all(d1[key] == d2[key])
        elif isinstance(d1[key], dict):
            res = res and eq_dict(d1[key], d2[key])
        else:
            res = res and (d1[key] == d2[key])

    return res


def test_scimba_ssbfgs_initialization(simple_nn):
    optimizer = ScimbaSSBFGS(simple_nn.parameters())
    assert isinstance(optimizer, SSBroyden)
    group = optimizer.param_groups[0]
    assert float(group["lr"]) == 1.0
    assert group["tolerance_grad"] == 1e-10
    assert group["method"] == "ssbfgs"
    assert not optimizer.scheduler_exists
    assert len(optimizer.scheduler) == 0


def test_scimba_ssbfgs_step(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaSSBFGS(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    initial_loss = closure()
    optimizer.optimizer_step(closure)
    final_loss = closure()
    assert final_loss < initial_loss


def test_scimba_ssbfgs_update_best_optimizer(simple_nn):
    optimizer = ScimbaSSBFGS(simple_nn.parameters())
    initial_state = optimizer.state_dict()
    optimizer.update_best_optimizer()
    best_state = optimizer.best_optimizer
    assert eq_dict(initial_state, best_state)


def test_scimba_ssbfgs_dict_for_save(simple_nn):
    optimizer = ScimbaSSBFGS(simple_nn.parameters())
    save_dict = optimizer.dict_for_save()
    assert "optimizer_state_dict" in save_dict
    assert "scheduler_state_dict" not in save_dict


def test_scimba_ssbfgs_load(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaSSBFGS(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )
    for i in range(10):
        optimizer.optimizer_step(closure)
    optimizer.update_best_optimizer()

    current_state1 = optimizer.best_optimizer
    save_dict = optimizer.dict_for_save()

    optimizer2 = ScimbaSSBFGS(simple_nn.parameters())
    optimizer2.load(save_dict)
    current_state2 = optimizer2.state_dict()

    assert eq_dict(current_state2, current_state1)

    save_dict.pop("optimizer_state_dict", None)
    optimizer3 = ScimbaSSBFGS(simple_nn.parameters())
    current_state3 = copy.deepcopy(optimizer3.state_dict())
    optimizer3.load(save_dict)
    current_state4 = optimizer3.state_dict()
    assert eq_dict(current_state3, current_state4)


# test for SSBroyden
def test_scimba_ssbroyden_initialization(simple_nn):
    optimizer = ScimbaSSBroyden(simple_nn.parameters())
    assert isinstance(optimizer, SSBroyden)
    group = optimizer.param_groups[0]
    assert float(group["lr"]) == 1.0
    assert group["tolerance_grad"] == 1e-10
    assert group["method"] == "ssbroyden"
    assert not optimizer.scheduler_exists
    assert len(optimizer.scheduler) == 0


def test_scimba_ssbroyden_step(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaSSBroyden(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    initial_loss = closure()
    optimizer.optimizer_step(closure)
    final_loss = closure()
    assert final_loss < initial_loss


def test_scimba_ssbroyden_update_best_optimizer(simple_nn):
    optimizer = ScimbaSSBroyden(simple_nn.parameters())
    initial_state = optimizer.state_dict()
    optimizer.update_best_optimizer()
    best_state = optimizer.best_optimizer
    assert eq_dict(initial_state, best_state)


def test_scimba_ssbroyden_dict_for_save(simple_nn):
    optimizer = ScimbaSSBroyden(simple_nn.parameters())
    save_dict = optimizer.dict_for_save()
    assert "optimizer_state_dict" in save_dict
    assert "scheduler_state_dict" not in save_dict


def test_scimba_ssbroyden_load(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaSSBroyden(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )
    for i in range(10):
        optimizer.optimizer_step(closure)
    optimizer.update_best_optimizer()

    current_state1 = optimizer.best_optimizer
    save_dict = optimizer.dict_for_save()

    # print("current_state1: ", current_state1)
    # print("loss: ", loss)
    # loss = closure()
    # print("loss: ", loss)

    optimizer2 = ScimbaSSBroyden(simple_nn.parameters())
    optimizer2.load(save_dict)
    current_state2 = optimizer2.state_dict()

    # print("current_state2: ", current_state2)

    assert eq_dict(current_state2, current_state1)

    save_dict.pop("optimizer_state_dict", None)
    optimizer3 = ScimbaSSBroyden(simple_nn.parameters())
    current_state3 = copy.deepcopy(optimizer3.state_dict())
    optimizer3.load(save_dict)
    current_state4 = optimizer3.state_dict()
    assert eq_dict(current_state3, current_state4)


# Test for ScimbaMomentum
def test_scimba_Momentum_initialization(simple_nn):
    optimizer = ScimbaMomentum(simple_nn.parameters())
    assert optimizer.scheduler_exists
    assert len(optimizer.scheduler) == 1
    assert isinstance(optimizer.scheduler[0], torch.optim.lr_scheduler.StepLR)


def test_scimba_Momentum_step(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaMomentum(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    initial_loss = closure()
    optimizer.optimizer_step(closure)
    final_loss = closure()
    assert final_loss < initial_loss


def test_scimba_Momentum_scheduler(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = ScimbaMomentum(simple_nn.parameters())

    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    optimizer.optimizer_step(closure)
    lr_before = optimizer.param_groups[0]["lr"]

    epochs = 100
    for epoch in range(epochs):
        optimizer.optimizer_step(closure)

    lr_after = optimizer.param_groups[0]["lr"]

    assert lr_before != lr_after
