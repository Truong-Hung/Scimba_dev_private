import math

import pytest
import torch

from scimba_torch.optimizers.ssbroyden import (
    SSBroyden,
    _cubic_interpolate,
    _strong_wolfe,
)


def test_cubic_interpolate():
    x1 = torch.tensor(0.0)
    x2 = torch.tensor(1.0)
    f1 = torch.tensor(1.0)
    f2 = torch.tensor(0.0)
    g1 = torch.tensor(-1.0)
    g2 = torch.tensor(0.0)

    # Output is a scalar tensor
    x_new = _cubic_interpolate(x1, f1, g1, x2, f2, g2)

    assert isinstance(x_new, torch.Tensor)
    assert x_new.ndim == 0

    # symmetry
    x_new2 = _cubic_interpolate(x2, f2, g2, x1, f1, g1)

    assert x_new == x_new2

    # test values within implicit bounds
    assert 0.0 <= x_new <= 1.0

    # test values within explicit bounds

    x1 = torch.tensor(0.0)
    x2 = torch.tensor(2.0)
    f1 = torch.tensor(1.0)
    f2 = torch.tensor(0.5)
    g1 = torch.tensor(-0.5)
    g2 = torch.tensor(-0.1)

    bounds = (torch.tensor(0.8), torch.tensor(1.2))
    x_new = _cubic_interpolate(x1, f1, g1, x2, f2, g2, bounds)
    assert bounds[0] <= x_new <= bounds[1]

    # symmetry
    x_new = _cubic_interpolate(x2, f2, g2, x1, f1, g1)
    assert 0.0 <= x_new <= 2.0


# Simple quadratic objective: f(x) = 0.5 * ||x + t d||^2
def quadratic_obj(x, t, d):
    x_new = x + t * d
    f = 0.5 * x_new.dot(x_new)
    g = x_new.clone()
    return f, g


def test_strong_wolfe_basic_quadratic():
    x = torch.tensor([1.0, 2.0])
    d = -x  # steepest descent
    f = 0.5 * x.dot(x)
    g = x.clone()
    gtd = g.dot(d)
    t0 = torch.tensor(1.0)

    f_new, g_new, t, evals = _strong_wolfe(quadratic_obj, x, t0, d, f, g, gtd)

    # step should reduce objective
    assert f_new < f
    # returned step must be positive
    assert t > 0
    # gradient should be smaller in norm
    assert g_new.norm() < g.norm()
    assert evals >= 1

    assert torch.isclose(t, torch.tensor(1.0), atol=1e-2)

    _, _, _, evals = _strong_wolfe(quadratic_obj, x, t0, d, f, g, gtd, max_ls=3)

    assert evals <= 4

    x = torch.tensor([1.0, -1.0])
    d = -x
    f = 0.5 * x.dot(x)
    g = x.clone()
    gtd = g.dot(d)
    t0 = torch.tensor(1.0)

    f_new, g_new, t, _ = _strong_wolfe(quadratic_obj, x, t0, d, f, g, gtd)

    assert torch.isfinite(f_new)
    assert torch.isfinite(g_new).all()
    assert torch.isfinite(t)

    x = torch.tensor([1.0])
    d = torch.zeros_like(x)
    f = 0.5 * x.dot(x)
    g = x.clone()
    gtd = g.dot(d)
    t0 = torch.tensor(1.0)

    f_new, g_new, t, _ = _strong_wolfe(quadratic_obj, x, t0, d, f, g, gtd)

    assert torch.isclose(f_new, f)
    assert torch.isclose(t, torch.tensor(0.0)) or t >= 0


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


def test_SSBroyden_init_errors(simple_nn):
    with pytest.raises(ValueError):
        _ = SSBroyden(simple_nn.parameters(), lr=torch.Tensor([1.0, 1.0]))

    with pytest.raises(ValueError):
        _ = SSBroyden(simple_nn.parameters(), lr=-0.9)

    with pytest.raises(ValueError):
        _ = SSBroyden(simple_nn.parameters(), tolerance_grad=-0.9)

    with pytest.raises(ValueError):
        _ = SSBroyden(simple_nn.parameters(), method="test")


def test_SSBroyden_init(simple_nn):
    optimizer = SSBroyden(simple_nn.parameters())
    assert optimizer._params is not None
    state = optimizer.state[optimizer._params[0]]
    assert isinstance(state, dict)
    assert state["k"] == 0
    assert isinstance(state["Hk"], torch.Tensor)
    assert state["Hk"].shape == (11, 11)

    group = optimizer.param_groups[0]
    assert float(group["lr"]) == 1.0
    assert group["tolerance_grad"] == 1e-10
    assert group["method"] == "ssbfgs"

    optimizer = SSBroyden(
        simple_nn.parameters(), lr=2.0, tolerance_grad=3.0, method="ssbroyden"
    )

    group = optimizer.param_groups[0]
    assert float(group["lr"]) == 2.0
    assert group["tolerance_grad"] == 3.0
    assert group["method"] == "ssbroyden"


def test_SSBroyden_numel(simple_nn):
    optimizer = SSBroyden(simple_nn.parameters())
    assert optimizer._numel() == 11


def test_SSBroyden_gather_flat_grad(simple_nn):
    optimizer = SSBroyden(simple_nn.parameters())
    a = optimizer._gather_flat_grad()
    assert isinstance(a, torch.Tensor)
    assert a.shape == (11,)


def test_SSBroyden_flatten(simple_nn):
    optimizer = SSBroyden(simple_nn.parameters())
    theta = optimizer._flatten(optimizer._params)
    assert isinstance(theta, torch.Tensor)
    assert theta.shape == (11,)


def test_SSBroyden_clone_params(simple_nn):
    optimizer = SSBroyden(simple_nn.parameters())
    theta2 = optimizer._clone_param()
    assert all(torch.all(p1 == p2) for p1, p2 in zip(theta2, optimizer._params))
    theta2[0] *= 0.0

    assert not all(torch.all(p1 == p2) for p1, p2 in zip(theta2, optimizer._params))
    # print(theta2)
    # assert optimizer._params[0] != 0.

    theta = optimizer._flatten(optimizer._params)
    theta2 = optimizer._flatten(optimizer._clone_param())

    assert isinstance(theta2, torch.Tensor)
    assert theta2.shape == (11,)
    assert torch.all(theta == theta2)


def test_SSBroyden_set_param(simple_nn):
    optimizer = SSBroyden(simple_nn.parameters())
    theta2 = optimizer._clone_param()
    theta2[0] *= 0.0

    with torch.no_grad():
        optimizer._set_param(theta2)
    assert all(torch.all(p1 == p2) for p1, p2 in zip(theta2, optimizer._params))


def test_SSBroyden_add_grad(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )
    closure()

    a = optimizer._gather_flat_grad()
    b = optimizer._flatten(optimizer._clone_param())

    with torch.no_grad():
        optimizer._add_grad(torch.tensor(1.0), a)

    c = optimizer._flatten(optimizer._clone_param())

    assert torch.allclose(c, a + b)


def test_SSBroyden_directional_evaluate(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )
    closure()

    closure = torch.enable_grad()(closure)

    x_init = optimizer._clone_param()
    a = optimizer._gather_flat_grad()
    with torch.no_grad():
        loss, flat_grad = optimizer._directional_evaluate(
            closure, x_init, torch.tensor(1.0), a
        )

        theta = optimizer._flatten(optimizer._params)
        theta2 = optimizer._flatten(x_init)
        assert torch.all(theta2 == theta)


def test_SSBroyden_1_step_ssbfgs(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    loss = closure()

    theta = optimizer._flatten(optimizer._clone_param())

    loss2 = optimizer.step(closure)
    assert isinstance(loss2, float)
    assert loss == loss2

    theta2 = optimizer._flatten(optimizer._params)
    assert not torch.all(theta == theta2)


def test_SSBroyden_1_step_ssbroyden(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters(), method="ssbroyden")
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    loss = closure()

    theta = optimizer._flatten(optimizer._clone_param())

    loss2 = optimizer.step(closure)
    assert isinstance(loss2, float)
    assert loss == loss2

    theta2 = optimizer._flatten(optimizer._params)
    assert not torch.all(theta == theta2)


def test_SSBroyden_2_steps_ssbfgs(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    # loss = closure()

    theta = optimizer._flatten(optimizer._clone_param())

    loss2 = optimizer.step(closure)
    loss2 = optimizer.step(closure)
    assert isinstance(loss2, float)

    theta2 = optimizer._flatten(optimizer._params)
    assert not torch.all(theta == theta2)


def test_SSBroyden_2_steps_ssbroyden(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters(), method="ssbroyden")
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    # loss = closure()

    theta = optimizer._flatten(optimizer._clone_param())

    loss2 = optimizer.step(closure)
    loss2 = optimizer.step(closure)
    assert isinstance(loss2, float)

    theta2 = optimizer._flatten(optimizer._params)
    assert not torch.all(theta == theta2)


def test_SSBroyden_several_steps(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters())
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    loss = closure()
    theta = optimizer._flatten(optimizer._clone_param())

    for _ in range(50):
        loss2 = optimizer.step(closure)

    assert not (math.isnan(loss2) or math.isnan(loss2))
    theta2 = optimizer._flatten(optimizer._params)
    assert not (torch.any(torch.isnan(theta2)) or torch.any(torch.isnan(theta2)))
    grad = optimizer._gather_flat_grad()
    assert not (torch.any(torch.isnan(grad)) or torch.any(torch.isnan(grad)))
    assert loss2 < loss
    assert not torch.all(theta == theta2)


def test_SSBroyden_several_steps_nans(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters(), tolerance_grad=1e-25)
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    loss = closure()
    theta = optimizer._flatten(optimizer._clone_param())

    for _ in range(50):
        loss2 = optimizer.step(closure)

    assert not (math.isnan(loss2) or math.isnan(loss2))
    theta2 = optimizer._flatten(optimizer._params)
    assert not (torch.any(torch.isnan(theta2)) or torch.any(torch.isnan(theta2)))
    grad = optimizer._gather_flat_grad()
    assert not (torch.any(torch.isnan(grad)) or torch.any(torch.isnan(grad)))
    assert loss2 < loss
    assert not torch.all(theta == theta2)


def test_SSBroyden_several_steps_broyden(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(simple_nn.parameters(), method="ssbroyden")
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    loss = closure()
    theta = optimizer._flatten(optimizer._clone_param())

    for _ in range(50):
        loss2 = optimizer.step(closure)

    # print(optimizer.state_dict())

    assert not (math.isnan(loss2) or math.isnan(loss2))
    theta2 = optimizer._flatten(optimizer._params)
    assert not (torch.any(torch.isnan(theta2)) or torch.any(torch.isnan(theta2)))
    grad = optimizer._gather_flat_grad()
    assert not (torch.any(torch.isnan(grad)) or torch.any(torch.isnan(grad)))
    assert loss2 < loss
    assert not torch.all(theta == theta2)


def test_SSBroyden_several_steps_nans_broyden(simple_nn, input_target_tensors):
    input_tensor, target_tensor = input_target_tensors
    loss_func = torch.nn.MSELoss()
    optimizer = SSBroyden(
        simple_nn.parameters(), tolerance_grad=1e-25, method="ssbroyden"
    )
    closure = get_closure_function(
        input_tensor, target_tensor, simple_nn, loss_func, optimizer
    )

    loss = closure()
    theta = optimizer._flatten(optimizer._clone_param())

    for _ in range(50):
        loss2 = optimizer.step(closure)

    assert not (math.isnan(loss2) or math.isnan(loss2))
    theta2 = optimizer._flatten(optimizer._params)
    assert not (torch.any(torch.isnan(theta2)) or torch.any(torch.isnan(theta2)))
    grad = optimizer._gather_flat_grad()
    assert not (torch.any(torch.isnan(grad)) or torch.any(torch.isnan(grad)))
    assert loss2 < loss
    assert not torch.all(theta == theta2)
