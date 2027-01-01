import torch

from scimba_torch.optimizers.line_search import (
    backtracking_armijo_line_search,
    logarithmic_grid_line_search,
)


def L(x):
    return torch.pow(x[..., 0] * x[..., 1], 2)


def GradL(x: torch.Tensor):
    x.requires_grad_(True)
    loss = L(x)
    gradLx = torch.autograd.grad(loss, x, create_graph=True)[0]
    return gradLx


def test_logarithmic_grid_line_search():
    theta = torch.tensor([[1.0, 1.0]])
    dsearch = torch.tensor([1.0, 1.0])
    eta = logarithmic_grid_line_search(L, theta, dsearch, m=10, log_basis=10.0)

    assert torch.allclose(eta, torch.tensor(1.0))
    assert torch.all(L(theta) > L(theta - eta * dsearch))

    theta = torch.tensor([[2.0, 2.0]])
    eta = logarithmic_grid_line_search(L, theta, dsearch, m=10, log_basis=10.0)
    assert torch.allclose(eta, torch.tensor(1.0))
    assert torch.all(L(theta) > L(theta - eta * dsearch))

    eta = logarithmic_grid_line_search(
        L, theta, dsearch, m=10, interval=[0.0, 2.0], log_basis=10.0
    )
    assert torch.allclose(eta, torch.tensor(2.0))
    assert torch.all(L(theta) > L(theta - eta * dsearch))

    theta = torch.tensor([[0.5, 0.5]])
    eta = logarithmic_grid_line_search(L, theta, dsearch, m=10, log_basis=10.0)
    assert torch.allclose(eta, torch.tensor(0.1))
    assert torch.all(L(theta) > L(theta - eta * dsearch))


def test_backtracking_armijo_line_search():
    dsearch = torch.tensor([1.0, 1.0])
    n_step_max = 10

    theta = torch.tensor([[1.0, 1.0]])
    eta, n_steps = backtracking_armijo_line_search(
        L, GradL, theta, dsearch, alpha=0.1, beta=0.5, n_step_max=n_step_max
    )
    assert torch.all(L(theta) > L(theta - eta * dsearch))
    assert 0 <= n_steps <= n_step_max

    theta = torch.tensor([[2.0, 2.0]])
    eta, n_steps = backtracking_armijo_line_search(
        L, GradL, theta, dsearch, alpha=0.1, beta=0.5, n_step_max=n_step_max
    )
    assert torch.all(L(theta) > L(theta - eta * dsearch))
    assert 0 <= n_steps <= n_step_max

    eta, n_steps = backtracking_armijo_line_search(
        L, GradL, theta, dsearch, alpha=0.1, beta=0.5, n_step_max=n_step_max
    )
    assert torch.all(L(theta) > L(theta - eta * dsearch))
    assert 0 <= n_steps <= n_step_max

    theta = torch.tensor([[0.5, 0.5]])
    eta, n_steps = backtracking_armijo_line_search(
        L, GradL, theta, dsearch, alpha=0.1, beta=0.5, n_step_max=n_step_max
    )
    assert torch.all(L(theta) > L(theta - eta * dsearch))
    assert 0 <= n_steps <= n_step_max

    eta, n_steps = backtracking_armijo_line_search(
        L, GradL, theta, dsearch, alpha=0.1, beta=0.9, n_step_max=n_step_max
    )
    assert torch.all(L(theta) > L(theta - eta * dsearch))
    assert 0 <= n_steps <= n_step_max
