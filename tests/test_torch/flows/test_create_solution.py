import torch

from scimba_torch.flows.create_solution import (
    create_solution,
    solution_to_training_format,
)


def f(t, mu, x):
    return -mu * x


def s_dh_q(p, mu):
    return p


def s_dh_p(q, mu):
    return mu * q


def test_shape_solution_rk4():
    mu = torch.tensor([[1.2], [1.2]])
    x0 = torch.tensor([[1.0, 1.0, 2.0], [2.0, -1.0, 1.0]])
    dt = 0.1
    x, y = create_solution(x0, mu, 10, dt, f, solver="RK4")
    assert x[0].shape == (2, 9, 1)
    assert x[1].shape == (2, 9, 1)
    assert x[2].shape == (2, 9, 3)
    assert y.shape == (2, 9, 3)
    y_new = solution_to_training_format(y, solver="RK4")
    assert y_new.shape == (18, 3)


def test_shape_solution_verlet():
    mu = torch.tensor([[1.2], [1.2]])
    x0 = torch.tensor([[[1.0, 2.2]], [[2.0, 2.2]]])
    dt = 0.1
    x, y = create_solution(x0, mu, 6, dt, (s_dh_p, s_dh_q), solver="Verlet_explicit")
    assert x[0].shape == (2, 1, 5, 1)
    assert x[1].shape == (2, 1, 5, 1)
    assert x[2].shape == (2, 1, 5, 2)
    assert y.shape == (2, 1, 5, 2)
    x0_new = solution_to_training_format(x[0], solver="Verlet_explicit")
    assert x0_new.shape == (10, 1)


if __name__ == "__main__":
    test_shape_solution_rk4()
    test_shape_solution_verlet()
    print("all the ")
