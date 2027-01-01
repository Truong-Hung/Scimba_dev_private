import torch

from scimba_torch.flows.integrators_ode import (
    rk4,
    verlet_explicit,
)


def f(t, mu, x):
    return -mu * x


def s_dh_q(p, mu):
    return p


def s_dh_p(q, mu):
    return mu * q


def test_RK4():
    ## one trajectory in dim 1
    res1 = rk4(
        f, torch.tensor([[1.2]]), torch.tensor([[1.0]]), torch.linspace(0, 1, 10)
    )
    ## two trajectories in dim 1
    res2 = rk4(
        f,
        torch.tensor([[1.2], [1.2]]),
        torch.tensor([[1.0], [2.0]]),
        torch.linspace(0, 1, 12),
    )
    ## two trajectories in dim 3
    res3 = rk4(
        f,
        torch.tensor([[1.2], [1.2]]),
        torch.tensor([[1.0, 1.0, 2.0], [2.0, -1.0, 1.0]]),
        torch.linspace(0, 1, 13),
    )
    assert res1.shape == (1, 10, 1)
    assert res2.shape == (2, 12, 1)
    assert res3.shape == (2, 13, 3)


def test_verlet_explicit():
    ## one trajectory in dim 2
    res1 = verlet_explicit(
        s_dh_p,
        s_dh_q,
        torch.tensor([[1.2]]),
        torch.tensor([[[1.0, 2.0]]]),
        torch.linspace(0, 1, 10),
    )
    ## two trajectories in dim 1
    res2 = verlet_explicit(
        s_dh_p,
        s_dh_q,
        torch.tensor([[1.2], [1.2]]),
        torch.tensor([[[1.0, 2.2]], [[2.0, 2.2]]]),
        torch.linspace(0, 1, 12),
    )
    assert res1.shape == (1, 1, 10, 2)
    assert res2.shape == (2, 1, 12, 2)


if __name__ == "__main__":
    test_RK4()
    test_verlet_explicit()
    print("all the tests passed")
