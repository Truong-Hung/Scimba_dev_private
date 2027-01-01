import pytest
import torch

from scimba_torch.numerical_solvers.pinn_preconditioners.nystrom_ng import _cg


def _test_cg_from_matrix(A, b, sol):
    nb = torch.linalg.norm(b)
    invA = torch.linalg.inv(A)

    def func_a(x):
        return A @ x

    def func_inva(x):
        return invA @ x

    rtol = 1e-5 / nb
    # atol = nb * rtol
    # print(atol)
    maxit = 2
    x, it = _cg(func_a, b, rtol, maxit, func_inva)

    r = b - func_a(x)

    assert it > maxit or (torch.linalg.norm(r) <= nb * rtol)

    print(it)

    if it <= maxit:
        assert torch.allclose(x, sol, rtol=10 * (nb * rtol))


@pytest.mark.parametrize("n", [1, 2, 3, 10, 101])
def test_cg(n):
    torch.manual_seed(0)

    # test with identity matrix
    A = torch.eye(n)
    b = torch.rand(n)
    sol = b

    _test_cg_from_matrix(A, b, sol)

    # test with random matrix
    A = torch.rand((n, n))
    A = A @ A.T  # makes A semidefinite positive symetric
    xsol = torch.rand(n)
    b = A @ xsol

    _test_cg_from_matrix(A, b, xsol)
