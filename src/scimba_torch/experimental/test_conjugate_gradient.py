import torch
from .linear_algebra.conjugate_gradient import ConjugateGradient


def test_conjugate_gradient():
    A = torch.tensor([[4.0, 1.0], [1.0, 3.0]])
    b = torch.tensor([1.0, 2.0])

    # Solve without preconditioner
    CG = ConjugateGradient(tol=1e-10, maxiter=100)
    x = CG.Apply(A, b)
    expected_x = torch.linalg.solve(A, b)  # Exact solution
    assert torch.allclose(x, expected_x, atol=1e-6), (
        "Test without preconditioner failed."
    )

    # With diagonal preconditioner (approximate)
    M_left = torch.diag(1.0 / A.diagonal())
    CGp = ConjugateGradient(tol=1e-10, maxiter=100)
    CGp.set_preconditioners(M_left=M_left)
    x_precond = CG.Apply(A, b)

    assert torch.allclose(x_precond, expected_x, atol=1e-6), (
        "Test with preconditioner failed."
    )
