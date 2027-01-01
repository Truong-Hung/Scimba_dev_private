import torch
import torch.nn as nn
import torch.optim as optim

from .linear_algebra.conjugate_gradient import ConjugateGradient
from .linear_algebra.linearsolver import LinearSolverMatrix

# REMI: the next line should be activated ONLY for debug;
# see also src/scimba_torch/optimizers/linear_algebra/linearsolver.py
# torch.autograd.set_detect_anomaly(True)


class Rotation(nn.Module):
    def __init__(self, theta_0):
        super().__init__()
        self.theta = torch.nn.Parameter(theta_0 + torch.randn(()) * 0.1)
        self.solver = LinearSolverMatrix()

    def forward(self, b):
        A = torch.zeros((2, 2))
        A[0, 0] = self.theta**2.0 + 1.1
        A[0, 1] = 1.0
        A[1, 0] = 1.0
        A[1, 1] = 1.0
        x = self.solver.apply(A, b, ConjugateGradient(tol=1e-5))
        return x


def test_DiffLinearSystem():
    torch.manual_seed(0)
    b = torch.tensor([3.1, 2.0])
    xref = torch.tensor([1.0, 1.0])
    model = Rotation(theta_0=0.5)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.05)
    epochs = 100
    for epoch in range(epochs):
        optimizer.zero_grad()
        x = model(b)
        ### on applique le modèle au données.
        loss = criterion(x, xref)
        loss.backward(retain_graph=True)
        optimizer.step()
        print("full >>>", epoch, " ", loss.item(), " ", model.theta)

    assert torch.abs(model.theta - 1.0) < 5e-2
