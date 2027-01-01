"""A module for conjugate gradient optimizer."""

from typing import Callable

import torch


class ConjugateGradient:
    """A conjugate gradient optimizer.

    Args:
        tol: Convergence tolerance. Default is 1e-10.
        maxiter: Maximum number of iterations. Default is 1000.

    """

    def __init__(self, tol: float = 1e-10, maxiter: int = 1000):
        self.tol = tol  # Convergence tolerance
        self.maxiter = maxiter  # Maximum number of iterations.
        self.M_left = None  # Left preconditioner
        self.M_right = None  # Right preconditioner

    def set_preconditioners(
        self,
        M_left: torch.Tensor | Callable | None = None,
        M_right: torch.Tensor | Callable | None = None,
    ):
        """Set preconditioners for the solver.

        Args:
            M_left: Left preconditioner (matrix or operator).
            M_right: Right preconditioner (matrix or operator).
        """
        self.M_left = M_left
        self.M_right = M_right

    def apply_preconditioner(
        self, vector: torch.Tensor, preconditioner: torch.Tensor | Callable
    ) -> torch.Tensor:
        """Apply a preconditioner to a vector.

        If no preconditioner is set, return the vector unchanged.

        Args:
            vector: Input vector.
            preconditioner: Preconditioner to apply.

        Returns:
            torch.Tensor: The preconditioned vector.
        """
        if preconditioner is None:
            return vector
        if callable(preconditioner):
            return preconditioner(vector)
        return preconditioner @ vector

    def Apply(
        self, A: torch.Tensor, b: torch.Tensor, x0: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Solve the linear system Ax = b using the Conjugate Gradient method.

        Args:
            A: Symmetric positive-definite matrix or operator.
            b: Right-hand side vector.
            x0: Initial guess. If None, initialized to zeros.

        Returns:
            x: Solution vector.
            info (dict): dictionary with convergence info:
                         - "converged" (bool): Whether the solver converged.
                         - "iterations" (int): Number of iterations performed.
                         - "residual" (float): Final residual norm.
        """
        # n = b.shape[0]
        if x0 is None:
            x = torch.zeros_like(b)
        else:
            x = x0.clone()

        # Initial residual and preconditioned residual
        r = b - (A @ x if callable(A) else A @ x)
        r = self.apply_preconditioner(r, self.M_left)
        z = self.apply_preconditioner(r, self.M_right)

        p = z.clone()
        rz_old = torch.dot(r, z)
        converged = False

        for k in range(self.maxiter):
            Ap = A @ p if callable(A) else A @ p
            alpha = rz_old / torch.dot(p, Ap)
            x += alpha * p

            residual = torch.norm(b - (A @ x if callable(A) else A @ x))
            if residual < self.tol:
                converged = True
                break

            r -= alpha * Ap
            r = self.apply_preconditioner(r, self.M_left)
            z = self.apply_preconditioner(r, self.M_right)

            rz_new = torch.dot(r, z)
            beta = rz_new / (rz_old + 1e-12)
            p = z + beta * p
            rz_old = rz_new

        residual = torch.norm(b - (A @ x if callable(A) else A @ x))
        self.info = {"converged": converged, "iterations": k + 1, "residual": residual}
        return x
