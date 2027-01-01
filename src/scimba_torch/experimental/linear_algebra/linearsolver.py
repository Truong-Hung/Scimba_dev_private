"""Undocumented module."""

import torch

# REMI: the next line should be activated ONLY for debugging
# torch.autograd.set_detect_anomaly(True)


# differntiation work only for matrix not for linear operator
class LinearSolverMatrix(torch.autograd.Function):
    """Undocumented class."""

    @staticmethod
    def forward(ctx, A, b, Solver):
        """Passe avant : résolution du système linéaire Ax = b via gradient conjugué.

        :param ctx: Le contexte autograd pour sauvegarder des variables
        :param A: Matrice symétrique définie positive (n x n)
        :param b: Vecteur cible (n,)
        :return: La solution x qui approxime Ax = b
        """
        x = Solver.Apply(A, b)
        ctx._the_function = Solver.Apply
        ctx.save_for_backward(A, x)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        """Passe arrière : résoudre le problème adjoint A.T @ dx_db = grad_output.

        En utilisant aussi le gradient conjugué.

        :param grad_output: Le gradient de la sortie x par rapport à la perte
        :return: Les gradients par rapport à A et b
        """
        A, x = ctx.saved_tensors
        apply = ctx._the_function
        dx_db = apply(A.T, grad_output)

        # Gradient par rapport à b (dx_db est la dérivée de la perte par rapport à b)
        grad_b = dx_db

        # Gradient par rapport à A
        grad_A = -torch.outer(dx_db, x)

        return grad_A, grad_b, None
