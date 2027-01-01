# """A module to linear operators as networks."""
#
#
# import torch.nn as nn
#
#
# class LinearOperator(nn.Module):
#     """Represents a generic linear operator in PyTorch.
#
#     Args:
#         shape: Shape of the operator (rows, cols).
#         matvec: Function to compute the matrix-vector product Ax.
#         rmatvec: Function to compute the transposed matrix-vector product A^T x.
#                                            If None, defaults to matvec.
#     """
#
#     def __init__(self, shape: tuple[int, ...]):
#         super().__init__()
#         self.shape = shape
#
#     def __matmul__(self, x):
#         """Perform matrix-vector product Ax."""
#         return self.forward(x)
