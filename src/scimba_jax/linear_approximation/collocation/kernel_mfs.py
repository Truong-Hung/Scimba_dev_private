"""Method of Fundamental Solutions (MFS) with Green's-function kernels.

The Green's-function basis satisfies the interior PDE, so only the boundary
collocation equations are assembled.
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    CollocationScheme,
)
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    LinearLeastSquares,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel


class EllipticMFSScheme(CollocationScheme):
    """Method of Fundamental Solutions: ``u(x) = sum_i c_i G(x, y_i)``.

    ``G`` is the free-space Green's function; only boundary equations are enforced.

    Args:
        pde: Physical model providing the ``"boundary"`` residual and RHS.
        variables: Kernel variables built on a Green's-function basis.
        bc_collocation_points: Boundary collocation points.
    """

    def __init__(
        self,
        pde: AbstractPhysicalModel,
        variables: CollocationVariables,
        bc_collocation_points: scimba.xp.ndarray = None,
    ):
        self.pde = pde
        self.variables = variables
        self.dim = variables.basis.dim
        # numpy: fixed sampling locations, as in EllipticCollocationScheme.
        self.bc_collocation_points = (
            None if bc_collocation_points is None else np.asarray(bc_collocation_points)
        )

        self.nb_variables = (
            self.variables.basis.output_dim
            * self.variables._nb_variables_pre_postprocessing
        )

    @staticmethod
    def _residual(scheme_pytree: Any, var: Any) -> scimba.xp.ndarray:
        """Boundary collocation equations ``u(x_bc) - g(x_bc)``."""
        bc_residual = scheme_pytree.pde.physical_residuals[
            "boundary"
        ].pre_processed_construct_residual
        rhs_bc = scheme_pytree.pde.physical_residuals["boundary"].f_rhs

        lhs_bc = scimba.vmap(
            lambda x, n, mu: bc_residual(var)(scheme_pytree, x, n, mu)
        )(scheme_pytree.bc_collocation_points, None, None)
        rhs_bc_eval = scimba.vmap(rhs_bc)(
            scheme_pytree.bc_collocation_points, None, None
        )
        # A datum returning (1, nb_var) per point must not broadcast.
        return lhs_bc - rhs_bc_eval.reshape(lhs_bc.shape)

    @staticmethod
    def solve_least_squares(
        scheme_pytree: Any, reg: float = 1e-8
    ) -> "EllipticMFSScheme":
        """Solve ``min_c ||A c - g||^2 + reg ||c||^2`` in one factorised step.

        Args:
            scheme_pytree: The scheme pytree.
            reg: Tikhonov regularization parameter.

        Returns:
            The scheme pytree with ``variables.dofsl`` set to the solution.
        """
        return EllipticMFSScheme.solve(
            scheme_pytree, solver=LinearLeastSquares(), matrix_regularization=reg
        )
