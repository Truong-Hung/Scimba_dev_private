"""Multi-space FEM for saddle-point systems: Stokes, mixed Darcy, and the like."""

from typing import Any

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.galerkin import Galerkin


class EllipticSaddleScheme(EllipticFEscheme):
    """Multi-space scheme for a symmetric indefinite (saddle-point) system.

    Same assembly as its parent; ``solve`` defaults to MINRES. The spaces must
    satisfy an inf-sup (LBB) condition, e.g. Taylor-Hood.
    """

    @staticmethod
    def solve(
        scheme_pytree: "EllipticSaddleScheme",
        dofsl_init: scimba.xp.ndarray | None = None,
        **kwargs: Any,
    ) -> "Galerkin":
        """Solve, defaulting to a Krylov method that tolerates indefiniteness.

        Args:
            scheme_pytree: The scheme to solve.
            dofsl_init: Starting DOFs; defaults to the parent's.
            **kwargs: Passed to :meth:`Galerkin.solve`; ``cg_solver`` overrides MINRES.

        Returns:
            Whatever :meth:`Galerkin.solve` returns.
        """
        kwargs.setdefault("matrix_free", True)
        if "solver" not in kwargs:
            kwargs.setdefault("cg_solver", "minres")
        return Galerkin.solve(scheme_pytree, dofsl_init, **kwargs)
