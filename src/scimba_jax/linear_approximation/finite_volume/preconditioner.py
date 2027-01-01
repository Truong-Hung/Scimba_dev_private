"""Jacobi preconditioner built from the finite-volume face stencil."""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.preconditioners import (
    AbstractPreconditioner,
    solved_inverse_diagonal,
)
from scimba_jax.utils.host_graph import greedy_colours


def _cell_colours(mesh: Any) -> np.ndarray:
    """Greedy colours of the cell adjacency graph, built eagerly from topology."""
    faces = np.asarray(mesh.internal_faces_idx)
    if not scimba.xp.size(faces):
        return np.zeros(mesh.n_cells_total, dtype=np.int64)
    return greedy_colours(mesh.n_cells_total, *mesh.face_neighbors_numpy(faces))


class FVJacobiPreconditioner(AbstractPreconditioner):
    """Exact point-Jacobi extracted with one JVP per FV graph colour.

    Each component of a vector state gets its own colour; the probes are the
    ``scan`` of :func:`solved_inverse_diagonal` (one colour at a time, never a
    ``(n_colours, n_dofs)`` constant).

    Args:
        eps: Floor used to guard the diagonal before inverting it.
    """

    def __init__(self, eps: float = 1e-14):
        self.eps = float(eps)

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        _residual_fn: Any,
        jvp_fn: Any = None,
    ) -> Any:
        """Build ``r -> diag(J)^-1 r`` at the supplied linearisation point.

        Args:
            scheme_pytree: The finite-volume scheme.
            dofsl: Degrees of freedom at the linearisation point.
            _residual_fn: Unused; kept for the preconditioner interface.
            jvp_fn: A Jacobian-vector product, ``f(dofsl, v)``; required.

        Returns:
            A callable mapping a residual to its Jacobi-scaled version.

        Raises:
            ValueError: If ``jvp_fn`` is None.
        """
        if jvp_fn is None:
            raise ValueError("FVJacobiPreconditioner requires a JVP function")
        mesh = scheme_pytree.variables.mesh
        n_variables = scheme_pytree.variables.nb_variables
        colours = _cell_colours(mesh)[:, None] * n_variables + np.arange(n_variables)
        inverse = solved_inverse_diagonal(
            colours.reshape(-1), dofsl, jvp_fn=jvp_fn, eps=self.eps
        )
        return lambda residual: inverse * residual
