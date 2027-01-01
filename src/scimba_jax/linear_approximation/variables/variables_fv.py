"""Cell-centred, differentiable finite-volume unknowns."""

from __future__ import annotations

from typing import Any, Callable, Optional

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic


class VariablesFV(ScimbaPytree):
    """One vector-valued degree of freedom (a cell average) per mesh cell.

    ``projection="center"`` is a cheap initialisation on affine symmetric cells.

    Args:
        mesh: Mesh carrying cell topology and physical quadrature.
        nb_variables: Number of components in each cell state.
        projection: ``"average"`` or ``"center"``.

    Raises:
        ValueError: If ``projection`` is neither ``"average"`` nor ``"center"``.
    """

    #: Always a child of the tree, even without array leaves.
    mesh: Mesh = dynamic()

    def __init__(
        self,
        mesh: Mesh,
        nb_variables: int = 1,
        projection: str = "average",
    ):
        if projection not in ("average", "center"):
            raise ValueError(
                f"projection must be 'average' or 'center', got {projection!r}"
            )
        self.mesh = mesh
        self.nb_variables = int(nb_variables)
        self.projection = projection
        self.variable_type = "scalar" if nb_variables == 1 else "vec"
        self.ndof_linear = mesh.n_cells_total * self.nb_variables
        self.ndof = self.ndof_linear
        self.dofsl = scimba.xp.zeros((mesh.n_cells_total, self.nb_variables))
        # A cache, outside the pytree (`_scimba_`).
        self._scimba_jit_projector: Optional[Callable] = None

    @staticmethod
    def _values_at(
        f: Callable, points: scimba.xp.ndarray, n_variables: int
    ) -> scimba.xp.ndarray:
        """Normalise a user field evaluation to ``(n_points, n_variables)``."""
        values = scimba.xp.asarray(f(points))
        return values.reshape(points.shape[0], n_variables)

    @staticmethod
    def _project_pure(variables_pytree, f: Callable) -> scimba.xp.ndarray:
        def one_cell(cell):
            if variables_pytree.projection == "center":
                center = variables_pytree.mesh.cell_centroid(cell)[None, :]
                return VariablesFV._values_at(f, center, variables_pytree.nb_variables)[
                    0
                ]
            weights, points = variables_pytree.mesh._local_weights_points(cell)
            values = VariablesFV._values_at(f, points, variables_pytree.nb_variables)
            return scimba.xp.sum(weights[:, None] * values, axis=0) / scimba.xp.sum(
                weights
            )

        return scimba.vmap(one_cell)(
            scimba.xp.arange(variables_pytree.mesh.n_cells_total)
        )

    def projector(self, f: Callable) -> scimba.xp.ndarray:
        """Project ``f`` to the configured cell representation.

        Args:
            f: The field to project.

        Returns:
            The projected cell values, shape ``(n_cells, nb_variables)``.
        """
        return self._project_pure(self, f)

    def project(self, f: Callable) -> None:
        """Project ``f`` and store its cell values.

        Args:
            f: The field to project.

        Returns:
            None; the cell values are stored in ``dofsl`` in place.
        """
        self.dofsl = self.projector(f)

    def project_jit(self, f: Callable) -> None:
        """JIT the projection function once for repeated projections.

        Args:
            f: The field to project.

        Returns:
            None; the cell values are stored in ``dofsl`` in place.
        """
        if self.__dict__.get("_scimba_jit_projector") is None:
            self._scimba_jit_projector = scimba.jit(
                self._project_pure, static_argnums=1
            )
        self.dofsl = self._scimba_jit_projector(self, f)

    @staticmethod
    def local_evaluate_pure(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Value of the piecewise-constant field at one point.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read.
            point: One point, shape ``(dim,)``.

        Returns:
            The cell value at ``point``, shape ``(nb_variables,)``.
        """
        cell, _, _ = variables_pytree.mesh.locate_pointwise(point)
        return dofsl[cell]

    def local_evaluate(self, point: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Value of the stored field at one point.

        Args:
            point: One point, shape ``(dim,)``.

        Returns:
            The cell value at ``point``, shape ``(nb_variables,)``.
        """
        return self.local_evaluate_pure(self, self.dofsl, point)

    @staticmethod
    def evaluate_pure(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, points: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Evaluate a piecewise-constant field at one or several points.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read.
            points: One point ``(dim,)`` or several ``(n_points, dim)``.

        Returns:
            The cell values at ``points``.
        """
        if points.ndim == 1:
            return VariablesFV.local_evaluate_pure(variables_pytree, dofsl, points)
        return scimba.vmap(
            lambda point: VariablesFV.local_evaluate_pure(
                variables_pytree, dofsl, point
            )
        )(points)

    def evaluate(self, points: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Evaluate the stored field at one or several points.

        Args:
            points: One point ``(dim,)`` or several ``(n_points, dim)``.

        Returns:
            The cell values at ``points``.
        """
        return self.evaluate_pure(self, self.dofsl, points)
