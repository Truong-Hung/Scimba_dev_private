"""What the FE and DG unknowns share: one polynomial expansion per cell.

The two differ in where a cell reads its coefficients (through the
connectivity, or its own block): every method here reads them through
``type(variables).cell_coefficients``.
"""

from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.basis.general_bases import (
    AnalyticBasis,
    GeneralBasis,
    basis_values,
)
from scimba_jax.physical_models.abstract_postprocessing_op import (
    apply_post_processing,
)
from scimba_jax.utils.padded_batch import concrete_jit


def _classical_evaluate_of(variables: Any, inputs: Any) -> Any:
    """``type(variables)._classical_evaluate_pure``, one function for ``jit``."""
    return type(variables)._classical_evaluate_pure(variables, inputs)


#: Eager evaluations as one compiled program per structure (see the NOTES).
_classical_evaluate_compiled = concrete_jit(_classical_evaluate_of)


def _postprocessing_evaluate_of(variables: Any, inputs: Any) -> Any:
    """``_local_postprocessing_evaluate_pure``, one function for ``jit``."""
    return type(variables)._local_postprocessing_evaluate_pure(variables, inputs)


def _postprocessing_evaluate_quad_of(variables: Any, inputs: Any) -> Any:
    """``_local_postprocessing_evaluate_quad_pure``, one function for ``jit``."""
    return type(variables)._local_postprocessing_evaluate_quad_pure(variables, inputs)


#: The same with a post-processing: eager, its operations compiled one by one
#: (47 programs and 0.56 s for an identity FeatureOp at 4096 points, then 4 ms).
_postprocessing_evaluate_compiled = concrete_jit(_postprocessing_evaluate_of)
_postprocessing_evaluate_quad_compiled = concrete_jit(_postprocessing_evaluate_quad_of)


def _cell_value(variables_pytree, dofsl, cell_idx, point, x_hat):
    """The value in cell ``cell_idx`` at ``point`` (its unit preimage ``x_hat``)."""
    basis = variables_pytree.trial_basis
    # Pass the preimage only to a basis that can use it.
    usable = getattr(basis, "local_basis_by_logical", None) is not None
    theta = type(variables_pytree).cell_coefficients(variables_pytree, dofsl, cell_idx)
    b = basis_values(basis, cell_idx, point, x_hat if usable else None)
    return scimba.xp.einsum("iv,qiv->qv", theta, b)[0]


class CellExpansionVariables:
    """Evaluation, post-processing and projection dispatch of FE and DG unknowns.

    A mixin of :class:`VariablesFE` and :class:`VariablesDG`: no field, so the
    treedef of either is unchanged.
    """

    #: Newton iterations of a projection through a nonlinear post-processing.
    _postprocessing_iterations = 20

    @staticmethod
    def local_expansion_pure(
        variables_pytree: Any,
        dofsl: scimba.xp.ndarray,
        cell_idx: int,
        x: scimba.xp.ndarray,
        x_hat: Any = None,
        geom: Any = None,
    ) -> scimba.xp.ndarray:
        """Value of ``sum_i theta_i phi_i`` at ``x``, known to be in ``cell_idx``.

        ``theta`` is the class's :meth:`cell_coefficients` (a FE cell gathers
        them through its connectivity, a DG cell owns them).

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read.
            cell_idx: Cell containing ``x``.
            x: One point, shape ``(dim,)``.
            x_hat: Unit-cell coordinate of ``x``, if needed.
            geom: Precomputed geometry, if any.

        Returns:
            Field value at ``x``, shape ``(nb_variables,)``.
        """
        theta = type(variables_pytree).cell_coefficients(
            variables_pytree, dofsl, cell_idx
        )
        b = basis_values(variables_pytree.trial_basis, cell_idx, x, x_hat, geom)
        return scimba.xp.einsum("iv,qiv->qv", theta, b)[0]

    @staticmethod
    def local_test_expansion_pure(
        variables_pytree: Any,
        c: scimba.xp.ndarray,
        cell_idx: int,
        x: scimba.xp.ndarray,
        x_hat: Any = None,
        geom: Any = None,
    ) -> scimba.xp.ndarray:
        """Test field ``w_c = sum_j c_j phi_j`` at ``x``, ``x`` in ``cell_idx``.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            c: Test coefficients, shape ``(nb_basis,)``.
            cell_idx: Cell containing ``x``.
            x: One point, shape ``(dim,)``.
            x_hat: Unit-cell coordinate of ``x``, if needed.
            geom: Precomputed geometry, if any.

        Returns:
            Test field value at ``x``, shape ``(nb_variables,)``.
        """
        b = basis_values(variables_pytree.test_basis, cell_idx, x, x_hat, geom)
        return scimba.xp.einsum("i,qiv->qv", c, b)[0]

    def _set_bases(
        self,
        trial_basis: Any,
        nb_variables: int,
        post_processing: Any,
        test_basis: Any,
        basis: Any,
    ) -> None:
        """Check and store the trial and test bases and the post-processing."""
        if basis is not None and trial_basis is not basis:
            raise ValueError("Specify either `trial_basis` or `basis`, not both.")
        if test_basis is None:
            test_basis = trial_basis
        elif not isinstance(test_basis, (AnalyticBasis, type(trial_basis))):
            raise TypeError(
                f"test_basis must be an AnalyticBasis or the same type as "
                f"trial_basis ({type(trial_basis).__name__}), "
                f"but got {type(test_basis).__name__}."
            )
        for what in ("out_dim", "nb_basis"):
            if getattr(test_basis, what) != getattr(trial_basis, what):
                raise ValueError(
                    f"test_basis.{what} ({getattr(test_basis, what)}) must match "
                    f"trial_basis.{what} ({getattr(trial_basis, what)})."
                )
        # nb_variables is the size of Op(u); the expansion, the operator's
        # input, has the trial basis's (the operator's own default output).
        expected = (
            trial_basis.out_dim
            if post_processing is None
            else post_processing.output_space(trial_basis).out_dim
        )
        if nb_variables != expected:
            raise ValueError(
                f"nb_variables ({nb_variables}) must match "
                + (
                    f"trial_basis.out_dim ({trial_basis.out_dim})"
                    if post_processing is None
                    else f"the output size of {type(post_processing).__name__} "
                    f"({expected}), whose input is the expansion of size "
                    f"trial_basis.out_dim ({trial_basis.out_dim})"
                )
            )
        self.nb_variables = nb_variables
        self._nb_variables_pre_postprocessing = trial_basis.out_dim
        self.trial_basis = trial_basis
        # Stored only when it differs from the trial basis (never flattened twice).
        self._test_basis = None if test_basis is trial_basis else test_basis
        self.post_processing = post_processing

    # -- Derived, not stored --

    @property
    def test_basis(self) -> GeneralBasis:
        """The test basis: the trial basis itself in the Galerkin case.

        Returns:
            The test basis.
        """
        return self.trial_basis if self._test_basis is None else self._test_basis

    @property
    def basis(self) -> GeneralBasis:
        """Backward-compatible alias of :attr:`trial_basis`.

        Returns:
            The trial basis.
        """
        return self.trial_basis

    @property
    def mesh(self) -> Any:
        """The mesh of the trial basis.

        Returns:
            The mesh.
        """
        return self.trial_basis.mesh

    @property
    def variable_type(self) -> str:
        """The basis type (``"scalar"``, ``"vec"``, ...).

        Returns:
            The trial basis's type.
        """
        return self.trial_basis.basis_type

    @property
    def n_iter(self) -> int:
        """Iterations of the post-processed projection (1 if linear).

        Returns:
            The iteration count.
        """
        return 1 if self.post_processing.linear else self._postprocessing_iterations

    # -- One method per operation, dispatching on the post-processing --

    def evaluate(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Values at points.

        Args:
            inputs: ``(N, dim)`` points.

        Returns:
            ``(N, nb_variables)`` values.
        """
        if self.post_processing is None:
            return self._classical_evaluate(inputs)
        return self._local_postprocessing_evaluate(inputs)

    def local_evaluate(self, point: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Value at one point.

        Args:
            point: The point.

        Returns:
            The value.
        """
        if self.post_processing is None:
            return self._classical_local_evaluate(point)
        return self._local_postprocessing_local_evaluate(point)

    @staticmethod
    def local_evaluate_pure(variables_pytree: Any, *args: Any) -> scimba.xp.ndarray:
        """Value at one point, as a pure function of the variables.

        Args:
            variables_pytree: The variables, possibly traced.
            *args: The DOFs and the point, as the underlying pure function takes.

        Returns:
            The value.
        """
        cls = type(variables_pytree)
        if variables_pytree.post_processing is None:
            return cls._classical_local_evaluate_pure(variables_pytree, *args)
        return cls._local_postprocessing_local_evaluate_pure(variables_pytree, *args)

    def evaluate_quad(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Values at quadrature points.

        Args:
            inputs: The quadrature points.

        Returns:
            The values.
        """
        if self.post_processing is None:
            return self._classical_evaluate_quad(inputs)
        return self._local_postprocessing_evaluate_quad(inputs)

    def projector(self, f: Callable) -> scimba.xp.ndarray:
        """The DOFs of the projection of ``f``.

        Args:
            f: The function to project.

        Returns:
            The DOFs.

        Raises:
            NotImplementedError: If the post-processing changes the output type
                or size.
        """
        if self.post_processing is None:
            return self._classical_projector(f)
        if self.post_processing.changes_output():
            raise NotImplementedError(
                f"{type(self.post_processing).__name__} changes the output type "
                "or size: the projection onto Op(space) fits a target of the "
                "space's size."
            )
        return self._projector_with_local_postprocessing(f)

    def project(self, f: Callable):
        """Project ``f`` and store the result in ``self.dofsl``.

        Args:
            f: The function to project.
        """
        self.dofsl = self.projector(f)

    def project_jit(self, f: Callable):
        """Project ``f`` with a cached jitted projector and store it in ``dofsl``.

        Args:
            f: The function to project.
        """
        # A compiled function: a cache, outside the pytree (`_scimba_`).
        if self.__dict__.get("_scimba_jit_projector") is None:
            self._scimba_jit_projector = scimba.jit(self.projector, static_argnums=0)
        self.dofsl = self._scimba_jit_projector(f)

    def local_dofs(self, idx: int) -> scimba.xp.ndarray:
        """The coefficients of cell ``idx``, ``(nb_basis, out_dim)``.

        Args:
            idx: The cell index.

        Returns:
            The local DOF array of that cell.
        """
        return type(self).cell_coefficients(self, self.dofsl, idx)

    @staticmethod
    def local_expansion_by_logical_pure(
        variables_pytree: Any,
        dofsl: scimba.xp.ndarray,
        cell_idx: int,
        x_hat: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """The field at a unit-cell point, through ``local_basis_by_logical``.

        No cell map nor inverse: a polynomial of ``x_hat``, what a Newton in
        reference coordinates differentiates (``critical_points``).

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read.
            cell_idx: The cell.
            x_hat: Unit-cell point, ``(dim,)``.

        Returns:
            Field value, ``(nb_variables,)``.
        """
        basis = variables_pytree.trial_basis
        theta = type(variables_pytree).cell_coefficients(
            variables_pytree, dofsl, cell_idx
        )
        values = basis.local_basis_by_logical(x_hat, cell_idx, basis.mesh)
        return scimba.xp.einsum("iv,iv->v", theta, values)

    def critical_points(
        self,
        box: Any = None,
        spacing: Any = None,
        inside: Any = None,
        seeds: Any = None,
        *,
        cells: Any = None,
        n_newton: int = 8,
        component: int = 0,
    ) -> Any:
        """The critical points of the field, one Newton per cell.

        The signature every field shares (approximation spaces search a grid
        of ``box`` with step ``spacing`` from ``seeds``); here the cells are
        the search, so those three are not needed. See
        :func:`~scimba_jax.linear_approximation.variables.critical_points.
        cellwise_critical_points`.

        Args:
            box: Unused (the cells are the search).
            spacing: Unused.
            inside: ``(n, dim) -> (n,)`` booleans: only points inside count.
            seeds: Unused.
            cells: The cells to search, or None for all.
            n_newton: Newton iterations per cell.
            component: Which component of a vector field.

        Returns:
            The candidates (a ``CriticalPoints``), differentiable in ``dofsl``
            through their values.
        """
        from scimba_jax.linear_approximation.variables.critical_points import (
            cellwise_critical_points,
        )

        del box, spacing, seeds
        found = cellwise_critical_points(
            self, self.dofsl, cells, n_newton, component=component
        )
        if inside is None:
            return found
        return found._replace(found=found.found & inside(found.x))

    # ========== Classical (no post-processing) ==========

    def _classical_local_evaluate(self, point: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Non-differentiable local evaluation (uses self)."""
        return self._classical_local_evaluate_pure(self, self.dofsl, point)

    @staticmethod
    def _classical_local_evaluate_pure(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable value at one point, located by ``locate_pointwise``."""
        cell_idx, x_hat, _ = variables_pytree.mesh.locate_pointwise(point)
        return _cell_value(variables_pytree, dofsl, cell_idx, point, x_hat)

    @staticmethod
    def evaluate_at_unit_point_pure(
        variables_pytree: Any,
        dofsl: scimba.xp.ndarray,
        cell_idx: Any,
        x_hat: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Value at the unit-cell point ``x_hat`` of cell ``cell_idx``, no location.

        Args:
            variables_pytree: The variables, possibly traced.
            dofsl: The DOFs to read.
            cell_idx: The cell (may be traced).
            x_hat: The point in the unit cell, ``(dim,)``.

        Returns:
            The value, ``(nb_variables,)``.
        """
        point = variables_pytree.mesh._cell_forward(cell_idx)(x_hat)
        return _cell_value(variables_pytree, dofsl, cell_idx, point, x_hat)

    def _classical_evaluate(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Non-differentiable version of evaluate (uses self)."""
        return _classical_evaluate_compiled(self, scimba.xp.asarray(inputs))

    def _classical_evaluate_quad(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return self._classical_evaluate_quad_pure(self, inputs)

    # ========== Local post-processing ==========

    @staticmethod
    def _apply_op(
        variables_pytree: Any,
        theta: scimba.xp.ndarray,
        cell_idx: int,
        pt: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """``Op(u_theta)`` at one point of one cell."""
        dim = (
            getattr(variables_pytree.mesh, "ambient_dim", None)
            or variables_pytree.mesh.dim
        )

        def fn(vp, x_pt):
            b = vp.trial_basis(cell_idx, x_pt[scimba.xp.newaxis, :])
            return scimba.xp.einsum("iv,qiv->qv", theta, b)[0]

        op = variables_pytree.post_processing
        projection = None
        if not op.pointwise:
            from scimba_jax.linear_approximation.variables.variables_dg import (
                cell_projection,
            )

            projection = cell_projection(lambda vp: vp, cell_idx)
        op_fn, _ = apply_post_processing(
            op,
            variables_pytree.trial_basis,
            dim,
            fn,
            lambda vp: vp.post_processing,
            projection,
        )
        return op_fn(variables_pytree, pt)

    def _local_postprocessing_local_evaluate(
        self, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Non-differentiable local evaluation with post-processing (uses self)."""
        return self._local_postprocessing_local_evaluate_pure(self, self.dofsl, point)

    @staticmethod
    def _local_postprocessing_local_evaluate_pure(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable value with post-processing at one point."""
        cls = type(variables_pytree)
        # a scalar cell index for a single point
        _, cell_idx = variables_pytree.mesh.find_cell_index(point[scimba.xp.newaxis, :])
        theta = cls.cell_coefficients(variables_pytree, dofsl, cell_idx)
        return cls._apply_op(variables_pytree, theta, cell_idx, point)

    def _local_postprocessing_evaluate(
        self, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Non-differentiable evaluation with post-processing (uses self)."""
        return _postprocessing_evaluate_compiled(self, scimba.xp.asarray(inputs))

    @staticmethod
    def _local_postprocessing_evaluate_pure(
        variables_pytree: Any, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable version: takes variables_pytree as argument."""
        cls = type(variables_pytree)
        _, cell_indices = variables_pytree.mesh.find_cell_index(inputs)

        def func(cell_idx, pt):
            dofsl = variables_pytree.dofsl
            theta = cls.cell_coefficients(variables_pytree, dofsl, cell_idx)
            return cls._apply_op(variables_pytree, theta, cell_idx, pt)

        return scimba.vmap(func, in_axes=(0, 0))(cell_indices, inputs)

    def _local_postprocessing_evaluate_quad(
        self, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Non-differentiable evaluation with post-processing at quadrature points."""
        return _postprocessing_evaluate_quad_compiled(self, scimba.xp.asarray(inputs))

    @staticmethod
    def _local_postprocessing_evaluate_quad_pure(
        variables_pytree: Any, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable version: takes variables_pytree as argument."""
        cls = type(variables_pytree)

        def func(cell_idx, inputs):
            dofsl = variables_pytree.dofsl
            theta = cls.cell_coefficients(variables_pytree, dofsl, cell_idx)
            return scimba.vmap(
                lambda pt: cls._apply_op(variables_pytree, theta, cell_idx, pt)
            )(inputs)

        return scimba.vmap(func, in_axes=(0, 0))(
            scimba.xp.arange(variables_pytree.mesh.n_cells_total), inputs
        )

    def _projector_with_local_postprocessing(self, f: Callable) -> scimba.xp.ndarray:
        """Non-differentiable projector with local post-processing (uses self)."""
        return self._projector_with_local_postprocessing_pure(self, f)
