"""CG-FEM scheme on one approximation space, with the single-array API.

Every term is written in ``EllipticFEscheme``; this subclass keeps DOFs
``(n_nodes, width)``, element matrices ``(n_cells, k, o, k, o)`` and
``scheme.variables``.
"""

import copy
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
    EllipticFEscheme,
    _dirichlet_slopes,
    _GatheredSpace,
    blended_projector,
    cell_products,
    galerkin_column_scale,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
    _lift_dirichlet as _lift_dirichlet_spaces,
)
from scimba_jax.linear_approximation.galerkin.fem.stencil import (
    StencilBlock,
    dense_blocks,
)
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    MaterialisingProjector,
    SumFactorisedOperator,
    kronecker_coarsening,
)
from scimba_jax.linear_approximation.galerkin.galerkin import element_blocks
from scimba_jax.linear_approximation.galerkin.projection import CellProjector
from scimba_jax.linear_approximation.scheme_api import OneArrayScheme
from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamFieldFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    split_space_key,
)
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.scimba_pytree import StaticRef

_MS = EllipticFEscheme


def _from_wrapped_blocks(name: str, core: str | None = None) -> staticmethod:
    """``_MS.<core>`` on one-array blocks, ``None`` if a subclass owns its COO."""

    def method(scheme_pytree: Any, blocks: Any, *args: Any) -> Any:
        own = EllipticFEschemeMonoSpace.coo_from_blocks
        if type(scheme_pytree).coo_from_blocks is not own:
            return None
        return getattr(_MS, core or name)(scheme_pytree, ((blocks,),), *args)

    method.__name__ = name
    return staticmethod(method)


def _lift_dirichlet(scheme_pytree: Any, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Substitute the Dirichlet data into the constrained DOFs of the one space."""
    return _lift_dirichlet_spaces(scheme_pytree, [dofsl])[0]


def _dirichlet_slope(scheme_pytree: Any, shape: tuple) -> scimba.xp.ndarray:
    """The linear part of :func:`_lift_dirichlet`: ``lift(u) = lift(0) + slope * u``."""
    return _dirichlet_slopes(scheme_pytree, [shape])[0]


class EllipticFEschemeMonoSpace(OneArrayScheme, EllipticFEscheme):
    """CG-FEM scheme on one continuous finite element space.

    Dirichlet is imposed strongly by lifting; Neumann and Robin by their face
    integral.

    Args:
        pde: The physical model.
        variables: The continuous finite element space (``VariablesFE`` or
            ``VariablesVectorElement``).
        boundary_scale: One factor per boundary condition (registration
            order) or a ``BoundaryScale``; ``None`` means all ones.
        linearization: ``"blocks"`` (the linearisation stored: element
            matrices, or factorised on a tensor space; also for ``None``) or
            ``"jvp"`` (quadrature redone at every product).
        assembly: ``"auto"`` (default, fast engine where it applies),
            ``"general"``, or ``None`` for the class default.
    """

    #: The single-array API (see ``scheme_api.is_multi_space``).
    SINGLE_SPACE_API = True

    #: The residual is not jitted (keeps the ``JetOrderError`` fallback alive).
    _JIT_ASSEMBLY = False

    def __init__(
        self,
        pde: AbstractWeakForm,
        variables: VariablesFE,
        boundary_scale: Any = None,
        linearization: str | None = None,
        assembly: str | None = None,
    ):
        super().__init__(
            pde,
            [variables],
            linearization=linearization,
            assembly=assembly,
            boundary_scale=boundary_scale,
        )

    # -- The one space, and what derives from it ------------------------------

    @property
    def _boundary_node_indices(self) -> np.ndarray:
        """Indices of the nodes of the whole boundary."""
        return self._bnd_aux_cache["bnd_nodes"][0][0][1].array

    @property
    def _boundary_node_positions(self) -> scimba.xp.ndarray:
        """Positions of the nodes of the whole boundary."""
        return self._bnd_positions[0][0]

    def _boundary_nodes(self, name: str = "boundary") -> tuple[np.ndarray, Any]:
        """Nodes of a named boundary, as prepared at construction."""
        return self._bnd_nodes[0][name]

    # -- The trial and test functions: overridable one-space hooks -----------

    def _as_param_function(
        self, fn: Any
    ) -> ParamScalarFunction | ParamFieldFunction | ParamVecFunction:
        """Wrap a local evaluation in the ParamFunction class its basis calls for."""
        dims = {"x": self.variables.mesh.dim, "mu": 0}
        basis_type = self.variables.trial_basis.basis_type
        if basis_type == "scalar":
            return ParamScalarFunction(dims=dims, fn=fn, f_type="x")
        if basis_type == "field":
            return ParamFieldFunction(dims=dims, fn=fn, f_type="x")
        return ParamVecFunction(size=self.out_dim, dim=dims, fn=fn, f_type="x")

    def local_variables(
        self,
        idx: int,
        dofsl: scimba.xp.ndarray | None = None,
        x_hat: scimba.xp.ndarray | None = None,
        geom: Any = None,
        dofsl_is_gathered: bool = False,
    ) -> Any:
        """The FE unknown on cell ``idx``, as a ParamFunction of ``(scheme, x)``.

        Args:
            idx: Cell index.
            dofsl: Global DOFs ``(n_nodes, width)``; ``None`` reads the
                variables' own.
            x_hat: Optional unit-cell point; given, the bases skip the inverse map.
            geom: Precomputed geometry, if any.
            dofsl_is_gathered: If True, ``dofsl`` holds this cell's coefficients
                ``(nb_basis, width)`` and the gather is skipped.

        Returns:
            The unknown, with its ``freeze("dofsl")`` variant registered.
        """
        theta = _GatheredSpace(dofsl) if dofsl_is_gathered else dofsl
        return _MS._space_functions(self, idx, [theta], x_hat, geom)[0]

    def local_test_basis(
        self,
        idx: int,
        i: int,
        x_hat: scimba.xp.ndarray | None = None,
        geom: Any = None,
    ) -> Any:
        """The i-th test basis function on cell idx.

        Args:
            idx: Cell index.
            i: Index of the test basis function.
            x_hat: Optional unit-cell point the evaluation is centred on.
            geom: Precomputed geometry, if any.

        Returns:
            The test function, as a ParamFunction.
        """
        return _MS.local_test_basis_for_equation(self, 0, idx, i, x_hat, geom)

    def local_test_field(
        self,
        idx: int,
        c: scimba.xp.ndarray,
        x_hat: scimba.xp.ndarray | None = None,
        geom: Any = None,
    ) -> Any:
        """Test field with coefficients c: w_c(x) = sum_j c_j phi_j(x).

        Args:
            idx: Cell index.
            c: Test coefficients, shape (nb_basis,).
            x_hat: Optional unit-cell point the evaluation is centred on.
            geom: Precomputed geometry, if any.

        Returns:
            The test field, as a ParamFunction.
        """
        return _MS.local_test_field_for_equation(self, 0, idx, c, x_hat, geom)

    # The engine reads the three hooks above, so subclasses can override them.

    def local_variables_for_equation(  # noqa: D102
        self, eq_idx, cell_idx, dofsl_list, x_hat=None, geom=None
    ):
        theta = dofsl_list[0]
        if isinstance(theta, _GatheredSpace):
            return self.local_variables(
                cell_idx, theta.theta, x_hat, geom, dofsl_is_gathered=True
            )
        return self.local_variables(cell_idx, theta, x_hat, geom)

    def local_test_basis_for_equation(  # noqa: D102
        self, eq_idx, cell_idx, j, x_hat=None, geom=None
    ):
        return self.local_test_basis(cell_idx, j, x_hat, geom)

    def local_test_field_for_equation(  # noqa: D102
        self, eq_idx, cell_idx, c, x_hat=None, geom=None
    ):
        return self.local_test_field(cell_idx, c, x_hat, geom)

    # -- Local terms, in the one-array spelling -------------------------------

    def assembly_local_volume_terms(
        self, dofsl: scimba.xp.ndarray, g: int
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        """Bilinear and linear volume terms for the (cell, j) pair ``g``.

        Args:
            dofsl: Global DOF array of shape ``(n_nodes_total, width)``.
            g: Global index into the (cell, local_basis) pairs.

        Returns:
            ``(b_integral, l_integral)``, each of shape ``(width,)``.
        """
        return self._assembly_local_volume_terms_pure(self, dofsl, g)

    @staticmethod
    def _assembly_local_volume_terms_pure(  # noqa: D102
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, g: int
    ):
        return _MS._assembly_local_volume_terms_pure(scheme_pytree, [dofsl], 0, g)

    @staticmethod
    def _assembly_local_volume_cell_pure(
        scheme_pytree: Any,
        dofsl: scimba.xp.ndarray,
        cell_idx: int,
        dofsl_is_gathered: bool = False,
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        """All nb_basis (bilinear, linear) volume integrals of one cell."""
        theta = _GatheredSpace(dofsl) if dofsl_is_gathered else dofsl
        return _MS._assembly_local_volume_cell_pure(scheme_pytree, [theta], 0, cell_idx)

    @staticmethod
    def _assembly_local_boundary_face_pure(
        scheme_pytree: Any,
        dofsl: scimba.xp.ndarray,
        idf: int,
        bc: Any,
        name: str,
        dofsl_is_gathered: bool = False,
    ) -> scimba.xp.ndarray:
        """Face integral of one boundary weak form on one boundary face."""
        theta = _GatheredSpace(dofsl) if dofsl_is_gathered else dofsl
        return _MS._assembly_local_boundary_face_pure(
            scheme_pytree, [theta], idf, bc, name, 0
        )

    # -- Blocks, in the one-array spelling ------------------------------------

    @staticmethod
    def element_matrices(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ) -> scimba.xp.ndarray:
        """The element matrices at ``dofsl``.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl: Global DOF array ``(n_nodes, width)``.
            chunk: Cells per batch; ``None`` means ``resolve_block_chunk``.

        Returns:
            ``(n_cells, nb_basis, width, nb_basis, width)``.
        """
        return element_blocks(EllipticFEschemeMonoSpace, scheme_pytree, dofsl, chunk)

    @staticmethod
    @scimba.torch_compile_site
    def linearisation_blocks_and_residual(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The blocks a block linearisation stores, and the residual.

        A tensor space's blocks factorised (``SumFactorisedOperator``), else the
        element matrices of :meth:`element_matrices_and_residual`.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl: Global DOF array ``(n_nodes, width)``.
            chunk: Cells per batch.

        Returns:
            ``(blocks, residual)``.
        """
        blocks, residual = _MS.linearisation_blocks_and_residual.core(
            scheme_pytree, dofsl, chunk
        )
        return blocks[0][0], residual

    @staticmethod
    @scimba.torch_compile_site
    def element_matrices_and_residual(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        """The element matrices and the residual at ``dofsl``, from one trace.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl: Global DOF array ``(n_nodes, width)``.
            chunk: Cells per batch; ``None`` means ``resolve_block_chunk``,
                ``0`` all cells at once.

        Returns:
            ``(blocks, residual)``: blocks ``(n_cells, k, width, k, width)``,
            ``[c, i, a, j, b] = d row (i, a) / d coeff (j, b)``; residual flat.
        """
        blocks, residual = _MS.element_matrices_and_residual.core(
            scheme_pytree, dofsl, chunk
        )
        return blocks[0][0], residual

    @staticmethod
    def block_operator(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ):
        """The Jacobian at ``dofsl``, assembled once in blocks, as ``x -> J x``.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl: Where to linearise.
            chunk: See :meth:`element_matrices`.

        Returns:
            ``x -> J x`` on arrays shaped like ``dofsl``.
        """
        blocks = EllipticFEschemeMonoSpace.element_matrices(scheme_pytree, dofsl, chunk)
        return lambda x: EllipticFEschemeMonoSpace._block_apply(
            scheme_pytree, blocks, x
        )

    @staticmethod
    def _block_apply(
        scheme_pytree: Any, blocks: scimba.xp.ndarray, x: scimba.xp.ndarray
    ):
        """``J x`` from already assembled element matrices."""
        return _MS._block_apply.core(scheme_pytree, ((blocks,),), x).reshape(x.shape)

    @staticmethod
    def _raw_block_apply(
        scheme_pytree: Any, blocks: scimba.xp.ndarray, x: scimba.xp.ndarray
    ):
        """The block product without the Dirichlet rows."""
        connectivity = scheme_pytree.variables.connectivity
        n_nodes, out_dim = x.shape
        if isinstance(blocks, (SumFactorisedOperator, StencilBlock)):
            out = blocks.apply(x, connectivity)
        else:
            local = cell_products(blocks, x[connectivity])
            out = scimba.at(scimba.xp.zeros((n_nodes, out_dim)))[
                connectivity.reshape(-1)
            ].add(local.reshape(-1, out_dim))
        # The nonlocal boundary terms, which no element matrix holds.
        if scheme_pytree._nonlocal:
            out = _MS._add_nonlocal_terms(
                scheme_pytree, _dirichlet_slope(scheme_pytree, x.shape) * x, out
            )
        return out

    @staticmethod
    def block_row_apply(
        scheme_pytree: Any,
        blocks: scimba.xp.ndarray,
        x: scimba.xp.ndarray,
        row: int,
        cols: tuple | None = None,
    ):
        """One component of ``J x``, columns restricted (for component-wise smoothers).

        Args:
            scheme_pytree: This scheme, possibly traced.
            blocks: What :meth:`element_matrices` returned.
            x: The direction, shaped like ``dofsl``.
            row: The component of the product to compute.
            cols: The components of ``x`` to multiply by; all of them if None.

        Returns:
            ``(J x)[:, row]``, shape ``(n_nodes,)``.
        """
        connectivity = scheme_pytree.variables.connectivity
        n_nodes = x.shape[0]
        blocks = dense_blocks(blocks)  # a component's rows: the element matrices
        if isinstance(blocks, SumFactorisedOperator):
            # the columns outside `cols` are zeroed before the product
            if cols is not None:
                keep = np.zeros(x.shape[1])
                keep[np.asarray(tuple(int(c) for c in cols), dtype=int)] = 1.0
                x_cols = x * scimba.xp.asarray(keep, dtype=x.dtype)
            else:
                x_cols = x
            out = blocks.apply(x_cols, connectivity)[:, row]
            return _MS._dirichlet_blend(scheme_pytree, 0, x[:, row], out)
        sub = blocks[:, :, row]
        if cols is None:
            gathered = x[connectivity]
        else:
            cols = tuple(int(c) for c in cols)
            sub = sub[:, :, :, cols]
            # Sliced before the gather: the gather is the expensive half.
            gathered = x[:, cols][connectivity]
        local = cell_products(sub, gathered)
        out = scimba.at(scimba.xp.zeros((n_nodes,)))[connectivity.reshape(-1)].add(
            local.reshape(-1)
        )
        # The kernel acts on each component alike: component `row` of the
        # nonlocal term reads column `row` of x only.
        if scheme_pytree._nonlocal and (cols is None or row in cols):
            column = x[:, row : row + 1]
            slope = _dirichlet_slope(scheme_pytree, column.shape)
            out = _MS._add_nonlocal_terms(scheme_pytree, slope * column, out[:, None])[
                :, 0
            ]
        return _MS._dirichlet_blend(scheme_pytree, 0, x[:, row], out)

    @staticmethod
    def coo_from_blocks(
        scheme_pytree: Any, blocks: scimba.xp.ndarray
    ) -> tuple[scimba.xp.ndarray, np.ndarray, np.ndarray]:
        """The Jacobian as ``(values, rows, cols)`` triplets, straight from the blocks.

        Args:
            scheme_pytree: This scheme, possibly traced.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            ``(values, rows, cols)``, flat DOF indices (node * width + comp).
        """
        return _MS.coo_from_blocks.core(scheme_pytree, ((blocks,),))

    # ``A[I, I]`` per patch, Kronecker patch solves, the global fast
    # diagonalisation (data, plan), the diagonal: see ``EllipticFEscheme``.
    patch_blocks_from_blocks = _from_wrapped_blocks("patch_blocks_from_blocks")
    patch_fast_diagonalisation_from_blocks = _from_wrapped_blocks(
        "patch_fast_diagonalisation_from_blocks"
    )
    global_fast_diagonalisation_from_blocks = _from_wrapped_blocks(
        "global_fast_diagonalisation_from_blocks"
    )
    global_fast_diagonalisation_plan = _from_wrapped_blocks(
        "global_fast_diagonalisation_plan"
    )
    diagonal_from_blocks = _from_wrapped_blocks(
        "diagonal_from_blocks", "_diagonal_from_blocks"
    )

    @staticmethod
    def _linearize_scheme(scheme_pytree: Any, dofsl: scimba.xp.ndarray):
        """The residual and the operator, the way ``linearization`` says."""
        residual, operator = _MS._linearize_scheme.core(scheme_pytree, dofsl)
        if scheme_pytree.linearization != "blocks":
            return residual, operator
        if isinstance(operator, BlockMatvec):
            # kept whole: its `coo()` is what a preconditioner extracts blocks
            # from (wrapped in a lambda, a Schwarz preconditioner probed)
            return residual, operator
        return residual, lambda x: operator(x).reshape(x.shape)

    # -- Multigrid: a vector element projects its boundary rows ---------------

    @staticmethod
    def galerkin_projector(
        fine_blocks: scimba.xp.ndarray,
        prolongation: tuple,
        coarse_scheme: Any,
        fine_scheme: Any = None,
        multiplicity: np.ndarray | None = None,
    ) -> CellProjector:
        """The projector ``P^T K P`` of this scheme's element matrices, cell by cell.

        A nodal space leaves its Dirichlet rows to the coarse scheme; a vector
        element projects the whole blended fine operator ``P^T (M K + (I - M)) P``.

        Args:
            fine_blocks: What :meth:`element_matrices` returned on the fine
                level; only its shape is read here.
            prolongation: ``transfer.local_prolongation()``.
            coarse_scheme: The coarse scheme, for its cell count and space.
            fine_scheme: The fine scheme; required for a vector element.
            multiplicity: Cells sharing each fine DOF, ``(n_fine,)``; by default
                counted on this scheme's connectivity (a block container counts
                over all its patches).

        Returns:
            A :class:`~scimba_jax.linear_approximation.galerkin.projection.
            CellProjector`, ``fine_blocks -> coarse_blocks``.

        Raises:
            ValueError: If a vector element is coarsened without its fine
                scheme.
        """
        fine_blocks = dense_blocks(fine_blocks)
        per_cell, parent = prolongation
        n_coarse = int(coarse_scheme.variables.connectivity.shape[0])
        if isinstance(fine_blocks, SumFactorisedOperator):
            # constant coefficients: the coarse operator factorised too
            coarsening = kronecker_coarsening(fine_blocks, coarse_scheme)
            if coarsening is not None:
                return coarsening
            # else the fine element matrices made from the factorised ones
            if fine_scheme is None:
                raise ValueError(
                    "Galerkin coarsening of factorised blocks needs the fine scheme."
                )
            return MaterialisingProjector(
                CellProjector(
                    per_cell,
                    per_cell,
                    parent,
                    n_coarse,
                    column_scale=galerkin_column_scale(coarse_scheme, 0, parent),
                ),
                fine_scheme.variables.connectivity,
            )
        if getattr(coarse_scheme.variables.trial_basis, "dof_layout", None) is None:
            return CellProjector(
                per_cell,
                per_cell,
                parent,
                n_coarse,
                column_scale=galerkin_column_scale(coarse_scheme, 0, parent),
            )
        if fine_scheme is None:
            raise ValueError(
                "Galerkin coarsening of a vector element projects the fine "
                "boundary rows and needs the fine scheme."
            )
        # Fine rows are `(1 - s) K + s I`; a shared DOF's identity is split
        # between its cells.
        n_fine, out_dim = fine_scheme.variables.dofsl.shape
        return blended_projector(
            per_cell,
            per_cell,
            parent,
            n_coarse,
            fine_scheme.variables.connectivity,
            dirichlet_row_scale(fine_scheme, n_fine),
            out_dim,
            True,
            multiplicity,
        )

    @staticmethod
    def galerkin_projector_without_prolongation(
        fine_blocks: Any, coarse_scheme: Any
    ) -> Any:
        """The Galerkin projector when it needs no cell matrices of ``P``, or ``None``.

        Factorised Kronecker blocks: the coarse level is factorised with the
        same ``D`` (``sum_factorisation.KroneckerCoarsening``).

        Args:
            fine_blocks: The fine level's blocks.
            coarse_scheme: The coarse scheme.

        Returns:
            The projector, or ``None``.
        """
        return kronecker_coarsening(fine_blocks, coarse_scheme)

    @staticmethod
    def galerkin_blocks(
        fine_blocks: scimba.xp.ndarray,
        prolongation: tuple,
        coarse_scheme: Any,
        fine_scheme: Any = None,
    ) -> scimba.xp.ndarray:
        """The coarse element matrices ``P^T A_h P``, by :meth:`galerkin_projector`.

        Args:
            fine_blocks: What :meth:`element_matrices` returned on the fine
                level.
            prolongation: ``transfer.local_prolongation()``.
            coarse_scheme: The coarse scheme.
            fine_scheme: The fine scheme.

        Returns:
            Coarse blocks, ``(n_coarse_cells, k, width, k, width)``.
        """
        return EllipticFEschemeMonoSpace.galerkin_projector(
            fine_blocks, prolongation, coarse_scheme, fine_scheme
        )(fine_blocks)

    # -- Solve hooks ------------------------------------------------------------


def dirichlet_row_scale(scheme: Any, n_dofs: int) -> np.ndarray:
    """The blend ``s`` of every DOF's row, ``(1 - s) K + s I``, all conditions composed.

    A DOF held by several Dirichlet conditions (two sides meeting at a
    corner, a 3D edge on two faces, a whole boundary and one of its sides)
    gets ``s = 1 - prod_k (1 - s_k)``, the composition the residual applies
    (``coo_from_blocks``): independent of the conditions' order. It used to be
    overwritten condition by condition (the last key won).

    Args:
        scheme: A one-space FE scheme.
        n_dofs: Number of DOFs of its space.

    Returns:
        ``(n_dofs,)``, 0 on a free DOF.
    """
    keep = np.ones(n_dofs)
    for name, bc in scheme.pde.boundary_conditions.items():
        if isinstance(bc, Dirichlet):
            nodes = np.asarray(scheme._boundary_nodes(name)[0])
            keep[nodes] *= 1.0 - float(scheme.boundary_scale[name])
    return 1.0 - keep


class SpaceView(EllipticFEschemeMonoSpace):
    """One space of a multi-space scheme under the one-array API (`as_space_view`).

    For what a conforming container reads of a patch's space: its DOF
    layout, its Dirichlet sites and data, its evaluation. A view carries the
    multi-space model's weak form, so it is not assembled on its own.

    Attributes:
        view_space: The space of the multi-space scheme this view shows.
    """

    #: Which space of the multi-space scheme this is (static).
    view_space: int = 0

    def _resolve_key(self, key: str) -> list[tuple[int, str]]:
        """``"<s>/<side>"`` and ``"<side>"`` name this view's one space."""
        space, side = split_space_key(key)
        if space is not None and int(space) != self.view_space:
            raise KeyError(
                f"boundary key {key!r} names space {space}; this view shows "
                f"space {self.view_space}."
            )
        return [(0, side)]


#: One filtered model per (model, space), so that the views of one model share it.
_SPACE_MODELS = BoundedCache(64)


def space_model(model: Any, space: int) -> Any:
    """``model`` with the Dirichlet conditions on ``space`` only, keys unchanged.

    A key without a space (``"west"``) holds every space and is kept. A
    shallow copy: the weak forms and the conditions are the model's own
    objects. One copy per concrete (model, space), shared by every caller.

    Args:
        model: A multi-space model.
        space: The space.

    Returns:
        The filtered model.
    """
    concrete = not any(
        scimba.is_tracing(leaf) for leaf in scimba.tree_util.tree_leaves(model)
    )
    key = (id(model), int(space))
    held = _SPACE_MODELS.get(key) if concrete else None
    if held is not None and held[0] is model:
        return held[1]
    out = copy.copy(model)
    out.boundary_conditions = {
        name: condition
        for name, condition in model.boundary_conditions.items()
        if isinstance(condition, Dirichlet)
        and split_space_key(name)[0] in (None, str(int(space)))
    }
    if concrete:
        _SPACE_MODELS[key] = (model, out)
    return out


def as_space_view(scheme: Any, space: int) -> "SpaceView":
    """Space ``space`` of a multi-space scheme, as a one-space scheme on the same data.

    Attribute selection only (works on a group-stacked scheme, adds no
    leaf): the space's variables, its boundary nodes and their positions,
    the full ``BoundaryScale`` (looked up by name) and a model holding only
    the Dirichlet conditions on that space (:func:`space_model`, original
    keys). The view never prepares a fast-assembly plan and carries none of
    the scheme's (no duplicated leaves).

    Args:
        scheme: An ``EllipticFEscheme`` with several spaces (or a stack of them).
        space: The space.

    Returns:
        A :class:`SpaceView`.

    Raises:
        ValueError: If ``space`` is not a space of the scheme.
    """
    space = int(space)
    if not 0 <= space < scheme.n_spaces:
        raise ValueError(f"space {space} of a scheme with {scheme.n_spaces} spaces.")
    out = copy.copy(scheme)
    out.__class__ = SpaceView
    out.view_space = space
    held = scheme.__dict__.get("_pde")
    model = space_model(scheme.pde, space)
    out._pde = StaticRef(model) if isinstance(held, StaticRef) else model
    out.variables_list = [scheme.variables_list[space]]
    out.equation_spaces = [0]
    out.out_dims = (scheme.out_dims[space],)
    out.component_offsets = (0,)
    out.total_out_dim = scheme.out_dims[space]
    out._dof_sizes = (scheme._dof_sizes[space],)
    out._dof_shapes = (scheme._dof_shapes[space],)
    out._dof_splits = ()
    out._bnd_aux_cache = {"bnd_nodes": (scheme._bnd_aux_cache["bnd_nodes"][space],)}
    out._bnd_positions = (scheme._bnd_positions[space],)
    out._nonlocal = ()
    # no plan of its own, and none of the scheme's (its leaves stay there)
    out._fast_plan, out._fast_refs = None, None
    out._sumfact_plan, out._sumfact_geometry = None, None
    out._skip_preparation, out._prepared = True, False
    out.stored_blocks, out.stored_residual = None, None
    out.__dict__.pop("given_dirichlet_dofs", None)
    return out
