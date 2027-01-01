"""CG-FEM scheme on one or several approximation spaces sharing one mesh.

Each space (``VariablesFE``, ``VariablesVectorElement``) has its own basis on
the same refinement. ``EllipticFEschemeMonoSpace`` is the one-space case with
a single-array API. Boundary keys name the space and the side (``"1/east"``);
a key without a space applies to every space.
"""

from __future__ import annotations

import copy
import functools
import math
import types
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.galerkin.fem import (
    sum_factorisation,
    tensor_assembly,
)
from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
    FastAssembly,
)
from scimba_jax.linear_approximation.galerkin.fem.stencil import (
    StencilBlock,
    dense_blocks,
)
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    MaterialisingProjector,
    SumFactorisedOperator,
)
from scimba_jax.linear_approximation.galerkin.galerkin import (
    LOCAL_JACOBIAN_MIN_RATIO,
    Galerkin,
    _chunked_map,
    blocks_and_rows,
    check_same_refinement,
    differentiates_pre_computation,
    element_blocks,
    forward_parameter_jacobian,
    has_pre_computation,
    local_parameter_jacobian,
    refuse_blocks_with_global_derivative,
    resolve_block_chunk,
    with_pre_computation,
)
from scimba_jax.linear_approximation.galerkin.jet_probe import JetOrderError
from scimba_jax.linear_approximation.galerkin.nonlocal_boundary import (
    build_nonlocal_operators,
)
from scimba_jax.linear_approximation.galerkin.projection import (
    CellProjector,
    MultiSpaceProjector,
)
from scimba_jax.linear_approximation.scheme_api import (
    SpaceList,
    one_array_dispatch,
)
from scimba_jax.linear_approximation.transfer.hierarchy import BlockMatvec
from scimba_jax.physical_models.abstract_weak_form import (
    AbstractWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    BoundaryScale,
    Dirichlet,
    NonlocalBoundaryWeakForm,
    boundary_faces,
    make_boundary_scale,
)
from scimba_jax.utils.batched_bricks import element_apply
from scimba_jax.utils.indexing import rows_add_in_bounds, rows_in_bounds
from scimba_jax.utils.padded_batch import is_concrete
from scimba_jax.utils.scimba_pytree import _HashableArray, dynamic


@functools.partial(scimba.jit, static_argnums=0)
def _blend_coo_values(
    n_dof: int,
    values: scimba.xp.ndarray,
    rows: np.ndarray,
    diag: np.ndarray,
    held_dofs: tuple,
    scales: tuple,
) -> scimba.xp.ndarray:
    """The COO values with the Dirichlet blends applied, plus the diagonal entries."""
    factor = scimba.xp.ones((n_dof,))
    for dofs, s in zip(held_dofs, scales):
        factor = scimba.at(factor)[dofs].multiply(1.0 - s)
    return scimba.xp.concatenate([values * factor[rows], 1.0 - factor[diag]])


def _with_stencil(scheme_pytree: Any, blocks: tuple) -> tuple:
    """The blocks of a scalar tensor space as a ``StencilBlock``, if asked for."""
    if getattr(scheme_pytree, "block_format", "dense") != "stencil":
        return blocks
    block = blocks[0][0]
    if not hasattr(block, "ndim"):  # factorised blocks: their own product
        return blocks
    return ((StencilBlock(block, scheme_pytree._stencil_layout),),)


def cell_products(
    blocks: scimba.xp.ndarray, x_local: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Each cell's matrix times its gathered vector, ``einsum("eiajb,ejb->eia")``.

    The trailing axes of ``blocks`` that ``x_local`` does not have are the rows
    (``(i, a)``, or ``(i,)`` for one component), the others the columns.

    Args:
        blocks: ``(n_cells, *rows, *cols)``.
        x_local: ``(n_cells, *cols)``.

    Returns:
        ``(n_cells, *rows)``.
    """
    n_cells = blocks.shape[0]
    rows = tuple(blocks.shape[1 : blocks.ndim - x_local.ndim + 1])
    # math.prod: dynamo traces np.prod into a tensor, and int() of it into a
    # data-dependent size, inside the compiled Krylov loop.
    flat = blocks.reshape(n_cells, math.prod(rows), -1)
    scalar = x_local.shape[-1] == 1 and (len(rows) < 2 or rows[-1] == 1)
    if scimba.get_backend() == "jax" and not scalar:
        # Several components: a broadcast product and a sum, one pass over the
        # blocks; the einsum's dot_general was 7-12x slower on CPU. The barrier
        # keeps the reduction out of what follows (a second term, the scatter):
        # fused with them it ran 2.7x slower (NOTES).
        out = scimba.lax.optimization_barrier(
            (flat * x_local.reshape(n_cells, 1, -1)).sum(-1)
        )
    else:
        out = scimba.xp.einsum("eij,ej->ei", flat, x_local.reshape(n_cells, -1))
    return out.reshape((n_cells,) + rows)


def _dirichlet_datum(
    scheme_pytree: Any, space: int, cond: Any, idx: Any, pos: Any
) -> scimba.xp.ndarray:
    """What a Dirichlet condition writes into the constrained DOFs ``idx``."""
    given = getattr(scheme_pytree, "given_dirichlet_dofs", None)
    if given is not None:
        return scheme_pytree._split_dofs(given)[space][idx]
    return scheme_pytree.variables_list[space].dirichlet_trace_values(
        cond.value, pos, indices=idx
    )


def _lift_dirichlet(scheme_pytree: Any, dofsl_list: list) -> list:
    """Substitute each space's Dirichlet data into its constrained DOFs."""
    lifted = list(dofsl_list)
    scale = scheme_pytree.boundary_scale
    for key, cond in scheme_pytree.pde.boundary_conditions.items():
        if not isinstance(cond, Dirichlet):
            continue
        for space, _side in scheme_pytree._resolve_key(key):
            idx, pos = scheme_pytree._bnd_nodes[space][key]
            values = _dirichlet_datum(scheme_pytree, space, cond, idx, pos)
            # Blended by the (dynamic) boundary_scale so that every patch
            # keeps one traced signature; looked up by name.
            lifted[space] = scimba.at(lifted[space])[idx].set(
                scale[key] * values + (1.0 - scale[key]) * lifted[space][idx]
            )
    return lifted


def _dirichlet_slopes(scheme_pytree: Any, shapes: list) -> list:
    """The linear part of :func:`_lift_dirichlet`, per space."""
    slopes = [scimba.xp.ones(shape) for shape in shapes]
    scale = scheme_pytree.boundary_scale
    for key, cond in scheme_pytree.pde.boundary_conditions.items():
        if not isinstance(cond, Dirichlet):
            continue
        for space, _side in scheme_pytree._resolve_key(key):
            idx = scheme_pytree._bnd_nodes[space][key][0]
            slopes[space] = scimba.at(slopes[space])[idx].set(
                (1.0 - scale[key]) * slopes[space][idx]
            )
    return slopes


def galerkin_row_scale(scheme: Any, space: int) -> np.ndarray:
    """The blend ``s`` of the rows of each node of ``space``, conditions composed.

    The rows are ``(1 - s) K + s I`` with ``s = 1 - prod_k (1 - s_k)`` over the
    Dirichlet conditions holding the node (``dirichlet_row_scale`` of the
    one-space scheme). Read on the host from concrete scales.

    Args:
        scheme: The (fine) scheme.
        space: The space of the rows.

    Returns:
        ``(n_nodes,)``, 0 on a free node.
    """
    keep = np.ones(int(scheme.variables_list[space].dofsl.shape[0]))
    for key, cond in scheme.pde.boundary_conditions.items():
        if not isinstance(cond, Dirichlet):
            continue
        for s, _side in scheme._resolve_key(key):
            if s == space:
                idx = np.asarray(scheme._bnd_nodes[s][key][0])
                keep[idx] *= 1.0 - float(np.asarray(scheme.boundary_scale[key]))
    return 1.0 - keep


def blended_projector(
    left: Any,
    right: Any,
    parent: Any,
    n_coarse: int,
    connectivity: Any,
    scale: np.ndarray,
    out_dim: int,
    diagonal: bool,
    multiplicity: np.ndarray | None = None,
) -> CellProjector:
    """The projector of the blended fine rows ``P_l^T (M K + (I - M)) P_r``.

    A level whose rows are projected whole (a vector element): the coarse
    scheme does not re-impose them (:meth:`EllipticFEscheme.galerkin_level_scheme`).
    The identity part only sits on a diagonal pair, split between the cells
    sharing each DOF.

    Args:
        left: The rows' prolongation.
        right: The columns' prolongation.
        parent: Fine cells' parents.
        n_coarse: Number of coarse cells.
        connectivity: The rows' fine connectivity.
        scale: ``(n_fine,)`` row blends (:func:`galerkin_row_scale`).
        out_dim: Components per DOF of the rows.
        diagonal: Whether the pair is ``(s, s)``.
        multiplicity: Cells sharing each fine DOF; counted on ``connectivity``
            by default.

    Returns:
        The projector.
    """
    connectivity = np.asarray(connectivity)
    if multiplicity is None:
        multiplicity = np.bincount(connectivity.reshape(-1), minlength=scale.shape[0])
    local_scale = scale[connectivity]
    local_weight = local_scale / np.maximum(multiplicity[connectivity], 1)
    return CellProjector(
        left,
        right,
        parent,
        n_coarse,
        local_scale=scimba.xp.asarray(local_scale),
        local_weight=scimba.xp.asarray(local_weight) if diagonal else None,
        out_dim=int(out_dim),
    )


def galerkin_column_scale(coarse_scheme: Any, space: int, parent: Any) -> Any:
    """The slopes ``prod (1 - s)`` of each fine cell's parent DOFs, or ``None``.

    The columns of the rediscretised blocks carry these slopes (the lifting:
    a Dirichlet column is zero), and a Galerkin level ``P^T K P`` must too,
    or its operator is not symmetric: free rows keep a coupling to the
    constrained columns, and a multiplicative smoother's transposed
    post-sweep writes into the constrained DOFs (NOTES, "Galerkin levels:
    constrained columns"). Read on the host from concrete scales.

    Args:
        coarse_scheme: The coarse scheme.
        space: The space of the columns.
        parent: ``(n_fine_cells,)`` each fine cell's coarse cell.

    Returns:
        ``(n_fine_cells, out_dim, 1, k_coarse)``, or ``None`` when no column
        is constrained.
    """
    variables = coarse_scheme.variables_list[space]
    shape = tuple(variables.dofsl.shape)
    slope = np.ones(shape)
    scale = coarse_scheme.boundary_scale
    for key, cond in coarse_scheme.pde.boundary_conditions.items():
        if not isinstance(cond, Dirichlet):
            continue
        for s, _side in coarse_scheme._resolve_key(key):
            if s != space:
                continue
            idx = np.asarray(coarse_scheme._bnd_nodes[s][key][0])
            slope[idx] *= 1.0 - float(np.asarray(scale[key]))
    if np.all(slope == 1.0):
        return None
    connectivity = np.asarray(variables.connectivity)[np.asarray(parent)]
    gathered = slope.reshape(shape[0], -1)[connectivity]  # (n_fine, k_c, o)
    return scimba.xp.asarray(np.transpose(gathered, (0, 2, 1))[:, :, None, :])


def _decorated(functions: Any) -> Any:
    """``functions`` with the normal and the local size, a tuple element-wise."""
    if isinstance(functions, tuple):
        return tuple(_decorated(f) for f in functions)
    return functions.with_normals().with_local_size()


def _side_positions(variables: Any, known: dict, idx: np.ndarray) -> Any:
    """The positions of the DOFs ``idx`` of a side, read off the whole boundary's."""
    every, positions = known["boundary"]
    if isinstance(positions, np.ndarray) and every.size and idx.size:
        order = np.argsort(every, kind="stable")
        where = order[np.clip(np.searchsorted(every[order], idx), 0, every.size - 1)]
        if np.array_equal(every[where], idx):
            return positions[where]
    return variables.boundary_dof_positions(idx)


class _GatheredSpace:
    """One space's DOFs in the current cell: ``dofsl[connectivity[c]]``.

    Any index returns the cell's coefficients, so a term can be differentiated
    with respect to them and the element matrix is ``(k, k)``.

    Args:
        theta: The cell's coefficients in this space, ``(nb_basis, width)``.
    """

    __slots__ = ("theta",)

    def __init__(self, theta: scimba.xp.ndarray):
        self.theta = theta

    def __getitem__(self, _idx: Any) -> scimba.xp.ndarray:
        return self.theta


def _as_block_tuple(blocks: Any) -> Any:
    """``((block,),)`` for one bare block (a stored mass), else ``blocks``."""
    return blocks if isinstance(blocks, (tuple, list)) else ((blocks,),)


class EllipticFEscheme(SpaceList, FastAssembly, Galerkin):
    """CG-FEM scheme where each variable group lives on its own basis.

    Args:
        pde: The physical model: its weak form reads one function per space
            (the function itself with one space), its boundary conditions are
            keyed ``"<space>/<side>"`` (or ``"<side>"`` for every space).
        variables_list: One ``VariablesFE`` (or ``VariablesVectorElement``)
            per approximation space, all on the same refinement of the
            domain; the bases may differ.
        equation_spaces: ``equation_spaces[k]`` is the space whose test basis
            integrates equation ``k``. Default: equation ``k`` on space ``k``.
        linearization: How a Krylov solve applies the Jacobian: ``"blocks"``
            (default, also for ``None``) stores the linearisation once (element
            matrices, or factorised on a tensor space), ``"jvp"`` recomputes
            the quadrature at every product (for a memory limit).
        assembly: ``"auto"`` (default) uses the fast engine where it applies,
            ``"general"`` always the cell-by-cell path, ``None`` the class
            default.
        boundary_scale: One factor per boundary condition, in registration
            order, or a ``BoundaryScale``; ``None`` means all ones. A 0
            releases a side without changing the traced signature.
        block_format: How a block linearisation stores the element matrices:
            ``"stencil"`` (also one array per offset of the tensor grid, which
            the product reads, ``stencil.py``), ``"dense"``, or ``None``: the
            basis's choice (the stencil on a scalar tensor space,
            ``tensor_assembly.block_format_of``).

    Raises:
        ValueError: If ``linearization`` is neither ``"jvp"`` nor ``"blocks"``,
            ``assembly`` neither ``"auto"`` nor ``"general"``, if the spaces
            do not share their refinement, or if a flux condition sits on a
            space that carries more (or fewer) than one equation.
        NotImplementedError: For a nonlocal boundary condition on a scheme
            with several spaces or equations.
    """

    _JIT_ASSEMBLY = True

    _MONO_SPACE = (
        "scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space",
        "EllipticFEschemeMonoSpace",
    )

    #: Mesh storage this scheme reads: volumes only (no interior face flux).
    STORAGE_NEEDS = "volumes"

    #: Two DOFs meet in the Jacobian only through a cell they share (read by
    #: the colouring of a coloured Jacobi, ``solvers.preconditioners``).
    JACOBIAN_COUPLES_FACES = False

    #: Cells per batch of :meth:`element_matrices`, at most (peak memory only).
    BLOCK_CHUNK: int = 512

    #: Jacobian columns pulled back per batch of the general path.
    BLOCK_COLUMNS: int = 4608

    #: Working memory of a batch of the general path, at most (see
    #: :meth:`block_column_bytes`; binds on 3D cells of many DOFs).
    BLOCK_BYTES: int = 256 << 20

    #: Assembles a :class:`~scimba_jax.physical_models.weak_boundary_conditions.
    #: NonlocalBoundaryWeakForm` (one space only; see :class:`Galerkin`).
    SUPPORTS_NONLOCAL_BOUNDARY = True

    #: The nonlocal boundary operators, built at construction.
    _nonlocal: tuple = ()

    #: Element matrices pinned by a time-stepper, and the residual at zero of
    #: an affine problem; children even when ``None``.
    stored_blocks = dynamic()
    stored_residual = dynamic()
    #: A constant load (flat, every space's rows) subtracted from the residual,
    #: before the Dirichlet rows: the known data of a time stage, assembled once.
    load = dynamic()

    def __init__(
        self,
        pde: AbstractWeakForm,
        variables_list: list,
        equation_spaces: list[int] | None = None,
        linearization: str | None = None,
        assembly: str | None = None,
        boundary_scale: Any = None,
        block_format: str | None = None,
    ):
        super().__init__(pde)
        self._init_fast(assembly)
        if linearization is None:
            linearization = tensor_assembly.default_linearization(
                variables_list, assembly
            )
        if linearization not in ("jvp", "blocks"):
            raise ValueError(
                f"linearization={linearization!r}: expected 'jvp' (a Jacobian-"
                "vector product per Krylov iteration, nothing stored) or "
                "'blocks' (the element matrices assembled once per "
                "linearisation, see element_matrices)."
            )
        self.linearization = linearization
        #: When set, a block linearisation applies these element matrices
        #: instead of assembling (an operator fixed across time steps).
        self.stored_blocks = None
        #: With ``stored_blocks``, ``F(0)`` of an affine problem:
        #: ``F(u) = stored_residual + J u``.
        self.stored_residual = None
        self.load = None
        if not isinstance(variables_list, (list, tuple)):
            # One space: the usual case, written without a list.
            variables_list = [variables_list]
        self.variables_list = list(variables_list)

        if equation_spaces is None:
            equation_spaces = list(range(self.n_spaces))
        self.equation_spaces = list(equation_spaces)

        check_same_refinement(self.variables_list)
        # The scheme requests the storage it reads (a union over requests).
        for variables in self.variables_list:
            mesh = getattr(variables, "mesh", None)
            if mesh is not None and hasattr(mesh, "request_storage"):
                mesh.request_storage(type(self).STORAGE_NEEDS)
        self.boundary_scale = make_boundary_scale(
            boundary_scale, pde.boundary_conditions
        )

        # DOF width per space (differs from the field dimension for RT/Nedelec).
        out_dims = [int(v.dofsl.shape[1]) for v in self.variables_list]
        offsets = []
        acc = 0
        for d in out_dims:
            offsets.append(acc)
            acc += d
        self.total_out_dim = acc
        self.component_offsets = tuple(offsets)
        self.out_dims = tuple(out_dims)

        self._dof_sizes = tuple(v.ndof_linear for v in self.variables_list)
        self._dof_shapes = tuple(tuple(v.dofsl.shape) for v in self.variables_list)
        cum = 0
        splits = []
        for s in self._dof_sizes[:-1]:
            cum += s
            splits.append(cum)
        self._dof_splits = tuple(splits)
        # The storage of the blocks, the basis's choice by default
        self.block_format, self._stencil_layout = tensor_assembly.block_format_of(
            self.variables_list, block_format
        )

        # Constrained nodes per (space, key), computed here: under jit the
        # mapping that gives their positions is traced.
        nodes = []
        for v in self.variables_list:
            idx = np.asarray(v.boundary_dofs("boundary"))
            nodes.append({"boundary": (idx, v.boundary_dof_positions(idx))})
        flux_spaces = set()
        for key, cond in getattr(pde, "boundary_conditions", {}).items():
            for space, side in self._resolve_key(key):
                if not isinstance(cond, Dirichlet):
                    flux_spaces.add(space)
                    continue
                v = self.variables_list[space]
                v.check_strong_constraint(side, cond.value)
                if key not in nodes[space]:
                    idx = np.asarray(v.boundary_dofs(side))
                    nodes[space][key] = (idx, _side_positions(v, nodes[space], idx))
        for space in flux_spaces:
            if self.equation_spaces.count(space) != 1:
                raise ValueError(
                    f"a flux boundary condition on space {space} goes to the "
                    "one equation that lives on it; this scheme has "
                    f"{self.equation_spaces.count(space)}."
                )
        # Indices static (integer topology), positions dynamic (float data).
        self._bnd_aux_cache = {
            "bnd_nodes": tuple(
                tuple((k, _HashableArray(i)) for k, (i, _pos) in per_space.items())
                for per_space in nodes
            ),
        }
        self._bnd_positions = tuple(
            tuple(scimba.xp.asarray(pos) for _i, pos in per_space.values())
            for per_space in nodes
        )
        # Nonlocal conditions: a dense operator on the boundary DOFs.
        has_nonlocal = any(
            isinstance(c, NonlocalBoundaryWeakForm)
            for c in getattr(pde, "boundary_conditions", {}).values()
        )
        if has_nonlocal and (self.n_spaces != 1 or self.n_equations != 1):
            raise NotImplementedError(
                "a nonlocal boundary condition is assembled on one space and "
                "one equation only."
            )
        if has_nonlocal:
            self._nonlocal = build_nonlocal_operators(
                types.SimpleNamespace(pde=pde, variables=self.variables_list[0])
            )

    def _pre_computation_dofs(self, dofsl_list: list) -> list:
        """The DOFs with the Dirichlet data substituted (the solution's values)."""
        return _lift_dirichlet(self, dofsl_list)

    # -- Derived, not stored: what a round trip must neither carry nor lose --

    @property
    def _bnd_nodes(self) -> list:
        """Per space, ``{key: (numpy indices, positions)}``."""
        return [
            {k: (wrapped.array, pos) for (k, wrapped), pos in zip(per_space, positions)}
            for per_space, positions in zip(
                self._bnd_aux_cache["bnd_nodes"], self._bnd_positions
            )
        ]

    @property
    def _boundary_node_indices(self) -> tuple:
        """Per space, the indices of the nodes of its whole boundary."""
        return tuple(
            per_space[0][1].array for per_space in self._bnd_aux_cache["bnd_nodes"]
        )

    @property
    def _boundary_node_positions(self) -> tuple:
        """Per space, the positions of the nodes of its whole boundary."""
        return tuple(positions[0] for positions in self._bnd_positions)

    # ── Variable construction ─────────────────────────────────────────────

    def _expansion(self, s, freeze, cell_idx, dofsl_list, x_hat, geom) -> Any:
        """``(scheme, x) -> u_s(x)`` in a cell (a gathered or a global ``theta``)."""

        def fn(scheme_pytree, x):
            variables_pytree = scheme_pytree.variables_list[s]
            theta = dofsl_list[s]
            gathered = isinstance(theta, _GatheredSpace)
            if gathered:
                theta = theta.theta
            elif theta is None:
                theta = variables_pytree.dofsl
            if freeze:
                theta = scimba.lax.stop_gradient(theta)
            if gathered:
                return variables_pytree.local_expansion_from_gathered(
                    variables_pytree, theta, cell_idx, x, x_hat, geom
                )
            return variables_pytree.local_expansion_pure(
                variables_pytree, theta, cell_idx, x, x_hat, geom
            )

        return fn

    def local_test_basis_for_equation(
        self, eq_idx: int, cell_idx: Any, j: int, x_hat: Any = None, geom: Any = None
    ) -> Any:
        """Test basis j on cell cell_idx of equation eq_idx's space.

        Args:
            eq_idx: The equation index.
            cell_idx: The cell index.
            j: The local test basis index.
            x_hat: Unit-cell coordinates, or ``None``.
            geom: Stored cell-map geometry, or ``None``.

        Returns:
            One function per space, zero outside the equation's space (the
            function itself for a one-space scheme).
        """
        return self._test_functions(
            eq_idx,
            cell_idx,
            lambda var, x: basis_values(var.test_basis, cell_idx, x, x_hat, geom)[
                0, j, :
            ],
        )

    def local_test_field_for_equation(
        self,
        eq_idx: int,
        cell_idx: Any,
        c: scimba.xp.ndarray,
        x_hat: Any = None,
        geom: Any = None,
    ) -> Any:
        """Test field ``w_c = sum_j c_j phi_j`` on equation eq_idx's space.

        ``jacfwd`` with respect to ``c`` gives every test contribution at once.

        Args:
            eq_idx: The equation index.
            cell_idx: The cell index.
            c: The test-basis coefficients, shape (nb_basis,).
            x_hat: Unit-cell coordinates, or ``None``.
            geom: Stored cell-map geometry, or ``None``.

        Returns:
            One function per space, zero outside the equation's space (the
            function itself for a one-space scheme).
        """
        return self._test_functions(
            eq_idx,
            cell_idx,
            lambda var, x: var.local_test_expansion_pure(
                var, c, cell_idx, x, x_hat, geom
            ),
        )

    # ── Volume terms ──────────────────────────────────────────────────────

    @staticmethod
    def _assembly_local_volume_terms_pure(
        scheme_pytree: Any, dofsl_list: list, eq_idx: int, g: Any
    ) -> Any:
        """Volume integral of equation eq_idx for the pair ``g = cell * n + j``."""
        space_s = scheme_pytree.equation_spaces[eq_idx]
        var_s = scheme_pytree.variables_list[space_s]
        n_basis = var_s.trial_basis.nb_basis

        cell_idx, j = g // n_basis, g % n_basis
        return EllipticFEscheme._cell_integrals(
            scheme_pytree,
            dofsl_list,
            eq_idx,
            cell_idx,
            lambda x_hat, geom: scheme_pytree.local_test_basis_for_equation(
                eq_idx, cell_idx, j, x_hat, geom
            ),
        )

    @staticmethod
    def _assembly_local_volume_cell_pure(
        scheme_pytree: Any, dofsl_list: list, eq_idx: int, cell_idx: Any
    ) -> Any:
        """All (bilinear, linear) volume integrals of one cell for equation eq_idx."""
        var_s = scheme_pytree.variables_list[scheme_pytree.equation_spaces[eq_idx]]
        n_basis = var_s.trial_basis.nb_basis

        def integrals(c):
            return EllipticFEscheme._volume_cell_integrals(
                scheme_pytree, dofsl_list, eq_idx, cell_idx, c
            )

        b_rows, l_rows = scimba.jacfwd(integrals)(scimba.xp.zeros(n_basis))
        return b_rows.T, l_rows.T

    @staticmethod
    def _volume_cell_integrals(
        scheme_pytree: Any, dofsl_list: list, eq_idx: int, cell_idx: Any, c: Any
    ) -> tuple:
        """``(a(u, w_c), l(w_c))`` on one cell, ``w_c = sum_j c_j phi_j``."""
        return EllipticFEscheme._cell_integrals(
            scheme_pytree,
            dofsl_list,
            eq_idx,
            cell_idx,
            lambda x_hat, geom: scheme_pytree.local_test_field_for_equation(
                eq_idx, cell_idx, c, x_hat, geom
            ),
        )

    # ── Boundary faces (Neumann, Robin, the local part of a nonlocal) ─────

    def _flux_conditions(self, eq_idx: int) -> list:
        """The non-Dirichlet conditions on the equation's space, in key order."""
        space_s = self.equation_spaces[eq_idx]
        if self.equation_spaces.index(space_s) != eq_idx:
            return []
        out = []
        # Sorted by key: a pytree round trip (any jit argument) rebuilds the
        # dict in sorted key order, and the pointwise groups index this list.
        conditions = sorted(
            self.pde.boundary_conditions.items(), key=lambda kv: str(kv[0])
        )
        for key, bc in conditions:
            if isinstance(bc, Dirichlet):
                continue
            for space, side in self._resolve_key(key):
                if space == space_s:
                    out.append((key, bc, side))
        return out

    @staticmethod
    def _assembly_local_boundary_face_pure(
        scheme_pytree: Any,
        dofsl_list: list,
        idf: int,
        bc: Any,
        key: str,
        eq_idx: int,
    ) -> scimba.xp.ndarray:
        """``a(u, v) - l(v)`` of one boundary weak form on one boundary face."""
        space_s = scheme_pytree.equation_spaces[eq_idx]
        var_s = scheme_pytree.variables_list[space_s]
        n_basis = var_s.trial_basis.nb_basis
        out_dim = scheme_pytree.out_dims[space_s]
        mesh = var_s.mesh

        idxL_arr, idxR_arr = mesh._face_fidx_to_neighbors_fidx(scimba.xp.array([idf]))
        idxL, idxR = idxL_arr[0], idxR_arr[0]
        idx_interior = scimba.xp.where(idxL < 0, idxR, idxL)
        w_quad, x_quad = mesh._local_weights_points_interface(idf)
        # Orient the normal outward from the cell that actually carries the DOFs.
        n_out_all = scimba.xp.where(
            idxL < 0, -1.0, 1.0
        ) * mesh._local_unit_normals_interface(idf)
        # h = |K| / |F|, the length across the cell, as DG's boundary faces
        # (`_face_length`); not differentiated (a learned mapping would
        # shrink cells).
        h_face = scimba.lax.stop_gradient(
            scimba.xp.atleast_1d(
                scimba.xp.sum(mesh._local_weights_points(idx_interior)[0])
                / scimba.xp.sum(w_quad)
            )
        )

        def own(functions):
            return functions if scheme_pytree.n_spaces == 1 else functions[space_s]

        u_func = _decorated(
            own(
                scheme_pytree.local_variables_for_equation(
                    eq_idx, idx_interior, dofsl_list
                )
            )
        )

        def bc_accessor(sp):
            return sp.pde.boundary_conditions[key]

        def integrals(c):
            v_func = (
                own(
                    scheme_pytree.local_test_field_for_equation(eq_idx, idx_interior, c)
                )
                .with_normals()
                .with_local_size()
            )
            b_func = bc._eval_bilinear_form(u_func, v_func, pde_accessor=bc_accessor)
            l_func = bc._eval_linear_form(v_func, pde_accessor=bc_accessor)

            def quad(func):
                vals = scimba.vmap(lambda x, n: func(scheme_pytree, x, n, h_face))(
                    x_quad, n_out_all
                )
                vals = vals.reshape(vals.shape[0], -1)
                return scimba.xp.sum(vals * w_quad[:, None], axis=0)

            total = scimba.xp.zeros(out_dim)
            if b_func is not None:
                total = total + quad(b_func)
            if l_func is not None:
                total = total - quad(l_func)
            return total

        return scimba.jacfwd(integrals)(
            scimba.xp.zeros(n_basis)
        ).T  # (nb_basis, out_dim)

    @staticmethod
    def _faces_behind(scheme_pytree: Any, eq_idx: int, side: str) -> tuple:
        """The boundary faces of a side of the equation's space, and their cells."""
        mesh = scheme_pytree.variables_list[scheme_pytree.equation_spaces[eq_idx]].mesh
        faces = scimba.xp.asarray(boundary_faces(mesh, side))
        idx_l, idx_r = mesh._face_fidx_to_neighbors_fidx(faces)
        return faces, scimba.xp.where(idx_l < 0, idx_r, idx_l)

    @staticmethod
    def _add_face_terms(
        scheme_pytree: Any, dofsl_list: list, eq_idx: int, res: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Add the face integrals of an equation's flux conditions (Neumann, Robin)."""
        cls = EllipticFEscheme
        connectivity = scheme_pytree.variables_list[
            scheme_pytree.equation_spaces[eq_idx]
        ].connectivity
        scale = scheme_pytree.boundary_scale
        for key, bc, side in scheme_pytree._flux_conditions(eq_idx):
            faces, behind = cls._faces_behind(scheme_pytree, eq_idx, side)
            contrib = scimba.vmap(
                lambda f, _bc=bc, _k=key: cls._assembly_local_boundary_face_pure(
                    scheme_pytree, dofsl_list, f, _bc, _k, eq_idx
                )
            )(faces)
            rows = connectivity[behind].reshape(-1)
            res = scimba.at(res)[rows].add(
                scale[key] * contrib.reshape(-1, *contrib.shape[2:])
            )
        return res

    @staticmethod
    def _add_nonlocal_terms(
        scheme_pytree: Any, lifted: scimba.xp.ndarray, res: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Add ``s T^T L T lifted`` for every nonlocal boundary condition."""
        for op in scheme_pytree._nonlocal:
            res = res + scheme_pytree.boundary_scale[op.name] * op.apply(lifted)
        return res

    # ── Parameter Jacobian ────────────────────────────────────────────────

    @staticmethod
    def parameter_jacobian(
        scheme_of: Callable,
        theta: scimba.xp.ndarray,
        dofsl_flat: scimba.xp.ndarray,
        chunk: int,
    ) -> scimba.xp.ndarray | None:
        """``dF/dtheta`` at fixed DOFs: the volume rows cell by cell, the rest forward.

        The residual is ``finish(faces(scatter(volume rows)))``, linear in the
        rows. Each cell's rows depend on ``theta`` only through that cell, so
        their Jacobian is taken in reverse mode, cell by cell (``chunk`` cells
        at a time), and scattered; the face, nonlocal and Dirichlet terms go
        through :func:`forward_parameter_jacobian` with the volume rows frozen;
        a constrained row keeps ``1 - s`` of its volume part.

        Args:
            scheme_of: ``theta -> scheme``, this scheme with the parameters set.
            theta: The parameters, flat.
            dofsl_flat: The DOFs, fixed (the solution).
            chunk: Cells per batch, and columns per batch of the forward part.

        Returns:
            ``(n_dofs, n_theta)``, or ``None`` when the model's
            ``pre_computation`` is differentiated (it couples every cell), a
            subclass assembles its own residual, or the parameters are too few
            for the local Jacobian to pay (``LOCAL_JACOBIAN_MIN_RATIO``).
        """
        cls = EllipticFEscheme
        scheme0 = scheme_of(theta)
        if has_pre_computation(scheme0):
            return None  # the local terms read values of the whole solution
        if type(scheme0)._assembly_scheme_pure is not cls._assembly_scheme_pure:
            return None  # a subclass assembling its own residual
        n_coeffs = max(v.trial_basis.nb_basis for v in scheme0.variables_list)
        if theta.shape[0] < LOCAL_JACOBIAN_MIN_RATIO * n_coeffs:
            return None  # few parameters: the forward Jacobian is cheaper
        dofsl_list = scheme0._split_dofs(dofsl_flat)
        lift0 = _lift_dirichlet(scheme0, dofsl_list)
        frozen_rows = [
            scimba.lax.stop_gradient(scheme0._volume_rows_eq(scheme0, lift0, eq_idx))
            for eq_idx in range(scheme0.n_equations)
        ]

        def rest(params):
            scheme = scheme_of(params)
            lifted = _lift_dirichlet(scheme, dofsl_list)
            out = []
            for eq_idx in range(scheme.n_equations):
                res = type(scheme)._scatter_rows(scheme, eq_idx, frozen_rows[eq_idx])
                res = type(scheme)._add_face_terms(scheme, lifted, eq_idx, res)
                out.append(
                    type(scheme)._finish_residual(
                        scheme, dofsl_list, lifted, eq_idx, res
                    )
                )
            return scimba.xp.concatenate(out)

        jacobian = forward_parameter_jacobian(rest, theta, chunk)

        volume = []
        scale = scheme0.boundary_scale
        for eq_idx in range(scheme0.n_equations):
            space_s = scheme0.equation_spaces[eq_idx]
            var_s = scheme0.variables_list[space_s]

            def contribution(params, cell, c, eq_idx=eq_idx):
                scheme = scheme_of(params)
                lifted = _lift_dirichlet(scheme, dofsl_list)
                bilinear, linear = cls._volume_cell_integrals(
                    scheme, lifted, eq_idx, cell, c
                )
                return bilinear - linear  # (width,)

            per_cell = local_parameter_jacobian(
                contribution,
                theta,
                var_s.trial_basis.nb_basis,
                scimba.xp.arange(var_s.mesh.n_cells_total),
                chunk,
            )  # (n_cells, k, width, n_theta)
            n_theta = theta.shape[0]
            width = per_cell.shape[2]
            part = scimba.at(
                scimba.xp.zeros(
                    (var_s.n_nodes_total, width, n_theta), dtype=per_cell.dtype
                )
            )[var_s.connectivity.reshape(-1)].add(per_cell.reshape(-1, width, n_theta))
            for key in scheme0._dirichlet_keys(space_s):
                nodes = scheme0._bnd_nodes[space_s][key][0]
                part = scimba.at(part)[nodes].multiply(1.0 - scale[key])
            volume.append(part.reshape(-1, n_theta))
        return jacobian + scimba.xp.concatenate(volume, axis=0)

    # ── Residual ──────────────────────────────────────────────────────────

    @staticmethod
    @scimba.torch_compile_site
    @with_pre_computation
    def _assembly_scheme_pure(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The residual: volume rows, face terms, nonlocal terms, Dirichlet rows."""
        # the hooks come from the actual class: a subclass overrides them
        cls = type(scheme_pytree)
        dofsl_list = scheme_pytree._split_dofs(dofsl_flat)
        dofsl_lift = _lift_dirichlet(scheme_pytree, dofsl_list)
        residuals = []
        for eq_idx in range(scheme_pytree.n_equations):
            rows = scheme_pytree._volume_rows_eq(scheme_pytree, dofsl_lift, eq_idx)
            res = cls._scatter_rows(scheme_pytree, eq_idx, rows)
            res = cls._add_face_terms(scheme_pytree, dofsl_lift, eq_idx, res)
            residuals.append(
                cls._finish_residual(scheme_pytree, dofsl_list, dofsl_lift, eq_idx, res)
            )
        return scimba.xp.concatenate(residuals)

    @staticmethod
    def _scatter_rows(
        scheme_pytree: Any, eq_idx: int, rows: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Scatter an equation's cell rows to its space's nodes."""
        space_s = scheme_pytree.equation_spaces[eq_idx]
        var_s = scheme_pytree.variables_list[space_s]
        out_dim_s = scheme_pytree.out_dims[space_s]
        return scimba.at(scimba.xp.zeros((var_s.n_nodes_total, out_dim_s)))[
            var_s.connectivity.reshape(-1)
        ].add(rows.reshape(-1, out_dim_s))

    @staticmethod
    def _finish_residual(
        scheme_pytree: Any,
        dofsl_list: list,
        dofsl_lift: list,
        eq_idx: int,
        res: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Add the nonlocal terms, then the constrained rows, to a residual."""
        space_s = scheme_pytree.equation_spaces[eq_idx]
        if scheme_pytree.load is not None:
            sizes = [scheme_pytree._dof_sizes[s] for s in scheme_pytree.equation_spaces]
            start, size = int(sum(sizes[:eq_idx])), int(sizes[eq_idx])
            load = scheme_pytree.load.reshape(-1)[start : start + size]
            res = res - load.reshape(res.shape)
        res = EllipticFEscheme._add_nonlocal_terms(
            scheme_pytree, dofsl_lift[space_s], res
        )
        # Constrained rows u_i - g(x_i), applied last: Dirichlet wins at corners.
        scale = scheme_pytree.boundary_scale
        for key in scheme_pytree._dirichlet_keys(space_s):
            cond = scheme_pytree.pde.boundary_conditions[key]
            bnd_indices, bnd_positions = scheme_pytree._bnd_nodes[space_s][key]
            bnd_vals = _dirichlet_datum(
                scheme_pytree, space_s, cond, bnd_indices, bnd_positions
            )
            s = scale[key]
            res = scimba.at(res)[bnd_indices].set(
                s * (dofsl_list[space_s][bnd_indices] - bnd_vals)
                + (1.0 - s) * res[bnd_indices]
            )
        return res.reshape(-1)

    @staticmethod
    def _volume_rows_eq(
        scheme_pytree: Any, dofsl_lift: list, eq_idx: int
    ) -> scimba.xp.ndarray:
        """The volume rows ``a(u, phi_j) - l(phi_j)`` of equation ``eq_idx``."""
        cls = EllipticFEscheme
        if tensor_assembly.applies(scheme_pytree):
            try:
                return tensor_assembly.factorised_rows(
                    scheme_pytree, dofsl_lift, eq_idx
                )
            except JetOrderError:
                pass  # order-1 jets only: the paths below (fem NOTES)
        if sum_factorisation.applies(scheme_pytree):
            try:
                return sum_factorisation.volume_rows(scheme_pytree, dofsl_lift[0])
            except JetOrderError:
                scheme_pytree._sumfact_plan = None

        def fast() -> scimba.xp.ndarray:
            thetas = [
                d[v.connectivity]
                for d, v in zip(dofsl_lift, scheme_pytree.variables_list)
            ]
            return FastAssembly._fast_rows(
                scheme_pytree, scheme_pytree.equation_spaces[eq_idx], thetas
            )

        return FastAssembly._fast_or_general(
            scheme_pytree,
            fast,
            lambda: cls._general_volume_rows_eq(scheme_pytree, dofsl_lift, eq_idx),
        )

    @staticmethod
    def _general_volume_rows_eq(
        scheme_pytree: Any, dofsl_lift: list, eq_idx: int
    ) -> scimba.xp.ndarray:
        """``_volume_rows_eq`` cell by cell."""
        cls = EllipticFEscheme
        space_s = scheme_pytree.equation_spaces[eq_idx]
        cells = scimba.xp.arange(
            scheme_pytree.variables_list[space_s].mesh.n_cells_total
        )
        b_all, l_all = scimba.vmap(
            lambda c: cls._assembly_local_volume_cell_pure(
                scheme_pytree, dofsl_lift, eq_idx, c
            )
        )(cells)
        return b_all - l_all

    # ── Dense Jacobian and JVP ────────────────────────────────────────────

    @staticmethod
    def _space_flat_offsets(scheme_pytree: Any) -> Any:
        """Start index of each space's block inside the flat DOF vector."""
        return (0,) + tuple(scheme_pytree._dof_splits)

    @staticmethod
    def _jacobian_scheme(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The dense Jacobian, cell by cell and face by face."""
        if differentiates_pre_computation(scheme_pytree):
            # The cell-by-cell route would not see the pre-computation move.
            flat = dofsl_flat.reshape(-1)
            return scimba.jacrev(
                lambda d: EllipticFEscheme._assembly_scheme_pure(scheme_pytree, d)
            )(flat)
        dense = EllipticFEscheme._dense_from_blocks(scheme_pytree, dofsl_flat)
        if dense is not None:
            return dense
        return EllipticFEscheme._local_jacobian(scheme_pytree, dofsl_flat)

    @staticmethod
    def _dense_from_blocks(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray | None:
        """The dense Jacobian scattered from the element matrices."""
        cls = type(scheme_pytree)
        if cls._assembly_scheme_pure is not EllipticFEscheme._assembly_scheme_pure:
            return None
        blocks = cls.element_matrices(scheme_pytree, dofsl_flat)
        try:
            values, rows, cols = cls.coo_from_blocks(scheme_pytree, blocks)
        except (
            scimba.errors.TracerArrayConversionError,
            scimba.errors.ConcretizationTypeError,
        ):
            return None
        n_dofs = int(sum(scheme_pytree._dof_sizes))
        dense = scimba.xp.zeros((n_dofs, n_dofs), dtype=values.dtype)
        return scimba.at(dense)[rows, cols].add(values)

    @staticmethod
    @with_pre_computation
    def _local_jacobian(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``_jacobian_scheme`` without a differentiated pre-computation."""
        cls = EllipticFEscheme
        flat = dofsl_flat.reshape(-1)
        n_dof_total = flat.shape[0]
        offsets_flat = cls._space_flat_offsets(scheme_pytree)
        scale = scheme_pytree.boundary_scale

        def lifted(d_flat):
            # Lifted inside: the constrained columns come out zero.
            return _lift_dirichlet(scheme_pytree, scheme_pytree._split_dofs(d_flat))

        jac_blocks = []
        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            var_s = scheme_pytree.variables_list[space_s]
            out_dim_s = scheme_pytree.out_dims[space_s]
            n_nodes = var_s.n_nodes_total

            def cell_rows(d_flat, c, eq_idx=eq_idx):
                b, lin = cls._assembly_local_volume_cell_pure(
                    scheme_pytree, lifted(d_flat), eq_idx, c
                )
                return b - lin  # (nb_basis, out_dim_s)

            cells = scimba.xp.arange(var_s.mesh.n_cells_total)
            jac = scimba.vmap(lambda c: scimba.jacrev(cell_rows)(flat, c))(cells)
            J_eq = scimba.xp.zeros((n_nodes, out_dim_s, n_dof_total))
            J_eq = scimba.at(J_eq)[var_s.connectivity.reshape(-1)].add(
                jac.reshape(-1, out_dim_s, n_dof_total)
            )

            def face_rows(d_flat, f, bc, key, eq_idx=eq_idx):
                return cls._assembly_local_boundary_face_pure(
                    scheme_pytree, lifted(d_flat), f, bc, key, eq_idx
                )

            for key, bc, side in scheme_pytree._flux_conditions(eq_idx):
                faces, behind = cls._faces_behind(scheme_pytree, eq_idx, side)
                contrib = scimba.vmap(
                    lambda f, _bc=bc, _k=key: scimba.jacrev(face_rows)(flat, f, _bc, _k)
                )(faces)
                rows = var_s.connectivity[behind].reshape(-1)
                J_eq = scimba.at(J_eq)[rows].add(
                    scale[key] * contrib.reshape(-1, out_dim_s, n_dof_total)
                )
            if scheme_pytree._nonlocal:
                J_eq = J_eq + scimba.jacrev(
                    lambda d: cls._add_nonlocal_terms(
                        scheme_pytree,
                        lifted(d)[space_s],
                        scimba.xp.zeros((n_nodes, out_dim_s)),
                    )
                )(flat)

            # The constrained rows are the identity, blended by their scale.
            off_s = offsets_flat[space_s]
            v_idx = scimba.xp.arange(out_dim_s)
            for key in scheme_pytree._dirichlet_keys(space_s):
                bnd = scimba.xp.asarray(scheme_pytree._bnd_nodes[space_s][key][0])
                flat_dof = off_s + bnd[:, None] * out_dim_s + v_idx[None, :]
                rows = scimba.xp.zeros((bnd.shape[0], out_dim_s, n_dof_total))
                rows = scimba.at(rows)[
                    scimba.xp.arange(bnd.shape[0])[:, None], v_idx[None, :], flat_dof
                ].set(1.0)
                s = scale[key]
                J_eq = scimba.at(J_eq)[bnd].set(s * rows + (1.0 - s) * J_eq[bnd])

            jac_blocks.append(J_eq.reshape(n_nodes * out_dim_s, n_dof_total))

        return scimba.xp.concatenate(jac_blocks, axis=0)

    @staticmethod
    def _jacobian_vector_product(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, v_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``J v``: the JVP of the residual, every term included."""
        return scimba.jvp(
            lambda d: EllipticFEscheme._assembly_scheme_pure(scheme_pytree, d),
            (dofsl_flat.reshape(-1),),
            (v_flat.reshape(-1),),
        )[1]

    # ── Block linearisation: one block per (equation, space) pair ─────────

    @staticmethod
    def block_column_bytes(variables: Any) -> int:
        """Working memory of one Jacobian column of one cell, estimated.

        The local functions and their gradients at the cell's quadrature
        points (``n_points nb_basis (dim + 1)`` reals). Measured 170 kB per
        column against 287 kB estimated on a cubic C^1 section times 5
        Fourier modes (112 points, 80 functions).

        Args:
            variables: The space.

        Returns:
            Bytes, or 0 if the quadrature is not known.
        """
        mesh = getattr(variables, "mesh", None)
        n_points = getattr(getattr(mesh, "ref_quad", None), "n_points", None)
        if n_points is None:
            return 0
        nb_basis = int(variables.trial_basis.nb_basis)
        dim = int(getattr(mesh, "dim", 1))
        return 8 * int(n_points) * nb_basis * (dim + 1)

    @staticmethod
    @one_array_dispatch(0)
    def element_matrices(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The Jacobian at ``dofsl_flat`` in blocks, per (equation, space) pair.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl_flat: The DOFs, all spaces concatenated (any shape).
            chunk: Cells per batch; ``None`` means :func:`resolve_block_chunk`.

        Returns:
            ``blocks[eq][t]`` of shape ``(n_cells, k_s, o_s, k_t, o_t)``.
        """
        return element_blocks(EllipticFEscheme, scheme_pytree, dofsl_flat, chunk)

    @staticmethod
    @scimba.torch_compile_site
    @one_array_dispatch(0)
    def element_matrices_and_residual(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The Jacobian in blocks and the residual at ``dofsl_flat``, from one trace.

        One block ``(k_s, o_s, k_t, o_t)`` per cell and (equation, space) pair,
        flux conditions and the Dirichlet lifting included. Constrained rows
        and nonlocal terms are applied by :meth:`_block_apply`. Factorised
        blocks (:meth:`linearisation_blocks_and_residual`) are made dense.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl_flat: The DOFs, all spaces concatenated (any shape).
            chunk: Cells per batch; ``None`` for the default, ``0`` for all.

        Returns:
            ``(blocks, residual)``, ``blocks[eq][t]`` of shape
            ``(n_cells, k_s, o_s, k_t, o_t)``.
        """
        blocks, residual = EllipticFEscheme.linearisation_blocks_and_residual.core(
            scheme_pytree, dofsl_flat, chunk
        )
        variables = scheme_pytree.variables_list
        dense = tuple(
            tuple(
                sum_factorisation.as_element_matrices(b, variables[t].connectivity)
                for t, b in enumerate(eq_blocks)
            )
            for eq_blocks in blocks
        )
        return dense, residual

    @staticmethod
    @scimba.torch_compile_site
    @one_array_dispatch(0)
    @with_pre_computation
    def linearisation_blocks_and_residual(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """:meth:`element_matrices_and_residual`, a tensor space's blocks factorised.

        What a block linearisation stores and :meth:`_block_apply` reads: on
        a sum-factorised space (``sum_factorisation.py``) the volume blocks
        are a ``SumFactorisedOperator`` instead of the element matrices.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl_flat: The DOFs, all spaces concatenated (any shape).
            chunk: Cells per batch; ``None`` for the default, ``0`` for all.

        Returns:
            ``(blocks, residual)``, ``blocks[eq][t]`` element matrices or a
            ``SumFactorisedOperator``.
        """
        cls = EllipticFEscheme
        dofsl_list = scheme_pytree._split_dofs(dofsl_flat)
        # The lifting, node by node and space by space: offset + slope * dofs.
        zeros = [scimba.xp.zeros_like(d) for d in dofsl_list]
        ones = [scimba.xp.ones_like(d) for d in dofsl_list]
        offsets = _lift_dirichlet(scheme_pytree, zeros)
        slopes = [
            lifted - offset
            for lifted, offset in zip(_lift_dirichlet(scheme_pytree, ones), offsets)
        ]
        lifted = [o + sl * d for o, sl, d in zip(offsets, slopes, dofsl_list)]
        scale = scheme_pytree.boundary_scale
        blocks, residuals = [], []
        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            var_s = scheme_pytree.variables_list[space_s]
            n_cells = int(var_s.mesh.n_cells_total)
            width = int(var_s.trial_basis.nb_basis) * scheme_pytree.out_dims[space_s]
            eq_chunk = (
                resolve_block_chunk(
                    scheme_pytree,
                    width,
                    n_cells,
                    EllipticFEscheme.block_column_bytes(var_s),
                )
                if chunk is None
                else chunk
            )
            eq_blocks, eq_rows = scheme_pytree._volume_blocks_and_rows_eq(
                scheme_pytree, dofsl_list, offsets, slopes, eq_idx, eq_chunk
            )
            eq_blocks = list(eq_blocks)
            res = type(scheme_pytree)._scatter_rows(scheme_pytree, eq_idx, eq_rows)

            # Flux conditions, into the block of the cell behind each face.
            connectivity = var_s.connectivity
            for key, bc, side in scheme_pytree._flux_conditions(eq_idx):
                faces, behind = cls._faces_behind(scheme_pytree, eq_idx, side)

                def face_block(face, cell, _bc=bc, _key=key, _eq=eq_idx):
                    def rows(theta):
                        local = list(lifted)
                        nodes = connectivity[cell]
                        local[space_s] = _GatheredSpace(
                            offsets[space_s][nodes] + slopes[space_s][nodes] * theta
                        )
                        return cls._assembly_local_boundary_face_pure(
                            scheme_pytree, local, face, _bc, _key, _eq
                        )

                    ((block,),), primal = blocks_and_rows(
                        rows, dofsl_list[space_s][connectivity[cell]]
                    )
                    return block, primal

                face_blocks, face_rows = scimba.vmap(face_block)(faces, behind)
                if isinstance(eq_blocks[space_s], SumFactorisedOperator):
                    eq_blocks[space_s] = eq_blocks[space_s].with_extra(
                        behind, scale[key] * face_blocks
                    )
                else:
                    eq_blocks[space_s] = scimba.at(eq_blocks[space_s])[behind].add(
                        scale[key] * face_blocks
                    )
                res = scimba.at(res)[connectivity[behind].reshape(-1)].add(
                    (scale[key] * face_rows).reshape(-1, res.shape[1])
                )
            blocks.append(tuple(eq_blocks))
            residuals.append(
                type(scheme_pytree)._finish_residual(
                    scheme_pytree, dofsl_list, lifted, eq_idx, res
                )
            )
        return _with_stencil(scheme_pytree, tuple(blocks)), scimba.xp.concatenate(
            residuals
        )

    @staticmethod
    def _volume_blocks_and_rows_eq(
        scheme_pytree: Any,
        dofsl_list: list,
        offsets: list,
        slopes: list,
        eq_idx: int,
        chunk: int,
    ) -> tuple:
        """Equation ``eq_idx``'s volume blocks (one per space) and rows."""
        variables = scheme_pytree.variables_list
        if tensor_assembly.applies(scheme_pytree):
            # a tensor space: the tangent at the product points contracted
            # factor by factor (the general path took a reverse pass per
            # local function on the product basis: 16.7 s on JET A32)
            lifted = [o + sl * d for o, sl, d in zip(offsets, slopes, dofsl_list)]
            try:
                blocks, rows = tensor_assembly.factorised_blocks_and_rows(
                    scheme_pytree, lifted, eq_idx
                )
                slope = slopes[0][variables[0].connectivity]
                return (blocks * slope[:, None, None, :, :],), rows
            except JetOrderError:
                pass  # order-1 jets only: the paths below (fem NOTES)
        if sum_factorisation.applies(scheme_pytree):
            # one space: its blocks in factorised form (sum_factorisation.py)
            try:
                operator, rows = sum_factorisation.volume_operator(
                    scheme_pytree,
                    offsets[0] + slopes[0] * dofsl_list[0],
                    slopes[0],
                )
                return (operator,), rows
            except JetOrderError:
                scheme_pytree._sumfact_plan = None

        def fast() -> tuple:
            thetas = [
                (o + sl * d)[v.connectivity]
                for d, o, sl, v in zip(dofsl_list, offsets, slopes, variables)
            ]
            local_slopes = [sl[v.connectivity] for sl, v in zip(slopes, variables)]
            return FastAssembly._fast_blocks_and_rows(
                scheme_pytree,
                scheme_pytree.equation_spaces[eq_idx],
                thetas,
                local_slopes,
            )

        return FastAssembly._fast_or_general(
            scheme_pytree,
            fast,
            lambda: EllipticFEscheme._general_volume_blocks_and_rows_eq(
                scheme_pytree, dofsl_list, offsets, slopes, eq_idx, chunk
            ),
        )

    @staticmethod
    def _general_volume_blocks_and_rows_eq(
        scheme_pytree: Any,
        dofsl_list: list,
        offsets: list,
        slopes: list,
        eq_idx: int,
        chunk: int,
    ) -> tuple:
        """``_volume_blocks_and_rows_eq`` by ``jacrev`` on each cell."""
        cls = EllipticFEscheme
        connectivities = [v.connectivity for v in scheme_pytree.variables_list]
        n_cells = int(scheme_pytree.variables_list[0].mesh.n_cells_total)

        def gathered(cell):
            return tuple(d[c[cell]] for d, c in zip(dofsl_list, connectivities))

        def cell_blocks(cell):
            def rows(*thetas):
                lifted = [
                    _GatheredSpace(o[c[cell]] + sl[c[cell]] * th)
                    for th, o, sl, c in zip(thetas, offsets, slopes, connectivities)
                ]
                b, lin = cls._assembly_local_volume_cell_pure(
                    scheme_pytree, lifted, eq_idx, cell
                )
                return b - lin

            (per_space,), primal = blocks_and_rows(rows, *gathered(cell))
            return per_space, primal

        return _chunked_map(cell_blocks, scimba.xp.arange(n_cells), chunk)

    @staticmethod
    @one_array_dispatch(2)
    def galerkin_projector(
        fine_blocks: tuple,
        prolongations: list,
        coarse_scheme: Any,
        fine_scheme: Any = None,
    ) -> MultiSpaceProjector:
        """The projector ``P^T A_h P``, per (equation, space) pair.

        Nodal spaces only: the Dirichlet rows are not projected,
        :meth:`_block_apply` re-imposes them. With a vector element every
        space's blended rows are projected whole, as the one-space scheme does
        (:func:`blended_projector`), and the coarse level does not re-impose
        them. Factorised blocks are projected through their element matrices.

        Args:
            fine_blocks: Fine-level ``blocks[eq][t]`` (shapes only).
            prolongations: One ``(P_local, parent)`` per space.
            coarse_scheme: The coarse scheme.
            fine_scheme: The fine scheme; required for factorised blocks and
                for a vector element.

        Returns:
            A :class:`~scimba_jax.linear_approximation.galerkin.projection.
            MultiSpaceProjector`.

        Raises:
            ValueError: If the spaces do not share their parent table, or if
                the fine scheme is needed and missing.
        """
        fine_blocks = dense_blocks(fine_blocks)
        vector = any(
            getattr(v.trial_basis, "dof_layout", None) is not None
            for v in coarse_scheme.variables_list
        )
        factorised = any(
            isinstance(b, SumFactorisedOperator)
            for eq_blocks in fine_blocks
            for b in eq_blocks
        )
        if (vector or factorised) and fine_scheme is None:
            raise ValueError(
                "Galerkin coarsening of factorised blocks or of a vector element "
                "needs the fine scheme."
            )
        parents = [np.asarray(parent) for _, parent in prolongations]
        for other in parents[1:]:
            if not np.array_equal(other, parents[0]):
                raise ValueError("the spaces of a multi-space scheme share one mesh.")
        n_coarse = int(coarse_scheme.variables_list[0].connectivity.shape[0])
        grid = []
        for eq_idx in range(coarse_scheme.n_equations):
            s = coarse_scheme.equation_spaces[eq_idx]
            row = []
            for t in range(coarse_scheme.n_spaces):
                left, right = prolongations[s][0], prolongations[t][0]
                if vector:
                    fine = fine_scheme.variables_list[s]
                    projector = blended_projector(
                        left,
                        right,
                        parents[0],
                        n_coarse,
                        fine.connectivity,
                        galerkin_row_scale(fine_scheme, s),
                        int(fine.dofsl.shape[1]),
                        s == t,
                    )
                else:
                    projector = CellProjector(
                        left,
                        right,
                        parents[0],
                        n_coarse,
                        column_scale=galerkin_column_scale(
                            coarse_scheme, t, parents[0]
                        ),
                    )
                if isinstance(fine_blocks[eq_idx][t], SumFactorisedOperator):
                    projector = MaterialisingProjector(
                        projector, fine_scheme.variables_list[t].connectivity
                    )
                row.append(projector)
            grid.append(row)
        return MultiSpaceProjector(grid, "fem")

    @classmethod
    def galerkin_level_scheme(cls, coarse_scheme: Any) -> Any:
        """The scheme a Galerkin-coarsened level carries.

        With a vector element, a copy with zero boundary scales: the projected
        blocks already hold the fine boundary rows (:func:`blended_projector`).

        Args:
            coarse_scheme: The coarse scheme as built.

        Returns:
            The scheme the level should use, never prepared (see
            ``FastAssembly.galerkin_level_scheme``).
        """
        coarse_scheme = super().galerkin_level_scheme(coarse_scheme)
        if all(
            getattr(v.trial_basis, "dof_layout", None) is None
            for v in coarse_scheme.variables_list
        ):
            return coarse_scheme
        released = copy.copy(coarse_scheme)
        released.boundary_scale = BoundaryScale(
            coarse_scheme.boundary_scale.names,
            scimba.xp.zeros_like(coarse_scheme.boundary_scale.values),
        )
        return released

    @staticmethod
    def _dirichlet_blend(
        scheme_pytree: Any, space_s: int, x: scimba.xp.ndarray, out: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The constrained rows of a product: the identity, blended by the scale."""
        scale = scheme_pytree.boundary_scale
        n_nodes = out.shape[0]
        mask_shape = (n_nodes, 1) if out.ndim == 2 else (n_nodes,)
        for key in scheme_pytree._dirichlet_keys(space_s):
            nodes = scimba.xp.asarray(scheme_pytree._bnd_nodes[space_s][key][0])
            mask = scimba.at(scimba.xp.zeros(mask_shape, dtype=out.dtype))[nodes].set(
                1.0
            )
            weight = scimba.xp.asarray(scale[key], dtype=out.dtype)
            out = out + weight * mask * (x - out)
        return out

    @staticmethod
    @one_array_dispatch(0)
    def _block_apply(scheme_pytree: Any, blocks: tuple, x_flat: scimba.xp.ndarray):
        """``J x`` from :meth:`element_matrices`: gather, cell products, scatter-add."""
        cls = EllipticFEscheme
        x_list = scheme_pytree._split_dofs(x_flat)
        slopes = (
            _dirichlet_slopes(scheme_pytree, [x.shape for x in x_list])
            if scheme_pytree._nonlocal
            else None
        )
        out = []
        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            var_s = scheme_pytree.variables_list[space_s]
            out_dim_s = scheme_pytree.out_dims[space_s]
            local, factorised = None, None
            # Plain per-cell arrays only: sum-factorised and stencil-stored
            # blocks keep their own products below.
            dense = [
                not isinstance(b, (SumFactorisedOperator, StencilBlock))
                for b in blocks[eq_idx]
            ]
            if len(dense) == 1 and dense[0]:
                # EXPERIMENT (batched_bricks): one brick whose vmap sees what
                # is batched (block path when only the vector is).
                jv_eq = element_apply(
                    blocks[eq_idx][0],
                    scheme_pytree.variables_list[0].connectivity,
                    x_list[0],
                    var_s.connectivity,
                    var_s.n_nodes_total,
                ).reshape(var_s.n_nodes_total, out_dim_s)
                if scheme_pytree._nonlocal:
                    jv_eq = cls._add_nonlocal_terms(
                        scheme_pytree, slopes[space_s] * x_list[space_s], jv_eq
                    )
                jv_eq = cls._dirichlet_blend(
                    scheme_pytree, space_s, x_list[space_s], jv_eq
                )
                out.append(jv_eq.reshape(-1))
                continue
            for t, (block, x_t) in enumerate(zip(blocks[eq_idx], x_list)):
                conn_t = scheme_pytree.variables_list[t].connectivity
                if isinstance(block, (SumFactorisedOperator, StencilBlock)):
                    term = block.apply(x_t, conn_t)
                    factorised = term if factorised is None else factorised + term
                    continue
                term = cell_products(block, rows_in_bounds(x_t, conn_t))
                local = term if local is None else local + term
            jv_eq = scimba.xp.zeros(
                (var_s.n_nodes_total, out_dim_s), dtype=x_flat.dtype
            )
            if local is not None:
                jv_eq = rows_add_in_bounds(
                    jv_eq, var_s.connectivity.reshape(-1), local.reshape(-1, out_dim_s)
                )
            if factorised is not None:
                jv_eq = jv_eq + factorised
            # Nonlocal terms; constrained columns carry `1 - s` as in the blocks.
            if scheme_pytree._nonlocal:
                jv_eq = cls._add_nonlocal_terms(
                    scheme_pytree, slopes[space_s] * x_list[space_s], jv_eq
                )
            jv_eq = cls._dirichlet_blend(scheme_pytree, space_s, x_list[space_s], jv_eq)
            out.append(jv_eq.reshape(-1))
        return scimba.xp.concatenate(out)

    @staticmethod
    @one_array_dispatch(0)
    def block_row_apply(
        scheme_pytree: Any,
        blocks: tuple,
        x_flat: scimba.xp.ndarray,
        row: int,
        cols: tuple | None = None,
    ) -> scimba.xp.ndarray:
        """Equation ``row`` of ``J x``, reading only the spaces in ``cols``.

        For a block sweep over spaces.

        Args:
            scheme_pytree: This scheme, possibly traced.
            blocks: What :meth:`element_matrices` returned.
            x_flat: The direction, all spaces concatenated.
            row: The equation.
            cols: The spaces of ``x`` to multiply by; all of them if None.

        Returns:
            ``(J x)`` restricted to equation ``row``, flat (its space's size).
        """
        cls = EllipticFEscheme
        x_list = scheme_pytree._split_dofs(x_flat)
        space_s = scheme_pytree.equation_spaces[row]
        var_s = scheme_pytree.variables_list[space_s]
        out_dim_s = scheme_pytree.out_dims[space_s]
        cols = range(len(x_list)) if cols is None else tuple(int(c) for c in cols)
        local = None
        jv_eq = scimba.xp.zeros((var_s.n_nodes_total, out_dim_s))
        for t in cols:
            conn_t = scheme_pytree.variables_list[t].connectivity
            if isinstance(blocks[row][t], SumFactorisedOperator):
                jv_eq = jv_eq + blocks[row][t].apply(x_list[t], conn_t)
                continue
            term = cell_products(blocks[row][t], x_list[t][conn_t])
            local = term if local is None else local + term
        if local is not None:
            jv_eq = scimba.at(jv_eq)[var_s.connectivity.reshape(-1)].add(
                local.reshape(-1, out_dim_s)
            )
        if scheme_pytree._nonlocal and space_s in cols:
            slope = _dirichlet_slopes(scheme_pytree, [x.shape for x in x_list])[space_s]
            jv_eq = cls._add_nonlocal_terms(
                scheme_pytree, slope * x_list[space_s], jv_eq
            )
        jv_eq = cls._dirichlet_blend(scheme_pytree, space_s, x_list[space_s], jv_eq)
        return jv_eq.reshape(-1)

    def _coo_pattern(self) -> tuple[np.ndarray, np.ndarray, list, list]:
        """Rows and columns of the block entries, then the Dirichlet bookkeeping."""
        offsets = self._space_flat_offsets(self)
        rows, cols = [], []
        for eq_idx in range(self.n_equations):
            space_s = self.equation_spaces[eq_idx]
            out_s = self.out_dims[space_s]
            conn_s = np.asarray(self.variables_list[space_s].connectivity)
            local_s = offsets[space_s] + (
                conn_s[:, :, None] * out_s + np.arange(out_s)
            ).reshape(conn_s.shape[0], -1)
            for t in range(self.n_spaces):
                out_t = self.out_dims[t]
                conn_t = np.asarray(self.variables_list[t].connectivity)
                local_t = offsets[t] + (
                    conn_t[:, :, None] * out_t + np.arange(out_t)
                ).reshape(conn_t.shape[0], -1)
                w_s, w_t = local_s.shape[1], local_t.shape[1]
                rows.append(np.repeat(local_s, w_t, axis=1).reshape(-1))
                cols.append(np.tile(local_t, (1, w_s)).reshape(-1))
        # The nonlocal boundary entries follow the element ones (one space).
        for op in self._nonlocal:
            _, op_rows, op_cols = op.coo(self.out_dims[0])
            rows.append(np.asarray(op_rows))
            cols.append(np.asarray(op_cols))
        held_dofs, keys = self._held_dofs()
        return np.concatenate(rows), np.concatenate(cols), held_dofs, keys

    def _held_dofs(self) -> tuple[list, list]:
        """The flat DOFs of each (Dirichlet key, space) pair, and the keys."""
        offsets = self._space_flat_offsets(self)
        held_dofs, keys = [], []
        for key, bc in self.pde.boundary_conditions.items():
            if not isinstance(bc, Dirichlet):
                continue
            for space, _side in self._resolve_key(key):
                nodes = np.asarray(self._bnd_nodes[space][key][0])
                out_s = self.out_dims[space]
                held_dofs.append(
                    offsets[space]
                    + (nodes[:, None] * out_s + np.arange(out_s)).reshape(-1)
                )
                keys.append(key)
        return held_dofs, keys

    @staticmethod
    @one_array_dispatch(0)
    def diagonal_from_blocks(
        scheme_pytree: Any, blocks: tuple
    ) -> scimba.xp.ndarray | None:
        """The Jacobian's diagonal, flat, read off the blocks.

        The ``rows == cols`` entries of :meth:`coo_from_blocks`, Dirichlet blends
        included, without its ``n_cells k^2`` index arrays.

        Args:
            scheme_pytree: This scheme; its connectivities concrete.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            The diagonal, or ``None`` where only the triplets give it (a
            nonlocal term, a cell holding one node twice, a subclass with its
            own triplets).
        """
        if type(scheme_pytree).coo_from_blocks is not EllipticFEscheme.coo_from_blocks:
            return None
        return EllipticFEscheme._diagonal_from_blocks(scheme_pytree, blocks)

    @staticmethod
    def _diagonal_from_blocks(
        scheme_pytree: Any, blocks: tuple
    ) -> scimba.xp.ndarray | None:
        """:meth:`diagonal_from_blocks`, whatever the class."""
        blocks = dense_blocks(blocks)
        if scheme_pytree._nonlocal:
            return None
        offsets = scheme_pytree._space_flat_offsets(scheme_pytree)
        n_dof = int(sum(scheme_pytree._dof_sizes))
        diagonal = scimba.xp.zeros((n_dof,))
        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            out_s = scheme_pytree.out_dims[space_s]
            block = blocks[eq_idx][space_s]
            if isinstance(block, SumFactorisedOperator):
                var = scheme_pytree.variables_list[space_s]
                index = offsets[space_s] + np.arange(var.n_nodes_total * out_s)
                diagonal = scimba.at(diagonal)[index].add(
                    block.diagonal(var.connectivity).reshape(-1)
                )
                continue
            conn = np.asarray(scheme_pytree.variables_list[space_s].connectivity)
            ordered = np.sort(conn, axis=1)
            if np.any(ordered[:, 1:] == ordered[:, :-1]):
                return None
            local = scimba.xp.einsum("eiaia->eia", block)
            index = offsets[space_s] + conn[:, :, None] * out_s + np.arange(out_s)
            diagonal = scimba.at(diagonal)[index.reshape(-1)].add(local.reshape(-1))
        # The blends of `coo_from_blocks`: rows scaled by `prod(1 - s)`, plus
        # `1 - prod(1 - s)` on the diagonal.
        held_dofs, keys = scheme_pytree._held_dofs()
        scale = scheme_pytree.boundary_scale
        factor = scimba.xp.ones((n_dof,))
        for dofs, key in zip(held_dofs, keys):
            factor = scimba.at(factor)[dofs].multiply(1.0 - scale[key])
        return diagonal * factor + (1.0 - factor)

    @staticmethod
    def patch_blocks_from_blocks(
        scheme_pytree: Any, blocks: tuple, idx: Any
    ) -> scimba.xp.ndarray | None:
        """``A[I, I]`` per patch from factorised blocks, without the triplets.

        The Kronecker form only (one space, no nonlocal term, no flux
        condition): each entry is a product of 1D entries. Dirichlet blends as
        in :meth:`coo_from_blocks`.

        Args:
            scheme_pytree: This scheme.
            blocks: What :meth:`element_matrices` returned.
            idx: ``(n_patch, width)`` flat DOFs, padded with ``n_dofs``.

        Returns:
            ``(n_patch, width, width)``, zero on the padding, or ``None``
            (the triplets then serve).
        """
        blocks = dense_blocks(blocks)
        if scheme_pytree._nonlocal or len(blocks) != 1 or len(blocks[0]) != 1:
            return None
        block = blocks[0][0]
        if (
            not isinstance(block, SumFactorisedOperator)
            or not block.plan.kronecker
            or block.extra_cells is not None
        ):
            return None
        local = block.kronecker_patch_blocks(idx)
        n_dof = int(sum(scheme_pytree._dof_sizes))
        held_dofs, keys = scheme_pytree._held_dofs()
        scale = scheme_pytree.boundary_scale
        factor = scimba.xp.ones((n_dof,), dtype=local.dtype)
        for dofs, key in zip(held_dofs, keys):
            factor = scimba.at(factor)[dofs].multiply(1.0 - scale[key])
        factor = scimba.xp.concatenate([factor, scimba.xp.ones(1, dtype=local.dtype)])
        rows = factor[scimba.xp.asarray(idx)]
        eye = scimba.xp.eye(local.shape[-1], dtype=local.dtype)
        return local * rows[:, :, None] + eye[None] * (1.0 - rows)[:, :, None]

    @staticmethod
    def patch_fast_diagonalisation_from_blocks(
        scheme_pytree: Any, blocks: tuple, idx: np.ndarray
    ) -> Any:
        """Exact Kronecker patch solves read off factorised blocks, or ``None``.

        One space, no nonlocal term, Dirichlet sides fully imposed (a scale of
        0 or 1); see ``SumFactorisedOperator.fast_diagonalisation``. Concrete.

        Args:
            scheme_pytree: This scheme.
            blocks: What :meth:`element_matrices` returned.
            idx: ``(n_patch, width)`` flat DOFs.

        Returns:
            The ``KroneckerInverse`` data, or ``None``.
        """
        blocks = dense_blocks(blocks)
        held = EllipticFEscheme._fully_held(scheme_pytree, blocks)
        block = blocks[0][0] if held is not None else None
        if not isinstance(block, SumFactorisedOperator):
            return None
        return block.fast_diagonalisation(idx, held)

    @staticmethod
    def _fully_held(scheme_pytree: Any, blocks: tuple) -> np.ndarray | None:
        """The identity rows of a one-block scheme, or ``None`` (host)."""
        blocks = _as_block_tuple(blocks)
        if scheme_pytree._nonlocal or len(blocks) != 1 or len(blocks[0]) != 1:
            return None
        n_dof = int(sum(scheme_pytree._dof_sizes))
        factor = np.ones(n_dof)
        held_dofs, keys = scheme_pytree._held_dofs()
        for dofs, key in zip(held_dofs, keys):
            scale = scheme_pytree.boundary_scale[key]
            if scimba.is_tracing(scale):
                return None
            factor[dofs] *= 1.0 - float(scale)
        if np.any((factor > 0.0) & (factor < 1.0)):
            return None  # a partly released side: not identity rows
        return factor == 0.0

    @staticmethod
    def global_fast_diagonalisation_from_blocks(
        scheme_pytree: Any, blocks: tuple, diag: Any, model: str = "constant"
    ) -> Any:
        """A global fast-diagonalisation smoother of the blocks, or ``None``.

        A separable (Kronecker sum) model of the volume operator, inverted on
        the whole tensor grid (``sum_factorisation.global_fast_diagonalisation``):
        read off factorised blocks, or fitted to dense element matrices of a
        tensor space (eager only). One scalar space, a first-order form, no
        nonlocal term, Dirichlet sides fully imposed.

        Args:
            scheme_pytree: This scheme.
            blocks: What :meth:`element_matrices` returned.
            diag: The operator's diagonal, flat (Dirichlet rows blended).
            model: The model fitted to dense blocks (``"constant"``,
                ``"separable"``: ``sum_factorisation.fitted_separable_model``).

        Returns:
            ``(data, sizes)`` of ``sum_factorisation.global_fd_apply``, or
            ``None``.
        """
        blocks = dense_blocks(blocks)
        held = EllipticFEscheme._fully_held(scheme_pytree, blocks)
        if held is None:
            return None
        block = _as_block_tuple(blocks)[0][0]
        if isinstance(block, SumFactorisedOperator):
            layout = block.layout
            built = block.separable_model()
        else:
            fitted = sum_factorisation.fitted_separable_model(
                scheme_pytree, block, held, model
            )
            layout, built = (None, None) if fitted is None else fitted
        if built is None:
            return None
        return sum_factorisation.global_fast_diagonalisation(
            layout, built[0], built[1], held, diag
        )

    @staticmethod
    def global_fast_diagonalisation_plan(
        scheme_pytree: Any, blocks: tuple, model: str = "constant"
    ) -> Any:
        """The structure of :meth:`global_fast_diagonalisation_from_blocks` (host).

        For a refresh (``sum_factorisation.global_fd_refresh`` on new
        blocks of the same structure).

        Args:
            scheme_pytree: This scheme (concrete).
            blocks: What :meth:`element_matrices` returned.
            model: The fitted model's kind (as
                :meth:`global_fast_diagonalisation_from_blocks`).

        Returns:
            A ``sum_factorisation.GlobalFDPlan``, or ``None``.
        """
        blocks = dense_blocks(blocks)
        held = EllipticFEscheme._fully_held(scheme_pytree, blocks)
        if held is None:
            return None
        block = _as_block_tuple(blocks)[0][0]
        if isinstance(block, SumFactorisedOperator):
            built = block.separable_model()
            if built is None:
                return None
            return sum_factorisation.global_fd_plan(block.layout, built[1], held, None)
        fitted = sum_factorisation.fitted_plan(scheme_pytree, block, held)
        if fitted is None:
            return None
        layout, tables, cells = fitted
        return sum_factorisation.global_fd_plan(
            layout, False, held, (tables, cells), model
        )

    @staticmethod
    def _block_entries(scheme_pytree: Any, blocks: tuple) -> scimba.xp.ndarray:
        """The block values in :meth:`_coo_pattern`'s order, nonlocal included."""
        blocks = dense_blocks(blocks)
        values = [
            (
                b.element_matrices(scheme_pytree.variables_list[t].connectivity)
                if isinstance(b, SumFactorisedOperator)
                else b
            ).reshape(-1)
            for eq_blocks in blocks
            for t, b in enumerate(eq_blocks)
        ]
        if scheme_pytree._nonlocal:
            slope = _dirichlet_slopes(scheme_pytree, [scheme_pytree._dof_shapes[0]])[
                0
            ].reshape(-1)
            for op in scheme_pytree._nonlocal:
                op_values, _, op_cols = op.coo(scheme_pytree.out_dims[0])
                values.append(
                    scheme_pytree.boundary_scale[op.name] * op_values * slope[op_cols]
                )
        if all(isinstance(v, np.ndarray) for v in values):
            return np.concatenate(values)  # host blocks: no eager op
        return scimba.xp.concatenate(values)

    @staticmethod
    @one_array_dispatch(0)
    def coo_from_blocks(
        scheme_pytree: Any, blocks: tuple
    ) -> tuple[scimba.xp.ndarray, np.ndarray, np.ndarray]:
        """The Jacobian as ``(values, rows, cols)`` triplets, from the blocks.

        Duplicates are to be summed. ``rows``/``cols`` are ``numpy``; Dirichlet
        blends compose at a node held by several sides.

        Args:
            scheme_pytree: This scheme, possibly traced.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            ``(values, rows, cols)``, flat DOF indices.
        """
        rows, cols, held_dofs, keys = scheme_pytree._coo_pattern()
        values = EllipticFEscheme._block_entries(scheme_pytree, blocks)
        if not held_dofs:
            return values, rows, cols
        n_dof = int(sum(scheme_pytree._dof_sizes))
        held = np.zeros((n_dof,), bool)
        for dofs in held_dofs:
            held[dofs] = True
        diag = np.flatnonzero(held)
        scale = scheme_pytree.boundary_scale
        scales = tuple(scale[key] for key in keys)
        if is_concrete(values, scales):
            # on the host: compiled, one program per patch shape of a container
            factor = np.ones((n_dof,))
            for dofs, s in zip(held_dofs, scales):
                np.multiply.at(factor, dofs, 1.0 - np.asarray(s))
            values = np.concatenate(
                [np.asarray(values) * factor[rows], 1 - factor[diag]]
            )
            values = scimba.xp.asarray(values)
            return values, np.concatenate([rows, diag]), np.concatenate([cols, diag])
        values = _blend_coo_values(n_dof, values, rows, diag, tuple(held_dofs), scales)
        return values, np.concatenate([rows, diag]), np.concatenate([cols, diag])

    def csr_pattern(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The CSR pattern of the Jacobian, in ``numpy``, Dirichlet diagonals included.

        Returns:
            ``(indices, indptr, slots)``: CSR column indices, row pointers, and
            the position in ``indices`` of each entry of :meth:`_coo_pattern`.
        """
        rows, cols, held_dofs, _ = self._coo_pattern()
        n_dof = int(sum(self._dof_sizes))
        diag = (
            np.unique(np.concatenate(held_dofs))
            if held_dofs
            else np.zeros(0, dtype=np.int64)
        )
        keys = np.concatenate([rows * n_dof + cols, diag * n_dof + diag])
        flat, inverse = np.unique(keys, return_inverse=True)
        indptr = np.searchsorted(flat // n_dof, np.arange(n_dof + 1))
        slots = inverse.reshape(-1)[: scimba.xp.size(rows)]
        return (flat % n_dof).astype(np.int64), indptr.astype(np.int64), slots

    def sparse_jacobian(
        self, dofsl: scimba.xp.ndarray, pattern: tuple | None = None
    ) -> tuple[scimba.xp.ndarray, np.ndarray, np.ndarray]:
        """The Jacobian at ``dofsl`` in CSR form, ``(values, indices, indptr)``.

        For an external sparse direct solver (``scipy.sparse.csr_matrix``).
        For Krylov products, use the blocks.

        Args:
            dofsl: Where to linearise (any shape).
            pattern: What :meth:`csr_pattern` returned, if already computed.

        Returns:
            ``(values, indices, indptr)``.
        """
        cls = EllipticFEscheme
        refuse_blocks_with_global_derivative(self, "sparse_jacobian")
        indices, indptr, slots = self.csr_pattern() if pattern is None else pattern
        n_dof = scimba.xp.size(indptr) - 1
        # The jitted setup assembly (eager would compile op by op).
        blocks = cls._make_element_matrices_fn()(self, dofsl)[0]
        if getattr(self, "SINGLE_SPACE_API", False):
            blocks = ((blocks,),)
        entries = cls._block_entries(self, blocks)
        values = scimba.at(scimba.xp.zeros((scimba.xp.size(indices),)))[
            scimba.xp.asarray(slots)
        ].add(entries)
        rows = scimba.xp.asarray(np.repeat(np.arange(n_dof), np.diff(indptr)))
        cols = scimba.xp.asarray(indices)
        _, _, held_dofs, keys = self._coo_pattern()
        scale = self.boundary_scale
        for dofs, key in zip(held_dofs, keys):
            held = scimba.at(scimba.xp.zeros((n_dof,), bool))[
                scimba.xp.asarray(dofs)
            ].set(True)
            s = scale[key]
            identity = scimba.xp.where(rows == cols, 1.0, 0.0)
            values = scimba.xp.where(
                held[rows], s * identity + (1.0 - s) * values, values
            )
        return values, indices, indptr

    def pin_affine_operator(self) -> None:
        """Assemble an affine problem once and keep its operator on the scheme.

        Sets :attr:`stored_blocks` and :attr:`stored_residual` (``F(0)``), so
        that ``F(u) = F(0) + J u`` and no later solve assembles anything. A
        block preconditioner built afterwards on this scheme reads these same
        arrays (``BlockSchurPreconditioner``'s couplings,
        ``MultigridInverse.frozen_component``'s diagonal block): one stored set.
        Only for a problem whose Jacobian does not depend on the state (Stokes,
        linear elasticity, a linear PDE); the caller says so.

        Raises:
            ValueError: If the scheme is not linearised in blocks.
        """
        if self.linearization != "blocks":
            raise ValueError(
                "pin_affine_operator stores element matrices: build the scheme "
                "with linearization='blocks'."
            )
        # The jitted setup assembly (eager would compile op by op).
        blocks, residual = type(self)._make_linearisation_blocks_fn()(
            self, self._initial_dofs()
        )
        self.stored_blocks = blocks
        self.stored_residual = residual

    @staticmethod
    @one_array_dispatch(0)
    def block_operator(
        scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray, chunk: int | None = None
    ):
        """The Jacobian at ``dofsl_flat``, assembled once in blocks, as ``x -> J x``.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl_flat: Where to linearise.
            chunk: See :meth:`element_matrices`.

        Returns:
            ``x -> J x`` on flat vectors.
        """
        cls = EllipticFEscheme
        blocks = cls.element_matrices(scheme_pytree, dofsl_flat, chunk)
        return lambda x: cls._block_apply(scheme_pytree, blocks, x)

    @staticmethod
    @one_array_dispatch(0)
    def _linearize_scheme(scheme_pytree: Any, dofsl_flat: scimba.xp.ndarray):
        """The residual and the operator, the way ``linearization`` says."""
        cls = EllipticFEscheme
        if scheme_pytree.linearization != "blocks":
            return Galerkin._linearize_scheme(scheme_pytree, dofsl_flat)
        refuse_blocks_with_global_derivative(
            scheme_pytree, f"{type(scheme_pytree).__name__}(linearization='blocks')"
        )
        shape = dofsl_flat.shape
        stored = scheme_pytree.stored_blocks
        if stored is not None:
            operator = BlockMatvec(scheme_pytree, stored, shape)
            at_zero = scheme_pytree.stored_residual
            if at_zero is not None:
                # Affine problem with everything stored: no assembly at all.
                return at_zero.reshape(shape) + operator(dofsl_flat).reshape(
                    shape
                ), operator
            return (
                cls._assembly_scheme_pure(scheme_pytree, dofsl_flat).reshape(shape),
                operator,
            )
        # One trace for both: the residual is the primal of the blocks' vjp.
        blocks, residual = type(scheme_pytree).linearisation_blocks_and_residual(
            scheme_pytree, dofsl_flat
        )
        # Row-major once here: torch keeps the assembly's permuted strides (a
        # vector field's blocks), and every product of a Krylov loop copied
        # them in `cell_products` (NOTES.md). A no-op on JAX.
        blocks = scimba.tree_util.tree_map(scimba.xp.ascontiguousarray, blocks)
        return residual.reshape(shape), BlockMatvec(scheme_pytree, blocks, shape)

    # ── Boundary keys ─────────────────────────────────────────────────────

    def _dirichlet_keys(self, space: int) -> list[str]:
        """Keys of the Dirichlet conditions constraining one space."""
        return [
            key
            for key, cond in self.pde.boundary_conditions.items()
            if isinstance(cond, Dirichlet)
            and any(s == space for s, _ in self._resolve_key(key))
        ]

    # ── Solve hooks ───────────────────────────────────────────────────────
