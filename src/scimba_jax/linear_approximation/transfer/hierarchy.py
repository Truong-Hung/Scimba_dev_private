"""The stack of levels a cycle walks, and what each level must be able to do.

A hierarchy holds the levels (coarse to fine) and the transfers between them;
each level carries its scheme and its flat, bound ``residual_fn`` and
``matvec``. The builders here are the only place the kind of mesh matters.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Callable, Sequence

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.scheme_api import is_multi_space
from scimba_jax.linear_approximation.transfer.hermite_bezier import (
    HermiteBezierTransfer,
)
from scimba_jax.linear_approximation.transfer.modal import (
    CellwiseL2Transfer,
    CellwiseTransfer,
    structured_children,
    structured_children_nd,
)
from scimba_jax.linear_approximation.transfer.nested import (
    NestedDegreeTransfer,
    NestedTransfer,
)
from scimba_jax.linear_approximation.transfer.patch import (
    ConformingPatchTransfer,
    MultiSpaceTransfer,
    PatchTransfer,
)
from scimba_jax.linear_approximation.transfer.spline import SplineTransfer
from scimba_jax.linear_approximation.transfer.tensor import StructuredTransfer
from scimba_jax.linear_approximation.transfer.vector_element import (
    NestedVectorElementTransfer,
    VectorElementTransfer,
)
from scimba_jax.mapping.reparametrised import mesh_breaks
from scimba_jax.utils.padded_batch import concrete_jit, is_concrete
from scimba_jax.utils.scimba_pytree import ScimbaPytree, _HashableArray


def _block_matvec(op: Any, v_flat: Any) -> Any:
    """``op(v_flat)``, one function for ``jit``."""
    return op(v_flat)


#: An eager ``BlockMatvec`` product as one compiled program.
_block_matvec_compiled = concrete_jit(_block_matvec)


class BlockMatvec(ScimbaPytree):
    """``v_flat -> (J v)_flat`` from assembled blocks, and the blocks themselves.

    Smoothers read the diagonal or dense sub-blocks from ``blocks`` (through the
    scheme's ``coo_from_blocks``) instead of probing.

    Args:
        scheme: The level's scheme.
        blocks: What its ``element_matrices`` returned at ``dofsl_lin``.
        shape: The level's DOF shape.
    """

    # No `__slots__`: `scimba.jit(matvec)` keeps a weak reference to the callable.
    # A pytree: scheme and blocks are children, the shape is static.

    def __init__(self, scheme: Any, blocks: Any, shape: tuple):
        self.scheme = scheme
        self.blocks = blocks
        self.shape = tuple(shape)

    def __call__(self, v_flat: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``J v`` from the blocks, in the shape of ``v`` (flat or the DOFs')."""
        if is_concrete(self, v_flat):
            # One compiled program instead of one per primitive (eager caller).
            return _block_matvec_compiled(self, v_flat)
        apply = type(self.scheme)._block_apply
        out = apply(self.scheme, self.blocks, v_flat.reshape(self.shape))
        return out.reshape(v_flat.shape)

    def coo(self) -> tuple | None:
        """``(values, rows, cols)`` of the operator, or ``None`` if the scheme cannot.

        Under a trace the triplets are tried, and ``None`` is returned if the pattern
        cannot be read.

        Returns:
            The triplets, duplicates allowed, or ``None``.
        """
        method = getattr(type(self.scheme), "coo_from_blocks", None)
        if method is None:
            return None
        if not self._traced():
            return method(self.scheme, self.blocks)
        try:
            return method(self.scheme, self.blocks)
        except (
            scimba.errors.TracerArrayConversionError,
            scimba.errors.ConcretizationTypeError,
        ):
            return None

    def _traced(self) -> bool:
        if scimba.outside_traces():  # no tracer without a trace: no walk
            return False
        leaves = scimba.tree_util.tree_leaves((self.scheme, self.blocks))
        return any(scimba.is_tracing(leaf) for leaf in leaves)

    def patch_fast_diagonalisation(self, idx: np.ndarray) -> Any:
        """The data of exact Kronecker patch solves, when the blocks allow them.

        Factorised Kronecker blocks and cell-closure patches
        (``KroneckerInverse``); eager only.

        Args:
            idx: ``(n_patch, width)`` flat DOFs, padded with ``n_dofs``.

        Returns:
            The data, or ``None``.
        """
        method = getattr(
            type(self.scheme), "patch_fast_diagonalisation_from_blocks", None
        )
        if method is None or self._traced():
            return None
        return method(self.scheme, self.blocks, idx)

    def global_fast_diagonalisation(self, model: str = "constant") -> Any:
        """The data of a global fast-diagonalisation smoother, when the blocks allow it.

        A separable (Kronecker sum) model of a scalar tensor space's operator,
        inverted on the whole grid (``sum_factorisation.global_fd_apply``).

        Args:
            model: The model fitted to dense blocks (``"constant"``,
                ``"separable"``).

        Returns:
            ``(data, sizes)``, or ``None``.
        """
        method = getattr(
            type(self.scheme), "global_fast_diagonalisation_from_blocks", None
        )
        if method is None or self._traced():
            return None
        inverse = self.inverse_diagonal()
        if inverse is None:
            return None
        if model == "constant":
            return method(self.scheme, self.blocks, 1.0 / inverse)
        return method(self.scheme, self.blocks, 1.0 / inverse, model=model)

    def global_fast_diagonalisation_plan(self, model: str = "constant") -> Any:
        """The structure of :meth:`global_fast_diagonalisation`, read on the host.

        Args:
            model: As :meth:`global_fast_diagonalisation`.

        Returns:
            A ``sum_factorisation.GlobalFDPlan``, or ``None``.
        """
        method = getattr(type(self.scheme), "global_fast_diagonalisation_plan", None)
        if method is None or self._traced():
            return None
        if model == "constant":
            return method(self.scheme, self.blocks)
        return method(self.scheme, self.blocks, model=model)

    def global_fast_diagonalisation_refreshed(self, plan: Any) -> Any:
        """The data of :meth:`global_fast_diagonalisation` on ``plan`` (traceable).

        Args:
            plan: What :meth:`global_fast_diagonalisation_plan` returned.

        Returns:
            ``(data, sizes)``.
        """
        from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
            global_fd_refresh,
        )

        blocks = self.blocks
        block = blocks[0][0] if isinstance(blocks, tuple) else blocks
        data = global_fd_refresh(plan, block, 1.0 / self.inverse_diagonal())
        return data, tuple(plan.layout.n_global)

    def patch_blocks(self, idx: np.ndarray) -> Any:
        """Dense ``A[I, I]`` per patch when the scheme reads them off its blocks.

        Factorised blocks (``sum_factorisation.py``) in Kronecker form give
        them as products of 1D entries, with no triplet (``n_cells k^2`` of
        them) and no probe.

        Args:
            idx: ``(n_patch, width)`` flat DOFs, padded with ``n_dofs``.

        Returns:
            ``(n_patch, width, width)`` (numpy when concrete), or ``None``.
        """
        method = getattr(type(self.scheme), "patch_blocks_from_blocks", None)
        if method is None:
            return None
        if self._traced():
            return method(self.scheme, self.blocks, idx)
        out = _make_patch_blocks_fn(type(self.scheme))(
            self.scheme, self.blocks, scimba.xp.asarray(idx)
        )
        return None if out is None else np.asarray(out)

    def inverse_diagonal(self) -> scimba.xp.ndarray | None:
        """``1 / diag(J)`` read off the blocks, in one compiled call.

        Float leaves are traced; integer leaves (the pattern) are static arguments.

        Under a trace (every solve of a batch) the traced blocks are read
        directly: ``diagonal_from_blocks`` when the scheme has it, else the
        triplets when their pattern is concrete.

        Returns:
            The inverted diagonal, flat, or ``None`` if the scheme reads no
            diagonal off its blocks (or, traced, cannot read the pattern).
        """
        cls = type(self.scheme)
        if getattr(cls, "coo_from_blocks", None) is None:
            return None
        if self._traced():
            return _read_inverse_diagonal(
                cls, self.scheme, self.blocks, int(np.prod(self.shape)), self.coo
            )
        leaves, treedef = scimba.tree_util.tree_flatten((self.scheme, self.blocks))
        traced = tuple(
            isinstance(leaf, (scimba.Array, np.ndarray))
            and scimba.xp.issubdtype(scimba.xp.asarray(leaf).dtype, scimba.xp.inexact)
            for leaf in leaves
        )
        floats = [leaf for leaf, is_float in zip(leaves, traced) if is_float]
        frozen = tuple(
            _HashableArray(leaf)
            if isinstance(leaf, (scimba.Array, np.ndarray))
            else leaf
            for leaf, is_float in zip(leaves, traced)
            if not is_float
        )
        return _inverse_diagonal(
            type(self.scheme),
            treedef,
            traced,
            frozen,
            int(np.prod(self.shape)),
            floats,
        )


@functools.lru_cache(maxsize=None)
def _make_patch_blocks_fn(cls: type) -> Callable:
    """``(scheme, blocks, idx) -> patch blocks``, jitted once per class."""

    @scimba.jit
    def patch_blocks(scheme, blocks, idx):
        return cls.patch_blocks_from_blocks(scheme, blocks, idx)

    return patch_blocks


@functools.partial(scimba.jit, static_argnums=(0, 1, 2, 3, 4))
def _inverse_diagonal(
    cls: type, treedef: Any, traced: tuple, frozen: tuple, n_dofs: int, floats: list
):
    """``1 / diag(J)``, read off the blocks or from ``cls.coo_from_blocks``."""
    floats, frozen = iter(floats), iter(frozen)
    leaves = [
        next(floats)
        if is_float
        else (lambda leaf: leaf.array if isinstance(leaf, _HashableArray) else leaf)(
            next(frozen)
        )
        for is_float in traced
    ]
    scheme, blocks = scimba.tree_util.tree_unflatten(treedef, leaves)
    return _read_inverse_diagonal(
        cls, scheme, blocks, n_dofs, lambda: cls.coo_from_blocks(scheme, blocks)
    )


def _read_inverse_diagonal(
    cls: type, scheme: Any, blocks: Any, n_dofs: int, triplets: Callable
) -> Any:
    """``1 / diag(J)`` off ``diagonal_from_blocks`` or the triplets; None if unread."""
    read = getattr(cls, "diagonal_from_blocks", None)
    diagonal = None if read is None else read(scheme, blocks)
    if diagonal is None:
        coo = triplets()
        if coo is None:
            return None
        values, rows, cols = coo
        try:
            rows, cols = np.asarray(rows), np.asarray(cols)
        except (
            scimba.errors.TracerArrayConversionError,
            scimba.errors.ConcretizationTypeError,
        ):
            return None
        on_diagonal = rows == cols
        diagonal = scimba.at(scimba.xp.zeros((n_dofs,), dtype=values.dtype))[
            rows[on_diagonal]
        ].add(values[on_diagonal])
    return 1.0 / scimba.xp.reshape(diagonal, (-1,))
    values, rows, cols = cls.coo_from_blocks(scheme, blocks)
    rows, cols = np.asarray(rows), np.asarray(cols)
    on_diagonal = rows == cols
    diagonal = scimba.at(scimba.xp.zeros((n_dofs,)))[rows[on_diagonal]].add(
        values[on_diagonal]
    )
    return 1.0 / diagonal


class Level(ScimbaPytree):
    """One level of a hierarchy: a space, its scheme, and its two operators.

    The operators are properties built on demand; the data are pytree children.

    Attributes:
        space: ``VariablesFE`` or ``VariablesDG``.
        scheme: The ``Galerkin`` scheme discretising the problem on ``space``.
        dofsl_lin: Linearisation point of :attr:`matvec`.
        shape: Shape of this level's DOF array.
        n_dofs: Number of unknowns.
        blocks: The scheme's element matrices at ``dofsl_lin`` when the scheme
            says ``linearization="blocks"``, else ``None``.

    Args:
        space: ``VariablesFE`` or ``VariablesDG``.
        scheme: The ``Galerkin`` scheme discretising the problem on ``space``.
        dofsl_lin: Linearisation point of the level's matvec.
        shape: Shape of this level's DOF array.
        n_dofs: Number of unknowns.
        blocks: See the attribute; ``None`` to assemble them here if the
            scheme asks for blocks.
        residual_lin: The residual at ``dofsl_lin``, when known; assembled
            with the blocks otherwise (same trace).
    """

    space: Any = None
    scheme: Any = None
    dofsl_lin: Any = None
    shape: tuple = ()
    n_dofs: int = 0
    blocks: Any = None
    residual_lin: Any = None

    def __init__(
        self,
        space: Any,
        scheme: Any,
        dofsl_lin: Any,
        shape: tuple,
        n_dofs: int,
        blocks: Any = None,
        residual_lin: Any = None,
    ):
        self.space = space
        self.scheme = scheme
        self.dofsl_lin = dofsl_lin
        self.shape = tuple(int(n) for n in shape)
        self.n_dofs = int(n_dofs)
        if blocks is None and getattr(scheme, "linearization", "jvp") == "blocks":
            cls = type(scheme)
            if hasattr(cls, "element_matrices_and_residual"):
                # The residual at the point, from the same trace as the blocks
                # (factorised blocks on a tensor space, sum_factorisation.py).
                blocks, residual_lin = cls._make_linearisation_blocks_fn()(
                    scheme, dofsl_lin
                )
            else:
                blocks = cls._make_element_matrices_fn()(scheme, dofsl_lin)
        self.blocks = blocks
        self.residual_lin = residual_lin

    def csr(self) -> "scipy.sparse.csr_matrix | None":
        """The operator as a scipy CSR matrix, duplicates summed, or ``None``.

        Returns:
            The ``(n_dofs, n_dofs)`` CSR matrix, or ``None`` for a level whose
            scheme gives no triplets or whose blocks are being traced.
        """
        if self.blocks is None:
            return None
        triplets = self.matvec.coo()
        if triplets is None:
            return None
        return csr_from_triplets(self.n_dofs, *triplets)

    def relinearised(self, dofsl_lin: Any, scheme: Any = None) -> "Level":
        """The same level at another linearisation point, blocks reassembled.

        Args:
            dofsl_lin: The new point, in this level's DOF shape.
            scheme: The scheme to assemble with, when its parameters moved too;
                ``None`` keeps this level's.

        Returns:
            A fresh ``Level``.
        """
        return Level(
            space=self.space,
            scheme=self.scheme if scheme is None else scheme,
            dofsl_lin=dofsl_lin,
            shape=self.shape,
            n_dofs=self.n_dofs,
        )

    def with_blocks(
        self, blocks: Any, dofsl_lin: Any, residual_lin: Any = None
    ) -> "Level":
        """The same level holding other blocks (a Galerkin refresh).

        A level of another kind (a coarse level with no scheme) keeps its kind
        by overriding this.

        Args:
            blocks: The new blocks.
            dofsl_lin: The new linearisation point.
            residual_lin: The residual there, if known.

        Returns:
            A fresh ``Level``.
        """
        return Level(
            space=self.space,
            scheme=self.scheme,
            dofsl_lin=dofsl_lin,
            shape=self.shape,
            n_dofs=self.n_dofs,
            blocks=blocks,
            residual_lin=residual_lin,
        )

    @property
    def residual_fn(self) -> Callable:
        """``u_flat -> F(u)_flat``, built on demand.

        Returns:
            The residual of this level.
        """
        assembly_fn = type(self.scheme)._make_assembly_fn()
        return lambda u_flat: assembly_fn(
            self.scheme, u_flat.reshape(self.shape)
        ).reshape(-1)

    @property
    @scimba.static_value
    def constrained_static(self) -> tuple[int, ...] | None:
        """:attr:`constrained` as Python ints, for a compiled torch cycle.

        A value computed from static tables, which a compiled torch cycle
        reads back instead of tracing the numpy that builds it (see
        ``scimba.static_value``). A tuple is NOT an index array for numpy
        (``a[(3, 7)]`` indexes two axes): only for ``scimba.xp.asarray``.

        Returns:
            The indices, or ``None`` if the scheme constrains nothing.
        """
        indices = self.constrained
        return None if indices is None else tuple(int(i) for i in indices)

    @property
    def constrained(self) -> np.ndarray | None:
        """The flat DOFs this level imposes strongly (Dirichlet sides), or ``None``.

        Returns:
            An index array, or ``None`` if the scheme constrains nothing.
        """
        return self._constrained_array()

    def _constrained_array(self) -> np.ndarray | None:
        """The constrained DOFs as a numpy index array."""
        return constrained_flat_dofs(self.scheme)

    @property
    def matvec(self) -> Callable:
        """``v_flat -> (J v)_flat`` at :attr:`dofsl_lin`, built on demand.

        Returns:
            The linearised operator of this level.
        """
        if self.blocks is not None:
            return BlockMatvec(self.scheme, self.blocks, self.shape)
        jvp_fn = type(self.scheme)._make_jvp_base_fn()
        return lambda v_flat: jvp_fn(
            self.scheme, self.dofsl_lin, v_flat.reshape(self.shape)
        ).reshape(-1)


def with_model_of(scheme: Any, source: Any) -> Any:
    """A shallow copy of ``scheme`` discretising the model of ``source``.

    How a rediscretised coarse level follows the solved scheme's parameters:
    the coarse scheme keeps its space and tables, and takes the model (weak
    forms and boundary conditions, with their coefficients) of the fine
    scheme being solved. Traceable: only a pytree field changes. A weak form
    holding data of the fine space defines ``level_form()``, the form a coarse
    level takes instead.

    Args:
        scheme: The level's scheme, built on the hierarchy's reference model.
        source: The scheme being solved (traced inside a solve).

    Returns:
        The copied scheme.

    Raises:
        ValueError: If one of the two has no own model (a container sharing
            its patches' model), if the coarse scheme stores an operator
            assembled with its own model, or if the two models do not have
            the same weak forms and boundary conditions.
    """
    import copy

    if scheme is source:
        return scheme
    for name, candidate in (("coarse", scheme), ("solved", source)):
        if getattr(candidate, "pde", None) is None or getattr(
            candidate, "pde_owned_by_parent", False
        ):
            raise ValueError(
                f"the {name} scheme ({type(candidate).__name__}) has no model of "
                "its own to read or replace: a rediscretised coarse level cannot "
                "follow the solved parameters. Use Galerkin coarse levels "
                "(coarse_blocks='galerkin')."
            )
    if getattr(scheme, "stored_blocks", None) is not None:
        raise ValueError(
            "the coarse scheme stores its operator (pin_affine_operator): a new "
            "model would not reach it. Use Galerkin coarse levels."
        )
    old, new = scheme.pde, source.pde
    same = sorted(map(str, old.weak_forms)) == sorted(map(str, new.weak_forms)) and (
        sorted(map(str, getattr(old, "boundary_conditions", {})))
        == sorted(map(str, getattr(new, "boundary_conditions", {})))
    )
    if not same:
        raise ValueError(
            "the coarse level's model and the solved one do not have the same "
            "weak forms and boundary conditions: the coarse scheme was not built "
            "from the same problem."
        )
    # A form that reads fields of the fine space (a time stage: u_n and its
    # known stages) gives the one a coarse level assembles.
    forms = {
        label: form.level_form() if hasattr(form, "level_form") else form
        for label, form in new.weak_forms.items()
    }
    if any(form is not new.weak_forms[label] for label, form in forms.items()):
        new = copy.copy(new)
        new.weak_forms = forms
    copied = copy.copy(scheme)
    copied.pde = new
    return copied


def constrained_flat_dofs(scheme: Any) -> np.ndarray | None:
    """The flat DOFs a scheme imposes strongly (its Dirichlet sides).

    Args:
        scheme: A scheme (mono-domain, multi-space or container).

    Returns:
        The flat indices, or ``None`` if the scheme constrains nothing.
    """
    indices = getattr(scheme, "_boundary_node_indices", None)
    if indices is None or len(indices) == 0:
        return None
    # The nodes of the Dirichlet sides only (natural sides are free rows).
    dirichlet = _dirichlet_nodes(scheme)
    if dirichlet is not None:
        indices = dirichlet

    # Nodes expanded to the flat DOFs of every component.
    def flat(nodes: Any, width: int) -> np.ndarray:
        nodes = np.asarray(nodes).reshape(-1)
        return (nodes[:, None] * width + np.arange(width)[None, :]).reshape(-1)

    # A multi-space scheme has one table per space: shift by the offsets.
    spaces = scheme.variables_list if is_multi_space(scheme) else None
    if spaces is None:
        if len(indices) == 0:
            return None
        # A patch container says its width: its `dofsl` view is flat when
        # the patches are refined differently. Otherwise the width is the
        # DOF width, read off `dofsl`: an RT or Nedelec space has
        # `out_dim = dim` and one DOF per node (`out_dim` there zeroed the
        # wrong rows and made the H(div) cycle amplify by 4.3, 2026-10-12).
        variables = scheme.variables
        shape = getattr(variables, "dofsl_shape", None)
        shape = tuple(variables.dofsl.shape) if shape is None else shape
        width = shape[-1] if len(shape) == 2 else None
        if width is None:
            width = getattr(scheme, "out_dim", None)
        return flat(indices, int(width))

    shifted, offset = [], 0
    for space, per_space in zip(spaces, indices):
        shifted.append(flat(per_space, int(space.dofsl.shape[-1])) + offset)
        offset += int(scimba.xp.size(space.dofsl))
    joined = np.concatenate(shifted) if shifted else np.zeros(0, int)
    return joined if scimba.xp.size(joined) else None


def level_from_scheme(scheme: Any, dofsl_lin: Any = None) -> Level:
    """Bind a scheme's residual and JVP into a `Level`.

    Args:
        scheme: A ``Galerkin`` scheme (mono-domain or container).
        dofsl_lin: Linearisation point for the JVP; the scheme's zero vector by
            default.

    Returns:
        The level.
    """
    zeros = scheme._initial_dofs()
    dofsl_lin = zeros if dofsl_lin is None else dofsl_lin
    shape = zeros.shape

    return Level(
        # `variables_list` for a multi-space scheme (no singular `variables`).
        space=getattr(scheme, "variables", None) or scheme.variables_list,
        scheme=scheme,
        dofsl_lin=dofsl_lin,
        shape=shape,
        n_dofs=int(scimba.xp.size(zeros)),
    )


def _dirichlet_nodes(scheme: Any) -> Any:
    """The nodes of the sides a scheme imposes strongly, per space if several."""
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    conditions = getattr(getattr(scheme, "pde", None), "boundary_conditions", None)
    if conditions is None:
        return None
    if is_multi_space(scheme):
        if not hasattr(scheme, "_dirichlet_keys") or not hasattr(scheme, "_bnd_nodes"):
            return None
        per_space = []
        for space in range(len(scheme.variables_list)):
            keys = scheme._dirichlet_keys(space)
            nodes = [np.asarray(scheme._bnd_nodes[space][key][0]) for key in keys]
            per_space.append(
                np.unique(np.concatenate(nodes)) if nodes else np.zeros(0, int)
            )
        return per_space
    if not hasattr(scheme, "_boundary_nodes"):
        return None
    names = [name for name, cond in conditions.items() if isinstance(cond, Dirichlet)]
    if not names:
        return np.zeros(0, int)
    return np.unique(
        np.concatenate([np.asarray(scheme._boundary_nodes(name)[0]) for name in names])
    )


class Hierarchy(ScimbaPytree):
    """Levels coarse to fine, and the transfers between them.

    ``transfers[k]`` relates ``levels[k]`` (coarse) and ``levels[k + 1]`` (fine).

    Args:
        levels: `Level` objects, coarse first.
        transfers: `AbstractTransfer` objects.
        projectors: One Galerkin projector per pair of levels, coarse first
            (``projectors[k]`` maps level ``k + 1``'s blocks to level ``k``'s),
            or ``None`` where the level rediscretises.

    Raises:
        ValueError: If the two lists do not match, or if a transfer does not
            connect the two levels it sits between.
    """

    levels: Any = None
    transfers: Any = None
    projectors: Any = None

    def __init__(self, levels: list, transfers: list, projectors: list | None = None):
        if len(levels) < 2:
            raise ValueError(f"A hierarchy needs at least 2 levels, got {len(levels)}.")
        if len(transfers) != len(levels) - 1:
            raise ValueError(
                f"{len(levels)} levels need {len(levels) - 1} transfers, got "
                f"{len(transfers)}."
            )
        for k, transfer in enumerate(transfers):
            # Checked on the DOF count, through the transfer's own examples.
            coarse_size = scimba.xp.size(transfer.coarse_example())
            fine_size = scimba.xp.size(transfer.fine_example())
            if coarse_size != levels[k].n_dofs:
                raise ValueError(
                    f"transfers[{k}] expects {coarse_size} coarse DOFs, "
                    f"levels[{k}] has {levels[k].n_dofs}."
                )
            if fine_size != levels[k + 1].n_dofs:
                raise ValueError(
                    f"transfers[{k}] expects {fine_size} fine DOFs, "
                    f"levels[{k + 1}] has {levels[k + 1].n_dofs}."
                )
        self.levels = list(levels)
        self.transfers = list(transfers)
        self.projectors = (
            [None] * len(transfers) if projectors is None else list(projectors)
        )

    @property
    def n_levels(self) -> int:
        """Number of levels."""
        return len(self.levels)

    @property
    def finest(self) -> Level:
        """The finest level, the one a solve is posed on."""
        return self.levels[-1]

    @property
    def coarsest(self) -> Level:
        """The coarsest level, the one that gets solved directly."""
        return self.levels[0]

    def prolong_flat(self, k: int, coarse_flat: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Prolong from level ``k`` to level ``k + 1``, flat in and flat out.

        Args:
            k: Index of the coarse level.
            coarse_flat: Flattened coarse DOFs.

        Returns:
            The flattened prolonged DOFs.
        """
        transfer = self.transfers[k]
        shaped = coarse_flat.reshape(self.levels[k].shape)
        # In the vector's precision (MG `precision`).
        return transfer.prolong(shaped).reshape(-1).astype(coarse_flat.dtype)

    def restrict_dual_flat(
        self, k: int, fine_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Restrict a residual from level ``k + 1`` to level ``k``.

        Args:
            k: Index of the coarse level.
            fine_flat: Flattened fine residual.

        Returns:
            The flattened restricted residual.
        """
        transfer = self.transfers[k]
        shaped = fine_flat.reshape(self.levels[k + 1].shape)
        return transfer.restrict_dual(shaped).reshape(-1)

    def restrict_primal_flat(
        self, k: int, fine_flat: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Restrict a solution from level ``k + 1`` to level ``k`` (FAS).

        Args:
            k: Index of the coarse level.
            fine_flat: Flattened fine solution.

        Returns:
            The flattened restricted solution.
        """
        transfer = self.transfers[k]
        shaped = fine_flat.reshape(self.levels[k + 1].shape)
        return transfer.restrict_primal(shaped).reshape(-1)


def transfer_between(
    coarse_scheme: Any, fine_scheme: Any, children_of: Any = None
) -> Any:
    """The transfer that fits two levels, chosen by a rule on the spaces.

    A container gets a patch transfer (conforming if it has an ``extraction``),
    a multi-space scheme one transfer per space, a single space
    :func:`transfer_between_spaces`.

    Args:
        coarse_scheme: The coarse level's scheme, or container.
        fine_scheme: The fine level's, same structure.
        children_of: ``(n_coarse_cells, 2**dim)`` fine cells of each coarse
            cell, in the ``2a+b`` order (``4a+2b+c`` in 3D); required for a
            nested unstructured mesh, derived
            when omitted (Cartesian). For a container, one table per patch; for
            several spaces the one table of their mesh (or one per space).

    Returns:
        An `AbstractTransfer`.
    """
    if hasattr(coarse_scheme, "schemes"):  # a patch container
        tables = children_of or [None] * len(coarse_scheme.schemes)
        patch_transfers = [
            transfer_between(coarse, fine, table)
            for coarse, fine, table in zip(
                coarse_scheme.schemes, fine_scheme.schemes, tables
            )
        ]
        # Conforming containers (an `extraction`) share DOFs between patches.
        if getattr(coarse_scheme, "extraction", None) is not None:
            return ConformingPatchTransfer(coarse_scheme, fine_scheme, patch_transfers)
        return PatchTransfer(coarse_scheme, fine_scheme, patch_transfers)

    if is_multi_space(coarse_scheme):
        # One transfer per space, chosen as if the space were alone.
        # The spaces share one mesh, hence one children table.
        tables = children_of
        if tables is None or getattr(tables, "ndim", 0) == 2:
            tables = [children_of] * len(coarse_scheme.variables_list)
        return MultiSpaceTransfer(
            coarse_scheme,
            fine_scheme,
            [
                transfer_between_spaces(coarse, fine, table)
                for coarse, fine, table in zip(
                    coarse_scheme.variables_list, fine_scheme.variables_list, tables
                )
            ],
        )

    return transfer_between_spaces(
        coarse_scheme.variables, fine_scheme.variables, children_of
    )


def _is_tensor_nodal(space: Any, if_traced: bool | None = None) -> bool:
    """Whether a broken space's basis is the tensor Lagrange basis, in its order."""
    basis = space.trial_basis
    dim = int(space.mesh.dim)
    n_basis = int(basis.nb_basis)
    order = round(n_basis ** (1.0 / dim)) - 1
    if (order + 1) ** dim != n_basis:
        return False
    axis = np.arange(order + 1) / max(order, 1)
    nodes = np.array(list(itertools.product(axis, repeat=dim)))
    by_logical = getattr(basis, "local_basis_by_logical", None)
    if by_logical is None:
        # The count alone is not an answer (a tensor Taylor basis has the count
        # of a Q_p): Kronecker test at the physical nodes of cell 0.
        mesh = space.mesh
        if not hasattr(mesh, "_unit_hypercube_to_cell") or not hasattr(mesh, "mapping"):
            return True
        points = mesh.mapping.local_mapping(
            mesh._unit_hypercube_to_cell(0, scimba.xp.asarray(nodes))
        )
        values = scimba.vmap(lambda x: basis_values(basis, 0, x, None))(points)
        if if_traced is not None and scimba.is_tracing(values):
            return if_traced
        values = np.asarray(values).reshape(nodes.shape[0], n_basis, -1)
        # a "vec" basis repeats each scalar shape function on every component
        return all(
            np.allclose(values[:, :, c], np.eye(n_basis), atol=1e-10)
            for c in range(values.shape[-1])
        )
    # Eager on purpose: a jit around this fresh closure compiles once per call.
    y_nodes = scimba.xp.asarray(nodes)
    values = scimba.vmap(lambda y: by_logical(y, 0, space.mesh))(y_nodes)
    if if_traced is not None and scimba.is_tracing(values):
        return if_traced
    values = np.asarray(values).reshape(nodes.shape[0], n_basis, -1)
    # a basis with ``out_dim > 1`` repeats each scalar shape function on every
    # component (as the physical branch above reads it)
    return all(
        np.allclose(values[:, :, c], np.eye(n_basis), atol=1e-10)
        for c in range(values.shape[-1])
    )


def _shared_factor(coarse: Any, fine: Any) -> Any:
    """``FactorTransfer`` for two tensor spaces with the same second factor."""
    from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
    from scimba_jax.linear_approximation.transfer.factor import FactorTransfer

    a, b = getattr(coarse, "trial_basis", None), getattr(fine, "trial_basis", None)
    if not (isinstance(a, TensorBasis) and isinstance(b, TensorBasis)):
        return None
    section_coarse = coarse._dof_map._section_variables()
    section_fine = fine._dof_map._section_variables()
    factor_of = getattr(coarse._dof_map, "_factor_variables", None)
    if factor_of is not None:
        # Both factors glued (GluedTensorDofMap): one transfer per factor.
        from scimba_jax.linear_approximation.transfer.factor import KroneckerTransfer

        return KroneckerTransfer(
            coarse,
            fine,
            transfer_between_spaces(section_coarse, section_fine),
            transfer_between_spaces(factor_of(), fine._dof_map._factor_variables()),
        )
    if a.basis_b.nb_basis != b.basis_b.nb_basis:
        return None
    return FactorTransfer(
        coarse, fine, transfer_between_spaces(section_coarse, section_fine)
    )


def transfer_between_spaces(coarse: Any, fine: Any, children_of: Any = None) -> Any:
    """The transfer that fits a pair of spaces.

    Broken: ``CellwiseTransfer`` (tensor nodal) or ``CellwiseL2Transfer``;
    Hermite-Bezier: ``HermiteBezierTransfer``; nested table: ``NestedTransfer``
    (``NestedVectorElementTransfer`` for a vector element); spline:
    ``SplineTransfer``; vector element on a Cartesian
    grid: ``NestedVectorElementTransfer`` on the arithmetic child table;
    tensor Lagrange nodal basis: ``StructuredTransfer``.

    Args:
        coarse: The coarse space.
        fine: The fine space.
        children_of: Children table for a nested hierarchy, or None.

    Returns:
        An `AbstractTransfer`.

    Raises:
        ValueError: If the element is continuous, unknown to the dispatcher and
            not the tensor Lagrange nodal basis.
    """
    # A spline de Rham member (vector or L2), or an H1 spline on a patch with
    # non-uniform breaks: the per-component knot-insertion transfer. The scalar
    # SplineTransfer (the same transfer) checks a degree read off
    # nb_basis ** (1/dim), wrong for both.
    if getattr(coarse.trial_basis, "spline_kind", None) in (
        "hcurl",
        "hdiv",
        "l2",
    ) or (
        getattr(coarse.trial_basis, "spline_regularity", None) is not None
        and (mesh_breaks(coarse.mesh) is not None or mesh_breaks(fine.mesh) is not None)
    ):
        from scimba_jax.linear_approximation.transfer.spline_derham import (
            SplineDerhamTransfer,
        )

        return SplineDerhamTransfer(coarse, fine)
    factored = _shared_factor(coarse, fine)
    if factored is not None:
        return factored
    if (
        getattr(fine.trial_basis, "hermite_frame", None) == "cells"
        and getattr(coarse.trial_basis, "hermite_frame", None) != "cells"
    ):
        # a nodal level on the HB cells (p-step under cells that cannot coarsen)
        from scimba_jax.linear_approximation.transfer.hermite_bezier_cells import (
            LagrangeToHermiteCellTransfer,
        )

        return LagrangeToHermiteCellTransfer(coarse, fine, children_of)
    # a vector element: a `dof_layout`, or the density-mapped DQ
    vector = (
        getattr(coarse.trial_basis, "dof_layout", None) is not None
        or getattr(coarse.trial_basis, "derham_kind", None) == "l2"
    )
    if children_of is not None and np.asarray(children_of).ndim == 2:
        if np.asarray(children_of).shape[1] == 1:  # same cells, two degrees
            if vector:
                return NestedVectorElementTransfer(coarse, fine, children_of)
            return NestedDegreeTransfer(coarse, fine, children_of)
    if not hasattr(coarse, "connectivity"):  # broken: a cell owns its DOFs
        table = (
            structured_children(coarse.mesh.n_cells)
            if children_of is None
            else children_of
        )
        # The basis decides (Kronecker test), not the DOF count.
        if _is_tensor_nodal(coarse) and _is_tensor_nodal(fine):
            return CellwiseTransfer(coarse, fine, table)
        return CellwiseL2Transfer(coarse, fine, table)
    # HB on a cell list (vertex frames, scaled gather): the cellwise subdivision.
    if getattr(coarse.trial_basis, "hermite_frame", None) == "cells":
        from scimba_jax.linear_approximation.transfer.hermite_bezier_cells import (
            HermiteCellTransfer,
        )

        return HermiteCellTransfer(coarse, fine, children_of)
    # A Hermite-Bezier basis declares its order; its DOFs are derivatives,
    # which neither nodal interpolation nor knot insertion prolongs.
    if getattr(coarse.trial_basis, "hermite_order", None) is not None:
        return HermiteBezierTransfer(coarse, fine, children_of)
    # A vector element (`vector`, above) declares a `dof_layout`; its DOFs are
    # face moments. The density-mapped DQ is fitted cell by cell too.
    if children_of is not None:
        if vector:
            return NestedVectorElementTransfer(coarse, fine, children_of)
        return NestedTransfer(coarse, fine, children_of)
    # A spline basis declares its regularity; its DOFs are coefficients.
    if getattr(coarse.trial_basis, "spline_regularity", None) is not None:
        return SplineTransfer(coarse, fine)
    if vector:
        # Cartesian children by arithmetic, then the same per-cell fit as on a
        # nested hierarchy; the dense VectorElementTransfer stays the oracle,
        # and the fallback for a mesh that does not count its cells per axis.
        if getattr(coarse.mesh, "n_cells", None) is None:
            return VectorElementTransfer(coarse, fine)
        counts = tuple(int(n) for n in np.atleast_1d(coarse.mesh.n_cells))
        dim = int(coarse.mesh.dim)
        if len(counts) == 1 and dim > 1:
            counts = counts * dim
        return NestedVectorElementTransfer(coarse, fine, structured_children_nd(counts))
    # Nodal interpolation is right for a Lagrange basis only: for any other
    # continuous element it moves the function, silently. Under a trace (a
    # geometry per member) the test cannot be read: the nodal rule as before.
    if not (
        _is_tensor_nodal(coarse, if_traced=True)
        and _is_tensor_nodal(fine, if_traced=True)
    ):
        raise ValueError(
            f"transfer_between_spaces has no rule for the continuous element "
            f"{type(coarse.trial_basis).__name__} (its basis is not the tensor "
            f"Lagrange nodal basis, so nodal interpolation would not preserve "
            f"the function). Give a children table, declare the element "
            f"(hermite_order, spline_regularity, dof_layout) or build the "
            f"transfer yourself (AbstractTransfer) and pass it to the hierarchy."
        )
    return StructuredTransfer(coarse, fine)


def galerkin_projector(fine_level: Level, transfer: Any, coarse_scheme: Any) -> Any:
    """The projector ``P^T A_h P`` from a fine level to the coarse scheme below it.

    Dispatched on the fine scheme's class; nothing of the coarse level is
    assembled.

    Args:
        fine_level: The level above, holding its blocks.
        transfer: The transfer between the two levels.
        coarse_scheme: The coarse scheme (or container), for its layout.

    Returns:
        A projector, ``fine blocks -> coarse blocks``.

    Raises:
        ValueError: If the fine level holds no blocks, or its scheme cannot
            coarsen them.
    """
    if fine_level.blocks is None:
        raise ValueError(
            "Galerkin coarsening needs the fine level's blocks: build the "
            "schemes with linearization='blocks'."
        )
    cls = type(fine_level.scheme)
    method = getattr(cls, "galerkin_projector", None)
    if method is None:
        raise ValueError(f"{cls.__name__} has no galerkin_projector.")
    # A projector that needs no cell matrices of P (factorised Kronecker
    # blocks): built before them (191M floats for a quintic 16^3 level).
    direct = getattr(cls, "galerkin_projector_without_prolongation", None)
    projector = None if direct is None else direct(fine_level.blocks, coarse_scheme)
    if projector is not None:
        if hasattr(projector, "set_dense_fallback"):
            # a relinearised cycle may hand it dense element matrices (the
            # diagonal block of a saddle system): projected the usual way
            projector.set_dense_fallback(
                lambda dense: method(
                    dense,
                    transfer.local_prolongation(),
                    coarse_scheme,
                    fine_level.scheme,
                )
            )
        return projector
    return method(
        fine_level.blocks,
        transfer.local_prolongation(),
        coarse_scheme,
        fine_level.scheme,
    )


def galerkin_coarse_blocks(fine_level: Level, transfer: Any, coarse_scheme: Any) -> Any:
    """The coarse level's blocks as ``P^T A_h P`` of the fine level's.

    :func:`galerkin_projector` applied once.

    Args:
        fine_level: The level above, holding its blocks.
        transfer: The transfer between the two levels.
        coarse_scheme: The coarse scheme (or container), for its layout.

    Returns:
        Blocks in the coarse scheme's own format.
    """
    return galerkin_projector(fine_level, transfer, coarse_scheme)(fine_level.blocks)


def galerkin_level(scheme: Any, blocks: Any, dofsl_lin: Any = None) -> Level:
    """A level carrying projected blocks, on the scheme a Galerkin level uses.

    Args:
        scheme: The coarse scheme as built.
        blocks: Its blocks, projected from the level above.
        dofsl_lin: Its linearisation point; the zero DOFs by default.

    Returns:
        The level.
    """
    scheme = type(scheme).galerkin_level_scheme(scheme)
    zeros = scheme._initial_dofs()
    dofsl_lin = zeros if dofsl_lin is None else dofsl_lin
    return Level(
        space=getattr(scheme, "variables", None) or scheme.variables_list,
        scheme=scheme,
        dofsl_lin=dofsl_lin,
        shape=zeros.shape,
        n_dofs=int(scimba.xp.size(zeros)),
        blocks=blocks,
    )


def _levels_from(
    schemes: list, transfers: list, coarse_blocks: str, finest: Any = None
) -> tuple:
    """The levels of a hierarchy, coarse first, blocks as ``coarse_blocks`` says."""
    if coarse_blocks not in ("rediscretised", "galerkin", "auto"):
        raise ValueError(
            "coarse_blocks must be 'rediscretised', 'galerkin' or 'auto', got "
            f"{coarse_blocks!r}."
        )
    projectors = [None] * len(transfers)
    if coarse_blocks == "rediscretised":
        return [level_from_scheme(scheme) for scheme in schemes], projectors
    levels = [None] * len(schemes)
    levels[-1] = level_from_scheme(schemes[-1]) if finest is None else finest
    for k in reversed(range(len(schemes) - 1)):
        scheme = schemes[k]
        # Level by level: under "auto" a level may rediscretise and the one
        # below project again from it.
        try:
            projector = galerkin_projector(levels[k + 1], transfers[k], scheme)
        except (NotImplementedError, ValueError):
            if coarse_blocks != "auto":
                raise
            levels[k] = level_from_scheme(scheme)
            continue
        projectors[k] = projector
        levels[k] = galerkin_level(scheme, projector(levels[k + 1].blocks))
    return levels, projectors


def build_hierarchy_structured(
    scheme_factory: Callable,
    n_cells_finest: Any,
    n_levels: int,
    refine: int = 2,
    coarse_blocks: str = "auto",
    coarse_factory: Callable | None = None,
) -> Hierarchy:
    """Nested Cartesian levels, coarsened by dividing the cell counts.

    Also serves a patch container of Cartesian patches.

    Args:
        scheme_factory: ``n_cells -> Galerkin``, called once per level with a
            tuple of cell counts, coarsest first.
        n_cells_finest: Cell counts of the finest level (per direction, or
            whatever the factory reads on a container).
        n_levels: Number of levels, including the finest.
        refine: Ratio between two consecutive levels, or one ratio per pair
            of consecutive levels, coarse first (``n_levels - 1`` integers:
            ``(2, 3)`` coarsens 6 to 3 then to 1).
        coarse_blocks: ``"auto"`` (default), ``"galerkin"`` or
            ``"rediscretised"``; see :func:`_levels_from`.
        coarse_factory: What builds the coarse levels' schemes, when it is not
            ``scheme_factory`` (e.g. without stored geometry under Galerkin).

    Returns:
        A `Hierarchy`, coarse first.

    Raises:
        ValueError: If the finest counts are not divisible by ``refine`` all the
            way down.
    """
    if n_levels < 2:
        raise ValueError(f"A hierarchy needs at least 2 levels, got {n_levels}.")
    counts = tuple(int(n) for n in np.atleast_1d(n_cells_finest))
    ratios = (
        (int(refine),) * (n_levels - 1)
        if np.ndim(refine) == 0
        else tuple(int(r) for r in refine)
    )
    if len(ratios) != n_levels - 1:
        raise ValueError(f"{len(ratios)} ratios for {n_levels} levels.")

    per_level = [counts]
    for level in range(1, n_levels):
        ratio = ratios[-level]
        coarser = []
        for n in per_level[0]:
            if n % ratio:
                raise ValueError(
                    f"{counts} cannot be coarsened {n_levels - 1} times by "
                    f"{refine}: {n} is not divisible at level {level}."
                )
            coarser.append(n // ratio)
        per_level.insert(0, tuple(coarser))
    return build_hierarchy_levels(
        scheme_factory, per_level, coarse_blocks, coarse_factory
    )


def build_hierarchy_levels(
    scheme_factory: Callable,
    levels: Sequence,
    coarse_blocks: str = "auto",
    coarse_factory: Callable | None = None,
) -> Hierarchy:
    """A hierarchy of the schemes ``scheme_factory(level)``, coarse first.

    What makes the levels is the caller's (cell counts, nested meshes, a
    spline sequence per level of break removal); the transfers are
    :func:`transfer_between` consecutive levels.

    Args:
        scheme_factory: ``level -> Galerkin``.
        levels: The levels' descriptions, coarse first.
        coarse_blocks: As in :func:`build_hierarchy_structured`.
        coarse_factory: As in :func:`build_hierarchy_structured`.

    Returns:
        A `Hierarchy`, coarse first.
    """
    per_level = list(levels)
    n_levels = len(per_level)
    coarse_factory = scheme_factory if coarse_factory is None else coarse_factory
    if coarse_blocks == "galerkin":
        # the coarse levels never assemble: their containers do not prepare
        from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
            deferred_preparation,
        )

        with deferred_preparation():
            schemes = [coarse_factory(c) for c in per_level[:-1]]
    else:
        schemes = [coarse_factory(c) for c in per_level[:-1]]
    schemes.append(scheme_factory(per_level[-1]))
    finest = _finest_beside(schemes[-1], coarse_blocks)
    transfers = [
        transfer_between(schemes[k], schemes[k + 1]) for k in range(n_levels - 1)
    ]
    finest = None if finest is None else finest.result()
    levels, projectors = _levels_from(schemes, transfers, coarse_blocks, finest)
    return Hierarchy(levels, transfers, projectors)


def _finest_beside(scheme: Any, coarse_blocks: str) -> Any:
    """The finest level made in a thread while the transfers are built, or None."""
    from scimba_jax.utils.host_workers import SETUP_THREADS

    if (
        not SETUP_THREADS
        or coarse_blocks == "rediscretised"
        or scimba.get_backend() != "jax"
        or not scimba.outside_traces()
        or getattr(scheme, "linearization", "jvp") != "blocks"
    ):
        return None
    import concurrent.futures

    pool = concurrent.futures.ThreadPoolExecutor(1)
    future = pool.submit(level_from_scheme, scheme)
    pool.shutdown(wait=False)  # the thread ends with its one job
    return future


def build_hierarchy_nested(
    scheme_factory: Callable,
    macro_hierarchy: Any,
    n_levels: int | None = None,
    coarse_blocks: str = "auto",
    coarse_factory: Callable | None = None,
) -> Hierarchy:
    """Levels from a nested macro-mesh hierarchy (GMSH, refined 1-to-4).

    The levels must come from ``mesh_hierarchy`` (genuine 1-to-4 refinements).

    Args:
        scheme_factory: ``macro_mesh -> Galerkin``, called once per level.
        macro_hierarchy: A `MeshHierarchy`.
        n_levels: How many of its levels to use, finest first; all of them by
            default.
        coarse_blocks: As in :func:`build_hierarchy_structured`.
        coarse_factory: As in :func:`build_hierarchy_structured`.

    Returns:
        A `Hierarchy`, coarse first.

    Raises:
        ValueError: If fewer than two levels are asked for or available.
    """
    available = macro_hierarchy.n_levels
    n_levels = available if n_levels is None else int(n_levels)
    if n_levels < 2:
        raise ValueError(f"A hierarchy needs at least 2 levels, got {n_levels}.")
    if n_levels > available:
        raise ValueError(
            f"The macro hierarchy has {available} levels, {n_levels} asked for."
        )

    first = available - n_levels  # keep the FINEST n_levels
    coarse_factory = scheme_factory if coarse_factory is None else coarse_factory
    schemes = [coarse_factory(macro_hierarchy[k]) for k in range(first, available - 1)]
    schemes.append(scheme_factory(macro_hierarchy[available - 1]))
    transfers = [
        transfer_between(
            schemes[k], schemes[k + 1], macro_hierarchy.children_of(first + k)
        )
        for k in range(n_levels - 1)
    ]
    levels, projectors = _levels_from(schemes, transfers, coarse_blocks)
    return Hierarchy(levels, transfers, projectors)


@functools.partial(scimba.jit, static_argnums=(0, 3))
def _level_columns(
    jvp_fn: Any, scheme: Any, dofsl_lin: Any, shape: tuple, probes: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``J`` applied to a batch of columns, without a closure in the cache key."""
    return scimba.vmap(
        lambda probe: jvp_fn(scheme, dofsl_lin, probe.reshape(shape)).reshape(-1)
    )(probes)


@functools.lru_cache(maxsize=None)
def _make_block_columns_fn(cls: type) -> Callable:
    """``(scheme, blocks, probes, shape) -> J probes``, jitted once per class."""

    @functools.partial(scimba.jit, static_argnums=3)
    def block_columns(scheme, blocks, probes, shape):
        def column(probe):
            return cls._block_apply(scheme, blocks, probe.reshape(shape)).reshape(-1)

        return scimba.vmap(column)(probes)

    return block_columns


def csr_from_triplets(
    n_dofs: int, values: Any, rows: Any, cols: Any
) -> "scipy.sparse.csr_matrix":
    """``(values, rows, cols)`` with duplicates into one scipy CSR matrix (host side).

    Args:
        n_dofs: The matrix size.
        values: The entries, concrete.
        rows: Their rows.
        cols: Their columns.

    Returns:
        The ``(n_dofs, n_dofs)`` CSR matrix, sorted, duplicates summed.
    """
    matrix = scipy.sparse.csr_matrix(
        (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
        shape=(int(n_dofs), int(n_dofs)),
    )
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


@functools.partial(scimba.jit, static_argnums=0)
def _dense_from_triplets(
    n_dofs: int, values: scimba.xp.ndarray, rows: np.ndarray, cols: np.ndarray
) -> scimba.xp.ndarray:
    """The dense matrix of COO triplets, duplicates summed."""
    return scimba.at(scimba.xp.zeros((n_dofs, n_dofs)))[rows, cols].add(values)


def assemble_level_operator(level: Level, chunk: int = 256) -> scimba.xp.ndarray:
    """The operator of a level, dense, keyed without a closure.

    Args:
        level: The level to materialise.
        chunk: Probe columns per vmapped call, capped at ``level.n_dofs``.

    Returns:
        ``(n_dofs, n_dofs)``.
    """
    n_dofs = level.n_dofs
    if level.blocks is not None:
        triplets = level.matvec.coo()
        if triplets is not None:
            # The entries are known: one scatter-add, no product at all.
            values, rows, cols = triplets
            return _dense_from_triplets(n_dofs, values, rows, cols)
        # A container: each column is a block product, and the blocks
        # travel as arguments, so the key is the class and the shapes.
        block_columns = _make_block_columns_fn(type(level.scheme))
        chunk = min(chunk, n_dofs)
        columns = [
            block_columns(
                level.scheme,
                level.blocks,
                scimba.nn.one_hot(scimba.xp.arange(start, start + chunk), n_dofs),
                level.shape,
            )
            for start in range(0, n_dofs, chunk)
        ]
        return scimba.xp.concatenate(columns, axis=0)[:n_dofs].T
    jvp_fn = type(level.scheme)._make_jvp_base_fn()
    # The width is capped at `n_dofs`, keeping every chunk the same shape.
    chunk = min(chunk, n_dofs)
    columns = [
        _level_columns(
            jvp_fn,
            level.scheme,
            level.dofsl_lin,
            level.shape,
            scimba.nn.one_hot(scimba.xp.arange(start, start + chunk), n_dofs),
        )
        for start in range(0, n_dofs, chunk)
    ]
    return scimba.xp.concatenate(columns, axis=0)[:n_dofs].T
