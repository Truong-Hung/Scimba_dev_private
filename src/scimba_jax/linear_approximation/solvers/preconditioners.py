"""Matrix-free preconditioners for the Krylov linear solvers.

Each ``AbstractPreconditioner`` builds the action ``v -> M^{-1} v`` of a DG or
CG-FEM linearised operator.
"""

from __future__ import annotations

import difflib
import functools
import inspect
import warnings
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.scheme_api import is_multi_space
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.host_graph import (  # noqa: F401 (re-exported)
    clique_pairs,
    greedy_colours,
    pattern_colours,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


@functools.partial(scimba.jit, static_argnums=(2, 3))
def _block_diag_apply(
    A_inv: scimba.xp.ndarray,  # noqa: N803
    v_flat: scimba.xp.ndarray,
    n_cells: int,
    block_size: int,  # noqa: N803
):
    """``vmap(A_inv @ x)`` on uniform blocks, compiled once per shape."""
    v = v_flat.reshape(n_cells, block_size)
    return scimba.vmap(lambda x: A_inv @ x)(v).reshape(-1)


@functools.partial(scimba.jit, static_argnums=(2, 3))
def _block_diag_apply_general(
    A_inv: scimba.xp.ndarray,  # noqa: N803
    v_flat: scimba.xp.ndarray,
    n_cells: int,
    block_size: int,  # noqa: N803
):
    """``vmap(A_k_inv @ x_k)``, one block per cell, compiled once per shape."""
    v = v_flat.reshape(n_cells, block_size)
    return scimba.vmap(lambda A, x: A @ x)(A_inv, v).reshape(-1)  # noqa: N803


def _central_cell(mesh: Any, n_cells: int) -> int:
    """The cell at the middle of a Cartesian grid, ``n_cells // 2`` otherwise."""
    per_direction = getattr(mesh, "n_cells", None)
    try:
        shape = tuple(int(n) for n in per_direction)
    except TypeError:
        return n_cells // 2
    if int(np.prod(shape)) != n_cells:
        return n_cells // 2
    return int(np.ravel_multi_index(tuple(n // 2 for n in shape), shape))


def _block_diag_factory(a_inv: scimba.xp.ndarray, sizes: tuple):
    """``v -> M^-1 v`` for a uniform block diagonal, from stored data."""
    n_cells, block_size = sizes
    return lambda v: _block_diag_apply(a_inv, v, n_cells, block_size)


def _block_diag_general_factory(a_inv: scimba.xp.ndarray, sizes: tuple):
    """The same, one block per cell."""
    n_cells, block_size = sizes
    return lambda v: _block_diag_apply_general(a_inv, v, n_cells, block_size)


def invert_cell_blocks(cells: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``(n, w, w)`` inverses of square cell blocks given as ``(n, ...)`` of ``w^2``.

    Args:
        cells: Cell blocks, ``(n, k, o, k, o)`` or already ``(n, w, w)``.

    Returns:
        The inverted blocks, ``(n, w, w)``.
    """
    n_cells = cells.shape[0]
    width = int(round(float(np.sqrt(np.prod(cells.shape[1:])))))
    return scimba.vmap(scimba.xp.linalg.inv)(cells.reshape(n_cells, width, width))


def apply_cell_inverses(
    inverses: scimba.xp.ndarray, r: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``r -> blockdiag(inverses) r``, the cells laid out one after the other.

    Args:
        inverses: ``(n, w, w)``.
        r: ``(n w,)``.

    Returns:
        ``(n w,)``.
    """
    n_cells, width = inverses.shape[:2]
    local = r.reshape(n_cells, width)
    return scimba.xp.einsum("eij,ej->ei", inverses, local).reshape(-1)


def _cell_table_factory(data: tuple, sizes: tuple):
    """``v -> M^-1 v`` for disjoint cell blocks read through an index table."""
    idx, inverses = data
    (n_dofs,) = sizes

    def apply(v):
        padded = scimba.xp.concatenate([v, scimba.xp.zeros(1, dtype=v.dtype)])
        local = scimba.xp.einsum("cij,cj->ci", inverses, padded[idx])
        out = scimba.xp.zeros(n_dofs + 1, dtype=local.dtype)
        return scimba.at(out)[idx].add(local)[:n_dofs]

    return apply


def _traced(*trees: Any) -> bool:
    """Whether any leaf of ``trees`` is a tracer (a solve's own values)."""
    return any(
        scimba.is_tracing(leaf)
        for leaf in scimba.tree_util.tree_leaves(trees)
        if isinstance(leaf, scimba.Array)
    )


def _batched(tree: Any) -> bool:
    """Whether a leaf of ``tree`` carries a batch axis of the ``vmap`` being traced."""
    return any(
        scimba.is_batched(leaf)
        for leaf in scimba.tree_util.tree_leaves(tree)
        if isinstance(leaf, scimba.Array)
    )


def refuse_frozen_in_batch(frozen: Any, operator: Any, name: str) -> None:
    """Raise when a preconditioner set up once meets an operator that varies.

    Inside a batch of solves (``vmap``), the operator a solve hands over
    varies over the batch when its values (the blocks it carries) are
    batched. A preconditioner whose own values are not would precondition
    every member with the operator it was set up on: not a wrong solution,
    but one member's preconditioner for all, which the Krylov may not
    survive (a multigrid whose smoother bounds belong to another operator).
    Only an operator carrying its blocks is checked; a JVP says nothing.

    Args:
        frozen: The preconditioner (its leaves are read).
        operator: The operator of the solve, or None.
        name: Its name, for the message.

    Raises:
        ValueError: If the operator's blocks are batched and ``frozen``'s
            leaves are not.
    """
    blocks = getattr(operator, "blocks", None)
    if blocks is None or not _batched(blocks) or _batched(frozen):
        return
    raise ValueError(
        f"{name} was set up once, on one operator, and is applied in a batch "
        "of solves whose operators vary (a vmap over parameters or PDE data): "
        "every member would get the preconditioner of the operator it was set "
        f"up on. Give per_solve({name.lower()}) to the solver (the "
        "preconditioner of each member, set up in the batch), or declare the "
        "sharing (MG(..., shared_in_batch=True), Schwarz.freeze(..., "
        "shared_in_batch=True)) for a deliberate reference preconditioner."
    )


def has_functional_field(scheme: Any) -> bool:
    """Whether the model of ``scheme`` holds a functional field (data on space).

    A ``ParametricField`` or an ``AbstractFunctionalField`` is a coefficient
    given as a function of the point and of per-member data: it varies in
    space by construction, so a preconditioner that replicates one cell's
    block (``BlockJacobiPreconditioner(uniform_mesh=True)``) cannot stand for
    it. Structural (the pytree's nodes), traceable.

    Args:
        scheme: A scheme (its ``pde`` is searched), or None.

    Returns:
        True when one is found.
    """
    from scimba_jax.utils.functional_fields import (
        AbstractFunctionalField,
        ParametricField,
    )

    kinds = (AbstractFunctionalField, ParametricField)
    model = getattr(scheme, "pde", None)
    if model is None:
        return False
    nodes = scimba.tree_util.tree_leaves(model, is_leaf=lambda x: isinstance(x, kinds))
    return any(isinstance(node, kinds) for node in nodes)


def _diagonal_factory(inverse: scimba.xp.ndarray):
    """``v -> inverse * v``."""
    return lambda v: inverse * v


#: The attributes the solvers read from a preconditioner (by duck typing). A
#: class attribute spelt close to one of these but not equal is a typo.
PRECONDITIONER_ATTRIBUTES = (
    "wants_operator",
    "builds_from_operator",
    "sets_up_on_solved_scheme",
    "transpose",
    "symmetric",
    "per_solve_version",
    "per_solve_refusal",
)


class PreconditionerProtocol:
    """The attributes of a preconditioner, with explicit defaults.

    The solvers read them with ``getattr(pc, name, default)``, so a duck-typed
    preconditioner works; a class that inherits this one has the defaults
    spelt out and is checked when it is defined:

    * a class attribute (or method) whose name is close to one of
      :data:`PRECONDITIONER_ATTRIBUTES` without being one (``want_operator``,
      ``sets_up_on_solved_schem``) raises ``TypeError`` instead of silently
      meaning the default;
    * a ``build`` that takes an ``operator`` argument while ``wants_operator``
      is False (it would receive ``operator=None``), or a ``wants_operator``
      class whose ``build`` takes no ``operator``, raises ``TypeError``.
    """

    #: ``build`` takes the solver's linearised operator as a 5th argument.
    wants_operator: bool = False
    #: ``build`` reads only ``self`` and the operator (a torch site compiles
    #: the Krylov and the preconditioner as one).
    builds_from_operator: bool = False
    #: ``build`` reads the scheme and operator it is handed: each solve of a
    #: batch gets its own set-up.
    sets_up_on_solved_scheme: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check the attributes of a new class.

        Args:
            **kwargs: Forwarded to the next base.

        Raises:
            TypeError: On a misspelt attribute, or on a ``build`` signature that
                disagrees with ``wants_operator``.
        """
        super().__init_subclass__(**kwargs)
        known = set(PRECONDITIONER_ATTRIBUTES)
        for name in vars(cls):
            if name.startswith("_") or name in known:
                continue
            close = difflib.get_close_matches(name, PRECONDITIONER_ATTRIBUTES, 1, 0.85)
            if close:
                raise TypeError(
                    f"{cls.__name__}.{name}: did you mean {close[0]!r}? The "
                    "solvers read that attribute by name; a misspelt one means "
                    "its default."
                )
        build = vars(cls).get("build")
        if build is None:
            return
        try:
            params = inspect.signature(build).parameters
        except (TypeError, ValueError):  # pragma: no cover - not introspectable
            return
        takes_operator = "operator" in params or any(
            p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values()
        )
        if "operator" in params and not cls.wants_operator:
            raise TypeError(
                f"{cls.__name__}.build takes an `operator` argument but "
                "wants_operator is False: build would be called without it and "
                "get operator=None. Set wants_operator = True."
            )
        if cls.wants_operator is True and not takes_operator:
            raise TypeError(
                f"{cls.__name__}.wants_operator is True but build has no "
                "`operator` parameter (the solver passes it as the 5th argument)."
            )


class AbstractPreconditioner(PreconditionerProtocol, ABC):
    """Operator ``M^-1`` for a Krylov solver: :meth:`build` returns ``v -> M^-1 v``.

    A solve calls :meth:`build` inside its trace with the scheme it solves.
    A preconditioner that sets itself up there (:attr:`sets_up_on_solved_scheme`)
    follows each member of a batch of solves; one whose setup was done once,
    eagerly, on a reference scheme (a multigrid, a coloured Jacobi) does so
    through :func:`per_solve`, which calls :meth:`on_scheme` in each solve.
    """

    #: :meth:`build` reads the scheme and operator it is handed (Jacobi blocks,
    #: polynomial, Nystrom, block Schur): each solve already gets its own.
    sets_up_on_solved_scheme: bool = False

    def on_scheme(
        self,
        scheme: Any,
        dofsl: Any,
        operator: Any = None,
        jvp_fn: Any = None,
    ) -> "AbstractPreconditioner":
        """This preconditioner set up on ``scheme`` (traced: the solved one).

        The setup is array computation on the scheme's values; what does not
        depend on them (colourings, transfers, sizes) is reused from ``self``.

        Args:
            scheme: The scheme being solved.
            dofsl: The linearisation point, in the scheme's DOF shape.
            operator: The solver's linearised operator, flat, or None.
            jvp_fn: ``(dofsl, v) -> J v`` on shaped arrays, or None.

        Returns:
            The set-up preconditioner (``self`` when :meth:`build` already
            sets itself up on the scheme it gets).

        Raises:
            NotImplementedError: If this preconditioner has no setup on a
                solved scheme.
        """
        if self.sets_up_on_solved_scheme:
            return self
        raise NotImplementedError(
            f"{type(self).__name__} is set up once on the scheme it was built "
            "on and has no setup on the solved scheme (on_scheme)."
        )

    def build_data(
        self, scheme_pytree: Any, dofsl: Any, residual_fn: Any, jvp_fn: Any = None
    ) -> Any:
        """``(factory, data, sizes)`` instead of a closure, when it can (optional).

        Args:
            scheme_pytree: The scheme.
            dofsl: Linearisation point.
            residual_fn: The residual, flat.
            jvp_fn: The linearised operator, flat.

        Returns:
            ``(factory, data, sizes)``, or None.
        """
        return None

    @abstractmethod
    def build(
        self, scheme_pytree: Any, dofsl: Any, residual_fn: Any, jvp_fn: Any = None
    ) -> Callable:
        """Build and return ``M_inv: (n_dof,) -> (n_dof,)``.

        Args:
            scheme_pytree: The scheme pytree.
            dofsl: Current DOFs (linearisation point).
            residual_fn: ``dofsl -> residual`` (volume and faces).
            jvp_fn: ``(dofsl, v) -> J @ v`` (needed by the multi-sweep variants).

        Returns:
            The action ``v -> M_inv v``, flat.
        """
        ...


class BlockJacobiPreconditioner(AbstractPreconditioner):
    """Block-diagonal preconditioner: ``A_kk`` = local volume Jacobian + SIPG faces.

    ``uniform_mesh`` replicates the block of one interior cell: exact
    for a uniform Cartesian mesh AND coefficients constant in space. ``None``
    (default) lets the scheme decide: replicate whenever that is safe, one
    block per cell otherwise, silently. ``True`` asks for it and warns when it
    cannot be honoured; ``False`` forces one block per cell. It is not used
    where it cannot be promised (one block per cell instead):
    when the model holds a functional field (``ParametricField``,
    ``AbstractFunctionalField``: data on space by construction), and, when
    the scheme assembles its cell blocks (DG ``linearization="blocks"``),
    inside a batch of solves (``vmap``), where the per-cell inverses cost
    only their inversion. A plain callable coefficient that varies in space
    is the caller's promise (``uniform_mesh=False`` then).

    Args:
        uniform_mesh: ``None`` (default): decided from the scheme, one block
            (interior cell) inverted and replicated, exact on a uniform
            Cartesian mesh with uniform coefficients, when no functional field
            or batch rules it out, else one block per cell. ``True``: the same
            request, with a ``UserWarning`` when it is overridden (functional
            field, batch of solves, block-structured container). ``False``:
            always one block per cell.
        linear_pde: The diagonal block does not depend on the DOFs (linear PDE);
            it is then evaluated at zero.
    """

    sets_up_on_solved_scheme = True

    def __init__(self, uniform_mesh: bool | None = None, linear_pde: bool = False):
        self.uniform_mesh = uniform_mesh
        self.linear_pde = linear_pde

    #: Read by ``PreconditionerSmoother``: this preconditioner accepts the
    #: level's element matrices (``blocks=``) and reads its diagonal off them.
    reads_blocks = True

    def build_data(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any,
        jvp_fn: Any = None,
        blocks: Any = None,
    ) -> Any:
        """``(factory, block inverse, sizes)``; see the abstract method.

        The scheme's cell blocks are read (never probed).

        Args:
            scheme_pytree: The scheme.
            dofsl: Linearisation point.
            residual_fn: The residual, flat.
            jvp_fn: The linearised operator, flat.
            blocks: ``(cells, couplings)`` of the scheme's
                ``element_matrices`` at ``dofsl``, when the caller has them.

        Returns:
            ``(factory, block inverse, sizes)``.

        Raises:
            ValueError: If the scheme has no cell blocks.
        """
        dofsl = scimba.lax.stop_gradient(dofsl)
        scheme_pytree = scimba.lax.stop_gradient(scheme_pytree)
        if hasattr(scheme_pytree, "schemes"):
            return self._build_container(scheme_pytree, dofsl, jvp_fn, blocks)
        cells = self._diagonal_blocks(scheme_pytree, dofsl, jvp_fn, blocks)
        if cells is None:
            raise ValueError(
                f"{type(self).__name__} reads the cell blocks of the scheme "
                "(element_matrices_and_residual, a DG scheme); "
                f"{type(scheme_pytree).__name__} has none"
            )
        varying = has_functional_field(scheme_pytree)
        n_cells, block_size = cells.shape[0], cells.shape[1] * cells.shape[2]
        square = cells.reshape(n_cells, block_size, block_size)
        # The flag: a bound method is a fresh object at every attribute read.
        overridden = varying or _batched(cells)
        if self.uniform_mesh is True and overridden:
            warnings.warn(
                "BlockJacobiPreconditioner(uniform_mesh=True) is overridden: "
                + (
                    "the model holds a functional field"
                    if varying
                    else "the solve is batched"
                )
                + ", one block per cell is used. Pass uniform_mesh=None to "
                "let the scheme decide, or False to silence this.",
                stacklevel=2,
            )
        if self.uniform_mesh is not False and not overridden:
            # An interior cell, so that the replicated block has no boundary flux.
            centre = _central_cell(scheme_pytree.variables.mesh, n_cells)
            return (
                _block_diag_factory,
                scimba.xp.linalg.inv(square[centre]),
                (n_cells, block_size),
            )
        return (
            _block_diag_general_factory,
            invert_cell_blocks(square),
            (n_cells, block_size),
        )

    def _level_blocks(
        self, scheme_pytree: Any, dofsl: Any, jvp_fn: Any, blocks: Any
    ) -> Any:
        """The scheme's ``element_matrices`` at ``dofsl``, or ``None``."""
        if blocks is None:
            blocks = getattr(jvp_fn, "blocks", None)
        # Read whatever the linearisation: a block preconditioner needs only the
        # local blocks, even of a scheme that linearises by JVP.
        if blocks is None and hasattr(
            type(scheme_pytree), "element_matrices_and_residual"
        ):
            point = scimba.xp.zeros_like(dofsl) if self.linear_pde else dofsl
            blocks = level_from_scheme(scheme_pytree, point).blocks
        return blocks

    def _diagonal_blocks(
        self, scheme_pytree: Any, dofsl: Any, jvp_fn: Any, blocks: Any
    ) -> scimba.xp.ndarray | None:
        """The ``cells`` of a DG block linearisation at ``dofsl``, or ``None``."""
        blocks = self._level_blocks(scheme_pytree, dofsl, jvp_fn, blocks)
        if not (isinstance(blocks, tuple) and len(blocks) == 2):
            return None
        cells = blocks[0]
        return cells if getattr(cells, "ndim", 0) == 5 else None

    def _build_container(
        self, scheme_pytree: Any, dofsl: Any, jvp_fn: Any, blocks: Any
    ) -> tuple:
        """``(factory, (idx, inverses), (n_dofs,))`` of a block-structured container."""
        # Local: the Schwarz modules import this one.
        from scimba_jax.linear_approximation.solvers.schwarz.local import (
            dense_blocks_from_coo,
            probe_dense_blocks,
        )
        from scimba_jax.linear_approximation.solvers.schwarz.patches import (
            _cell_graph,
        )

        n_dofs = int(scimba.xp.size(dofsl))
        idx, mask = _container_cell_table(scheme_pytree, n_dofs)
        width = idx.shape[1]
        blocks = self._level_blocks(scheme_pytree, dofsl, jvp_fn, blocks)
        triplets = None
        method = getattr(type(scheme_pytree), "coo_from_blocks", None)
        if blocks is not None and method is not None:
            try:
                triplets = method(scheme_pytree, blocks)
            except (
                scimba.errors.TracerArrayConversionError,
                scimba.errors.ConcretizationTypeError,
            ):
                triplets = None
        if triplets is not None:
            local = dense_blocks_from_coo(triplets, idx, width, n_dofs)
        else:
            if jvp_fn is None:
                raise ValueError(
                    "Block Jacobi on a container needs its blocks or jvp_fn."
                )
            point = scimba.xp.zeros_like(dofsl) if self.linear_pde else dofsl

            def matvec(v):
                return jvp_fn(point, v.reshape(point.shape)).reshape(-1)

            left, right, n_cells = _cell_graph(scheme_pytree)
            colours = greedy_colours(n_cells, left, right)
            local = probe_dense_blocks(matvec, colours, idx, width, n_dofs)
        # A 1 on the padded slots of a narrower patch, discarded on scatter.
        eye = scimba.xp.eye(width)[None] * scimba.xp.asarray(1.0 - mask)[:, None, :]
        inverses = scimba.vmap(scimba.xp.linalg.inv)(scimba.xp.asarray(local) + eye)
        return _cell_table_factory, (scimba.xp.asarray(idx), inverses), (n_dofs,)

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any,
        jvp_fn: Any = None,
        blocks: Any = None,
    ) -> Callable:
        """Build the block-Jacobi action ``v -> M_inv v``.

        Args:
            scheme_pytree: The scheme.
            dofsl: The linearisation point.
            residual_fn: The full residual, ``dofsl -> residual``.
            jvp_fn: The linearised operator, ``dofsl, v -> J @ v``.
            blocks: See :meth:`build_data`.

        Returns:
            The action ``v -> M_inv v``, flat.
        """
        factory, data, sizes = self.build_data(
            scheme_pytree, dofsl, residual_fn, jvp_fn, blocks
        )
        return factory(data, sizes)


def block_gauss_seidel_sweeps(
    block_apply: Callable,
    masks: scimba.xp.ndarray,
    u: scimba.xp.ndarray,
    b: scimba.xp.ndarray,
    nu: int,
    residual: Callable,
    omega: float = 1.0,
    reverse: bool = False,
) -> scimba.xp.ndarray:
    """``nu`` multiplicative block Gauss-Seidel sweeps, colour by colour.

    Cells of one colour share no face, so they update together; the colours
    are visited in turn, each seeing the update of the previous ones (one
    ``residual`` evaluation per colour). The reverse order is the adjoint of the
    forward one when the operator is symmetric (the cell blocks are), which is
    what keeps a V-cycle or a Krylov preconditioner symmetric.

    Args:
        block_apply: ``r -> D^-1 r``, the inverse of the block diagonal.
        masks: ``(n_colours, n_dofs)`` 0/1 masks, one row per colour.
        u: The iterate, flat.
        b: The right-hand side, flat.
        nu: Number of sweeps.
        residual: ``v -> J v``, flat.
        omega: Damping of each colour update (1 is Gauss-Seidel).
        reverse: Visit the colours in reverse order.

    Returns:
        The iterate after ``nu`` sweeps.
    """
    if reverse:
        masks = masks[::-1]

    def visit(current, mask):
        correction = block_apply(b - residual(current))
        return current + omega * mask * correction, None

    def sweep(current, _):
        current, _ = scimba.lax.scan(visit, current, masks)
        return current, None

    u, _ = scimba.lax.scan(sweep, u, None, length=nu)
    return u


class _BlockGaussSeidelAction:
    """The block-diagonal inverse and the colours of its sweeps.

    Called, it is the block-Jacobi action ``r -> D^-1 r`` (what the generic
    smoother loop uses); :meth:`sweep` is the Gauss-Seidel iteration built on
    it, which a smoother adapter uses when it finds it.

    Args:
        block_apply: ``r -> D^-1 r``.
        masks: ``(n_colours, n_dofs)`` colour masks.
    """

    def __init__(self, block_apply: Callable, masks: scimba.xp.ndarray):
        self.block_apply = block_apply
        self.masks = masks

    def __call__(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The block-Jacobi action ``D^-1 v``."""
        return self.block_apply(v)

    def sweep(
        self,
        u: scimba.xp.ndarray,
        b: scimba.xp.ndarray,
        nu: int,
        residual: Callable,
        omega: float = 1.0,
        reverse: bool = False,
    ) -> scimba.xp.ndarray:
        """``nu`` sweeps; see :func:`block_gauss_seidel_sweeps`."""
        return block_gauss_seidel_sweeps(
            self.block_apply, self.masks, u, b, nu, residual, omega, reverse
        )


def _block_gauss_seidel_factory(data: tuple, sizes: tuple) -> _BlockGaussSeidelAction:
    """The action of :class:`BlockGaussSeidelPreconditioner`, from its data."""
    inner_data, masks = data
    inner_factory, inner_sizes = sizes
    return _BlockGaussSeidelAction(inner_factory(inner_data, inner_sizes), masks)


class BlockGaussSeidelPreconditioner(BlockJacobiPreconditioner):
    """Cell-block Gauss-Seidel (DG), symmetric, as a preconditioner or smoother.

    The blocks are those of :class:`BlockJacobiPreconditioner`. A sweep visits
    the cell colours in turn (cells of one colour share no face), each colour
    seeing the update of the previous ones.

    * As a preconditioner (:meth:`build`), ``M^-1 v`` is ``n_sweeps`` times a
      forward sweep followed by the backward sweep, from zero: symmetric
      positive definite for a symmetric positive definite operator, so CG-safe.
    * As a smoother (``PreconditionerSmoother(BlockGaussSeidelPreconditioner())``),
      ``smooth`` runs forward sweeps and ``post_smooth`` backward ones, so a
      V-cycle stays symmetric. :meth:`build_data` returns an action that
      carries the colours.

    Args:
        n_sweeps: Number of (forward, backward) pairs per application as a
            preconditioner.
        omega: Damping of each colour update (1: Gauss-Seidel).
        uniform_mesh: ``None`` (default, decided from the scheme), ``True``
            (uniform single block, warns when overridden) or ``False``
            (per-cell strategy); see :class:`BlockJacobiPreconditioner`.
        linear_pde: The diagonal block does not depend on the DOFs (linear PDE);
            it is then evaluated at zero.
    """

    #: Read by ``PreconditionerSmoother``: the action it builds sweeps itself.
    sweeps = True

    def __init__(
        self,
        n_sweeps: int = 1,
        omega: float = 1.0,
        uniform_mesh: bool | None = None,
        linear_pde: bool = False,
    ):
        super().__init__(uniform_mesh=uniform_mesh, linear_pde=linear_pde)
        self.n_sweeps = n_sweeps
        self.omega = omega

    def build_data(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any,
        jvp_fn: Any = None,
        blocks: Any = None,
    ) -> Any:
        """``(factory, (block data, colour masks), (block factory, sizes))``.

        The block data (and its guard against a replicated block on a
        functional field) is that of block Jacobi; the colours are the cell
        colouring of the mesh, topological and memoised.

        Args:
            scheme_pytree: The scheme.
            dofsl: Linearisation point.
            residual_fn: The residual, flat.
            jvp_fn: The linearised operator, flat.
            blocks: See :meth:`BlockJacobiPreconditioner.build_data`.

        Returns:
            ``(factory, data, sizes)``.
        """
        built = super().build_data(scheme_pytree, dofsl, residual_fn, jvp_fn, blocks)
        if built is None:
            return None
        factory, data, sizes = built
        masks = scimba.xp.stack(
            _cell_colour_masks(
                scimba.lax.stop_gradient(scheme_pytree), int(scimba.xp.size(dofsl))
            )
        )
        return _block_gauss_seidel_factory, (data, masks), (factory, sizes)

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any,
        jvp_fn: Any = None,
        blocks: Any = None,
    ) -> Callable:
        """Build the symmetric block Gauss-Seidel action ``v -> M_inv v``.

        Without ``jvp_fn`` there is nothing to sweep with and the block-Jacobi
        action is returned.

        Args:
            scheme_pytree: The scheme.
            dofsl: The linearisation point.
            residual_fn: The full residual, ``dofsl -> residual``.
            jvp_fn: The linearised operator, ``dofsl, v -> J @ v``.
            blocks: See :meth:`BlockJacobiPreconditioner.build_data`.

        Returns:
            The action ``v -> M_inv v``, flat.
        """
        dofsl = scimba.lax.stop_gradient(dofsl)
        scheme_pytree = scimba.lax.stop_gradient(scheme_pytree)
        factory, data, sizes = self.build_data(
            scheme_pytree, dofsl, residual_fn, jvp_fn, blocks
        )
        action = factory(data, sizes)
        if jvp_fn is None:
            return action

        def residual(x):
            return jvp_fn(dofsl, x).reshape(-1)

        def precond(v_flat):
            def pair(x, _):
                x = action.sweep(x, v_flat, 1, residual, self.omega)
                return action.sweep(x, v_flat, 1, residual, self.omega, True), None

            x, _ = scimba.lax.scan(
                pair, scimba.xp.zeros_like(v_flat), None, length=self.n_sweeps
            )
            return x

        return precond


def _cell_colour_masks(scheme: Any, n_dofs: int) -> tuple:
    """One 0/1 mask per colour of the cell-adjacency graph."""
    if hasattr(scheme, "schemes"):
        return _container_cell_colour_masks(scheme, n_dofs)
    mesh = scheme.variables.mesh
    n_cells = int(scheme.variables.dofsl.shape[0])
    block = n_dofs // n_cells

    # Memoised on the geometry: the cell colouring is topological.
    key = ("cells", type(scheme), mesh, n_cells)
    colours = _COLOUR_CACHE.get(key)
    if colours is None:
        colours = greedy_colours(n_cells, *_face_neighbours(mesh))
        _COLOUR_CACHE[key] = colours

    masks = []
    for colour in np.unique(colours):
        per_cell = (colours == colour).astype(float)
        masks.append(scimba.xp.asarray(np.repeat(per_cell, block)))
    return tuple(masks)


def _container_cell_colour_masks(scheme: Any, n_dofs: int) -> tuple:
    """The same on a container: its stacked cells, interface faces as edges."""
    # Local: the Schwarz modules import this one.
    from scimba_jax.linear_approximation.solvers.schwarz.patches import _cell_graph

    idx, _ = _container_cell_table(scheme, n_dofs)
    left, right, n_cells = _cell_graph(scheme)
    colours = greedy_colours(n_cells, left, right)
    # The scratch slot `n_dofs` of the padded rows is dropped.
    per_dof = np.full(n_dofs + 1, -1, dtype=np.int64)
    per_dof[idx] = colours[:, None]
    per_dof = per_dof[:n_dofs]
    return tuple(
        scimba.xp.asarray((per_dof == colour).astype(float))
        for colour in np.unique(colours)
    )


# ── Point Jacobi by colouring, for every geometry and both methods ────────────


def _cell_dofs(scheme: Any, offset: int):
    """Global DOF indices of every cell, shifted by ``offset``."""
    return _space_cell_dofs(scheme.variables, offset)


def _space_cell_dofs(variables: Any, offset: int):
    """Global DOF indices of every cell of one space."""
    out_dim = variables.dofsl.shape[-1]
    if hasattr(variables, "connectivity"):  # CG-FEM: nodes, shared
        nodes = np.asarray(variables.connectivity)
        spread = nodes[:, :, None] * out_dim + np.arange(out_dim)[None, None, :]
        return offset + spread.reshape(nodes.shape[0], -1)
    n_cells, nb_basis, _ = variables.dofsl.shape  # DG: a block per cell
    block = nb_basis * out_dim
    return offset + np.arange(n_cells)[:, None] * block + np.arange(block)[None, :]


def _face_neighbours(mesh: Any):
    """The two cells of every interior face, as numpy."""
    if mesh._store_int_nb is not None:
        return np.asarray(mesh._store_int_nb[0]), np.asarray(mesh._store_int_nb[1])
    left, right = mesh.face_neighbors_numpy(mesh.internal_faces_idx)
    return np.asarray(left), np.asarray(right)


def _space_edges(variables: Any, offset: int):
    """The coupling edges of one space: in a cell, and across an interior face."""
    dofs = _space_cell_dofs(variables, offset)
    pairs = [clique_pairs(dofs)]
    left, right = _face_neighbours(variables.mesh)
    if scimba.xp.size(left):
        pairs.append(clique_pairs(dofs[left], dofs[right]))
    return tuple(np.concatenate(p) for p in zip(*pairs))


def multi_space_colours(scheme: Any):
    """A colouring disjoint between spaces, for a multi-space scheme.

    Two DOFs of different spaces never share a colour.

    Args:
        scheme: A scheme carrying ``variables_list``.

    Returns:
        ``(n_dofs,)`` integer colours.
    """
    colours, offset, first_colour = [], 0, 0
    for variables in scheme.variables_list:
        n_dofs = int(scimba.xp.size(variables.dofsl))
        local = greedy_colours(n_dofs, *_space_edges(variables, 0))
        colours.append(local + first_colour)
        first_colour += int(local.max()) + 1
        offset += n_dofs
    return np.concatenate(colours)


def _patch_dof_tables(scheme: Any, patches: Any):
    """``local DOF -> global DOF`` for each patch."""
    shared = getattr(scheme, "patch_to_global", None)
    if shared is None:
        tables, running = [], 0
        for patch in patches:
            size = int(scimba.xp.size(patch._initial_dofs()))
            tables.append(np.arange(size) + running)
            running += size
        return tables

    out_dim = int(scheme.out_dim)
    return [
        (np.asarray(nodes)[:, None] * out_dim + np.arange(out_dim)[None, :]).reshape(-1)
        for nodes in shared
    ]


def _patch_cell_dofs(scheme: Any, patches: Any) -> list:
    """Global DOFs of every cell, one ``(n_cells, width)`` table per patch."""
    extraction = getattr(scheme, "extraction", None)
    if extraction is None or extraction.is_permutation:
        tables = _patch_dof_tables(scheme, patches)
        return [table[_cell_dofs(patch, 0)] for patch, table in zip(patches, tables)]
    out_dim = int(scheme.out_dim)
    out = []
    for index, patch in enumerate(patches):
        local = _cell_dofs(patch, 0)
        nodes = local[:, ::out_dim] // out_dim
        n_cells, n_local = nodes.shape
        incidence = scipy.sparse.csr_matrix(
            (
                np.ones(nodes.size, dtype=np.int8),
                nodes.reshape(-1),
                np.arange(0, nodes.size + 1, n_local),
            ),
            shape=(n_cells, extraction.sizes[index]),
        )
        pattern = extraction.patch_pattern(index)
        cells = (incidence @ pattern).tocsr()
        cells.sort_indices()
        counts = np.diff(cells.indptr)
        width = int(counts.max())
        table = np.repeat(cells.indices[cells.indptr[:-1]][:, None], width, axis=1)
        for cell in range(n_cells):
            table[cell, : counts[cell]] = cells.indices[
                cells.indptr[cell] : cells.indptr[cell + 1]
            ]
        flat = table[:, :, None] * out_dim + np.arange(out_dim)[None, None, :]
        out.append(flat.reshape(n_cells, -1))
    return out


def _container_cell_table(scheme: Any, n_dofs: int) -> tuple:
    """The disjoint cell blocks of a container, over its global DOF layout."""
    rows = _patch_cell_dofs(scheme, scheme.schemes)
    width = max(r.shape[1] for r in rows)
    idx = np.concatenate(
        [
            np.pad(r, ((0, 0), (0, width - r.shape[1])), constant_values=n_dofs)
            for r in rows
        ]
    ).astype(np.int64)
    mask = (idx < n_dofs).astype(float)
    real = idx[idx < n_dofs]
    if real.size != n_dofs or np.unique(real).size != real.size:
        raise ValueError(
            "Block Jacobi needs disjoint cell blocks (a DG space); these cells "
            "share DOFs: use a Schwarz smoother on cell_closure_patches."
        )
    return idx, mask


_COLOUR_CACHE = BoundedCache(64)


def cached_colours(scheme: Any, n_dofs: int):
    """The DOF colouring, computed once per geometry (memoised on the mesh).

    Args:
        scheme: The scheme whose DOFs are coloured.
        n_dofs: Number of DOFs of the level.

    Returns:
        The colour array, ``(n_dofs,)``.
    """
    if is_multi_space(scheme):
        # No safe key for a multi-space scheme (its spaces may have other meshes).
        return multi_space_colours(scheme)

    # A container has no single mesh: no safe key, compute without memoising.
    try:
        mesh = scheme.variables.mesh
    except AttributeError:
        return _jacobian_colours(scheme, int(n_dofs))

    key = (type(scheme), mesh, int(n_dofs))
    colours = _COLOUR_CACHE.get(key)
    if colours is None:
        colours = _jacobian_colours(scheme, int(n_dofs))
        _COLOUR_CACHE[key] = colours
    return colours


def _couples_faces(scheme: Any) -> bool:
    """Whether the Jacobian couples cells through faces (declared; True if unsaid)."""
    traces = getattr(scheme, "traces", None)
    if traces is not None and len(traces.patch_left):
        return True
    patches = getattr(scheme, "schemes", [scheme])
    return any(getattr(p, "JACOBIAN_COUPLES_FACES", True) for p in patches)


def _jacobian_colours(scheme: Any, n_dofs: int) -> np.ndarray:
    """The colouring of the Jacobian's own pattern, for probing its diagonal."""
    if _couples_faces(scheme):
        return greedy_colours(n_dofs, *coupling_edges(scheme))
    patches = getattr(scheme, "schemes", [scheme])
    blocks = []
    for cells in _patch_cell_dofs(scheme, patches):
        n_cells, width = cells.shape
        blocks.append(
            scipy.sparse.csr_matrix(
                (
                    np.ones(cells.size, dtype=np.int32),
                    cells.reshape(-1),
                    np.arange(0, cells.size + 1, width),
                ),
                shape=(n_cells, n_dofs),
            )
        )
    return pattern_colours(scipy.sparse.vstack(blocks))


def coupling_edges(scheme: Any):
    """Every pair of DOFs the Jacobian can couple, as two index arrays.

    Same cell, face-adjacent cells, and either side of a patch interface.

    Args:
        scheme: A mono-domain scheme or a block-structured container.

    Returns:
        ``(rows, cols)``, not symmetrised.
    """
    patches = getattr(scheme, "schemes", [scheme])

    rows, cols = [], []
    per_patch = []
    for patch, dofs in zip(patches, _patch_cell_dofs(scheme, patches)):
        # A translation, not an offset: C0 containers share DOFs between patches.
        per_patch.append(dofs)
        # inside a cell, and across an interior face
        pairs = [clique_pairs(dofs)]
        left, right = _face_neighbours(patch.variables.mesh)
        if scimba.xp.size(left):
            pairs.append(clique_pairs(dofs[left], dofs[right]))
        for r, c in pairs:
            rows.append(r)
            cols.append(c)

    traces = getattr(scheme, "traces", None)
    if traces is not None and len(traces.patch_left):
        for face in range(len(traces.patch_left)):
            a = per_patch[traces.patch_left[face]][traces.cell_left[face]]
            b = per_patch[traces.patch_right[face]][traces.cell_right[face]]
            rows.append(np.repeat(a, scimba.xp.size(b)))
            cols.append(np.tile(b, scimba.xp.size(a)))

    return np.concatenate(rows), np.concatenate(cols)


class ColouredJacobi(AbstractPreconditioner):
    """``M = diag(J)``, the diagonal already computed. Applied as ``v / diag``.

    The diagonal is built outside any ``scimba.jit`` (see :func:`coloured_jacobi`).

    Args:
        inverse: ``1 / diag(J)``, concrete.
        linearisation: ``(residual_flat, matvec)`` at ``point``, when the
            diagonal was read off assembled blocks (see
            :meth:`finest_linearisation`).
        point: Where ``linearisation`` holds, in the scheme's DOF shape.
        colours: ``(n_dofs,)`` colour of every DOF (numpy), the probes of
            :meth:`on_scheme` when the solver's operator cannot hand its
            diagonal over; ``None`` probes every DOF on its own (one matvec
            per DOF, the only colouring valid without the coupling pattern).
    """

    needs_jacobian = False

    def __init__(
        self,
        inverse: scimba.xp.ndarray,
        linearisation: tuple | None = None,
        point: Any = None,
        colours: np.ndarray | None = None,
    ):
        self.inverse = inverse
        self._linearisation = linearisation
        #: Where the linearisation holds; read by ``linearisation_point_ok``.
        self.linearisation_point = point
        # A zero-argument callable is a colouring computed on first read
        # (NOTES: "Coloured Jacobi read off blocks: colours on demand").
        self._colours = (
            colours if colours is None or callable(colours) else (np.asarray(colours))
        )

    @property
    def colours(self) -> np.ndarray | None:
        """``(n_dofs,)`` colour of every DOF, computed on first read if deferred."""
        if callable(self._colours):
            with scimba.ensure_compile_time_eval():
                self._colours = np.asarray(self._colours())
        return self._colours

    def on_scheme(
        self,
        scheme: Any,
        dofsl: Any,
        operator: Any = None,
        jvp_fn: Any = None,
    ) -> "ColouredJacobi":
        """The diagonal of the solved operator (see :class:`SolveColouredJacobi`).

        Args:
            scheme: The scheme being solved (unused: the operator is read).
            dofsl: The linearisation point.
            operator: The solver's operator, read when it carries blocks.
            jvp_fn: ``(dofsl, v) -> J v``, probed by the colours otherwise.

        Returns:
            A :class:`ColouredJacobi` holding that diagonal.
        """
        # One colour per DOF without a colouring: a single colour would probe
        # with the all-ones vector and return row sums, not the diagonal.
        colours = (
            np.arange(int(scimba.xp.size(self.inverse)))
            if self.colours is None
            else self.colours
        )
        inverse = solved_inverse_diagonal(colours, dofsl, operator, jvp_fn)
        return ColouredJacobi(inverse, colours=self.colours)

    def finest_linearisation(self) -> tuple | None:
        """The residual and the operator at :attr:`linearisation_point`.

        Returns:
            ``(residual_flat, matvec)``, or ``None`` if the diagonal was
            probed rather than read off blocks.
        """
        return self._linearisation

    def build_data(
        self, scheme_pytree: Any, dofsl: Any, residual_fn: Any, jvp_fn: Any = None
    ) -> Any:
        """The inverted diagonal, as data.

        Args:
            scheme_pytree: Unused; the diagonal is precomputed at setup.
            dofsl: Unused; the diagonal is precomputed at setup.
            residual_fn: Unused.
            jvp_fn: Unused.

        Returns:
            ``(factory, data, sizes)``: the diagonal factory, the inverted
            diagonal, and ``None``.
        """
        return _diagonal_factory, self.inverse, None

    def build(
        self, scheme_pytree: Any, dofsl: Any, residual_fn: Any, jvp_fn: Any = None
    ) -> Callable:
        """Return ``v -> v / diag(J)``.

        Args:
            scheme_pytree: Unused; the diagonal is precomputed at setup.
            dofsl: Unused; the diagonal is precomputed at setup.
            residual_fn: Unused.
            jvp_fn: Unused.

        Returns:
            The action ``v -> v / diag(J)``, flat.
        """
        inverse = self.inverse
        return lambda v: inverse * v


class SolveColouredJacobi(AbstractPreconditioner):
    """``M = diag(J)`` of the operator being solved, built in each solve.

    Every solve of a batch (one scheme per parameter,
    ``Galerkin.solve_pure_batch``) is preconditioned by its own diagonal.
    It is read off the solver's operator when that operator carries its
    blocks (a ``BlockMatvec``: nothing to probe, nothing more to compile);
    otherwise it is probed with the solver's JVP, one matvec per colour of
    the colouring computed once at setup, the probes built one colour at a
    time inside a ``scan`` (never as a ``(n_colours, n_dofs)`` constant, see
    :class:`ColouredJacobi`).

    Args:
        colours: ``(n_dofs,)`` colour of every DOF (numpy).
    """

    needs_jacobian = False
    #: Take the solver's own linearised operator (its blocks hold the diagonal).
    wants_operator = True
    sets_up_on_solved_scheme = True

    def __init__(self, colours: np.ndarray):
        distinct, rank = np.unique(np.asarray(colours), return_inverse=True)
        self.colours = rank.reshape(-1)
        self.n_colours = int(distinct.size)

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> Callable:
        """``diag(J)`` at ``dofsl``, and ``v -> v / diag(J)``.

        Args:
            scheme_pytree: Unused (the operator is ``operator`` or ``jvp_fn``).
            dofsl: The linearisation point, in the scheme's shape.
            residual_fn: Unused.
            jvp_fn: ``(dofsl, v) -> J v``, probed when ``operator`` has no
                blocks.
            operator: The solver's linearised operator, flat, or None.

        Returns:
            The action, flat.

        """
        inverse = solved_inverse_diagonal(self.colours, dofsl, operator, jvp_fn)
        return lambda v: inverse * v


class PerSolve(ScimbaPytree, AbstractPreconditioner):
    """A preconditioner set up again in every solve, on the scheme solved.

    ``template`` is any preconditioner with an :meth:`~AbstractPreconditioner.on_scheme`
    (a multigrid, a coloured Jacobi or Gauss-Seidel), built once on a
    reference scheme for its structure: colourings, hierarchy, transfers,
    sizes. Each solve (each member of ``Galerkin.solve_pure_batch``) calls
    ``template.on_scheme`` on its traced scheme, linearisation point and
    operator, and applies the result. The template is a child when it is a
    pytree, so its arrays travel as arguments of the solve and a new
    parameter value recompiles nothing. Build it with :func:`per_solve`.

    Args:
        template: The preconditioner to set up in each solve.
    """

    needs_jacobian = False
    #: The solver's operator: a multigrid's finest blocks, a Jacobi's diagonal.
    wants_operator = True
    sets_up_on_solved_scheme = True

    template: Any = None

    def __init__(self, template: Any):
        self.template = template

    def on_scheme(
        self,
        scheme: Any,
        dofsl: Any,
        operator: Any = None,
        jvp_fn: Any = None,
    ) -> Any:
        """The template set up on ``scheme``.

        Args:
            scheme: The scheme being solved.
            dofsl: The linearisation point.
            operator: The solver's linearised operator, flat, or None.
            jvp_fn: ``(dofsl, v) -> J v`` on shaped arrays, or None.

        Returns:
            ``template.on_scheme(...)``.
        """
        return self.template.on_scheme(scheme, dofsl, operator=operator, jvp_fn=jvp_fn)

    def build(
        self,
        scheme_pytree: Any,
        dofsl: Any,
        residual_fn: Any,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> Callable:
        """Set the template up on the solved scheme, and return its action.

        Args:
            scheme_pytree: The scheme being solved (traced inside a solve).
            dofsl: The linearisation point.
            residual_fn: ``dofsl -> residual``.
            jvp_fn: ``(dofsl, v) -> J v`` on shaped arrays.
            operator: The solver's linearised operator, flat, or None.

        Returns:
            ``r -> M^-1 r``, flat.
        """
        built = self.on_scheme(scheme_pytree, dofsl, operator, jvp_fn)
        if getattr(built, "wants_operator", False):
            return built.build(scheme_pytree, dofsl, residual_fn, jvp_fn, operator)
        return built.build(scheme_pytree, dofsl, residual_fn, jvp_fn)


def per_solve(preconditioner: Any) -> Any:
    """The preconditioner of each solve, set up on the scheme solved.

    For a batch of parametric solves (``Galerkin.solve_pure_batch``,
    ``ParametricProblem``): each member gets the preconditioner of its own
    scheme (its diagonal, its multigrid coarse operators, its block Schur
    factors), set up inside the batched program. ``preconditioner`` is built
    once on a reference scheme, for its structure only.

    Args:
        preconditioner: A preconditioner with an ``on_scheme`` (multigrid,
            its shifted-Laplacian form with ``operator_of`` included, coloured
            Jacobi or Gauss-Seidel), or one whose ``build`` already sets
            itself up on the solved scheme (block Jacobi, block Schur,
            polynomial, Schwarz), returned as it is. A block Schur first
            rebuilds its frozen block inverses where it can
            (``per_solve_version``).

    Returns:
        A :class:`PerSolve`, or ``preconditioner``.

    Raises:
        ValueError: If the preconditioner says why it cannot
            (``per_solve_refusal``: a block Schur with a frozen block inverse
            that cannot be rebuilt, a FAS cycle, a cycle on its own operator
            without ``operator_of``, a Schwarz on a fixed ``model``).
        TypeError: If it has no setup on a solved scheme.
    """
    version = getattr(preconditioner, "per_solve_version", None)
    if version is not None:
        # What follows the solved scheme in it (a block Schur rebuilds its
        # frozen block inverses on the solved blocks).
        preconditioner = version()
    refusal = getattr(preconditioner, "per_solve_refusal", None)
    reason = None if refusal is None else refusal()
    if reason is not None:
        raise ValueError(reason)
    if getattr(preconditioner, "sets_up_on_solved_scheme", False):
        return preconditioner
    on_scheme = getattr(type(preconditioner), "on_scheme", None)
    if on_scheme is None or on_scheme is AbstractPreconditioner.on_scheme:
        raise TypeError(
            f"{type(preconditioner).__name__} has no setup on the solved scheme "
            "(on_scheme): per_solve cannot rebuild it in each solve."
        )
    return PerSolve(preconditioner)


def solved_inverse_diagonal(
    colours: np.ndarray,
    dofsl: Any,
    operator: Any = None,
    jvp_fn: Any = None,
    eps: float | None = None,
) -> Any:
    """``1 / diag(J)`` of the operator a solve hands over, traceable.

    Read off the operator's blocks when it carries them (``BlockMatvec``);
    otherwise probed with ``jvp_fn``, one matvec per colour inside a ``scan``
    (the probe of a colour built in the loop body, never a
    ``(n_colours, n_dofs)`` constant).

    Args:
        colours: ``(n_dofs,)`` colour of every DOF (numpy).
        dofsl: The linearisation point, in the scheme's shape.
        operator: The solver's linearised operator, flat, or None.
        jvp_fn: ``(dofsl, v) -> J v`` on shaped arrays, or None.
        eps: When given, a probed diagonal entry of modulus ``<= eps`` is
            replaced by 1 before inverting it.

    Returns:
        ``(n_dofs,)``.

    Raises:
        ValueError: With neither an operator holding blocks nor a JVP.
    """
    inverse = None
    if hasattr(operator, "inverse_diagonal"):
        inverse = operator.inverse_diagonal()
    if inverse is not None:
        return inverse.reshape(-1)
    if jvp_fn is None:
        raise ValueError(
            "the diagonal of a solve is read off the solver's blocks or probed "
            "with its JVP: give one of them"
        )
    shape = dofsl.shape
    distinct, rank = np.unique(np.asarray(colours), return_inverse=True)
    ranks = scimba.xp.asarray(rank.reshape(-1))

    def probe(diagonal, colour):
        mask = (ranks == colour).astype(dofsl.dtype)
        column = jvp_fn(dofsl, mask.reshape(shape)).reshape(-1)
        return diagonal + mask * column, None

    start = scimba.xp.zeros(ranks.shape[0], dtype=dofsl.dtype)
    diagonal, _ = scimba.lax.scan(probe, start, scimba.xp.arange(int(distinct.size)))
    if eps is not None:
        diagonal = scimba.xp.where(scimba.xp.abs(diagonal) > eps, diagonal, 1.0)
    return 1.0 / diagonal


@functools.partial(scimba.jit, static_argnums=(0,))
def _probed_columns(
    jvp_fn: Callable, scheme: Any, zeros: Any, probes: scimba.xp.ndarray
):
    """``J`` applied to a batch of probe vectors, in one compiled call."""
    shape = zeros.shape
    return scimba.vmap(
        lambda probe: jvp_fn(scheme, zeros, probe.reshape(shape)).reshape(-1)
    )(probes)


def coloured_jacobi(
    scheme: Any,
    dofsl: scimba.xp.ndarray = None,
    matvec: Any = None,
    per_solve: bool = False,
) -> ColouredJacobi:
    """The exact Jacobi preconditioner of any geometry, in one matvec per colour.

    Probing ``J`` with a colour's indicator returns the diagonal at the DOFs of
    that colour. Probed at ``dofsl``, read off blocks when the scheme has them.

    Args:
        scheme: A mono-domain scheme or a block-structured container.
        dofsl: The linearisation point; zero by default (exact for a linear
            problem only).
        matvec: The operator to probe, ``v -> A v`` flat; ``None`` rebuilds the
            JVP from the scheme. Needed when the cycle does not apply the
            scheme's operator (a Galerkin coarse level).
        per_solve: Colour ``scheme`` only, and probe the diagonal inside each
            solve from the operator solved (a :class:`SolveColouredJacobi`):
            the preconditioner of a batch of parametric schemes.

    Returns:
        A :class:`ColouredJacobi` (a :class:`SolveColouredJacobi` with
        ``per_solve``).
    """
    if per_solve:
        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        return SolveColouredJacobi(np.asarray(cached_colours(scheme, n_dofs)))
    zeros = scheme._initial_dofs()
    point = zeros if dofsl is None else dofsl.reshape(zeros.shape)
    # A scheme that linearises in blocks is not probed: the diagonal is read
    # off its assembled blocks.
    residual = None
    if (
        matvec is None
        and getattr(scheme, "linearization", "jvp") == "blocks"
        and getattr(type(scheme), "coo_from_blocks", None) is not None
    ):
        level = level_from_scheme(scheme, point)
        matvec, residual = level.matvec, level.residual_lin
    # An operator that carries its blocks hands its diagonal over.
    inverse = matvec.inverse_diagonal() if hasattr(matvec, "inverse_diagonal") else None
    if inverse is not None:
        # Kept for `on_scheme`, for a container too: without it a probe in a
        # solve had no valid colouring. Computed on first read only: a solve
        # that reads the diagonal off its operator's blocks never needs it,
        # and colouring 100 000 DOFs on the host costs about 0.4 s per level.
        n_dofs = int(scimba.xp.size(zeros))

        def colours():
            return cached_colours(scheme, n_dofs)

        # Hand the blocks and residual to a solve at `point`.
        linearisation = None if residual is None else (residual.reshape(-1), matvec)
        return ColouredJacobi(
            scimba.block_until_ready(inverse),
            linearisation=linearisation,
            point=point,
            colours=colours,
        )
    colours = cached_colours(scheme, int(scimba.xp.size(zeros)))
    distinct = np.unique(colours)
    probes = scimba.xp.asarray((colours[None, :] == distinct[:, None]).astype(float))

    # One vmapped call. Only the `_probed_columns` route (no `matvec`) is
    # cached across builds.
    if matvec is None:
        probed = _probed_columns(
            type(scheme)._make_jvp_base_fn(), scheme, point, probes
        )
    else:
        probed = scimba.jit(scimba.vmap(matvec))(probes)
    rank = np.searchsorted(distinct, colours)
    diagonal = probed[scimba.xp.asarray(rank), scimba.xp.arange(len(rank))]
    return ColouredJacobi(scimba.block_until_ready(1.0 / diagonal), colours=colours)
