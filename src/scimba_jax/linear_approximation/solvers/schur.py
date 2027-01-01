"""Physics-based block preconditioners: parabolisation by a Schur complement.

One block Gauss-Seidel (or Jacobi) sweep over the components or spaces of a
scheme, each diagonal block inverted by a user-supplied inverse (Chacón & Knoll
2002, Philip, Chacón & Pernice 2008).
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (
    EllipticFEschemeMonoSpace,
)
from scimba_jax.linear_approximation.galerkin.fem.stencil import dense_blocks
from scimba_jax.linear_approximation.scheme_api import is_multi_space
from scimba_jax.linear_approximation.solvers.preconditioners import (
    AbstractPreconditioner,
    _batched,
    apply_cell_inverses,
    invert_cell_blocks,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def dense_matrix(
    scheme: Any, dofsl: scimba.xp.ndarray | None = None
) -> scimba.xp.ndarray:
    """The dense Jacobian of a scheme, through its CSR export (Dirichlet rows identity).

    Args:
        scheme: An ``EllipticFEschemeMonoSpace`` (anything with ``sparse_jacobian``).
        dofsl: Where to linearise; the scheme's zero vector by default.

    Returns:
        ``(n_dof, n_dof)``.
    """
    if dofsl is None:
        dofsl = scimba.xp.zeros(scheme.variables.dofsl.shape)
    values, indices, indptr = scheme.sparse_jacobian(dofsl)
    n_dof = scimba.xp.size(indptr) - 1
    rows = scimba.xp.asarray(np.repeat(np.arange(n_dof), np.diff(indptr)))
    return scimba.at(scimba.xp.zeros((n_dof, n_dof)))[
        rows, scimba.xp.asarray(indices)
    ].add(values)


class ComponentLayout:
    """Blocks = the components of one nodal space, ``(n_nodes, n_components)``.

    Args:
        scheme: The scheme, possibly traced.
        dofsl: The linearisation point, shaped ``(n_nodes, n_components)``.
    """

    def __init__(self, scheme: Any, dofsl: scimba.xp.ndarray):
        self.scheme = scheme
        self.shape = tuple(dofsl.shape)

    def assemble(self, dofsl: scimba.xp.ndarray) -> Any:
        """The element matrices at ``dofsl``.

        Args:
            dofsl: The linearisation point.

        Returns:
            ``(n_cells, k, o, k, o)``.
        """
        return EllipticFEschemeMonoSpace.element_matrices_and_residual(
            self.scheme, dofsl
        )[0]

    def zeros(self) -> scimba.xp.ndarray:
        """The zero increment, in the layout's working form.

        Returns:
            ``(n_nodes, n_components)`` zeros.
        """
        return scimba.xp.zeros(self.shape)

    def block(self, x: Any, k: int) -> scimba.xp.ndarray:
        """Block ``k`` of a working-form vector, flat.

        Args:
            x: The vector, in working form.
            k: The block.

        Returns:
            Its ``k``-th component.
        """
        return x[:, k]

    def with_block(self, x: Any, k: int, value: scimba.xp.ndarray) -> Any:
        """``x`` with block ``k`` replaced.

        Args:
            x: The vector, in working form.
            k: The block.
            value: Its new value, flat.

        Returns:
            The updated vector.
        """
        return scimba.at(x)[:, k].set(value)

    def from_flat(self, flat: scimba.xp.ndarray) -> Any:
        """A flat vector in working form.

        Args:
            flat: The flat vector.

        Returns:
            ``(n_nodes, n_components)``.
        """
        return flat.reshape(self.shape)

    def to_flat(self, x: Any) -> scimba.xp.ndarray:
        """A working-form vector, flat.

        Args:
            x: The vector, in working form.

        Returns:
            Flat.
        """
        return x.reshape(-1)

    def row_apply(self, blocks: Any, x: Any, k: int, cols: tuple) -> scimba.xp.ndarray:
        """Row ``k`` of ``J x``, over the blocks in ``cols``.

        Args:
            blocks: The element matrices.
            x: The increment, in working form.
            k: The row block.
            cols: The column blocks.

        Returns:
            Flat, the size of block ``k``.
        """
        return EllipticFEschemeMonoSpace.block_row_apply(
            self.scheme, blocks, x, k, cols
        )

    def diagonal_block(self, blocks: Any, k: int) -> Any:
        """The ``(k, k)`` block, as the element matrices of a SCALAR space.

        Args:
            blocks: The full system's element matrices.
            k: The component.

        Returns:
            ``(n_cells, k, 1, k, 1)``.
        """
        return blocks[:, :, k, :, k][:, :, None, :, None]


class SpaceLayout(ComponentLayout):
    """Blocks = the spaces of a multi-space scheme (Stokes: velocity, pressure).

    Equation ``k`` must live on space ``k`` (``equation_spaces`` the identity).

    Args:
        scheme: A multi-space scheme, possibly traced.
        dofsl: The linearisation point, flat.

    Raises:
        ValueError: If the equations are not one per space, in order.
    """

    def __init__(self, scheme: Any, dofsl: scimba.xp.ndarray):
        super().__init__(scheme, dofsl)
        if list(scheme.equation_spaces) != list(range(scheme.n_spaces)):
            raise ValueError(
                "a block sweep over the spaces needs equation k on space k "
                f"(equation_spaces={list(scheme.equation_spaces)})."
            )

    def assemble(self, dofsl: scimba.xp.ndarray) -> Any:
        """The element matrices at ``dofsl``, per (equation, space) pair.

        Args:
            dofsl: The linearisation point, flat.

        Returns:
            What the scheme's ``element_matrices`` returns.
        """
        # the entries (a stencil's element matrices): Schur reads them
        return dense_blocks(
            type(self.scheme).element_matrices(self.scheme, dofsl.reshape(-1))
        )

    def zeros(self) -> tuple:
        """The zero increment: one zero array per space.

        Returns:
            A tuple of per-space arrays.
        """
        return tuple(self.scheme._split_dofs(scimba.xp.zeros(self.shape).reshape(-1)))

    def block(self, x: Any, k: int) -> scimba.xp.ndarray:
        """Space ``k``'s part, flat.

        Args:
            x: The vector, per space.
            k: The space.

        Returns:
            Flat.
        """
        return x[k].reshape(-1)

    def with_block(self, x: Any, k: int, value: scimba.xp.ndarray) -> tuple:
        """``x`` with space ``k`` replaced.

        Args:
            x: The vector, per space.
            k: The space.
            value: Its new value, flat.

        Returns:
            The updated tuple.
        """
        parts = list(x)
        parts[k] = value.reshape(parts[k].shape)
        return tuple(parts)

    def from_flat(self, flat: scimba.xp.ndarray) -> tuple:
        """A flat vector, per space.

        Args:
            flat: The flat vector.

        Returns:
            A tuple of per-space arrays.
        """
        return tuple(self.scheme._split_dofs(flat.reshape(-1)))

    def to_flat(self, x: Any) -> scimba.xp.ndarray:
        """Per-space parts, concatenated.

        Args:
            x: The vector, per space.

        Returns:
            Flat.
        """
        return scimba.xp.concatenate([part.reshape(-1) for part in x])

    def row_apply(self, blocks: Any, x: Any, k: int, cols: tuple) -> scimba.xp.ndarray:
        """Equation ``k`` of ``J x``, over the spaces in ``cols``.

        Args:
            blocks: The element matrices.
            x: The increment, per space.
            k: The equation.
            cols: The spaces.

        Returns:
            Flat, the size of space ``k``.
        """
        return type(self.scheme).block_row_apply(
            self.scheme, blocks, self.to_flat(x), k, cols
        )

    def diagonal_block(self, blocks: Any, k: int) -> Any:
        """Block ``(k, k)``, as the element matrices of a one-space scheme.

        Args:
            blocks: ``blocks[eq][t]`` (FEM) or ``(cells, couplings)`` (DG).
            k: The space.

        Returns:
            FEM: ``blocks[k][k]``; DG: ``(cells[k][k], couplings[k][k])``.
        """
        if _is_dg_blocks(blocks):
            cells, couplings = blocks
            return cells[k][k], couplings[k][k]
        return blocks[k][k]


class ContainerSpaceLayout(SpaceLayout):
    """Blocks = the spaces of a multi-space container (Stokes on patches).

    The blocks are the container's ``(flat, blocks_per_group)``,
    ``blocks_per_group[g][eq][t]``; block ``(k, k)`` is handed over in the
    format of space ``k``'s own conforming container
    (``(flat_k, blocks_per_group_k)``), which is what a multigrid on that
    container's hierarchy reads (``MultigridInverse.frozen_component``,
    ``per_solve``). The containers must group their patches alike
    (:func:`check_same_groups`).

    Args:
        scheme: A :class:`~...conforming_multi_space_scheme.
            ConformingMultiSpaceFEscheme`, possibly traced.
        dofsl: The linearisation point, flat.
    """

    def diagonal_block(self, blocks: Any, k: int) -> Any:
        """Block ``(k, k)``, as the blocks of space ``k``'s container.

        Args:
            blocks: ``(flat, blocks_per_group)``, and the face blocks per
                space (``ConformingMultiSpaceFEscheme(flux=)``).
            k: The space.

        Returns:
            ``(flat_k, (blocks_per_group[g][k][k], ...))``, and the face
            blocks of space ``k`` when it has an interface flux.
        """
        flat, per_group = blocks[:2]
        out = (
            self.scheme.split(flat)[k],
            tuple(group[k][k] for group in per_group),
        )
        faces = blocks[2][k] if len(blocks) == 3 else ()
        return out + (faces,) if faces else out


def check_same_groups(mg: Any, scheme: Any) -> None:
    """Refuse a cycle whose finest container groups its patches otherwise.

    The diagonal block of a multi-space container is read group by group: the
    cycle's finest container must have the same groups, in the same order.

    Args:
        mg: The multigrid.
        scheme: The solved scheme.

    Raises:
        ValueError: If both are containers with different groups.
    """
    finest = getattr(getattr(mg, "hierarchy", None), "finest", None)
    ours = getattr(scheme, "group_members", None)
    theirs = getattr(getattr(finest, "scheme", None), "group_members", None)
    if ours is not None and theirs is not None and tuple(ours) != tuple(theirs):
        raise ValueError(
            f"the cycle's finest container groups its patches as {theirs}, the "
            f"solved container as {ours}: its diagonal block would be read in "
            "another order. Build both from patches of the same structures."
        )


class DGComponentLayout(ComponentLayout):
    """Blocks = the components of one DG space, ``(n_cells, n_basis, n_components)``.

    The DG counterpart of :class:`ComponentLayout` (the shallow water state
    ``(h, q_x, q_y, q_z)`` in one broken space): the blocks are
    ``(cells, couplings)``, a cell table ``(n_cells, k, o, k, o)`` and the face
    couplings ``(rows, cols, block)``, ``block`` ``(n_faces, k, o, k, o)``.

    Args:
        scheme: A one-space DG scheme, possibly traced.
        dofsl: The linearisation point, ``(n_cells, n_basis, n_components)``.
    """

    def assemble(self, dofsl: scimba.xp.ndarray) -> Any:
        """The DG blocks at ``dofsl``.

        Args:
            dofsl: The linearisation point.

        Returns:
            ``(cells, couplings)``.
        """
        return dense_blocks(type(self.scheme).element_matrices(self.scheme, dofsl))

    def block(self, x: Any, k: int) -> scimba.xp.ndarray:
        """Component ``k`` of a working-form vector, flat.

        Args:
            x: The vector, ``(n_cells, n_basis, n_components)``.
            k: The component.

        Returns:
            ``(n_cells * n_basis,)``.
        """
        return x[..., k].reshape(-1)

    def with_block(self, x: Any, k: int, value: scimba.xp.ndarray) -> Any:
        """``x`` with component ``k`` replaced.

        Args:
            x: The vector, in working form.
            k: The component.
            value: Its new value, flat.

        Returns:
            The updated vector.
        """
        return scimba.at(x)[..., k].set(value.reshape(self.shape[:-1]))

    def row_apply(self, blocks: Any, x: Any, k: int, cols: tuple) -> scimba.xp.ndarray:
        """Row ``k`` of ``J x``, over the components in ``cols``.

        Args:
            blocks: ``(cells, couplings)``.
            x: The increment, in working form.
            k: The row component.
            cols: The column components.

        Returns:
            Flat, ``(n_cells * n_basis,)``.
        """
        cells, couplings = blocks
        cols = list(cols)
        x_cols = x[..., cols]
        term = scimba.xp.einsum("eijb,ejb->ei", cells[:, :, k][..., cols], x_cols)
        for rows, neighbours, block in couplings:
            term = scimba.at(term)[rows].add(
                scimba.xp.einsum(
                    "fijb,fjb->fi", block[:, :, k][..., cols], x_cols[neighbours]
                )
            )
        return term.reshape(-1)

    def diagonal_block(self, blocks: Any, k: int) -> Any:
        """The ``(k, k)`` block, as the blocks of a SCALAR DG space.

        Args:
            blocks: The full system's ``(cells, couplings)``.
            k: The component.

        Returns:
            ``(cells, couplings)`` with one component.
        """
        cells, couplings = blocks
        one = slice(k, k + 1)
        return cells[:, :, one, :, one], tuple(
            (rows, neighbours, block[:, :, one, :, one])
            for rows, neighbours, block in couplings
        )


def _is_dg_blocks(blocks: Any) -> bool:
    """Whether ``blocks`` is a DG ``(cells, couplings)`` pair of per-pair tables."""
    return (
        isinstance(blocks, tuple)
        and len(blocks) == 2
        and isinstance(blocks[1], (tuple, list))
        and len(blocks[1]) > 0
        and isinstance(blocks[1][0], (tuple, list))
        and len(blocks[1][0]) > 0
        and isinstance(blocks[1][0][0], (tuple, list))
    )


def block_layout(scheme: Any, dofsl: scimba.xp.ndarray) -> ComponentLayout:
    """The layout of a scheme's blocks: spaces if it has several, else components.

    Args:
        scheme: The scheme.
        dofsl: Its linearisation point.

    Returns:
        A :class:`ContainerSpaceLayout` for a multi-space container, a
        :class:`SpaceLayout` for a multi-space scheme, a
        :class:`DGComponentLayout` for one DG space (DOFs per cell), a
        :class:`ComponentLayout` otherwise.
    """
    if getattr(scheme, "multi_space_container", False):
        return ContainerSpaceLayout(scheme, dofsl)
    if is_multi_space(scheme):
        return SpaceLayout(scheme, dofsl)
    if scimba.xp.ndim(dofsl) == 3:
        return DGComponentLayout(scheme, dofsl)
    return ComponentLayout(scheme, dofsl)


def _setup_element_matrices(scheme: Any, dofsl: scimba.xp.ndarray) -> Any:
    """A scheme's element matrices, assembled at setup through one ``jit``."""
    cls = type(scheme)
    out = cls._make_element_matrices_fn()(scheme, dofsl)
    # the entries (a stencil's element matrices): Schur reads them
    return dense_blocks(
        out[0] if hasattr(cls, "element_matrices_and_residual") else out
    )


def _add_blocks(a: Any, b: Any) -> Any:
    """Sum of two one-space element-matrix sets, FEM array or DG pair."""
    if isinstance(a, tuple):
        cells_a, couplings_a = a
        cells_b, couplings_b = b
        return cells_a + cells_b, tuple(couplings_a) + tuple(couplings_b)
    return a + b


class AbstractBlockInverse(ScimbaPytree, ABC):
    """The inverse of one diagonal block, as :class:`BlockSchurPreconditioner` uses it.

    :meth:`apply` is ``r -> D^-1 r``; :meth:`relinearised` returns the inverse at a
    new point (``self`` for a constant block).

    In a batch of solves (``vmap`` over parameters or PDE data) an inverse
    either follows the solved scheme (:attr:`follows_solved_scheme`: its
    :meth:`relinearised` rebuilds it from the solved scheme or blocks), or
    was set up once on a scheme of its own and says so. Such a frozen
    inverse is accepted only when declared independent of the batch's
    parameters (``parameter_free=True``: a mass matrix on a fixed mesh), or
    when its dependence is modelled by a :class:`ScaledInverse` reading its
    factor off the solved scheme; otherwise it is rebuilt by
    :meth:`per_solve` when it can be (``scheme_of``, a frozen component), or
    refused (:meth:`batch_refusal`), never silently applied to another
    member's problem.
    """

    #: Whether :meth:`relinearised` rebuilds this inverse on the solved scheme.
    follows_solved_scheme: bool = False
    #: Declared independent of the parameters of a batch of solves.
    parameter_free: bool = False

    def batch_refusal(self) -> str | None:
        """Why this inverse would be wrong in a batch whose parameters vary.

        Returns:
            The reason, or ``None`` when it follows the solved scheme or is
            declared parameter free.
        """
        if self.follows_solved_scheme or self.parameter_free:
            return None
        return (
            f"{type(self).__name__} was set up once on a scheme of its own: in a "
            "batch whose parameters vary it would invert the same block for every "
            "member. Give it scheme_of=f (f: solved scheme -> the block's "
            "scheme) to rebuild it on each solved scheme, declare "
            "parameter_free=True if the block does not depend on the parameters, "
            "or wrap it in ScaledInverse(inverse, factor_of_scheme) when a "
            "scheme-read factor carries the dependence."
        )

    def per_solve(self) -> "AbstractBlockInverse":
        """This inverse in the form that follows the solved scheme, when it has one.

        Returns:
            ``self`` by default; a frozen component is rebuilt on the solved
            blocks (:meth:`MultigridInverse.per_solve`).
        """
        return self

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "AbstractBlockInverse":
        """The inverse at the linearisation point ``dofsl`` of the full system.

        Args:
            dofsl: The state the preconditioner is built at, shaped
                ``(n_nodes, n_components)``.
            blocks: The full system's element matrices at ``dofsl``, or None.
            scheme: The full system's scheme.

        Returns:
            ``self``: a constant block does not move.
        """
        return self

    @abstractmethod
    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``D^-1 r`` on the block's flat vector.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """


class DiagonalInverse(AbstractBlockInverse):
    """``r -> r / d``: a lumped mass, or any diagonal approximation.

    Args:
        diagonal: The block's diagonal, flat.
        parameter_free: The diagonal does not depend on the parameters of a
            batch of solves (see :class:`AbstractBlockInverse`).
    """

    diagonal: Any = None

    def __init__(self, diagonal: scimba.xp.ndarray, parameter_free: bool = False):
        self.diagonal = scimba.xp.asarray(diagonal)
        self.parameter_free = bool(parameter_free)

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``r / d``.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        return r / self.diagonal


class DenseInverse(AbstractBlockInverse):
    """A dense LU of the block, for blocks small enough to afford it.

    Args:
        scheme: The scalar scheme whose Jacobian at zero is the block.
        scheme_factory: ``dofsl -> scheme`` rebuilding the block at a
            linearisation point of the full system; ``None`` for a constant block.
        factors: The LU factors, when already computed (internal).
        scheme_of: ``solved scheme -> the block's scheme``: the block is
            refactorised on each solved scheme (a batch of solves), traceable.
            A module-level function or a value-equal callable (static).
        parameter_free: The block does not depend on the parameters of a batch.
    """

    factors: Any = None

    def __init__(
        self,
        scheme: Any = None,
        scheme_factory: Callable | None = None,
        factors: Any = None,
        scheme_of: Callable | None = None,
        parameter_free: bool = False,
    ):
        self.scheme_factory = scheme_factory
        self.scheme_of = scheme_of
        self.parameter_free = bool(parameter_free)
        if factors is None:
            factors = scimba.scipy.linalg.lu_factor(dense_matrix(scheme))
        self.factors = factors

    @property
    def follows_solved_scheme(self) -> bool:
        """With ``scheme_of``, refactorised on each solved scheme."""
        return self.scheme_of is not None

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "DenseInverse":
        """Refactorise the block at ``dofsl`` when it depends on the state.

        Args:
            dofsl: The linearisation point of the full system.
            blocks: Unused: a dense factorisation is rebuilt from the block's
                own scheme.
            scheme: The solved scheme, read by ``scheme_of``.

        Returns:
            A fresh inverse, or ``self`` without a factory.

        Raises:
            ValueError: With ``scheme_of`` and no scheme.
        """
        if self.scheme_of is not None:
            if scheme is None:
                raise ValueError("DenseInverse(scheme_of=...) needs the solved scheme.")
            return DenseInverse(
                self.scheme_of(scheme),
                self.scheme_factory,
                scheme_of=self.scheme_of,
                parameter_free=self.parameter_free,
            )
        if self.scheme_factory is None:
            return self
        return DenseInverse(
            self.scheme_factory(dofsl),
            self.scheme_factory,
            parameter_free=self.parameter_free,
        )

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Two triangular solves.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        return scimba.scipy.linalg.lu_solve(self.factors, r)


class ScaledInverse(AbstractBlockInverse):
    """``r -> factor * D^-1 r``: an inverse with a constant in front.

    The factor may be read off the scheme being solved: give a function
    ``scheme -> factor``, evaluated when the preconditioner is built for
    that scheme (:meth:`relinearised`). Inside a batch of solves each
    scheme then gets its own factor: the Stokes Schur ``S ~ -M_p / nu`` of
    each viscosity (``factor=lambda scheme: -viscosity_of(scheme)``), or a
    velocity block ``nu K`` inverted once at ``nu_0`` and rescaled by
    ``nu_0 / nu``.

    Args:
        inner: The inverse to scale.
        factor: The constant (e.g. ``-nu`` for the Stokes Schur ``S ~ -M_p / nu``),
            or a function ``scheme -> factor``.
    """

    inner: Any = None

    def __init__(self, inner: AbstractBlockInverse, factor: Any):
        self.inner = inner
        if callable(factor):
            self.factor_of = factor
            self.factor = None
        else:
            self.factor_of = None
            self.factor = factor if hasattr(factor, "shape") else float(factor)

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "ScaledInverse":
        """The inner inverse relinearised, the factor kept (or read off ``scheme``).

        Args:
            dofsl: The linearisation point of the full system.
            blocks: Its element matrices.
            scheme: Its scheme.

        Returns:
            ``self`` when nothing moves, a fresh one otherwise.

        Raises:
            ValueError: If the factor is read off a scheme and none is given.
        """
        inner = self.inner.relinearised(dofsl, blocks, scheme)
        if self.factor_of is not None:
            if scheme is None:
                raise ValueError(
                    "ScaledInverse reads its factor off the scheme: give it"
                )
            return ScaledInverse(inner, scimba.xp.asarray(self.factor_of(scheme)))
        return self if inner is self.inner else ScaledInverse(inner, self.factor)

    @property
    def follows_solved_scheme(self) -> bool:
        """The inner inverse does, or the factor is read off the solved scheme."""
        return self.factor_of is not None or self.inner.follows_solved_scheme

    def batch_refusal(self) -> str | None:
        """``None`` when the factor is read off the solved scheme, else the inner's.

        A factor read off the solved scheme is the modelled dependence.

        Returns:
            The reason, or ``None``.
        """
        if self.factor_of is not None:
            return None
        return self.inner.batch_refusal()

    def per_solve(self) -> "ScaledInverse":
        """The inner inverse in its per-solve form, the factor kept.

        Returns:
            A fresh inverse, or ``self``.
        """
        inner = self.inner.per_solve()
        if inner is self.inner:
            return self
        return ScaledInverse(
            inner, self.factor_of if self.factor_of is not None else self.factor
        )

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``factor * D^-1 r``.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.

        Raises:
            ValueError: If the factor is read off a scheme and the inverse was
                not relinearised on one.
        """
        if self.factor_of is not None:
            raise ValueError(
                "ScaledInverse reads its factor off the scheme: relinearise it "
                "on the scheme first (BlockSchurPreconditioner does)"
            )
        return self.factor * self.inner.apply(r)


class CellBlockInverse(AbstractBlockInverse):
    """The exact inverse of a cell-block-diagonal operator: a DG mass matrix.

    Args:
        scheme: A one-space DG scheme whose Jacobian is the operator (its
            element matrices must carry no face coupling).
        inverse_blocks: The inverted cell blocks, when already computed
            (internal).
        scheme_of: ``solved scheme -> the block's scheme``: inverted again on
            each solved scheme (a batch of solves), traceable; static.
        parameter_free: The block does not depend on the parameters of a batch
            (:meth:`mass_of`: a space's own mass).

    Raises:
        ValueError: If the operator couples cells through faces.
    """

    inverse_blocks: Any = None

    def __init__(
        self,
        scheme: Any,
        inverse_blocks: Any = None,
        scheme_of: Callable | None = None,
        parameter_free: bool = False,
    ):
        self.scheme_of = scheme_of
        self.parameter_free = bool(parameter_free)
        if inverse_blocks is None:
            cells, couplings = _setup_element_matrices(scheme, scheme._initial_dofs())
            if any(len(c) for c in couplings):
                raise ValueError(
                    "CellBlockInverse inverts a cell-block-diagonal operator; this "
                    "one couples cells through faces."
                )
            inverse_blocks = invert_cell_blocks(cells)
        self.inverse_blocks = inverse_blocks

    @property
    def follows_solved_scheme(self) -> bool:
        """With ``scheme_of``, inverted again on each solved scheme."""
        return self.scheme_of is not None

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: Any = None,
        scheme: Any = None,
    ) -> "CellBlockInverse":
        """Inverted again on ``scheme_of(scheme)``, or ``self``.

        Args:
            dofsl: Unused (a cell-block operator here is linear).
            blocks: Unused.
            scheme: The solved scheme.

        Returns:
            A fresh inverse, or ``self`` without ``scheme_of``.
        """
        if self.scheme_of is None or scheme is None:
            return self
        return CellBlockInverse(
            self.scheme_of(scheme),
            scheme_of=self.scheme_of,
            parameter_free=self.parameter_free,
        )

    @classmethod
    def mass_of(cls, variables: Any) -> "CellBlockInverse":
        """The inverse of a DG space's own mass, from its local mass matrices.

        Args:
            variables: A ``VariablesDG``.

        Returns:
            The exact inverse of its mass matrix.
        """
        mass = type(variables)._local_mass_matrices(variables)  # (E, out, k, k)
        n_cells, out_dim, k, _ = mass.shape
        inverse = scimba.xp.linalg.inv(mass)  # per cell and component
        # DOFs are laid out (cell, basis i, component a): flat index i*out + a.
        blocks = scimba.xp.zeros((n_cells, k, out_dim, k, out_dim))
        for a in range(out_dim):
            blocks = scimba.at(blocks)[:, :, a, :, a].set(inverse[:, a])
        return cls(
            None,
            blocks.reshape(n_cells, k * out_dim, k * out_dim),
            parameter_free=True,
        )

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``M^-1 r``, cell by cell.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        return apply_cell_inverses(self.inverse_blocks, r)


class CellBlockJacobiInverse(AbstractBlockInverse):
    """The cells of one component's diagonal block, inverted exactly (DG).

    Block Jacobi on the block's cells: the face couplings are dropped. For a DG
    stage block ``M + a dt A``, the mass and the cell terms of ``A`` are kept,
    which a :class:`CellBlockInverse` of the mass alone would not see.

    Args:
        component: Which component of the full system this block is.
        inverse_blocks: The inverted cell blocks (internal, set by
            :meth:`relinearised`).
    """

    inverse_blocks: Any = None
    follows_solved_scheme = True

    def __init__(self, component: int, inverse_blocks: Any = None):
        self.component = int(component)
        self.inverse_blocks = inverse_blocks

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: Any = None,
        scheme: Any = None,
    ) -> "CellBlockJacobiInverse":
        """Invert the cells of the ``(k, k)`` block at ``dofsl``.

        Args:
            dofsl: The linearisation point of the full system.
            blocks: Its DG blocks there.
            scheme: Its scheme.

        Returns:
            A fresh inverse.

        Raises:
            ValueError: If no blocks were given.
        """
        if blocks is None:
            raise ValueError(
                "CellBlockJacobiInverse reads its block off the system's element "
                "matrices, and none were given."
            )
        cells, _ = block_layout(scheme, dofsl).diagonal_block(blocks, self.component)
        return CellBlockJacobiInverse(self.component, invert_cell_blocks(cells))

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The inverted cell blocks, cell by cell.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        return apply_cell_inverses(self.inverse_blocks, r)


def _is_container(scheme: Any) -> bool:
    """Whether ``scheme`` is a multi-patch container (blocks per group)."""
    return hasattr(scheme, "group_members")


def _container_diagonal(scheme: Any, blocks: Any) -> scimba.xp.ndarray:
    """The diagonal of a container's operator, from its triplets (flat)."""
    values, rows, cols = type(scheme).coo_from_blocks(scheme, blocks)
    on = np.flatnonzero(np.asarray(rows) == np.asarray(cols))
    return scimba.at(scimba.xp.zeros(int(scheme.n_dofs)))[np.asarray(rows)[on]].add(
        scimba.xp.asarray(values)[on]
    )


class ChebyshevInverse(AbstractBlockInverse):
    """A fixed number of Jacobi-preconditioned Chebyshev steps on a constant block.

    For a mass matrix. The interval of ``D^-1 M`` comes from Wathen's element
    bound (IMA J. Numer. Anal. 7, 1987) unless ``bounds`` is given.

    Args:
        scheme: A one-space FEM scheme whose Jacobian (at zero) is the block,
            or a one-space conforming container (a pressure mass on patches:
            its diagonal read off its triplets, Wathen's bound over every
            patch's elements).
        degree: Chebyshev steps per application.
        bounds: ``(lambda_min, lambda_max)`` of ``D^-1 M``, or ``None`` for
            Wathen's element bound (arrays: computed, traced in a solve).
        blocks: Its element matrices, when already computed (internal).
        inverse_diagonal: ``1 / diag``, when already computed (internal).
        scheme_of: ``solved scheme -> the block's scheme``: set up again on
            each solved scheme (a batch of solves), traceable; static.
        parameter_free: The block does not depend on the parameters of a batch.
    """

    scheme: Any = None
    blocks: Any = None
    inverse_diagonal: Any = None
    bounds: Any = None

    def __init__(
        self,
        scheme: Any,
        degree: int = 8,
        bounds: tuple | None = None,
        blocks: Any = None,
        inverse_diagonal: Any = None,
        scheme_of: Callable | None = None,
        parameter_free: bool = False,
    ):
        self.scheme = scheme
        self.degree = int(degree)
        self.scheme_of = scheme_of
        self.parameter_free = bool(parameter_free)
        #: Whether ``bounds`` were given (kept on a rebuild) or computed.
        self.given_bounds = bounds is not None
        if blocks is None:
            blocks = _setup_element_matrices(scheme, scheme._initial_dofs())
        self.blocks = blocks
        container = _is_container(scheme)
        if inverse_diagonal is None and container:
            inverse_diagonal = 1.0 / _container_diagonal(scheme, blocks)
        if inverse_diagonal is None:
            n_cells, k, o = blocks.shape[:3]
            local = scimba.xp.einsum("eiaia->eia", blocks)
            diagonal = scimba.at(scimba.xp.zeros(scheme.variables.dofsl.shape))[
                scheme.variables.connectivity.reshape(-1)
            ].add(local.reshape(-1, o))
            inverse_diagonal = 1.0 / diagonal.reshape(-1)
        self.inverse_diagonal = inverse_diagonal
        if bounds is None:
            cells = (
                [group.reshape((-1,) + group.shape[2:]) for group in blocks[1]]
                if container
                else [blocks]
            )
            k, o = cells[0].shape[1:3]
            square = scimba.xp.concatenate(
                [c.reshape(c.shape[0], k * o, k * o) for c in cells]
            )
            d = scimba.vmap(scimba.xp.diag)(square)
            scaled = square / scimba.xp.sqrt(d[:, :, None] * d[:, None, :])
            eigenvalues = scimba.vmap(scimba.xp.linalg.eigvalsh)(scaled)
            # Arrays, not floats: traced on a solved scheme (a child).
            bounds = (eigenvalues.min(), eigenvalues.max())
        self.bounds = tuple(scimba.xp.asarray(b, dtype=float) for b in bounds)

    @property
    def follows_solved_scheme(self) -> bool:
        """With ``scheme_of``, set up again on each solved scheme."""
        return self.scheme_of is not None

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: Any = None,
        scheme: Any = None,
    ) -> "ChebyshevInverse":
        """Set up again on ``scheme_of(scheme)``, or ``self``.

        Args:
            dofsl: Unused (the block is linear).
            blocks: Unused.
            scheme: The solved scheme.

        Returns:
            A fresh inverse, or ``self`` without ``scheme_of``.
        """
        if self.scheme_of is None or scheme is None:
            return self
        return ChebyshevInverse(
            self.scheme_of(scheme),
            self.degree,
            bounds=self.bounds if self.given_bounds else None,
            scheme_of=self.scheme_of,
            parameter_free=self.parameter_free,
        )

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``degree`` Chebyshev steps on ``D^-1 M x = D^-1 r`` from zero.

        Three-term recurrence (Saad, Iterative Methods, alg. 12.1).

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        scheme, blocks = self.scheme, self.blocks
        shape = (
            (scheme.n_dofs,) if _is_container(scheme) else scheme.variables.dofsl.shape
        )

        def matvec(x):
            return (
                type(scheme)._block_apply(scheme, blocks, x.reshape(shape)).reshape(-1)
            )

        lo, hi = self.bounds
        theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
        sigma = theta / delta
        rho = 1.0 / sigma
        z = self.inverse_diagonal * r
        d = z / theta
        x = d
        residual = r - matvec(x)
        for _ in range(self.degree - 1):
            rho_next = 1.0 / (2.0 * sigma - rho)
            d = rho_next * rho * d + (2.0 * rho_next / delta) * (
                self.inverse_diagonal * residual
            )
            x = x + d
            residual = residual - matvec(d)
            rho = rho_next
        return x


def with_weak_form_field(scheme: Any, name: str, value: Any) -> Any:
    """A shallow copy of a one-form scheme whose weak form has ``name = value``.

    The scheme is built once outside any trace; only the leaf changes here.

    Args:
        scheme: A scheme whose model holds one weak form.
        name: The attribute of the weak form to set.
        value: Its new value.

    Returns:
        The copied scheme; ``scheme`` itself is untouched.
    """
    model = copy.copy(scheme.pde)
    label, form = next(iter(model.weak_forms.items()))
    form = copy.copy(form)
    setattr(form, name, value)
    model.weak_forms = {**model.weak_forms, label: form}
    copied = copy.copy(scheme)
    copied.pde = model
    return copied


class PCDInverse(AbstractBlockInverse):
    """PCD approximation of the Schur complement: ``S^-1 ~ -M_p^-1 F_p A_p^-1``.

    Kay, Loghin & Wathen 2002. For enclosed flows with a pure-Neumann ``A_p``
    and ``F_p`` (singular with an outflow: use :class:`LSCInverse`). For an
    implicit time stage ``M + a dt (nu K + C)``: ``F_p`` carries the shift
    ``1 / (a dt)`` (the form's ``delta``), ``A_p`` a Dirichlet condition on the
    outflow, and the whole is scaled by ``1 / (a dt)``
    (``ScaledInverse(PCDInverse(...), factor)``).

    Args:
        mass_inverse: ``M_p^-1`` (a :class:`ChebyshevInverse`).
        laplace_inverse: ``A_p^-1`` (a :class:`MultigridInverse`, constant).
        convection_scheme: The scheme of ``F_p`` on the pressure space, built
            once outside any trace; its weak form's ``velocity_dofs`` is
            replaced by the current velocity at each :meth:`relinearised`.
        velocity_space: Which space of the full system is the velocity.
        project_mean: Remove the mean of the argument and of the result
            (enclosed flows).
        convection_blocks: ``F_p``'s element matrices at the current point
            (internal; set by :meth:`relinearised`).
        parameter_free: ``F_p``'s coefficients (the viscosity of
            ``convection_scheme``) and the two inner inverses do not depend on
            the parameters of a batch of solves; without it a batch refuses
            this inverse (``F_p`` follows the velocity only).
        fields_of: ``solved scheme -> {field: value}``, the fields of ``F_p``'s
            weak form read off the solved scheme (``viscosity``, ``delta``), so
            that a batch, or another time step, gets its own ``F_p``. A
            module-level function (static).
    """

    mass_inverse: Any = None
    laplace_inverse: Any = None
    convection_scheme: Any = None
    convection_blocks: Any = None

    def __init__(
        self,
        mass_inverse: AbstractBlockInverse,
        laplace_inverse: AbstractBlockInverse,
        convection_scheme: Any,
        velocity_space: int = 0,
        project_mean: bool = False,
        convection_blocks: Any = None,
        parameter_free: bool = False,
        fields_of: Callable | None = None,
    ):
        self.parameter_free = bool(parameter_free)
        self.fields_of = fields_of
        self.mass_inverse = mass_inverse
        self.laplace_inverse = laplace_inverse
        self.convection_scheme = convection_scheme
        self.velocity_space = int(velocity_space)
        self.project_mean = bool(project_mean)
        self.convection_blocks = convection_blocks

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "PCDInverse":
        """``F_p`` reassembled at the velocity of ``dofsl``.

        Args:
            dofsl: The linearisation point of the full (multi-space) system.
            blocks: Unused: ``F_p`` is not a block of the system.
            scheme: The full system's scheme, to split ``dofsl`` by space.

        Returns:
            A fresh inverse carrying ``F_p`` at that point.
        """
        velocity = scheme._split_dofs(dofsl.reshape(-1))[self.velocity_space]
        f_scheme = with_weak_form_field(
            self.convection_scheme, "velocity_dofs", velocity
        )
        if self.fields_of is not None:
            for name, value in self.fields_of(scheme).items():
                f_scheme = with_weak_form_field(f_scheme, name, value)
        f_blocks = dense_blocks(
            type(f_scheme).element_matrices(f_scheme, f_scheme._initial_dofs())
        )
        return PCDInverse(
            self.mass_inverse.relinearised(dofsl, blocks, scheme),
            self.laplace_inverse.relinearised(dofsl, blocks, scheme),
            f_scheme,
            self.velocity_space,
            self.project_mean,
            f_blocks,
            self.parameter_free,
            self.fields_of,
        )

    def batch_refusal(self) -> str | None:
        """The inner inverses' reasons when ``F_p`` reads the solved scheme.

        Returns:
            The reason, or ``None``.
        """
        if self.fields_of is None:
            return super().batch_refusal()
        return self.mass_inverse.batch_refusal() or self.laplace_inverse.batch_refusal()

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``-M_p^-1 F_p A_p^-1 r``.

        Args:
            r: The pressure block's right-hand side, flat.

        Returns:
            The pressure increment, flat.

        Raises:
            ValueError: If ``F_p`` was never assembled (:meth:`relinearised`
                not called).
        """
        if self.convection_blocks is None:
            raise ValueError(
                "PCDInverse needs F_p at the linearisation point: it is built by "
                "`relinearised`, which BlockSchurPreconditioner.build calls."
            )
        f_scheme, f_blocks = self.convection_scheme, self.convection_blocks
        shape = f_scheme.variables.dofsl.shape
        if self.project_mean:
            r = r - scimba.xp.mean(r)
        x = self.laplace_inverse.apply(r)
        x = (
            type(f_scheme)
            ._block_apply(f_scheme, f_blocks, x.reshape(shape))
            .reshape(-1)
        )
        x = -self.mass_inverse.apply(x)
        if self.project_mean:
            x = x - scimba.xp.mean(x)
        return x


class CahouetChabatInverse(AbstractBlockInverse):
    """Schur complement of an implicit Stokes step: ``-(A_p^-1 / s^2 + nu/s M_p^-1)``.

    Cahouet & Chabat 1988, for the stage operator ``[[M + s nu K, s B^T],
    [s B, 0]]``, ``s = a_ii dt`` (the form of ``TimeDiscreteFEscheme``): exact in
    the two limits, ``S = -s^2 B M^-1 B^T`` (small ``s nu / h^2``) and
    ``S = -(s / nu) M_p``. The convection is not in it: for a cell Courant number
    of order one (use PCD or LSC beyond). With an outflow ``A_p`` takes the
    homogeneous Dirichlet condition there.

    Args:
        mass_inverse: ``M_p^-1`` (a :class:`ChebyshevInverse`).
        laplace_inverse: ``A_p^-1`` (a :class:`MultigridInverse`, constant).
        coefficients_of: ``solved scheme -> (s, nu)``, read at each
            :meth:`relinearised` (``stage_coefficients`` of the time scheme): a
            batch, or another time step, gets its own factors. Module level.
        coefficients: ``(s, nu)``, when already read (internal).
    """

    mass_inverse: Any = None
    laplace_inverse: Any = None
    coefficients: Any = None

    def __init__(
        self,
        mass_inverse: AbstractBlockInverse,
        laplace_inverse: AbstractBlockInverse,
        coefficients_of: Callable,
        coefficients: Any = None,
    ):
        self.mass_inverse = mass_inverse
        self.laplace_inverse = laplace_inverse
        self.coefficients_of = coefficients_of
        self.coefficients = coefficients

    def batch_refusal(self) -> str | None:
        """The inner inverses' reasons (the factors follow the solved scheme).

        Returns:
            The reason, or ``None``.
        """
        return self.mass_inverse.batch_refusal() or self.laplace_inverse.batch_refusal()

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "CahouetChabatInverse":
        """The factors read off ``scheme``, the inner inverses relinearised.

        Args:
            dofsl: The linearisation point of the full system.
            blocks: Its element matrices.
            scheme: Its scheme.

        Returns:
            A fresh inverse.
        """
        return CahouetChabatInverse(
            self.mass_inverse.relinearised(dofsl, blocks, scheme),
            self.laplace_inverse.relinearised(dofsl, blocks, scheme),
            self.coefficients_of,
            tuple(scimba.xp.asarray(c) for c in self.coefficients_of(scheme)),
        )

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``-(A_p^-1 r / s^2 + (nu / s) M_p^-1 r)``.

        Args:
            r: The pressure block's right-hand side, flat.

        Returns:
            The pressure increment, flat.

        Raises:
            ValueError: If the factors were never read.
        """
        if self.coefficients is None:
            raise ValueError("CahouetChabatInverse needs (s, nu): call `relinearised`.")
        step, viscosity = self.coefficients
        return -(
            self.laplace_inverse.apply(r) / step**2
            + (viscosity / step) * self.mass_inverse.apply(r)
        )


class ComposedInverse(AbstractBlockInverse):
    """``D^-1 ~ scale G_1 G_2 ... G_n``: block inverses and fixed operators.

    A Schur complement that is a product of operators the multigrid can
    handle one by one (``S = A M^-1 B``, inverted as ``B^-1 M A^-1``), as
    :class:`PCDInverse` is for the pressure. The factors are applied right to
    left; each is an :class:`AbstractBlockInverse` (relinearised with the
    system) or a fixed linear map ``flat -> flat`` (a pytree, for instance
    the :class:`~.transfer.hierarchy.BlockMatvec` of a scalar scheme's element
    matrices).

    Args:
        factors: ``G_1, ..., G_n``.
        scale: A constant factor in front.
        parameter_free: The fixed factors and the inverses do not depend on
            the parameters of a batch of solves.
    """

    factors: Any = None

    def __init__(
        self, factors: Sequence[Any], scale: float = 1.0, parameter_free: bool = False
    ):
        self.factors = list(factors)
        self.scale = float(scale)
        self.parameter_free = bool(parameter_free)

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "ComposedInverse":
        """Every inverse factor relinearised at ``dofsl``; the fixed maps kept.

        Args:
            dofsl: The linearisation point of the full system.
            blocks: The full system's element matrices there.
            scheme: The full system's scheme.

        Returns:
            A fresh composition.
        """
        factors = [
            f.relinearised(dofsl, blocks, scheme)
            if isinstance(f, AbstractBlockInverse)
            else f
            for f in self.factors
        ]
        return ComposedInverse(factors, self.scale, self.parameter_free)

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``scale G_1 (G_2 (... G_n r))``.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        for factor in reversed(self.factors):
            r = (
                factor.apply(r)
                if isinstance(factor, AbstractBlockInverse)
                else factor(r)
            )
        return self.scale * r


class FastDiagonalisationInverse(AbstractBlockInverse):
    """The exact inverse of a Kronecker block (a mass on a tensor space).

    :class:`~.smoothers.FastDiagonalisationPreconditioner` as a block
    inverse: on a scalar tensor space (B-splines, Lagrange ``Q_k``) of a
    structured mesh, the block ``c_0 M + sum_a c_a K_a`` of a scheme is
    inverted exactly by fast diagonalisation (``2 d`` contractions with the 1D
    eigenvectors). For a pressure mass of B-splines, whose Jacobi-Chebyshev
    interval (Wathen's element bound) is loose at degree 2 and above.

    Args:
        scheme: The block's scheme (a mass), set up once here.
        parameter_free: The block does not depend on the parameters of a
            batch of solves (see :class:`AbstractBlockInverse`).
    """

    data: Any = None

    def __init__(self, scheme: Any, parameter_free: bool = False):
        from scimba_jax.linear_approximation.solvers.smoothers import (
            FastDiagonalisationPreconditioner,
        )

        built = FastDiagonalisationPreconditioner(scheme)
        self.data, self.sizes = built.data, built.sizes
        self.parameter_free = bool(parameter_free)

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``D^-1 r``.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        from scimba_jax.linear_approximation.solvers.smoothers import (
            _global_fd_factory,
        )

        return _global_fd_factory(self.data, self.sizes)(r.reshape(-1)).reshape(r.shape)


class OperatorInverse(AbstractBlockInverse):
    """A block inverse given as an operator ``r -> B r``, set up elsewhere.

    For a block whose preconditioner is a pytree built once on the block's
    own space, e.g. the pressure mass of a multipatch spline container:
    ``OperatorInverse(PatchMassInverse(pressure, "h1", broken=False),
    parameter_free=True)`` (weight-adjusted Kronecker inverse patch by patch,
    ``kappa(B M)`` 1.3 where Jacobi gives 60).

    Args:
        operator: ``r -> B r`` on flat vectors, a pytree (its arrays are
            children of this inverse).
        parameter_free: The block does not depend on the parameters of a
            batch of solves (see :class:`AbstractBlockInverse`).
    """

    operator: Any = None

    def __init__(self, operator: Any, parameter_free: bool = False):
        self.operator = operator
        self.parameter_free = bool(parameter_free)

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``B r``.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        return self.operator(r.reshape(-1)).reshape(r.shape)


class BlockOperator(ScimbaPytree):
    """A callable ``v -> D v`` carried as a pytree field (its closure is static).

    Args:
        fn: The product.
    """

    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``D v``."""
        return self.fn(v)


class LSCInverse(AbstractBlockInverse):
    """Least-squares commutator approximation of a Navier-Stokes Schur complement.

    ``S^-1 ~ -(B D^-1 B^T)^-1 (B D^-1 F D^-1 B^T) (B D^-1 B^T)^-1`` (Elman et al.
    2006), read off the system's blocks. Inner CGs: use FGMRES outside.

    Args:
        velocity_mass_diagonal: ``diag(M_u)``, flat, the velocity space's
            size (constrained rows included; their value is irrelevant).
        pressure: Which block of the system is the pressure.
        velocity: Which block is the velocity.
        laplace_inverse: A preconditioner for the inner CGs (a
            :class:`MultigridInverse` on the pressure Laplacian), or ``None``.
        rtol: Relative tolerance of the inner CGs.
        max_iter: Cap on inner CG iterations.
        project_mean: Remove the constant from what goes into and comes out
            of the inner solves (enclosed flows).
        products: The ``B``, ``B^T`` and ``F`` products at the current point
            (internal; set by :meth:`relinearised`).
    """

    velocity_mass_diagonal: Any = None
    laplace_inverse: Any = None
    products: Any = None

    def batch_refusal(self) -> str | None:
        """The inner Laplacian inverse's reason, or ``None``.

        ``B``, ``B^T`` and ``F`` are read off the solved blocks; the velocity
        mass diagonal is taken parameter free (a mass on a fixed mesh).

        Returns:
            The reason, or ``None``.
        """
        if self.laplace_inverse is None:
            return None
        return self.laplace_inverse.batch_refusal()

    def per_solve(self) -> "LSCInverse":
        """The inner Laplacian inverse in its per-solve form.

        Returns:
            A copy, or ``self``.
        """
        if self.laplace_inverse is None:
            return self
        laplace = self.laplace_inverse.per_solve()
        if laplace is self.laplace_inverse:
            return self
        copied = copy.copy(self)
        copied.laplace_inverse = laplace
        return copied

    def __init__(
        self,
        velocity_mass_diagonal: scimba.xp.ndarray,
        pressure: int = 1,
        velocity: int = 0,
        laplace_inverse: AbstractBlockInverse | None = None,
        rtol: float = 1e-3,
        max_iter: int = 200,
        project_mean: bool = False,
        products: Any = None,
    ):
        self.velocity_mass_diagonal = scimba.xp.asarray(velocity_mass_diagonal).reshape(
            -1
        )
        self.pressure = int(pressure)
        self.velocity = int(velocity)
        self.laplace_inverse = laplace_inverse
        self.rtol = float(rtol)
        self.max_iter = int(max_iter)
        self.project_mean = bool(project_mean)
        self.products = products

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "LSCInverse":
        """``B``, ``B^T`` and ``F`` read off the system's blocks at ``dofsl``.

        Args:
            dofsl: The linearisation point of the full system.
            blocks: Its element matrices.
            scheme: Its scheme.

        Returns:
            A fresh inverse.

        Raises:
            ValueError: If the system assembles no blocks.
        """
        if blocks is None:
            raise ValueError("LSCInverse reads B, B^T and F off the system's blocks.")
        layout = block_layout(scheme, dofsl)
        zeros = layout.zeros()
        u, p = self.velocity, self.pressure

        def b(v_u):  # velocity -> pressure
            return layout.row_apply(blocks, layout.with_block(zeros, u, v_u), p, (u,))

        def bt(v_p):  # pressure -> velocity
            return layout.row_apply(blocks, layout.with_block(zeros, p, v_p), u, (p,))

        def f(v_u):  # velocity -> velocity
            return layout.row_apply(blocks, layout.with_block(zeros, u, v_u), u, (u,))

        laplace = (
            None
            if self.laplace_inverse is None
            else self.laplace_inverse.relinearised(dofsl, blocks, scheme)
        )
        return LSCInverse(
            self.velocity_mass_diagonal,
            p,
            u,
            laplace,
            self.rtol,
            self.max_iter,
            self.project_mean,
            (BlockOperator(b), BlockOperator(bt), BlockOperator(f)),
        )

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``-(B D^-1 B^T)^-1 (B D^-1 F D^-1 B^T) (B D^-1 B^T)^-1 r``.

        Args:
            r: The pressure block's right-hand side, flat.

        Returns:
            The pressure increment, flat.

        Raises:
            ValueError: If the products were never read (:meth:`relinearised`
                not called).
        """
        from scimba_jax.linear_approximation.solvers.krylov import cg_lax

        if self.products is None:
            raise ValueError("LSCInverse needs B, B^T and F: call `relinearised`.")
        b, bt, f = self.products
        d_inv = 1.0 / self.velocity_mass_diagonal
        precond = None if self.laplace_inverse is None else self.laplace_inverse.apply

        def centred(v):
            return v - scimba.xp.mean(v) if self.project_mean else v

        def laplacian(v):
            # B D^-1 B^T: a Gram form, symmetric positive semi-definite.
            return centred(b(d_inv * bt(v)))

        def solve(rhs):
            rhs = centred(rhs)
            x, _, _ = cg_lax(
                laplacian,
                rhs,
                tol=self.rtol * scimba.xp.linalg.norm(rhs),
                precond=precond,
                max_iter=self.max_iter,
            )
            return centred(x)

        y = solve(r)
        z = b(d_inv * f(d_inv * bt(y)))
        return -solve(z)


class MultigridInverse(AbstractBlockInverse):
    """A fixed number of multigrid cycles on the block (a linear inverse).

    The block is the ``(k, k)`` slice of the system's element matrices
    (``component``), plus a ``scheme_factory`` weak form, or a constant block.

    Args:
        mg: The :class:`~.multigrid.MG` on the block's hierarchy; its operator
            is replaced when the blocks are given.
        n_cycles: How many cycles per application.
        scheme_factory: ``dofsl -> scheme`` giving a scalar scheme whose
            element matrices are added to the block.
        component: Which component of the full system this block is.
        constant: The block does not depend on the state (see
            :meth:`frozen_component`).
        parameter_free: The block does not depend on the parameters of a batch
            of solves either: a frozen cycle kept as it is in a batch.
        assemble_blocks: Without the solver's blocks, assemble the solved
            scheme's element matrices (its stored ones when pinned) to read
            the component's block: the per-solve form of a frozen component.
    """

    mg: Any = None

    def __init__(
        self,
        mg: Any,
        n_cycles: int = 1,
        scheme_factory: Callable | None = None,
        component: int | None = None,
        constant: bool = False,
        parameter_free: bool = False,
        assemble_blocks: bool = False,
    ):
        self.mg = mg
        self.n_cycles = int(n_cycles)
        self.scheme_factory = scheme_factory
        self.component = None if component is None else int(component)
        self.constant = bool(constant)
        self.parameter_free = bool(parameter_free)
        self.assemble_blocks = bool(assemble_blocks)

    @property
    def follows_solved_scheme(self) -> bool:
        """A component read off the solved blocks, with no frozen added form."""
        return (
            not self.constant
            and self.component is not None
            and self.scheme_factory is None
        )

    def per_solve(self) -> "MultigridInverse":
        """A frozen component rebuilt on the solved blocks in each solve.

        Returns:
            ``MultigridInverse(mg, component=k)`` reading (or assembling) the
            solved scheme's block ``k``, for a frozen component that is not
            declared parameter free; ``self`` otherwise.
        """
        if not self.constant or self.parameter_free or self.component is None:
            return self
        return MultigridInverse(
            self.mg,
            self.n_cycles,
            component=self.component,
            assemble_blocks=True,
        )

    @classmethod
    def frozen_component(
        cls,
        mg: Any,
        scheme: Any,
        dofsl: scimba.xp.ndarray,
        component: int,
        n_cycles: int = 1,
        parameter_free: bool = False,
    ) -> "MultigridInverse":
        """A cycle on a row whose block does not depend on the state, built once.

        Built eagerly from the system's own element matrices: the ones the
        scheme stores (``pin_affine_operator``), read rather than copied, or
        assembled here. In a batch of solves whose parameters vary it is
        rebuilt on each solved scheme by ``per_solve`` (:meth:`per_solve`),
        and refused without it, unless declared ``parameter_free``.

        Args:
            mg: The cycle on the block's hierarchy, for its structure.
            scheme: The full system's scheme (a stage operator).
            dofsl: Any state: the block does not depend on it.
            component: Which component of that system this row is.
            n_cycles: Cycles per application.
            parameter_free: The block does not depend on the parameters of a
                batch either (kept frozen in a batch).

        Returns:
            A constant :class:`MultigridInverse`.
        """
        blocks = getattr(scheme, "stored_blocks", None)
        if blocks is None:
            blocks = _setup_element_matrices(scheme, dofsl)
        fine = block_layout(scheme, dofsl).diagonal_block(blocks, int(component))
        check_same_groups(mg, scheme)
        frozen = mg.relinearise(
            scimba.xp.zeros(mg.hierarchy.finest.n_dofs), fine_blocks=fine
        )
        return cls(
            frozen,
            n_cycles,
            component=component,
            constant=True,
            parameter_free=parameter_free,
        )

    def refresh_plan(self) -> Any:
        """The cycle's refresh plan (:meth:`~.multigrid.MG.refresh_plan`).

        Returns:
            The plan.
        """
        return self.mg.refresh_plan()

    def refreshed(
        self, plan: Any, fine_blocks: Any, in_place: bool = False
    ) -> "MultigridInverse":
        """The same inverse on new block values (:meth:`~.multigrid.MG.refreshed`).

        Args:
            plan: What :meth:`refresh_plan` returned.
            fine_blocks: The block's new element matrices.
            in_place: Donate the cycle's states and factors.

        Returns:
            A refreshed :class:`MultigridInverse`.
        """
        out = copy.copy(self)
        out.mg = self.mg.refreshed(plan, fine_blocks=fine_blocks, in_place=in_place)
        return out

    def relinearised(
        self,
        dofsl: scimba.xp.ndarray,
        blocks: scimba.xp.ndarray | None = None,
        scheme: Any = None,
    ) -> "MultigridInverse":
        """Relinearise the cycle on the block at ``dofsl``.

        Args:
            dofsl: The linearisation point of the full system.
            blocks: The full system's element matrices there.
            scheme: The full system's scheme.

        Returns:
            A fresh inverse, or ``self`` when the block is constant.

        Raises:
            ValueError: If a component's block was asked for and the caller
                assembled none.
        """
        if self.constant:
            return self
        if self.component is not None and blocks is None and self.assemble_blocks:
            blocks = getattr(scheme, "stored_blocks", None)
            if blocks is None:
                blocks = _setup_element_matrices(scheme, dofsl)
        if self.component is not None and blocks is None:
            raise ValueError(
                f"the inverse of component {self.component} reads its block off "
                "the system's element matrices, and none were given: the scheme "
                "assembles none (linearization='jvp'?). Give the block its own "
                "`scheme_factory`, or freeze it with `frozen_component`."
            )
        fine = None
        if self.component is not None and blocks is not None:
            # The (k, k) block, as the element matrices of a one-space scheme.
            layout = block_layout(scheme, dofsl)
            fine = layout.diagonal_block(blocks, self.component)
            check_same_groups(self.mg, scheme)
        if self.scheme_factory is not None:
            block_scheme = self.scheme_factory(dofsl)
            zeros = block_scheme._initial_dofs()
            added = dense_blocks(
                type(block_scheme).element_matrices(block_scheme, zeros)
            )
            fine = added if fine is None else _add_blocks(fine, added)
        if fine is None:
            return self
        n_fine = self.mg.hierarchy.finest.n_dofs
        mg = self.mg.relinearise(scimba.xp.zeros(n_fine), fine_blocks=fine)
        return MultigridInverse(
            mg,
            self.n_cycles,
            self.scheme_factory,
            self.component,
            parameter_free=self.parameter_free,
            assemble_blocks=self.assemble_blocks,
        )

    def apply(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``n_cycles`` cycles from zero.

        Args:
            r: The block's right-hand side, flat.

        Returns:
            The block's increment, flat.
        """
        # In the cycle's own precision (``MG(precision="float32")``).
        precision = getattr(self.mg, "precision", None)
        rhs = r if precision is None else r.astype(scimba.xp.dtype(precision))
        x = None
        for _ in range(self.n_cycles):
            x = self.mg.cycle(x, rhs)
        return x.astype(r.dtype)


class BlockSchurPreconditioner(ScimbaPytree, AbstractPreconditioner):
    """One block Gauss-Seidel sweep, each block inverted the way its physics says.

    Visiting ``k`` computes ``delta_k = D_k^-1 (r_k - sum_{j != k} J_kj delta_j)``;
    ``mode="jacobi"`` drops the coupling (block-diagonal, for MINRES).

    Args:
        sweep: The visiting order, as block indices (see :func:`block_layout`).
        inverses: One :class:`AbstractBlockInverse` per block of the sweep.
        mode: ``"gauss_seidel"`` (default) or ``"jacobi"``.

    Raises:
        ValueError: If a block of the sweep has no inverse, or on an unknown
            mode.
    """

    needs_jacobian = False
    #: Take the solver's own linearised operator for the couplings (one
    #: trace of the residual, not two).
    wants_operator = True
    #: :meth:`build` relinearises every block inverse on the solved scheme.
    sets_up_on_solved_scheme = True

    inverses: Any = None

    def per_solve_refusal(self) -> str | None:
        """Why this sweep would not follow the solved scheme, or ``None``.

        A block inverse set up once on a scheme of its own keeps that block
        in every solve; ``per_solve`` (after :meth:`per_solve_version`, which
        rebuilds what can be) refuses it rather than hand back a
        preconditioner of another problem (see
        :meth:`AbstractBlockInverse.batch_refusal`).

        Returns:
            The reason, or ``None``.
        """
        for k, inverse in self.inverses.items():
            reason = inverse.batch_refusal()
            if reason is not None:
                return f"the inverse of block {k}: {reason}"
        return None

    def per_solve_version(self) -> "BlockSchurPreconditioner":
        """The sweep whose block inverses follow the solved scheme where they can.

        A frozen component (``MultigridInverse.frozen_component``) becomes a
        cycle on the solved block ``k``; the others are kept.

        Returns:
            A new sweep, or ``self`` when nothing changes.
        """
        inverses = {k: inverse.per_solve() for k, inverse in self.inverses.items()}
        if all(inverses[k] is self.inverses[k] for k in inverses):
            return self
        return BlockSchurPreconditioner(self.sweep, inverses, self.mode)

    def __init__(self, sweep: Any, inverses: dict, mode: str = "gauss_seidel"):
        self.sweep = tuple(int(k) for k in sweep)
        missing = [k for k in self.sweep if k not in inverses]
        if missing:
            raise ValueError(
                f"Components {sorted(set(missing))} are visited by the sweep but "
                "have no inverse."
            )
        if mode not in ("gauss_seidel", "jacobi"):
            raise ValueError(
                f"mode={mode!r}: expected 'gauss_seidel' (each visit against the "
                "increments already computed) or 'jacobi' (block-diagonal)."
            )
        self.inverses = dict(inverses)
        self.mode = mode

    def build(
        self,
        scheme_pytree: Any = None,
        dofsl: Any = None,
        residual_fn: Any = None,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> Callable:
        """The sweep at ``dofsl``: ``r -> M^-1 r``, flat.

        State-dependent inverses are relinearised here. Couplings are read from the
        element matrices (stored, carried by the operator, or assembled here).

        Args:
            scheme_pytree: The scheme; read for its element matrices.
            dofsl: The linearisation point, shaped ``(n_nodes, n_components)``.
            residual_fn: Unused.
            jvp_fn: ``(dofsl, v) -> J v`` on shaped arrays, used when the
                solver hands no operator and the scheme holds no blocks.
            operator: The solver's linearised operator, flat.

        Returns:
            The action of the sweep on a flat residual.

        Raises:
            ValueError: If no route to the couplings is available, or inside a
                batch whose operators vary when a block inverse is frozen
                (:meth:`per_solve_refusal`).
        """
        shape = dofsl.shape
        layout = block_layout(scheme_pytree, dofsl)
        blocks = getattr(scheme_pytree, "stored_blocks", None)
        if blocks is None and getattr(operator, "blocks", None) is not None:
            # The solver's own blocks at this point, read; stop_gradient on the
            # values only (numpy index arrays stay numpy).
            blocks = scimba.tree_util.tree_map(
                lambda a: (
                    a if isinstance(a, np.ndarray) else scimba.lax.stop_gradient(a)
                ),
                operator.blocks,
            )
        if blocks is None and getattr(scheme_pytree, "linearization", None) == "blocks":
            blocks = layout.assemble(dofsl)
        elif operator is None and self.mode != "jacobi":
            if jvp_fn is None:
                raise ValueError(
                    "BlockSchurPreconditioner needs element matrices, an "
                    "operator or a JVP to read the couplings from."
                )

            def operator(v):
                return scimba.xp.asarray(jvp_fn(dofsl, v.reshape(shape))).reshape(-1)

        if blocks is not None and _batched(blocks):
            # A batch whose operators vary: a frozen inverse would invert one
            # member's block for all of them.
            reason = self.per_solve_refusal()
            if reason is not None:
                raise ValueError(
                    "BlockSchurPreconditioner in a batch of solves whose "
                    f"operators vary: {reason} (per_solve(preconditioner) "
                    "rebuilds a frozen component)."
                )
        inverses = {
            k: inv.relinearised(dofsl, blocks, scheme_pytree)
            for k, inv in self.inverses.items()
        }
        sweep = self.sweep
        jacobi = self.mode == "jacobi"

        def coupling(delta, k, cols):
            # Row `k` of `J delta`, over the blocks in `cols`.
            if blocks is not None:
                return layout.row_apply(blocks, delta, k, cols)
            product = layout.from_flat(operator(layout.to_flat(delta)))
            return layout.block(product, k)

        def apply(r):
            r = layout.from_flat(r)
            delta = layout.zeros()
            known: set = set()
            for k in sweep:
                rhs = layout.block(r, k)
                cols = () if jacobi else tuple(sorted(known - {k}))
                if cols:
                    # Its own block is zeroed: the visit solves for it.
                    delta = layout.with_block(delta, k, scimba.xp.zeros_like(rhs))
                    rhs = rhs - coupling(delta, k, cols)
                delta = layout.with_block(delta, k, inverses[k].apply(rhs))
                known.add(k)
            return layout.to_flat(delta)

        return apply
