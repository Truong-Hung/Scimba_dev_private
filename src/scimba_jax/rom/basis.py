"""Reduced bases and the builders that make them from snapshots.

A :class:`ReducedBasis` holds ``X``-orthonormal modes ``Phi`` (``n x r``,
``Phi^T X Phi = I``) and the inner product ``X``. It is one BLOCK of the
structure of the full space (``rom/structure.py``): a scalar space, the
components of a space of ``k`` variables sharing one scalar basis
(``u_c = Phi a_c``), a vector-element space (vector-valued modes), or a
monolithic block. Several spaces give a :class:`StructuredReducedBasis`,
``Phi = diag(Phi_1, Phi_2, ...)``, one block per space.

The builders (:class:`POD`, :class:`StrongGreedy`, :class:`WeakGreedy`,
:class:`~scimba_jax.rom.hyperreduction.collateral.CollateralBasis`, in
``rom/hyperreduction``) share :class:`AbstractBasisBuilder`: ``build`` is
pure, the sizes are static, so ``scimba.vmap(builder.build)`` makes several
bases at once and new snapshot values of the same size reuse the compiled
program.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.structure import (
    BlockLayout,
    block_layouts,
    default_inner_product,
    space_kind,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef

#: Relative size below which a singular value of the method of snapshots is
#: noise (the Gram matrix squares the condition number).
SNAPSHOT_FLOOR = float(np.sqrt(np.finfo(np.float64).eps))


def energy_rank(singular_values: Any, tol: float) -> int:
    """The smallest ``r`` whose discarded energy is at most ``tol``.

    ``sum_{i > r} s_i^2 <= tol * sum_i s_i^2``. Eager: returns a Python int.

    Args:
        singular_values: ``(k,)``, decreasing.
        tol: Relative discarded energy, in ``[0, 1)``.

    Returns:
        ``r`` in ``[1, k]``.
    """
    s = np.asarray(scimba.device_get(singular_values), dtype=np.float64)
    s2 = s * s
    total = s2.sum()
    if total == 0.0:
        return 1
    tail = total - np.cumsum(s2)
    hits = np.flatnonzero(tail <= tol * total)
    return int(hits[0]) + 1 if hits.size else int(s.size)


def greedy_rank(errors: Any, tol: float) -> int:
    """The number of greedy picks after which the error is at most ``tol * e_0``.

    ``errors[k]`` is the largest error before pick ``k`` (after ``k`` picks).
    Eager: returns a Python int.

    Args:
        errors: ``(k,)``, the greedy errors of a full run.
        tol: Relative error tolerance.

    Returns:
        ``r`` in ``[1, k]``.
    """
    e = np.asarray(scimba.device_get(errors), dtype=np.float64)
    after = np.concatenate([e[1:], [0.0]])  # after = errors once k + 1 are picked
    hits = np.flatnonzero(after <= tol * e[0])
    return int(hits[0]) + 1 if hits.size else int(e.size)


def _safe_inverse(norm: Any, floor: Any) -> Any:
    """``1 / norm`` where ``norm > floor``, 0 elsewhere (no inf, no nan)."""
    ok = norm > floor
    return ok / scimba.xp.where(ok, norm, 1.0)


def _one_hot(j: Any, n: int, dtype: Any) -> Any:
    return (scimba.xp.arange(n) == j).astype(dtype)


def _pool(u: Any, k: int) -> Any:
    """Full DOFs to one column per component.

    ``(N,) -> (n, k)`` and ``(N, m) -> (n, k m)``. The full layout is
    node-major (``u[node * k + c]``); pooled column ``c * m + j`` is component
    ``c`` of column ``j``.
    """
    if k == 1:
        return u
    if u.ndim == 1:
        return u.reshape(-1, k)
    n_full, m = u.shape
    return u.reshape(n_full // k, k, m).reshape(n_full // k, k * m)


def _unpool(p: Any, k: int, batched: bool) -> Any:
    """Inverse of :func:`_pool`."""
    if k == 1:
        return p
    if not batched:
        return p.reshape(-1)
    n, km = p.shape
    return p.reshape(n, k, km // k).reshape(n * k, km // k)


def _as_spaces(space: Any) -> tuple:
    """``()`` for None, the tuple for a list/tuple, ``(space,)`` otherwise."""
    if space is None:
        return ()
    if isinstance(space, (list, tuple)):
        return tuple(space)
    return (space,)


# ----------------------------------------------------------------------
# Bases
# ----------------------------------------------------------------------
def traced_energy_rank(singular_values: Any, tol: Any) -> Any:
    """:func:`energy_rank` as a traced integer (usable under ``jit``/``vmap``).

    Args:
        singular_values: ``(k,)``, decreasing.
        tol: Relative discarded energy.

    Returns:
        An integer array in ``[1, k]``.
    """
    s2 = singular_values * singular_values
    total = scimba.xp.sum(s2)
    tail = total - scimba.xp.cumsum(s2)
    hit = tail <= tol * total
    first = scimba.xp.argmax(hit) + 1
    rank = scimba.xp.where(scimba.xp.any(hit), first, s2.shape[0])
    return scimba.xp.where(total > 0.0, rank, 1)


def traced_greedy_rank(errors: Any, tol: Any) -> Any:
    """:func:`greedy_rank` as a traced integer (usable under ``jit``/``vmap``).

    Args:
        errors: ``(k,)``, the greedy errors.
        tol: Relative error tolerance.

    Returns:
        An integer array in ``[1, k]``.
    """
    after = scimba.xp.concatenate([errors[1:], scimba.xp.zeros((1,), errors.dtype)])
    hit = after <= tol * errors[0]
    first = scimba.xp.argmax(hit) + 1
    return scimba.xp.where(scimba.xp.any(hit), first, errors.shape[0])


class ReducedBasis(ScimbaPytree):
    """``X``-orthonormal modes of a snapshot space: one block of the structure.

    The reduced unknowns of a block with ``k`` components are component-major,
    ``a = (a_0, ..., a_{k-1})``, ``a_c`` of size ``r``: ``u_c = Phi a_c``.

    Args:
        modes: ``(n, r)``, ``Phi^T X Phi = I`` (``n = N / k``).
        inner_product: The ``X`` the modes are orthonormal for (on one
            component, size ``n``).
        singular_values: POD singular values (all of them), or None.
        selected: Greedy picks, the snapshot index of each mode, or None.
        errors: Greedy errors, the largest error before each pick, or None.
        space: The FE/DG variables the DOFs belong to (kept static), a tuple
            of them for a monolithic block over several spaces, or None.
        kind: The block kind (``rom/structure.py``): ``"scalar"``,
            ``"shared"``, ``"field"`` or ``"monolithic"``.
        components: ``k``, the components sharing the modes.
        mask: ``(r,)``, 1 on the modes kept and 0 on those beyond a traced
            rank (built with ``tol`` and ``r_max``; the masked modes are
            zero), or None (every mode kept).
    """

    def __init__(
        self,
        modes: scimba.xp.ndarray,
        inner_product: InnerProduct,
        singular_values: Any = None,
        selected: Any = None,
        errors: Any = None,
        space: Any = None,
        kind: str = "scalar",
        components: int = 1,
        mask: Any = None,
    ):
        self.modes = modes
        self.inner_product = inner_product
        self.singular_values = singular_values
        self.selected = selected
        self.errors = errors
        if isinstance(space, list):
            space = tuple(space)
        self.space_ref = None if space is None else StaticRef(space)
        self.kind = kind
        self.components = int(components)
        self.mask = mask

    @property
    def space(self) -> Any:
        """The snapshot space (``VariablesFE`` / ``VariablesDG`` / ...), or None.

        Returns:
            The space (a tuple of spaces for a monolithic multi-space block).
        """
        return None if self.space_ref is None else self.space_ref.value

    @property
    def spaces(self) -> tuple:
        """The spaces the block covers.

        Returns:
            A tuple, empty if unknown.
        """
        return _as_spaces(self.space)

    @property
    def blocks(self) -> list:
        """The blocks: this basis alone.

        Returns:
            ``[self]``.
        """
        return [self]

    @property
    def n(self) -> int:
        """Number of full DOFs ``N`` (all components).

        Returns:
            ``N``.
        """
        return self.modes.shape[0] * self.components

    @property
    def r(self) -> int:
        """Number of modes.

        Returns:
            ``r``.
        """
        return self.modes.shape[1]

    @property
    def ranks(self) -> tuple:
        """The number of modes of each block.

        Returns:
            ``(r,)``.
        """
        return (self.r,)

    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns, ``k r``.

        Returns:
            ``k r``.
        """
        return self.r * self.components

    def full_inner_product(self) -> InnerProduct:
        """``X`` on the full DOFs (``X`` on every component).

        Returns:
            The product of size ``N``.
        """
        if self.components == 1:
            return self.inner_product
        return InnerProduct.block_diagonal([self.inner_product], (self.components,))

    def coefficients(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The ``X``-orthogonal projection coefficients ``Phi^T X u_c``.

        Args:
            u: ``(N,)`` or ``(N, m)``.

        Returns:
            ``(k r,)`` or ``(k r, m)``.
        """
        k = self.components
        c = self.modes.T @ self.inner_product.apply(_pool(u, k))
        if k == 1:
            return c
        if u.ndim == 1:
            return c.T.reshape(-1)  # (r, k) -> (k, r)
        r, km = c.shape
        m = km // k
        return scimba.xp.swapaxes(c.reshape(r, k, m), 0, 1).reshape(k * r, m)

    def reconstruct(self, a: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Phi a`` (``u_c = Phi a_c``).

        Args:
            a: ``(k r,)`` or ``(k r, m)``.

        Returns:
            ``(N,)`` or ``(N, m)``.
        """
        k = self.components
        if k == 1:
            return self.modes @ a
        r = self.r
        if a.ndim == 1:
            return (self.modes @ a.reshape(k, r).T).reshape(-1)
        m = a.shape[1]
        nodal = scimba.xp.einsum("ni,kim->nkm", self.modes, a.reshape(k, r, m))
        return nodal.reshape(self.n, -1)

    def project(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Phi Phi^T X u``.

        Args:
            u: ``(N,)`` or ``(N, m)``.

        Returns:
            Same shape as ``u``.
        """
        return self.reconstruct(self.coefficients(u))

    def projection_error(
        self, u: scimba.xp.ndarray, relative: bool = False
    ) -> scimba.xp.ndarray:
        """``||u - Phi Phi^T X u||_X`` (divided by ``||u||_X`` if relative).

        Args:
            u: ``(N,)`` or ``(N, m)``.
            relative: Divide by ``||u||_X``.

        Returns:
            A scalar, or ``(m,)``.
        """
        ip = self.full_inner_product()
        error = ip.norm(u - self.project(u))
        if relative:
            error = error / ip.norm(u)
        return error

    def block_errors(self, u: scimba.xp.ndarray, relative: bool = False) -> list:
        """The projection error of each block.

        Args:
            u: ``(N,)`` or ``(N, m)``.
            relative: Relative to each block's norm.

        Returns:
            ``[projection_error(u)]``.
        """
        return [self.projection_error(u, relative)]

    def gram(self) -> scimba.xp.ndarray:
        """``Phi^T X Phi`` (the identity, up to round-off).

        Returns:
            ``(r, r)``.
        """
        return self.modes.T @ self.inner_product.apply(self.modes)

    def full_modes(self) -> scimba.xp.ndarray:
        """The modes on the full DOFs, ``(N, k r)``, so that ``u = M a``.

        Returns:
            ``Phi`` for one component, ``Phi`` on each component otherwise.
        """
        k = self.components
        if k == 1:
            return self.modes
        full = scimba.xp.einsum("ni,cd->ncdi", self.modes, scimba.xp.eye(k))
        return full.reshape(self.n, k * self.r)

    def reduced_mask(self) -> Any:
        """The mask on the reduced unknowns (component-major), or None.

        Returns:
            ``(k r,)`` (1 kept, 0 masked), or None when every mode is kept.
        """
        if self.mask is None:
            return None
        return scimba.xp.tile(self.mask, self.components)

    def truncate(self, r: int) -> "ReducedBasis":
        """The first ``r`` modes (POD and greedy bases are nested).

        Args:
            r: Number of modes kept, a Python int.

        Returns:
            A new basis.

        Raises:
            ValueError: If ``r`` exceeds the number of modes.
        """
        if isinstance(r, (tuple, list)):
            (r,) = r
        if not 1 <= r <= self.r:
            raise ValueError(f"truncate({r}) on a basis of {self.r} modes")
        out = copy.copy(self)
        out.modes = self.modes[:, :r]
        if self.mask is not None:
            out.mask = self.mask[:r]
        if self.selected is not None:
            out.selected = self.selected[:r]
        if self.errors is not None:
            out.errors = self.errors[:r]
        return out


class StructuredReducedBasis(ScimbaPytree):
    """One reduced basis per block, ``Phi = diag(Phi_1, Phi_2, ...)``.

    The full DOFs are the blocks one after the other (the multi-space layout),
    the reduced unknowns too. Each block is a :class:`ReducedBasis` with its
    own kind, size, product and number of modes.

    Args:
        blocks: The block bases, in the order of the full DOFs.
        selected: Global greedy picks (all blocks grow together), or None.
        errors: Global greedy errors, or None.
    """

    def __init__(self, blocks: list, selected: Any = None, errors: Any = None):
        self.blocks = list(blocks)
        self.selected = selected
        self.errors = errors

    @property
    def n_blocks(self) -> int:
        """Number of blocks.

        Returns:
            The count.
        """
        return len(self.blocks)

    def block(self, i: int) -> ReducedBasis:
        """Block ``i``.

        Args:
            i: Its index.

        Returns:
            The block basis.
        """
        return self.blocks[i]

    @property
    def kinds(self) -> tuple:
        """The kind of each block.

        Returns:
            A tuple of strings.
        """
        return tuple(b.kind for b in self.blocks)

    @property
    def ranks(self) -> tuple:
        """The number of modes of each block.

        Returns:
            A tuple of ints.
        """
        return tuple(b.r for b in self.blocks)

    @property
    def spaces(self) -> tuple:
        """The spaces, block after block.

        Returns:
            A tuple.
        """
        return tuple(s for b in self.blocks for s in b.spaces)

    @property
    def n(self) -> int:
        """Number of full DOFs.

        Returns:
            ``N``.
        """
        return sum(b.n for b in self.blocks)

    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns.

        Returns:
            ``sum_b k_b r_b``.
        """
        return sum(b.n_reduced for b in self.blocks)

    def _split(self, v: Any, sizes: list) -> list:
        out, start = [], 0
        for size in sizes:
            out.append(v[start : start + size])
            start += size
        return out

    def split_full(self, u: scimba.xp.ndarray) -> list:
        """The full DOFs block by block.

        Args:
            u: ``(N,)`` or ``(N, m)``.

        Returns:
            One array per block.
        """
        return self._split(u, [b.n for b in self.blocks])

    def split_reduced(self, a: scimba.xp.ndarray) -> list:
        """The reduced unknowns block by block.

        Args:
            a: ``(n_reduced,)`` or ``(n_reduced, m)``.

        Returns:
            One array per block.
        """
        return self._split(a, [b.n_reduced for b in self.blocks])

    def full_inner_product(self) -> InnerProduct:
        """``diag(X_1, X_2, ...)`` on the full DOFs.

        Returns:
            The product of size ``N``.
        """
        return InnerProduct.block_diagonal(
            [b.inner_product for b in self.blocks],
            tuple(b.components for b in self.blocks),
        )

    def coefficients(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Block-wise ``X``-orthogonal projection coefficients.

        Args:
            u: ``(N,)`` or ``(N, m)``.

        Returns:
            ``(n_reduced,)`` or ``(n_reduced, m)``.
        """
        parts = self.split_full(u)
        return scimba.xp.concatenate(
            [b.coefficients(p) for b, p in zip(self.blocks, parts)]
        )

    def reconstruct(self, a: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Phi a``, block by block.

        Args:
            a: ``(n_reduced,)`` or ``(n_reduced, m)``.

        Returns:
            ``(N,)`` or ``(N, m)``.
        """
        parts = self.split_reduced(a)
        return scimba.xp.concatenate(
            [b.reconstruct(p) for b, p in zip(self.blocks, parts)]
        )

    def project(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Phi Phi^T X u``, block by block.

        Args:
            u: ``(N,)`` or ``(N, m)``.

        Returns:
            Same shape as ``u``.
        """
        return self.reconstruct(self.coefficients(u))

    def block_errors(self, u: scimba.xp.ndarray, relative: bool = False) -> list:
        """The projection error of each block, in its own product.

        Args:
            u: ``(N,)`` or ``(N, m)``.
            relative: Relative to each block's norm.

        Returns:
            One scalar (or ``(m,)``) per block.
        """
        parts = self.split_full(u)
        return [b.projection_error(p, relative) for b, p in zip(self.blocks, parts)]

    def projection_error(
        self, u: scimba.xp.ndarray, relative: bool = False
    ) -> scimba.xp.ndarray:
        """``||u - Phi Phi^T X u||`` in ``diag(X_1, X_2, ...)``.

        Args:
            u: ``(N,)`` or ``(N, m)``.
            relative: Divide by ``||u||``.

        Returns:
            A scalar, or ``(m,)``.
        """
        errors = self.block_errors(u)
        error = scimba.xp.sqrt(sum(e * e for e in errors))
        if relative:
            error = error / self.full_inner_product().norm(u)
        return error

    def reduced_mask(self) -> Any:
        """The mask on the reduced unknowns, block after block, or None.

        Returns:
            ``(n_reduced,)`` (1 kept, 0 masked), or None when no block masks.
        """
        masks = [b.reduced_mask() for b in self.blocks]
        if all(m is None for m in masks):
            return None
        return scimba.xp.concatenate(
            [
                scimba.xp.ones(b.n_reduced) if m is None else m
                for b, m in zip(self.blocks, masks)
            ]
        )

    def full_modes(self) -> scimba.xp.ndarray:
        """The block-diagonal modes on the full DOFs, ``(N, n_reduced)``.

        Returns:
            ``diag(full_modes_1, full_modes_2, ...)``.
        """
        n = self.n
        columns, start = [], 0
        for b in self.blocks:
            m = b.full_modes()
            pad_top = scimba.xp.zeros((start, m.shape[1]), dtype=m.dtype)
            pad_bottom = scimba.xp.zeros((n - start - b.n, m.shape[1]), dtype=m.dtype)
            columns.append(scimba.xp.concatenate([pad_top, m, pad_bottom]))
            start += b.n
        return scimba.xp.concatenate(columns, axis=1)

    def gram(self) -> scimba.xp.ndarray:
        """``Phi^T X Phi`` on the full DOFs (the identity, up to round-off).

        Returns:
            ``(n_reduced, n_reduced)``.
        """
        m = self.full_modes()
        return m.T @ self.full_inner_product().apply(m)

    def truncate(self, r: Any) -> "StructuredReducedBasis":
        """The first ``r`` (or ``r_b`` per block) modes of each block.

        Args:
            r: An int (every block) or one int per block.

        Returns:
            A new basis.
        """
        ranks = (r,) * self.n_blocks if isinstance(r, int) else tuple(r)
        blocks = [b.truncate(rb) for b, rb in zip(self.blocks, ranks)]
        keep = max(ranks)
        selected = None if self.selected is None else self.selected[:keep]
        errors = None if self.errors is None else self.errors[:keep]
        return StructuredReducedBasis(blocks, selected, errors)


# ----------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------
def _snapshot_values(snapshots: Any) -> tuple[Any, tuple]:
    """``(values (N, Ns) or (B, N, Ns), spaces)`` of an array or a Snapshots."""
    values = getattr(snapshots, "values", snapshots)
    return values, tuple(getattr(snapshots, "spaces", ()))


def _per_block(value: Any, n_blocks: int, name: str) -> tuple:
    if value is None or isinstance(value, (int, float, np.integer, np.floating)):
        return (value,) * n_blocks
    value = tuple(value)
    if len(value) != n_blocks:
        raise ValueError(f"{name} gives {len(value)} entries for {n_blocks} blocks")
    return value


class AbstractBasisBuilder(ScimbaPytree, ABC):
    """Builds a reduced basis from a snapshot matrix ``S`` (``N x Ns``).

    The basis follows the structure of ``space`` (``rom/structure.py``): one
    block per space, of the space's kind; ``structure`` overrides it. Each
    block has its own size (``r``, or ``tol`` turned eagerly into ``r``) and
    inner product. ``r`` is static (it fixes shapes); everything else is a
    value: :meth:`build` is pure and vmappable.

    Args:
        r: Number of modes: an int (every block), one per block (None where
            ``tol`` applies), or None.
        tol: Tolerance turned into ``r`` (meaning set by the subclass): a
            float or one per block.
        inner_product: ``X``: an :class:`InnerProduct` (one block), a rule
            (``"l2"``, the consistent mass, default; ``"lumped"``;
            ``"identity"``), or one of these per block. A block of ``k``
            shared components takes a product on ONE component.
        space: The variables the snapshots live in: one space, or the list
            of a multi-space scheme.
        structure: ``"auto"`` (follow the spaces), ``"monolithic"`` (one
            block with vector modes over everything) or one
            ``"auto"``/``"monolithic"`` per space.
        r_max: With ``tol`` (and no ``r``): the static number of modes
            computed (an int, or one per block); the rank given by ``tol``
            is then computed inside the build (traced: it works under
            ``jit`` and ``vmap``, one rank per member of a batch), the modes
            beyond it are set to zero and the basis carries the mask
            (``ReducedBasis.mask``). The reduced models put the identity on
            the masked unknowns.

    Raises:
        ValueError: If a block has neither or both of ``r`` and ``tol``, if
            ``r_max`` comes without ``tol`` or with ``r``, or if no inner
            product can be made.
        NotImplementedError: ``r_max`` on a builder that does not take it.
    """

    #: Whether ``r_max`` (a traced rank and a mask) is offered.
    _MASKABLE = True

    #: Whether a missing inner product (and space) means the Euclidean one.
    _EUCLIDEAN_DEFAULT = False

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        inner_product: Any = None,
        space: Any = None,
        structure: Any = "auto",
        r_max: Any = None,
    ):
        spaces = _as_spaces(space)
        self.structure = structure if isinstance(structure, str) else tuple(structure)
        self.spaces_ref = StaticRef(spaces) if spaces else None
        if spaces:
            n_total = sum(int(np.prod(s.dofsl.shape)) for s in spaces)
            self.layouts = block_layouts(spaces, self.structure, n_total)
        else:
            self.layouts = None
        n_blocks = 1 if self.layouts is None else len(self.layouts)
        for rb, tb in zip(
            _per_block(r, n_blocks, "r"), _per_block(tol, n_blocks, "tol")
        ):
            if (rb is None) == (tb is None):
                raise ValueError(
                    "give exactly one of r (the size) and tol, for every block"
                )
        if r_max is not None:
            if not self._MASKABLE:
                raise NotImplementedError(
                    f"{type(self).__name__} does not take r_max (its indices and "
                    "factorisation need every mode)"
                )
            if r is not None or any(
                t is None for t in _per_block(tol, n_blocks, "tol")
            ):
                raise ValueError("r_max goes with tol (for every block) and no r")
            r_max = (
                int(r_max)
                if isinstance(r_max, (int, np.integer))
                else tuple(int(x) for x in r_max)
            )
        self.r_max = r_max
        self.r = r if r is None or isinstance(r, int) else tuple(r)
        self.tol = tol if tol is None or isinstance(tol, float) else tuple(tol)
        self.inner_products = self._resolve_products(inner_product, spaces)

    # -- configuration -------------------------------------------------
    def _resolve_products(self, inner_product: Any, spaces: tuple) -> Any:
        if self.layouts is None:
            if isinstance(inner_product, InnerProduct):
                return (inner_product,)
            if inner_product == "identity":
                return None  # sized at build time
            if inner_product is None and self._EUCLIDEAN_DEFAULT:
                return None
            raise ValueError(
                "no inner product: give `space` (L2 mass, the default) or "
                "`inner_product` (InnerProduct.identity(n) for the Euclidean one)"
            )
        n_blocks = len(self.layouts)
        if isinstance(inner_product, (InnerProduct, str)) or inner_product is None:
            entries = (inner_product,) * n_blocks
        else:
            entries = tuple(inner_product)
            if len(entries) != n_blocks:
                raise ValueError(
                    f"inner_product gives {len(entries)} entries for {n_blocks} blocks"
                )
        products = []
        for layout, entry in zip(self.layouts, entries):
            if entry is None or isinstance(entry, str):
                products.append(default_inner_product(layout, spaces, entry or "l2"))
                continue
            if entry.n != layout.n:
                hint = (
                    " (a block of shared components takes a product on one "
                    "component: InnerProduct.l2(space, component=True), or "
                    "structure='monolithic' for a product on the whole space)"
                    if layout.components > 1
                    else ""
                )
                raise ValueError(
                    f"a {layout.kind!r} block of size {layout.n} given an inner "
                    f"product of size {entry.n}{hint}"
                )
            products.append(entry)
        return tuple(products)

    @property
    def inner_product(self) -> InnerProduct | None:
        """The inner product of a one-block builder.

        Returns:
            ``X``, or None when it is sized at build time (Euclidean).

        Raises:
            ValueError: For several blocks (read ``inner_products``).
        """
        if self.inner_products is None:
            return None
        if len(self.inner_products) != 1:
            raise ValueError("several blocks: read `inner_products`")
        return self.inner_products[0]

    @property
    def spaces(self) -> tuple:
        """The spaces given to the builder.

        Returns:
            A tuple, empty if none.
        """
        return () if self.spaces_ref is None else self.spaces_ref.value

    def _layouts(self, n: int, snapshot_spaces: tuple) -> tuple:
        if self.layouts is not None:
            if sum(b.size for b in self.layouts) != n:
                raise ValueError(
                    f"snapshots of size {n}, spaces of total size "
                    f"{sum(b.size for b in self.layouts)}"
                )
            return self.layouts
        if self.inner_products is not None and self.inner_products[0].n != n:
            raise ValueError(
                f"snapshots of size {n}, inner product of size "
                f"{self.inner_products[0].n}"
            )
        # No space given: one block of the given product over everything,
        # labelled by the snapshots' spaces (vector modes when they have
        # several components or are several spaces).
        kind = "scalar"
        if len(snapshot_spaces) == 1:
            kind, k = space_kind(snapshot_spaces[0])
            kind = "monolithic" if k > 1 else kind
        elif snapshot_spaces:
            kind = "monolithic"
        return (BlockLayout(kind, n, 1, 0, tuple(range(len(snapshot_spaces)))),)

    def _products(self, layouts: tuple) -> tuple:
        if self.inner_products is not None:
            return self.inner_products
        return tuple(InnerProduct.identity(b.n) for b in layouts)

    def _block_spaces(self, layouts: tuple, snapshot_spaces: tuple) -> list:
        spaces = self.spaces or snapshot_spaces
        out = []
        for b in layouts:
            own = tuple(spaces[i] for i in b.spaces) if spaces else ()
            out.append(None if not own else own[0] if len(own) == 1 else own)
        return out

    def _ranks(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        residuals: Any,
        estimator: Any,
    ) -> tuple:
        ranks = _per_block(self.r, len(layouts), "r")
        if self.r_max is not None:
            ranks = _per_block(self.r_max, len(layouts), "r_max")
        if any(rb is None for rb in ranks):
            if scimba.is_tracing(values):
                raise ValueError(
                    "r is static: under jit/vmap give r, or r_max with tol "
                    "(a traced rank and a mask), or call "
                    "builder.with_rank(snapshots) eagerly first"
                )
            ranks = self._ranks_from_tolerance(
                values, layouts, products, ranks, residuals, estimator
            )
        n_s = values.shape[1]
        for b, rb in zip(layouts, ranks):
            if rb > b.components * n_s:
                raise ValueError(
                    f"r = {rb} modes from {n_s} snapshots"
                    + (f" of {b.components} components" if b.components > 1 else "")
                )
        return tuple(int(rb) for rb in ranks)

    # -- building -------------------------------------------------------
    def build(
        self,
        snapshots: Any,
        *,
        residuals: Any = None,
        estimator: Callable | None = None,
    ) -> ReducedBasis | StructuredReducedBasis:
        """The reduced basis of a snapshot set.

        Args:
            snapshots: ``(N, Ns)`` (columns are snapshots) or a ``Snapshots``.
            residuals: FOM residuals ``(j, u) -> R_j(u)`` (:class:`WeakGreedy`).
            estimator: ``basis -> (Ns,)`` error estimates (:class:`WeakGreedy`).

        Returns:
            A :class:`ReducedBasis` for one block, a
            :class:`StructuredReducedBasis` otherwise.
        """
        values, snapshot_spaces = _snapshot_values(snapshots)
        layouts = self._layouts(values.shape[0], snapshot_spaces)
        products = self._products(layouts)
        ranks = self._ranks(values, layouts, products, residuals, estimator)
        spaces = self._block_spaces(layouts, snapshot_spaces)
        basis = self._build(
            values, layouts, products, ranks, spaces, residuals, estimator
        )
        if self.r_max is None:
            return basis
        return self._masked(basis, _per_block(self.tol, len(layouts), "tol"))

    def _masked(self, basis: Any, tols: tuple) -> Any:
        """The basis with each block's modes beyond its traced rank set to zero."""
        blocks = basis.blocks if isinstance(basis, StructuredReducedBasis) else [basis]
        ranks = self._traced_ranks(basis, blocks, tols)
        for block, rank in zip(blocks, ranks):
            mask = (scimba.xp.arange(block.r) < rank).astype(block.modes.dtype)
            block.modes = block.modes * mask[None, :]
            block.mask = mask
        return basis

    def _traced_ranks(self, basis: Any, blocks: list, tols: tuple) -> list:
        """One traced rank per block, from ``tol`` (subclasses).

        Args:
            basis: The basis built with ``r_max`` modes per block.
            blocks: Its blocks.
            tols: The tolerance of each block.

        Returns:
            One traced integer per block.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError(f"{type(self).__name__} does not take r_max")

    def with_rank(
        self,
        snapshots: Any,
        *,
        residuals: Any = None,
        estimator: Callable | None = None,
    ) -> "AbstractBasisBuilder":
        """This builder with every ``r`` fixed from ``tol`` (eager).

        For a batch ``(B, N, Ns)``, each ``r`` is the largest over the batch.

        Args:
            snapshots: ``(N, Ns)``, ``(B, N, Ns)`` or a ``Snapshots``.
            residuals: As in :meth:`build` (one set; not batched).
            estimator: As in :meth:`build` (one set; not batched).

        Returns:
            A copy with ``r`` set (``self`` if ``r`` was given).
        """
        values, snapshot_spaces = _snapshot_values(snapshots)
        sets = [values] if values.ndim == 2 else list(values)
        layouts = self._layouts(sets[0].shape[0], snapshot_spaces)
        given = _per_block(self.r, len(layouts), "r")
        if all(rb is not None for rb in given):
            return self
        products = self._products(layouts)
        per_set = [
            self._ranks_from_tolerance(
                s, layouts, products, given, residuals, estimator
            )
            for s in sets
        ]
        ranks = tuple(max(rs[b] for rs in per_set) for b in range(len(layouts)))
        out = copy.copy(self)
        out.r = int(ranks[0]) if len(ranks) == 1 else ranks
        return out

    def _split(self, values: Any, layouts: tuple) -> list:
        return [values[b.offset : b.offset + b.size] for b in layouts]

    @abstractmethod
    def _build(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        ranks: tuple,
        spaces: list,
        residuals: Any,
        estimator: Any,
    ) -> ReducedBasis | StructuredReducedBasis:
        """The basis with ``ranks[b]`` modes in block ``b``."""

    @abstractmethod
    def _ranks_from_tolerance(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        given: tuple,
        residuals: Any,
        estimator: Any,
    ) -> tuple:
        """The ranks, from ``self.tol`` where ``given`` is None, eager."""


def _assemble(blocks: list, selected: Any = None, errors: Any = None) -> Any:
    """One block: the block itself (with the greedy data); several: structured."""
    if len(blocks) == 1:
        (block,) = blocks
        if selected is not None:
            block.selected, block.errors = selected, errors
        return block
    return StructuredReducedBasis(blocks, selected, errors)


class POD(AbstractBasisBuilder):
    """Proper orthogonal decomposition: the ``X``-optimal space, block by block.

    A block of ``k`` shared components is the POD of the components of all
    the snapshots pooled (``k Ns`` columns). ``tol`` is the relative
    discarded energy of each block (:func:`energy_rank`).

    Args:
        r: Number of modes (per block), or None (then ``tol``).
        tol: Relative discarded energy (per block).
        inner_product: See :class:`AbstractBasisBuilder`.
        space: See :class:`AbstractBasisBuilder`.
        structure: See :class:`AbstractBasisBuilder`.
        method: ``"svd"`` (SVD of ``X^{1/2} S``; a dense Cholesky of ``X``
            when ``X`` is not diagonal), ``"snapshots"`` (eigenvalues of
            ``S^T X S``) or ``"auto"`` (``"svd"`` for a diagonal ``X``,
            ``"snapshots"`` otherwise).
        weights: ``(Ns,)`` snapshot weights (quadrature in the parameter), or
            None.
        r_max: See :class:`AbstractBasisBuilder` (the traced rank is the
            energy rank of ``tol``).

    Raises:
        ValueError: If ``method`` is unknown.
    """

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        inner_product: Any = None,
        space: Any = None,
        structure: Any = "auto",
        method: str = "auto",
        weights: Any = None,
        r_max: Any = None,
    ):
        super().__init__(r, tol, inner_product, space, structure, r_max)
        if method not in ("auto", "svd", "snapshots"):
            raise ValueError(f"unknown POD method {method!r}")
        self.method = method
        self.weights = None if weights is None else scimba.xp.asarray(weights)

    def _resolved_method(self, ip: InnerProduct) -> str:
        if self.method != "auto":
            return self.method
        return "svd" if ip.is_diagonal else "snapshots"

    def _decompose(self, pooled: Any, ip: InnerProduct, k: int) -> tuple[Any, Any]:
        s_w = pooled
        if self.weights is not None:
            w = scimba.xp.tile(scimba.xp.sqrt(self.weights), k)
            s_w = pooled * w[None, :]
        method = self._resolved_method(ip)
        if method == "svd":
            if ip.is_diagonal:
                root = scimba.xp.sqrt(ip.diagonal_values())
                u, s, _ = scimba.xp.linalg.svd(root[:, None] * s_w, full_matrices=False)
                return u / root[:, None], s
            chol = scimba.xp.linalg.cholesky(ip.dense())  # X = L L^T
            u, s, _ = scimba.xp.linalg.svd(chol.T @ s_w, full_matrices=False)
            modes = scimba.scipy.linalg.solve_triangular(chol.T, u, lower=False)
            return modes, s
        # Method of snapshots.
        gram = s_w.T @ ip.apply(s_w)
        gram = 0.5 * (gram + gram.T)
        lam, vec = scimba.xp.linalg.eigh(gram)
        lam, vec = scimba.xp.flip(lam), scimba.xp.flip(vec, axis=1)
        s = scimba.xp.sqrt(scimba.xp.maximum(lam, 0.0))
        inverse = _safe_inverse(s, SNAPSHOT_FLOOR * s[0])
        return s_w @ (vec * inverse[None, :]), s

    def decompose_blocks(self, values: scimba.xp.ndarray) -> list:
        """All the modes and singular values of each block.

        Args:
            values: ``(N, Ns)``.

        Returns:
            One ``(modes (n_b, k), singular_values (k,))`` per block.
        """
        layouts = self._layouts(values.shape[0], ())
        products = self._products(layouts)
        return [
            self._decompose(_pool(v, b.components), ip, b.components)
            for v, b, ip in zip(self._split(values, layouts), layouts, products)
        ]

    def decompose(self, values: scimba.xp.ndarray) -> tuple[Any, Any]:
        """All the modes and singular values of a one-block snapshot set.

        Args:
            values: ``(N, Ns)``.

        Returns:
            ``(modes (n, k), singular_values (k,))``, decreasing.

        Raises:
            ValueError: For several blocks (use :meth:`decompose_blocks`).
        """
        blocks = self.decompose_blocks(values)
        if len(blocks) != 1:
            raise ValueError("several blocks: use decompose_blocks")
        return blocks[0]

    def _build(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        ranks: tuple,
        spaces: list,
        residuals: Any,
        estimator: Any,
    ) -> Any:
        blocks = []
        tols = _per_block(self.tol, len(layouts), "tol")
        for v, b, ip, r, space, tb in zip(
            self._split(values, layouts), layouts, products, ranks, spaces, tols
        ):
            modes, s = self._decompose(_pool(v, b.components), ip, b.components)
            modes = modes[:, :r]
            if self.r_max is not None:
                # Masked before the Newton-Schulz steps: the noise modes beyond
                # the rank would otherwise leak into the kept ones through the
                # Gram defect (measured 3e-4 on the singular reaction).
                rank = traced_energy_rank(s, tb)
                modes = modes * (scimba.xp.arange(r) < rank).astype(modes.dtype)
            if self._resolved_method(ip) == "snapshots":
                # Two Newton-Schulz steps toward Phi^T X Phi = I: the Gram matrix
                # leaves an O(eps / s_i^2) defect; a zero (noise) mode stays zero.
                eye = scimba.xp.eye(r)
                for _ in range(2):
                    defect = modes.T @ ip.apply(modes)
                    modes = modes @ (1.5 * eye - 0.5 * defect)
            blocks.append(self._make_basis(modes, ip, s, space, b))
        return _assemble(blocks)

    def _traced_ranks(self, basis: Any, blocks: list, tols: tuple) -> list:
        return [traced_energy_rank(b.singular_values, t) for b, t in zip(blocks, tols)]

    def _make_basis(
        self, modes: Any, ip: InnerProduct, s: Any, space: Any, layout: BlockLayout
    ) -> ReducedBasis:
        return ReducedBasis(
            modes,
            ip,
            singular_values=s,
            space=space,
            kind=layout.kind,
            components=layout.components,
        )

    def _ranks_from_tolerance(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        given: tuple,
        residuals: Any,
        estimator: Any,
    ) -> tuple:
        tols = _per_block(self.tol, len(layouts), "tol")
        ranks = []
        for v, b, ip, rb, tb in zip(
            self._split(values, layouts), layouts, products, given, tols
        ):
            if rb is not None:
                ranks.append(rb)
                continue
            s = self._decompose(_pool(v, b.components), ip, b.components)[1]
            ranks.append(energy_rank(s, tb))
        return tuple(ranks)


def _orthonormalise(v: Any, xv: Any, q_cols: list, xq_cols: list) -> tuple:
    """``v`` made ``X``-orthogonal to the ``q`` (two passes) and normalised.

    ``X v`` is carried along linearly (no product with ``X``). ``v`` may hold
    several columns ``(n, k)``: each is orthogonalised, then normalised.
    """
    if q_cols:
        q = scimba.xp.stack(q_cols, axis=1)
        xq = scimba.xp.stack(xq_cols, axis=1)
        for _ in range(2):
            c = xq.T @ v
            v, xv = v - q @ c, xv - xq @ c
    norm = scimba.xp.sqrt(scimba.xp.maximum((v * xv).sum(axis=0), 0.0))
    inverse = _safe_inverse(norm, 0.0)
    return v * inverse, xv * inverse


class _GreedyBlocks:
    """The growing modes of every block during a greedy run (Python lists)."""

    def __init__(self, layouts: tuple, products: tuple, spaces: list, ranks: tuple):
        self.layouts, self.products = layouts, products
        self.spaces, self.ranks = spaces, ranks
        self.q = [[] for _ in layouts]
        self.xq = [[] for _ in layouts]

    def add(self, b: int, q: Any, xq: Any) -> None:
        self.q[b].append(q)
        self.xq[b].append(xq)

    def modes(self, b: int, dtype: Any) -> Any:
        if self.q[b]:
            return scimba.xp.stack(self.q[b], axis=1)
        return scimba.xp.zeros((self.layouts[b].n, 0), dtype=dtype)

    def basis(self, dtype: Any, selected: Any = None, errors: Any = None) -> Any:
        blocks = [
            ReducedBasis(
                self.modes(b, dtype),
                ip,
                space=space,
                kind=layout.kind,
                components=layout.components,
            )
            for b, (layout, ip, space) in enumerate(
                zip(self.layouts, self.products, self.spaces)
            )
        ]
        return _assemble(blocks, selected, errors)

    def masks_after_pick(self, step: int) -> bool:
        """Whether a picked snapshot is fully captured (no re-pick needed).

        True when every block is one-component and grows at this step: the
        pick then lies in the span. Static (layouts and ranks are).
        """
        return all(
            layout.components == 1 and step < r
            for layout, r in zip(self.layouts, self.ranks)
        )


def _check_global_tolerance(tol: Any, n_blocks: int, given: tuple) -> float:
    tols = _per_block(tol, n_blocks, "tol")
    if any(rb is not None for rb in given) or len(set(tols)) != 1:
        raise ValueError(
            "a greedy selection is global (all blocks grow together): give one "
            "tol for all blocks, or r per block"
        )
    return float(tols[0])


class StrongGreedy(AbstractBasisBuilder):
    """Greedy over the snapshot set by ``X``-projection error, all blocks together.

    At each step the snapshot worst approximated by the current basis (the
    error of the whole set of blocks) is picked, and every block that has not
    reached its size adds one mode from it: its component with the largest
    residual (column-pivoted Gram-Schmidt in each block's ``X``). ``tol``
    (one for all blocks) is relative to the largest snapshot norm
    (:func:`greedy_rank`). If ``r`` exceeds the rank of the set, the extra
    modes are zero and their ``errors`` are 0.

    Args:
        r: Number of modes (per block), or None (then ``tol``).
        tol: Relative projection error.
        inner_product: See :class:`AbstractBasisBuilder`.
        space: See :class:`AbstractBasisBuilder`.
        structure: See :class:`AbstractBasisBuilder`.
        r_max: See :class:`AbstractBasisBuilder` (the traced rank is the
            greedy rank of ``tol``).
    """

    def _traced_ranks(self, basis: Any, blocks: list, tols: tuple) -> list:
        return _greedy_traced_ranks(basis, blocks, tols)

    def _greedy(
        self, values: Any, layouts: tuple, products: tuple, ranks: tuple, spaces: list
    ) -> tuple:
        n_s = values.shape[1]
        dtype = values.dtype
        state = _GreedyBlocks(layouts, products, spaces, ranks)
        rest = [
            _pool(v, b.components)
            for v, b in zip(self._split(values, layouts), layouts)
        ]
        x_rest = [ip.apply(p) for ip, p in zip(products, rest)]
        picks, errors = [], []
        taken = scimba.xp.zeros(n_s, dtype=bool)
        for step in range(max(ranks)):
            e2 = sum(
                scimba.xp.maximum((p * xp).sum(axis=0), 0.0)
                .reshape(b.components, n_s)
                .sum(axis=0)
                for p, xp, b in zip(rest, x_rest, layouts)
            )
            j = scimba.xp.argmax(scimba.xp.where(taken, -1.0, e2))
            hot = _one_hot(j, n_s, dtype)
            for i, (b, r) in enumerate(zip(layouts, ranks)):
                if step >= r:
                    continue
                k = b.components
                cand = rest[i].reshape(b.n, k, n_s) @ hot  # (n, k)
                x_cand = x_rest[i].reshape(b.n, k, n_s) @ hot
                pick = _one_hot(scimba.xp.argmax((cand * x_cand).sum(axis=0)), k, dtype)
                q, xq = _orthonormalise(
                    cand @ pick, x_cand @ pick, state.q[i], state.xq[i]
                )
                c = xq @ rest[i]
                rest[i] = rest[i] - q[:, None] * c[None, :]
                x_rest[i] = x_rest[i] - xq[:, None] * c[None, :]
                state.add(i, q, xq)
            picks.append(j)
            errors.append(scimba.xp.sqrt(e2 @ hot))
            if state.masks_after_pick(step):
                taken = taken | (hot > 0)
        return state, scimba.xp.stack(picks), scimba.xp.stack(errors)

    def _build(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        ranks: tuple,
        spaces: list,
        residuals: Any,
        estimator: Any,
    ) -> Any:
        state, picks, errors = self._greedy(values, layouts, products, ranks, spaces)
        return state.basis(values.dtype, picks, errors)

    def _ranks_from_tolerance(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        given: tuple,
        residuals: Any,
        estimator: Any,
    ) -> tuple:
        tol = _check_global_tolerance(self.tol, len(layouts), given)
        n_s = values.shape[1]
        caps = tuple(min(b.components * n_s, b.n) for b in layouts)
        spaces = [None] * len(layouts)
        errors = self._greedy(values, layouts, products, caps, spaces)[2]
        r = greedy_rank(errors, tol)
        return tuple(min(r, cap) for cap in caps)


def _greedy_traced_ranks(basis: Any, blocks: list, tols: tuple) -> list:
    """The greedy rank of the (global) errors, the same for every block."""
    rank = traced_greedy_rank(basis.errors, tols[0])
    return [rank] * len(blocks)


class WeakGreedy(AbstractBasisBuilder):
    """Greedy driven by an error estimator over a fixed candidate set.

    The candidates are the snapshot columns. At each step the candidate with
    the largest estimate is picked and every block that has not reached its
    size adds one mode from it (its component with the largest residual). The
    estimate is either a callable ``estimator(basis) -> (Ns,)``, or, from FOM
    residuals ``(j, u) -> R_j(u)``, the dual norm ``||R_j(Phi a_j)||_{X'}``
    (``X`` block-diagonal) at the Galerkin reduced solution ``a_j``
    (``n_newton`` reduced Newton steps from 0: exact for a linear problem).
    ``tol`` (one for all blocks) is relative to the first estimate
    (:func:`greedy_rank`).

    Args:
        r: Number of modes (per block), or None (then ``tol``).
        tol: Relative estimated error.
        inner_product: See :class:`AbstractBasisBuilder`.
        space: See :class:`AbstractBasisBuilder`.
        structure: See :class:`AbstractBasisBuilder`.
        n_newton: Reduced Newton steps of the residual estimator.
        r_max: See :class:`AbstractBasisBuilder` (the traced rank is the
            greedy rank of ``tol``).
    """

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        inner_product: Any = None,
        space: Any = None,
        structure: Any = "auto",
        n_newton: int = 1,
        r_max: Any = None,
    ):
        super().__init__(r, tol, inner_product, space, structure, r_max)
        self.n_newton = int(n_newton)

    def _traced_ranks(self, basis: Any, blocks: list, tols: tuple) -> list:
        return _greedy_traced_ranks(basis, blocks, tols)

    def residual_estimates(
        self, basis: Any, residuals: Any, n_candidates: int
    ) -> scimba.xp.ndarray:
        """``||R_j(Phi a_j)||_{X'}`` for every candidate ``j``.

        Args:
            basis: The current basis (possibly 0 modes), one block or
                structured.
            residuals: ``(j, u) -> R_j(u)``, ``u`` the homogeneous DOFs.
            n_candidates: Number of candidates.

        Returns:
            ``(n_candidates,)``.
        """
        from scimba_jax.rom.reduced_solve import reduced_galerkin_coefficients

        ip = basis.full_inner_product()
        modes = basis.full_modes()

        def one(j):
            def fn(u):
                return residuals(j, u)

            if basis.n_reduced == 0:
                return ip.dual_norm(fn(scimba.xp.zeros(basis.n, dtype=modes.dtype)))
            a = reduced_galerkin_coefficients(fn, modes, n_newton=self.n_newton)
            return ip.dual_norm(fn(modes @ a))

        return scimba.vmap(one)(scimba.xp.arange(n_candidates))

    def _greedy(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        ranks: tuple,
        spaces: list,
        residuals: Any,
        estimator: Any,
    ) -> tuple:
        if (residuals is None) == (estimator is None):
            raise ValueError("WeakGreedy needs exactly one of residuals and estimator")
        n_s = values.shape[1]
        dtype = values.dtype
        state = _GreedyBlocks(layouts, products, spaces, ranks)
        pooled = [
            _pool(v, b.components)
            for v, b in zip(self._split(values, layouts), layouts)
        ]
        picks, errors = [], []
        taken = scimba.xp.zeros(n_s, dtype=bool)
        for step in range(max(ranks)):
            current = state.basis(dtype)
            if estimator is not None:
                est = estimator(current)
            else:
                est = self.residual_estimates(current, residuals, n_s)
            j = scimba.xp.argmax(scimba.xp.where(taken, -scimba.xp.inf, est))
            hot = _one_hot(j, n_s, dtype)
            for i, (b, r) in enumerate(zip(layouts, ranks)):
                if step >= r:
                    continue
                k = b.components
                cand = pooled[i].reshape(b.n, k, n_s) @ hot  # (n, k)
                x_cand = products[i].apply(cand)
                v, xv = _orthonormalise(cand, x_cand, state.q[i], state.xq[i])
                if k == 1:
                    q, xq = v[:, 0], xv[:, 0]
                else:
                    # The component with the largest residual, normalised again.
                    rest, x_rest = cand, x_cand
                    if state.q[i]:
                        qm = scimba.xp.stack(state.q[i], axis=1)
                        xqm = scimba.xp.stack(state.xq[i], axis=1)
                        c = xqm.T @ cand
                        rest, x_rest = cand - qm @ c, x_cand - xqm @ c
                    pick = _one_hot(
                        scimba.xp.argmax((rest * x_rest).sum(axis=0)), k, dtype
                    )
                    q, xq = _orthonormalise(
                        cand @ pick, x_cand @ pick, state.q[i], state.xq[i]
                    )
                state.add(i, q, xq)
            picks.append(j)
            errors.append(est @ hot)
            if state.masks_after_pick(step):
                taken = taken | (hot > 0)
        return state, scimba.xp.stack(picks), scimba.xp.stack(errors)

    def _build(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        ranks: tuple,
        spaces: list,
        residuals: Any,
        estimator: Any,
    ) -> Any:
        state, picks, errors = self._greedy(
            values, layouts, products, ranks, spaces, residuals, estimator
        )
        return state.basis(values.dtype, picks, errors)

    def _ranks_from_tolerance(
        self,
        values: Any,
        layouts: tuple,
        products: tuple,
        given: tuple,
        residuals: Any,
        estimator: Any,
    ) -> tuple:
        tol = _check_global_tolerance(self.tol, len(layouts), given)
        n_s = values.shape[1]
        caps = tuple(min(b.components * n_s, b.n) for b in layouts)
        spaces = [None] * len(layouts)
        errors = self._greedy(
            values, layouts, products, caps, spaces, residuals, estimator
        )[2]
        r = greedy_rank(errors, tol)
        return tuple(min(r, cap) for cap in caps)
