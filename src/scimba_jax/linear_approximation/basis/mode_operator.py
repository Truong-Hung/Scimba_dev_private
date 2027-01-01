"""Linear maps between product spaces, one independent problem per mode.

:class:`LinearMap` is the small algebra (products, sums, adjoints) in which the
operators of a problem are written, kept factored; :class:`ModeOperator` is its
leaf, ``sum_t A_t x B_t(mode)``. A vector of one mode is the spaces' blocks end
to end, each ``(n_2d, 2 m)`` flattened (:mod:`~.periodic_factor`): the flat
numbering of a multi-space scheme whose spaces hold ``2 m`` fields.

The mode is an argument of the products (it may be traced: ``vmap`` over the
modes); ``matrix(mode)`` is the assembled matrix, on the host.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.derham import SparseIncidence
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class LinearMap(ScimbaPytree):
    """A linear map per mode: ``apply``, ``transpose``, ``matrix`` and an algebra.

    ``A @ B``, ``A + B``, ``c * A`` (``c`` may be traced), ``-A`` and ``A.T``.
    """

    shape: tuple = ()

    def apply(self, mode: Any, x: Any) -> Any:
        """The product on one mode's flat vector.

        Args:
            mode: Index of the mode.
            x: ``(columns,)``.

        Returns:
            ``(rows,)``.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def transpose(self, mode: Any, y: Any) -> Any:
        """The exact transpose's product.

        Args:
            mode: Index of the mode.
            y: ``(rows,)``.

        Returns:
            ``(columns,)``.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    def matrix(self, mode: int) -> scipy.sparse.csr_matrix:
        """One mode's matrix (host, concrete values).

        Args:
            mode: Index of the mode.

        Returns:
            The ``scipy`` CSR matrix.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError

    @property
    def T(self) -> "LinearMap":  # noqa: N802
        """The adjoint, factored like the map."""
        return _Adjoint(self)

    def __matmul__(self, other: "LinearMap") -> "LinearMap":
        """``self`` after ``other``."""
        return _Composition(self, other)

    def __add__(self, other: "LinearMap") -> "LinearMap":
        """The sum."""
        return _Sum(self, other)

    def __rmul__(self, scale: Any) -> "LinearMap":
        """``scale * self``."""
        return _Scaled(scale, self)

    def __neg__(self) -> "LinearMap":
        """``-self``."""
        return _Scaled(-1.0, self)

    def __sub__(self, other: "LinearMap") -> "LinearMap":
        """The difference."""
        return _Sum(self, -other)

    def held(self, free: Any) -> "LinearMap":
        """``F A F + (I - F)``: the essential unknowns held at zero.

        Args:
            free: ``(n,)``, 1 on the free unknowns, 0 on the held ones.

        Returns:
            The (square) map.
        """
        return _Held(self, free)


class _Adjoint(LinearMap):
    def __init__(self, inner: LinearMap):
        self.inner = inner
        self.shape = inner.shape[::-1]

    def apply(self, mode, x):
        return self.inner.transpose(mode, x)

    def transpose(self, mode, y):
        return self.inner.apply(mode, y)

    def matrix(self, mode):
        return self.inner.matrix(mode).T.tocsr()


class _Composition(LinearMap):
    def __init__(self, left: LinearMap, right: LinearMap):
        self.left, self.right = left, right
        self.shape = (left.shape[0], right.shape[1])

    def apply(self, mode, x):
        return self.left.apply(mode, self.right.apply(mode, x))

    def transpose(self, mode, y):
        return self.right.transpose(mode, self.left.transpose(mode, y))

    def matrix(self, mode):
        return (self.left.matrix(mode) @ self.right.matrix(mode)).tocsr()


class _Sum(LinearMap):
    def __init__(self, left: LinearMap, right: LinearMap):
        self.left, self.right = left, right
        self.shape = left.shape

    def apply(self, mode, x):
        return self.left.apply(mode, x) + self.right.apply(mode, x)

    def transpose(self, mode, y):
        return self.left.transpose(mode, y) + self.right.transpose(mode, y)

    def matrix(self, mode):
        return (self.left.matrix(mode) + self.right.matrix(mode)).tocsr()


class _Scaled(LinearMap):
    def __init__(self, scale: Any, inner: LinearMap):
        self.scale, self.inner = scimba.xp.asarray(scale, dtype=float), inner
        self.shape = inner.shape

    def apply(self, mode, x):
        return self.scale * self.inner.apply(mode, x)

    def transpose(self, mode, y):
        return self.scale * self.inner.transpose(mode, y)

    def matrix(self, mode):
        return float(self.scale) * self.inner.matrix(mode)


class _Held(LinearMap):
    def __init__(self, inner: LinearMap, free: Any):
        self.inner, self.free = inner, scimba.xp.asarray(free)
        self.shape = inner.shape

    def apply(self, mode, x):
        return self.free * self.inner.apply(mode, self.free * x) + (1 - self.free) * x

    def transpose(self, mode, y):
        free = self.free
        return free * self.inner.transpose(mode, free * y) + (1 - free) * y

    def matrix(self, mode):
        free = np.asarray(self.free)
        mask = scipy.sparse.diags(free)
        kept = mask @ self.inner.matrix(mode) @ mask
        return (kept + scipy.sparse.diags(1.0 - free)).tocsr()


class ModeOperator(LinearMap):
    """``sum_t A_t x B_t``, block by block, for every mode.

    Only the 2D matrices and one small block per mode are stored.

    Args:
        terms: ``[(row block, column block, A, B)]``, ``A`` a
            :class:`~.derham.SparseIncidence`, ``B`` of shape
            ``(n_modes, 2 m, 2 m)``.
        row_sizes: 2D sizes of the row blocks.
        col_sizes: 2D sizes of the column blocks.
        width: ``2 m``.
    """

    def __init__(self, terms: list, row_sizes: Any, col_sizes: Any, width: int):
        self.places = tuple((int(i), int(j)) for i, j, _, _ in terms)
        self.matrices = [a for _, _, a, _ in terms]
        self.symbols = [scimba.xp.asarray(b) for _, _, _, b in terms]
        self.row_sizes = tuple(int(n) for n in row_sizes)
        self.col_sizes = tuple(int(n) for n in col_sizes)
        self.width = int(width)
        self.shape = (self.width * sum(row_sizes), self.width * sum(col_sizes))

    def _blocks(self, x: Any, sizes: tuple) -> list:
        cuts = self.width * np.cumsum(sizes)[:-1]
        parts = scimba.xp.split(x, [int(c) for c in cuts])
        return [p.reshape(n, self.width) for p, n in zip(parts, sizes)]

    def apply(self, mode: Any, x: Any) -> Any:
        """See :meth:`LinearMap.apply`.

        Args:
            mode: Index of the mode.
            x: ``(columns,)``.

        Returns:
            ``(rows,)``.
        """
        blocks = self._blocks(x, self.col_sizes)
        out = [scimba.xp.zeros((n, self.width)) for n in self.row_sizes]
        for (i, j), a, b in zip(self.places, self.matrices, self.symbols):
            out[i] = out[i] + a @ (blocks[j] @ b[mode].T)
        return scimba.xp.concatenate([o.reshape(-1) for o in out])

    def transpose(self, mode: Any, y: Any) -> Any:
        """See :meth:`LinearMap.transpose`.

        Args:
            mode: Index of the mode.
            y: ``(rows,)``.

        Returns:
            ``(columns,)``.
        """
        blocks = self._blocks(y, self.row_sizes)
        out = [scimba.xp.zeros((n, self.width)) for n in self.col_sizes]
        for (i, j), a, b in zip(self.places, self.matrices, self.symbols):
            out[j] = out[j] + a.rmatvec(blocks[i]) @ b[mode]
        return scimba.xp.concatenate([o.reshape(-1) for o in out])

    def matrix(self, mode: int) -> scipy.sparse.csr_matrix:
        """See :meth:`LinearMap.matrix`.

        Args:
            mode: Index of the mode.

        Returns:
            The ``scipy`` CSR matrix.
        """
        n_rows = self.width * np.concatenate([[0], np.cumsum(self.row_sizes)])
        n_cols = self.width * np.concatenate([[0], np.cumsum(self.col_sizes)])
        rows, cols, values = [], [], []
        for (i, j), a, b in zip(self.places, self.matrices, self.symbols):
            block = scipy.sparse.kron(
                scipy.sparse.coo_matrix(
                    (np.asarray(a.values), (a.rows, a.cols)), shape=a.shape
                ),
                np.asarray(b[mode]),
                format="coo",
            )
            block.eliminate_zeros()
            rows.append(block.row + n_rows[i])
            cols.append(block.col + n_cols[j])
            values.append(block.data)
        out = scipy.sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=self.shape,
        )
        out.sum_duplicates()
        return out

    def restricted(self, row_free: Any = None, col_free: Any = None) -> "ModeOperator":
        """The operator with held rows and columns set to zero.

        Args:
            row_free: Per row block, a ``(n,)`` mask of 0 and 1 (or ``None``).
            col_free: Per column block (or ``None``).

        Returns:
            A new operator of the same structure.
        """
        terms = []
        for (i, j), a, b in zip(self.places, self.matrices, self.symbols):
            values = a.values
            if row_free is not None:
                values = values * row_free[i][a.rows]
            if col_free is not None:
                values = values * col_free[j][a.cols]
            terms.append((i, j, SparseIncidence(values, a.rows, a.cols, a.shape), b))
        return ModeOperator(terms, self.row_sizes, self.col_sizes, self.width)
