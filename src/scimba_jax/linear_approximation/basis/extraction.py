"""Extraction operator: each patch's local coefficients as a sparse map of global DOFs.

``c_p = E_p g`` for patch ``p``, ``E = [E_1; ...; E_P]``. A row of ``E_p`` with
one entry of weight ``+-1`` is a plain (signed) gather, the numbering of a
``BlockDofTable`` (C^0 nodal, RT / Nedelec, HB phase 1); a row with several
entries or a weight that is not ``+-1`` (a C^1 interface across a curved
edge, the scaling factors of an isoparametric HB mesh) sits in a separate
small table added after the gather. A pure (signed) permutation has no such
table, and its gathers and scatters are those of the block tables.

Applied by gathers and scatter-adds with static shapes only (no sparse
matrix type), on both backends, under ``jit``, ``vmap`` and torch.compile.
"""

from __future__ import annotations

import collections
import collections.abc
from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.dof_map import BlockDofTable, StaticTable
from scimba_jax.utils.padded_batch import is_concrete
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = ["ExtractionOperator"]


def _table(array: Any, dtype: Any) -> StaticTable:
    """An integer table for the ``aux_data``, contiguous, of the given dtype."""
    if isinstance(array, StaticTable):
        return array
    return StaticTable(np.ascontiguousarray(np.asarray(array, dtype=dtype)))


#: Stacked device tables by the identities of the tables stacked (the tables are
#: kept in the value, so an identity is never reused while cached); LRU.
#: The constructor arguments that ``ExtractionOperator._replace`` copies.
_FIELDS = (
    "index n_global masters signs rows cols weights master_signs n_b n_weighted "
    "pattern inverse_cols inverse_weights factor inverse_plan"
).split()

_STACKED: collections.OrderedDict = collections.OrderedDict()
_STACKED_KEPT = 256


def _cached_device(key: tuple, tables: tuple, host: Any) -> Any:
    """The device copy of ``host()``, made once per ``key`` (LRU, tables kept alive)."""
    cached = _STACKED.get(key)
    if cached is None:
        array = host()
        with scimba.ensure_compile_time_eval():
            cached = (scimba.xp.asarray(array), tables)
        _STACKED[key] = cached
        while len(_STACKED) > _STACKED_KEPT:
            _STACKED.popitem(last=False)
    else:
        _STACKED.move_to_end(key)
    return cached[0]


def _stacked_device(tables: tuple) -> Any:
    """``xp.stack`` of the tables' device arrays, made once as one constant."""
    # numpy: a stack of thousands of arrays is a program of that many
    # operands to compile (seconds each) when made by the backend
    key = tuple(id(t) for t in tables)
    return _cached_device(key, tables, lambda: np.stack([t.array for t in tables]))


def _joined_device(tables: tuple, offsets: tuple | None = None, column=False) -> Any:
    """The tables end to end (``offsets[i]`` added to table ``i``), one constant."""

    def host():
        shift = (0,) * len(tables) if offsets is None else offsets
        joined = np.concatenate(
            [np.asarray(t.array).reshape(-1) + s for t, s in zip(tables, shift)]
        )
        return joined[:, None] if column else joined

    key = ("joined", tuple(id(t) for t in tables), offsets, column)
    return _cached_device(key, tables, host)


class StackedArrays(collections.abc.Sequence):
    """Per-patch arrays that cross a trace stacked by shape, read as a sequence.

    A tuple of thousands of small arrays is thousands of arguments of a
    compiled program, stacked again inside it (one operation per array and
    use). This one flattens to its arrays stacked by equal shape (on the host
    when concrete), and :meth:`take` hands a group's stack back whole; a
    single item is sliced only when asked.

    Args:
        arrays: The arrays, or None for a traced rebuild.
        members: Per shape group, its indices (a traced rebuild).
        stacked: Per group, the arrays stacked (a traced rebuild).
    """

    def __init__(self, arrays: Any, members: Any = None, stacked: Any = None):
        self._list = None if arrays is None else tuple(arrays)
        if members is None:
            by_shape: dict = {}
            for i, a in enumerate(self._list):
                by_shape.setdefault(tuple(np.shape(a)), []).append(i)
            members = tuple(tuple(v) for v in by_shape.values())
        self.members = members
        self._stacked = stacked
        self._slot = {i: (g, k) for g, m in enumerate(members) for k, i in enumerate(m)}
        self._memo = None

    def __len__(self) -> int:
        """The number of arrays."""
        return len(self._slot)

    def __getitem__(self, index: Any) -> Any:
        """Array ``index`` (sliced from its stack in a trace)."""
        if isinstance(index, slice):
            return tuple(self[i] for i in range(len(self))[index])
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("index out of range")
        if self._list is not None:
            return self._list[index]
        g, k = self._slot[index]
        return self._stacked[g][k]

    def stacks(self) -> tuple:
        """The arrays stacked by shape group."""
        if self._list is None:
            return self._stacked
        if any(scimba.is_tracing(a) for a in self._list):
            # never kept: the memo would outlive the trace of its tracers
            return tuple(
                scimba.xp.stack([self._list[i] for i in m]) for m in self.members
            )
        key = tuple(id(a) for a in self._list)
        if self._memo is None or self._memo[0] != key:
            groups = tuple(
                scimba.xp.asarray(np.stack([np.asarray(self._list[i]) for i in m]))
                for m in self.members
            )  # on the host: a backend stack of thousands is a program to compile
            if any(scimba.is_tracing(g) for g in groups):
                return groups
            self._memo = (key, self._list, groups)
        return self._memo[2]

    def take(self, indices: Sequence[int]) -> Any:
        """``stack([self[i] for i in indices])``, one gather from the stacks."""
        indices = [int(i) for i in indices]
        groups = {self._slot[i][0] for i in indices}
        if len(groups) != 1:
            return scimba.xp.stack([self[i] for i in indices])
        g = groups.pop()
        stack = self.stacks()[g]
        slots = [self._slot[i][1] for i in indices]
        if slots == list(range(len(self.members[g]))):
            return stack
        return stack[np.asarray(slots)]


scimba.tree_util.register_pytree_node(
    StackedArrays,
    lambda s: (s.stacks(), s.members),
    lambda members, stacked: StackedArrays(None, members, tuple(stacked)),
)


def _nonzero_pattern(weights: Sequence[Any], n_weighted: Sequence[int]) -> Any:
    """Per patch, ``(m_p, k_p)`` int8: which entries of the weighted block are real."""
    tables = []
    for w, m in zip(weights, n_weighted):
        if scimba.is_tracing(w):
            return None
        nonzero = np.asarray(w) != 0.0
        nonzero[m:] = False
        tables.append(_table(nonzero, np.int8))
    return tuple(tables)


class ExtractionOperator(ScimbaPytree):
    """The sparse map ``g -> (c_1, ..., c_P)`` from global DOFs to patch coefficients.

    Storage per patch: a gather ``index (n_p,)`` with optional int8 ``signs``
    (``+-1``, or 0 on a weighted row), and an ELL block of weighted rows:
    ``rows (m_p,)`` local rows, ``cols (m_p, k_p)`` global DOFs and
    ``weights (m_p, k_p)``, padded with column 0 and weight 0. The integer
    tables are topology (``aux_data``, value-equal); the weights are floats,
    hence pytree children: two geometries of one topology share a compiled
    program, and a geometry can be differentiated through ``E``.

    Every global DOF has a master: a local coefficient (flat index in the
    patches' concatenation) whose row of ``E`` is ``+-1`` times that DOF
    alone, so ``R c = sign * c[masters]`` is a left inverse (``R E = I``).
    An operator may have no determining set (``masters=None``: the scaling
    factors of an isoparametric HB mesh weight every row); it then has no
    left inverse by gather.

    Such an operator gets a left inverse by small dense solves instead
    (:meth:`with_left_inverse`): ``g_j = sum_k w_jk c[l_jk]`` on a set of
    rows of ``E`` that determines the DOFs of each connected block (a vertex
    of the frame), held as ``inverse_cols`` / ``inverse_weights``.

    ``kron(n_b)`` makes the same operator act on the leading axis of a
    ``(n_section, n_b)`` product numbering (global ``g_a n_b + g_b``, local
    ``l_a n_b + l_b``): section x Fourier modes, section x 1D factor.
    ``kron(factor)``, ``factor`` a one-patch operator ``F``, is ``E_p x F``
    on that numbering (global ``g_a N_F + g_b``, local ``l_a n_F + l_b``):
    a 1D factor glued by its own extraction (a periodic spline). Neither
    builds a product table; :meth:`expanded` does, for the setup paths that
    read rows.

    Args:
        index: One ``(n_p,)`` integer gather per patch.
        n_global: Number of global DOFs (of the section, before ``kron``).
        masters: ``(n_global,)`` flat index of each global DOF's master in the
            concatenation of the patches' coefficients, or ``None`` (no
            determining set).
        signs: ``None`` (every gather row reads ``+g``), or one ``(n_p,)``
            array of ``+1``, ``-1`` or ``0`` per patch.
        rows: ``None`` (no weighted row), or one ``(m_p,)`` array per patch.
        cols: One ``(m_p, k_p)`` array per patch, with ``rows``.
        weights: One ``(m_p, k_p)`` float array per patch, with ``rows``.
        master_signs: ``(n_global,)`` sign of each master's row; ``None``
            reads them from ``signs``.
        n_b: The identity factor of :meth:`kron` (1: none).
        n_weighted: The number of real (unpadded) weighted rows per patch;
            ``None`` reads the length of ``rows``.
        pattern: Per patch, ``(m_p, k_p)`` int8, the real (nonzero) entries
            of the weighted block: topology, read without the weights (a
            level traced inside a solve); ``None`` reads it off concrete
            ``weights``.
        inverse_cols: ``(n_global, k)`` flat local rows of the left inverse
            of an operator without masters (:meth:`with_left_inverse`).
        inverse_weights: ``(n_global, k)`` its weights, with ``inverse_cols``.
        factor: ``None``, or a one-patch operator with masters acting on the
            trailing axis of the product numbering (:meth:`kron`).
        inverse_plan: ``(columns, rows)``, ``(n_blocks, s)`` each, padded with
            -1: the global DOFs of each block of the left inverse and the
            flat local rows that determine them (:meth:`with_left_inverse`),
            so that :meth:`with_weights` recomputes it from traced weights.

    Raises:
        ValueError: If the tables disagree in number or shape, or the factor
            is not a one-patch operator with masters.
    """

    def __init__(
        self,
        index: Sequence[Any],
        n_global: int,
        masters: Any,
        signs: Sequence[Any] | None = None,
        rows: Sequence[Any] | None = None,
        cols: Sequence[Any] | None = None,
        weights: Sequence[Any] | None = None,
        master_signs: Any = None,
        n_b: int = 1,
        n_weighted: Sequence[int] | None = None,
        pattern: Sequence[Any] | None = None,
        inverse_cols: Any = None,
        inverse_weights: Any = None,
        factor: ExtractionOperator | None = None,
        inverse_plan: tuple | None = None,
    ):
        n_patches = len(index)
        self.index = tuple(_table(t, np.int64) for t in index)
        self.sizes = tuple(int(t.array.shape[0]) for t in self.index)
        self.n_global = int(n_global)
        self.n_b = int(n_b)
        self.masters = None if masters is None else _table(masters, np.int64)
        if self.masters is not None and self.masters.array.shape != (self.n_global,):
            raise ValueError(
                f"masters has shape {self.masters.array.shape}, expected "
                f"({self.n_global},): one master per global DOF."
            )
        self.signs = None if signs is None else tuple(_table(s, np.int8) for s in signs)
        if (rows is None) != (weights is None) or (rows is None) != (cols is None):
            raise ValueError("rows, cols and weights come together.")
        if rows is None:
            self.rows = None
            self.cols = None
            self.weights = None
            self.n_weighted = None
            self.pattern = None
        else:
            if not len(rows) == len(cols) == len(weights) == n_patches:
                raise ValueError("one weighted block per patch.")
            rows = [np.asarray(getattr(r, "array", r), dtype=np.int64) for r in rows]
            cols = [np.asarray(getattr(c, "array", c), dtype=np.int64) for c in cols]
            self.n_weighted = (
                tuple(int(r.shape[0]) for r in rows)
                if n_weighted is None
                else tuple(int(m) for m in n_weighted)
            )
            for p, (r, c) in enumerate(zip(rows, cols)):
                if c.ndim != 2 or c.shape[0] != r.shape[0]:
                    raise ValueError(f"patch {p}: cols must be (m_p, k_p).")
                # A weighted row's gather must read nothing (sign 0).
                real = r[: self.n_weighted[p]]
                if real.size and (
                    self.signs is None or np.any(self.signs[p].array[real] != 0)
                ):
                    raise ValueError(
                        f"patch {p}: a weighted row needs gather sign 0, else "
                        "its gather entry is added to its weighted terms."
                    )
            # Padded once to a common (m, k) (row 0, column 0, weight 0: adds
            # nothing), so that a group stacks its tables without building any
            # table inside a trace.
            m = max(1, max(r.shape[0] for r in rows))
            k = max(1, max(c.shape[1] for c in cols))
            padded_rows, padded_cols, padded_weights = [], [], []
            for r, c, w in zip(rows, cols, weights):
                r_pad = np.zeros(m, dtype=np.int64)
                r_pad[: r.shape[0]] = r
                c_pad = np.zeros((m, k), dtype=np.int64)
                c_pad[: c.shape[0], : c.shape[1]] = c
                padded_rows.append(_table(r_pad, np.int64))
                padded_cols.append(_table(c_pad, np.int64))
                if is_concrete(w):
                    # on the host: eager, the two concatenations compiled
                    # again for each patch shape
                    w = np.asarray(
                        scimba.to_numpy(w) if hasattr(w, "shape") else w, dtype=float
                    )
                    w = np.pad(w, ((0, m - w.shape[0]), (0, k - w.shape[1])))
                w = scimba.xp.asarray(w, dtype=float)
                if tuple(w.shape) != (m, k):
                    w = scimba.xp.concatenate(
                        [w, scimba.xp.zeros((w.shape[0], k - w.shape[1]))], axis=1
                    )
                    w = scimba.xp.concatenate(
                        [w, scimba.xp.zeros((m - w.shape[0], k))], axis=0
                    )
                padded_weights.append(w)
            self.rows = tuple(padded_rows)
            self.cols = tuple(padded_cols)
            # Floats: children (geometry), one array per patch.
            self.weights = StackedArrays(padded_weights)
            self.pattern = (
                tuple(_table(t, np.int8) for t in pattern)
                if pattern is not None
                else _nonzero_pattern(padded_weights, self.n_weighted)
            )
        if self.signs is not None and len(self.signs) != n_patches:
            raise ValueError("one sign table per patch.")
        if master_signs is None:
            if self.signs is None or self.masters is None:
                master_signs = None
            else:
                flat = np.concatenate([s.array for s in self.signs])
                master_signs = flat[self.masters.array]
        self.master_signs = (
            None if master_signs is None else _table(master_signs, np.int8)
        )
        if (inverse_cols is None) != (inverse_weights is None):
            raise ValueError("inverse_cols and inverse_weights come together.")
        self.inverse_cols = (
            None if inverse_cols is None else _table(inverse_cols, np.int64)
        )
        self.inverse_weights = (
            None
            if inverse_weights is None
            else scimba.xp.asarray(inverse_weights, dtype=float)
        )
        self.inverse_plan = (
            None
            if inverse_plan is None
            else tuple(_table(t, np.int64) for t in inverse_plan)
        )
        if factor is not None and (
            factor.n_patches != 1
            or factor.factor is not None
            or factor.n_b != 1
            or self.n_b != 1
            or factor.masters is None
        ):
            raise ValueError(
                "a factor is a one-patch operator with masters and no kron of "
                "its own, on an operator without an identity factor."
            )
        self.factor = factor

    # ── Constructors ────────────────────────────────────────────────────────

    @classmethod
    def from_block_table(cls, table: BlockDofTable) -> ExtractionOperator:
        """The (signed) permutation of a block DOF table.

        Args:
            table: A :class:`~...basis.dof_map.BlockDofTable`.

        Returns:
            The operator, with no weighted block.
        """
        return cls(
            index=[np.asarray(g) for g in table.patch_to_global],
            n_global=int(table.n_nodes_total),
            masters=np.asarray(table.owner),
            signs=None
            if table.patch_signs is None
            else [np.asarray(s) for s in table.patch_signs],
        )

    @classmethod
    def from_matrices(
        cls,
        matrices: Sequence[Any],
        masters: Any,
        tol: float = 0.0,
        n_global: int | None = None,
    ) -> ExtractionOperator:
        """Split ``E_p`` (dense or scipy, ``(n_p, N)``) into gathers and weighted rows.

        A row with one entry equal to ``+-1`` (within ``tol``) becomes a gather
        row; any other row goes to the weighted block (gather sign 0).

        Args:
            matrices: One ``(n_p, N)`` matrix per patch.
            masters: ``(N,)`` flat master index of each global DOF, or ``None``
                (no determining set: give ``n_global``).
            tol: Entries with ``|e| <= tol`` are dropped, ``|e -+ 1| <= tol``
                read as ``+-1``.
            n_global: The number of global DOFs, when ``masters`` is ``None``.

        Returns:
            The operator; a signed permutation when every row is a gather.

        Raises:
            ValueError: If a master row is not a gather of its own DOF.
        """
        import scipy.sparse as sp

        if masters is not None:
            n_global = int(np.asarray(masters).shape[0])
        index, signs, rows, cols, weights = [], [], [], [], []
        any_weighted = False
        for matrix in matrices:
            m = sp.csr_matrix(matrix)
            m.data[np.abs(m.data) <= tol] = 0.0
            m.eliminate_zeros()
            counts = np.diff(m.indptr)
            first = np.where(
                counts > 0, m.indices[np.minimum(m.indptr[:-1], m.nnz - 1)], 0
            )
            lead = np.where(
                counts > 0, m.data[np.minimum(m.indptr[:-1], m.nnz - 1)], 0.0
            )
            plain = (counts == 1) & (np.abs(np.abs(lead) - 1.0) <= tol)
            idx = np.where(plain, first, 0).astype(np.int64)
            sgn = np.where(plain, np.sign(lead), 0).astype(np.int8)
            weighted = np.where(~plain & (counts > 0))[0]
            k = int(counts[weighted].max()) if weighted.size else 1
            c = np.zeros((weighted.size, k), dtype=np.int64)
            w = np.zeros((weighted.size, k))
            for slot, r in enumerate(weighted):
                lo, hi = m.indptr[r], m.indptr[r + 1]
                c[slot, : hi - lo] = m.indices[lo:hi]
                w[slot, : hi - lo] = m.data[lo:hi]
            any_weighted |= bool(weighted.size)
            index.append(idx)
            signs.append(sgn)
            rows.append(weighted.astype(np.int64))
            cols.append(c)
            weights.append(w)
        flat_signs = np.concatenate(signs)
        flat_index = np.concatenate(index)
        if masters is not None and (
            np.any(flat_signs[np.asarray(masters)] == 0)
            or np.any(flat_index[np.asarray(masters)] != np.arange(n_global))
        ):
            raise ValueError(
                "a master's row of E is not a gather of its own global DOF: the "
                "left inverse c[masters] would be wrong."
            )
        unsigned = not any_weighted and bool(np.all(flat_signs == 1))
        return cls(
            index=index,
            n_global=n_global,
            masters=masters,
            signs=None if unsigned else signs,
            rows=rows if any_weighted else None,
            cols=cols if any_weighted else None,
            weights=weights if any_weighted else None,
        )

    def kron(self, other: int | ExtractionOperator) -> ExtractionOperator:
        """The operator on a ``(section, factor)`` product numbering.

        Args:
            other: An integer ``n_b`` (the identity on ``n_b`` coefficients:
                Fourier modes, a 1D space with no gluing of its own), or a
                one-patch operator ``F`` (``E_p x F``: a 1D space glued by
                its own extraction, e.g. periodic).

        Returns:
            The same tables acting on rows of ``n_b`` (or ``F``'s)
            coefficients; no product table is built.

        Raises:
            ValueError: If this operator already has a factor.
        """
        if self.factor is not None:
            raise ValueError("this operator is already a product with a factor.")
        factor = other if isinstance(other, ExtractionOperator) else None
        return self._replace(
            n_b=self.n_b if factor is not None else self.n_b * int(other), factor=factor
        )

    def _replace(self, **changes: Any) -> ExtractionOperator:
        """A copy of the operator with ``changes`` to its constructor arguments."""
        fields = {f: getattr(self, f) for f in _FIELDS}
        return type(self)(**{**fields, **changes})

    @property
    def is_product(self) -> bool:
        """Whether the operator acts on a product numbering (``kron``)."""
        return self.n_b != 1 or self.factor is not None

    @property
    def section(self) -> ExtractionOperator:
        """The operator of the section alone (``kron`` undone).

        Returns:
            ``self`` when it is not a product.
        """
        if not self.is_product:
            return self
        return self._replace(n_b=1, factor=None)

    def expanded(self) -> ExtractionOperator:
        """The product as an explicit operator (``n_b = 1``, no factor).

        Its rows are those of ``E_p x I`` or ``E_p x F``: setup code that
        reads rows (Dirichlet sites, the COO export, the solvers' cell
        tables) sees the product as any other weighted operator. Built in
        numpy, from concrete weights.

        Returns:
            ``self`` when it is not a product, else the explicit operator.
        """
        if not self.is_product:
            return self
        import scipy.sparse as sp

        if self.factor is not None:
            right = self.factor.patch_matrix(0)
            local_b = self.factor.sizes[0]
            masters_b = self.factor.masters.array
        else:
            right = sp.identity(self.n_b, format="csr")
            local_b = self.n_b
            masters_b = np.arange(self.n_b)
        matrices = [
            sp.kron(self.patch_matrix(p), right, format="csr")
            for p in range(self.n_patches)
        ]
        n_global = self.n_global * right.shape[1]
        if self.masters is None:
            masters = None
        else:
            masters = (
                self.masters.array[:, None] * local_b + masters_b[None, :]
            ).reshape(-1)
        return type(self).from_matrices(matrices, masters, n_global=n_global)

    def with_left_inverse(
        self, tol: float = 1e-10, max_block: int = 512
    ) -> ExtractionOperator:
        """The same operator with a left inverse by small solves (no masters needed).

        The global DOFs split into blocks that no row of ``E`` couples (the
        connected components of ``E^T E``: one vertex of a frame mesh). In
        each, the rows reading it determine it (``E`` has full column rank);
        a set of them as large as the block is picked by column-pivoted QR
        and the block's DOFs are their inverse applied to those rows' local
        coefficients. Computed once in numpy (decision Q5).

        Args:
            tol: Relative rank tolerance of a block.
            max_block: Largest block solved densely.

        Returns:
            ``self`` if it has masters, else a copy holding
            ``inverse_cols`` / ``inverse_weights``.

        Raises:
            ValueError: If a block is larger than ``max_block`` or its rows do
                not determine it (``E`` is not of full column rank).
        """
        import scipy.linalg
        from scipy.sparse.csgraph import connected_components

        if self.masters is not None or self.inverse_cols is not None:
            return self
        if self.n_b != 1:
            # The identity factor needs no inverse: the section's serves it.
            return self.section.with_left_inverse(tol, max_block).kron(self.n_b)
        matrix = self.matrix().tocsc()
        pattern = abs(matrix).astype(bool).astype(np.int8)
        n_blocks, label = connected_components(
            (pattern.T @ pattern).tocsr(), directed=False
        )
        order = np.argsort(label, kind="stable")
        bounds = np.searchsorted(label[order], np.arange(n_blocks + 1))
        csr = matrix.tocsr()
        picked, weights, plan = [], [], []
        for b in range(n_blocks):
            columns = order[bounds[b] : bounds[b + 1]]
            if columns.size > max_block:
                raise ValueError(
                    f"a block of {columns.size} global DOFs is coupled by the "
                    f"rows of E (above max_block={max_block}): no left inverse "
                    "by small solves."
                )
            rows = np.unique(matrix[:, columns].tocoo().row)
            dense = csr[rows][:, columns].toarray()
            _, r, piv = scipy.linalg.qr(dense.T, pivoting=True, mode="economic")
            diag = np.abs(np.diag(r))
            if diag.size < columns.size or diag[-1] <= tol * diag[0]:
                raise ValueError(
                    "the rows of E do not determine a block of global DOFs: E "
                    "is not of full column rank, so it has no left inverse."
                )
            chosen = np.sort(piv[: columns.size])
            plan.append((columns, rows[chosen]))
            inverse = np.linalg.inv(dense[chosen])
            inverse[np.abs(inverse) <= 1e-14 * np.abs(inverse).max()] = 0.0
            for i, column in enumerate(columns):
                keep = np.flatnonzero(inverse[i])
                picked.append((column, rows[chosen[keep]]))
                weights.append(inverse[i, keep])
        width = max(1, max(p.size for _, p in picked))
        cols = np.zeros((self.n_global, width), dtype=np.int64)
        values = np.zeros((self.n_global, width))
        for (column, local), w in zip(picked, weights):
            cols[column, : local.size] = local
            values[column, : local.size] = w
        size = max(c.size for c, _ in plan)
        plan_cols = np.full((len(plan), size), -1, dtype=np.int64)
        plan_rows = np.full((len(plan), size), -1, dtype=np.int64)
        for b, (columns, chosen) in enumerate(plan):
            plan_cols[b, : columns.size] = columns
            plan_rows[b, : chosen.size] = chosen
        return self._replace(
            masters=None,
            inverse_cols=cols,
            inverse_weights=values,
            inverse_plan=(plan_cols, plan_rows),
        )

    def entry_positions(self, flat_rows: Any, cols: Any) -> np.ndarray:
        """Where the entries ``E[flat_rows, cols]`` of the section are stored.

        Topology only. Position ``i`` reads the vector of
        :meth:`entry_values`: the gather signs first (one per local row of
        the patches end to end), then the weighted blocks flattened patch by
        patch; ``-1`` marks an entry that is zero.

        Args:
            flat_rows: Flat local rows (patches end to end), any shape.
            cols: Global columns, same shape.

        Returns:
            Integer positions, same shape.
        """
        flat_rows = np.asarray(flat_rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(self.sizes)])
        n_rows = int(offsets[-1])
        out = np.full(flat_rows.shape, -1, dtype=np.int64)
        m = 1 if self.rows is None else self.rows[0].array.shape[0]
        k = 1 if self.rows is None else self.cols[0].array.shape[1]
        for index in np.ndindex(flat_rows.shape):
            row, col = int(flat_rows[index]), int(cols[index])
            if row < 0 or col < 0:
                continue
            patch = int(np.searchsorted(offsets, row, side="right") - 1)
            local = row - int(offsets[patch])
            sign = 1 if self.signs is None else int(self.signs[patch].array[local])
            if sign != 0:
                if int(self.index[patch].array[local]) == col:
                    out[index] = row
                continue
            slot = np.flatnonzero(
                self.rows[patch].array[: self.n_weighted[patch]] == local
            )
            if slot.size == 0:
                continue
            hit = np.flatnonzero(self.cols[patch].array[slot[0]] == col)
            hit = [h for h in hit if self.pattern[patch].array[slot[0], h]]
            if hit:
                out[index] = n_rows + (patch * m + int(slot[0])) * k + int(hit[0])
        return out

    def entry_values(self, weights: Sequence[Any] | None = None) -> Any:
        """The stored entries of the section, the vector :meth:`entry_positions` reads.

        Args:
            weights: The weighted blocks (``self.weights`` by default).

        Returns:
            The gather signs then the weighted blocks, flat.
        """
        signs = (
            np.ones(sum(self.sizes))
            if self.signs is None
            else np.concatenate([t.array for t in self.signs]).astype(float)
        )
        parts = [scimba.xp.asarray(signs)]
        if self.rows is not None:
            weights = self.weights if weights is None else weights
            parts += [scimba.xp.reshape(w, (-1,)) for w in weights]
        return scimba.xp.concatenate(parts)

    def with_weights(self, weights: Sequence[Any]) -> ExtractionOperator:
        """The same topology with other weights (traced or not), left inverse redone.

        For a geometry differentiated or batched through ``E``: the pattern,
        the masters and the left inverse's plan stay those of ``self`` (a
        reference geometry of the same topology); the weights and, without
        masters, the left inverse's weights are values (the inverse of each
        block of determining rows, ``with_left_inverse``, computed in the
        trace). The left inverse then reads the whole block of each global
        DOF (its small entries are kept), so ``E.with_weights(E.weights)``
        is the form two geometries share a treedef with.

        Args:
            weights: One ``(m, k)`` block per patch, as ``self.weights``.

        Returns:
            The operator.

        Raises:
            ValueError: If ``self`` has no weighted block, or no left inverse
                plan while it needs one.
        """
        if self.rows is None:
            raise ValueError("a permutation extraction has no weights to replace.")
        weights = tuple(scimba.xp.asarray(w) for w in weights)
        inverse_cols = self.inverse_cols
        inverse_weights = self.inverse_weights
        if self.masters is None and self.inverse_cols is not None:
            if self.inverse_plan is None:
                raise ValueError(
                    "this left inverse has no plan: build it with "
                    "`with_left_inverse()` of this version."
                )
            columns, rows = (t.array for t in self.inverse_plan)
            positions = self.entry_positions(
                np.broadcast_to(rows[:, :, None], rows.shape + (columns.shape[1],)),
                np.broadcast_to(columns[:, None, :], rows.shape + (columns.shape[1],)),
            )
            values = self.entry_values(weights)
            padded = scimba.xp.concatenate([values, scimba.xp.zeros((1,))])
            dense = padded[scimba.xp.asarray(np.where(positions < 0, -1, positions))]
            # padding slots: identity, so that each block stays invertible
            pad = (columns < 0)[:, None, :] & (columns < 0)[:, :, None]
            eye = np.eye(columns.shape[1], dtype=bool)[None]
            dense = scimba.xp.where(scimba.xp.asarray(pad & eye), 1.0, dense)
            inverse = scimba.xp.linalg.inv(dense)  # (B, s, s): g = inv . c
            real = columns >= 0
            take_b, take_i = np.nonzero(real)
            cols = np.zeros((self.n_global, columns.shape[1]), dtype=np.int64)
            cols[columns[real]] = np.where(rows < 0, 0, rows)[take_b]
            inverse_cols = cols
            inverse_weights = scimba.at(
                scimba.xp.zeros((self.n_global, columns.shape[1]))
            )[columns[real]].set(
                inverse[take_b, take_i] * scimba.xp.asarray(rows[take_b] >= 0)
            )
        return self._replace(
            weights=weights, inverse_cols=inverse_cols, inverse_weights=inverse_weights
        )

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def n_patches(self) -> int:
        """Number of patches."""
        return len(self.index)

    @property
    def is_permutation(self) -> bool:
        """Whether every row is a single ``+-1`` entry (no weighted block)."""
        return self.rows is None

    @property
    def has_left_inverse(self) -> bool:
        """Whether :meth:`left_inverse` applies (masters, or the solved table)."""
        return self.masters is not None or self.inverse_cols is not None

    @property
    def width_global(self) -> int:
        """Global coefficients of the product's second factor (1: none)."""
        return self.n_b if self.factor is None else self.factor.n_global

    @property
    def width_local(self) -> int:
        """Local coefficients of the product's second factor (1: none)."""
        return self.n_b if self.factor is None else self.factor.sizes[0]

    @property
    def n_dofs(self) -> int:
        """Global DOFs, ``kron`` factor included."""
        return self.n_global * self.width_global

    def patch_size(self, patch: int) -> int:
        """Coefficients of one patch, ``kron`` factor included.

        Args:
            patch: The patch.

        Returns:
            ``n_p * n_b`` (``n_p * n_F`` with a factor).
        """
        return self.sizes[patch] * self.width_local

    # ── Application (traced) ────────────────────────────────────────────────

    def _rows_view(self, values: Any) -> Any:
        """``(N n_b, D) -> (N, n_b D)``: one row per section DOF."""
        if not self.is_product:
            return values
        return scimba.xp.reshape(values, (self.n_global, -1))

    def _factor_axis(self, blocks: Any, width: int, transpose: bool = False) -> Any:
        """``F`` on the second axis, ``(..., N_F, D) -> (..., n_F, D)``, or ``F^T``."""
        n_in, n_out = self.factor.n_global, self.factor.sizes[0]
        if transpose:
            n_in, n_out = n_out, n_in
        lead = blocks.shape[:-2]
        moved = scimba.xp.moveaxis(scimba.xp.reshape(blocks, (-1, n_in, width)), 1, 0)
        moved = scimba.xp.reshape(moved, (n_in, -1))
        out = (
            self.factor.transpose_apply([moved])
            if transpose
            else self.factor.patch(moved, 0)
        )
        out = scimba.xp.moveaxis(scimba.xp.reshape(out, (n_out, -1, width)), 0, 1)
        return scimba.xp.reshape(out, (*lead, n_out, width))

    def _stacked(self, tables: tuple, patches: Sequence[int]) -> Any:
        """The device tables of ``patches``, stacked (shapes agree in a group)."""
        return _stacked_device(tuple(tables[p] for p in patches))

    def _signs_stacked(self, patches: Sequence[int]) -> Any:
        """``(len, n_p, 1)`` signs of ``patches``, or ``None`` (unsigned)."""
        if self.signs is None:
            return None
        return self._stacked(self.signs, patches)[..., None]

    def _weighted_stacked(self, patches: Sequence[int]) -> tuple:
        """``(rows, cols, weights)`` of ``patches``, stacked (padded once)."""
        return (
            self._stacked(self.rows, patches),
            self._stacked(self.cols, patches),
            self.weights.take(patches),
        )

    def gather(self, values: Any, patches: Sequence[int]) -> Any:
        """``E_p g`` for a group of patches of equal size, stacked.

        Args:
            values: The global coefficients, ``(N n_b, D)``.
            patches: The patches (equal ``n_p``).

        Returns:
            ``(len(patches), n_p n_b, D)``.
        """
        rows_view = self._rows_view(values)
        index_table = self._stacked(self.index, patches)
        blocks = rows_view[index_table]
        signs = self._signs_stacked(patches)
        if signs is not None:
            blocks = blocks * signs
        if self.rows is not None:
            rows, cols, weights = self._weighted_stacked(patches)
            n_members, n_p = index_table.shape
            width = blocks.shape[-1]
            # (len, m, k, n_b D) -> (len, m, n_b D)
            terms = scimba.xp.sum(
                rows_view[cols] * weights[..., None].astype(blocks.dtype), axis=-2
            )
            offsets = scimba.xp.arange(n_members)[:, None] * n_p
            flat = scimba.at(blocks.reshape(n_members * n_p, width))[
                (rows + offsets).reshape(-1)
            ].add(terms.reshape(-1, width))
            blocks = flat.reshape(n_members, n_p, width)
        if self.factor is not None:
            d = values.shape[-1]
            blocks = self._factor_axis(
                blocks.reshape(len(patches), -1, self.factor.n_global, d), d
            )
        if self.is_product:
            blocks = blocks.reshape(len(patches), -1, values.shape[-1])
        return blocks

    def _joined_groups(self, groups: Sequence[Sequence[int]]) -> tuple | None:
        """Tables of :meth:`gather_groups`: every patch of ``groups`` end to end."""
        if self.factor is not None or self.is_product or len(groups) < 2:
            return None
        order = [int(p) for g in groups for p in g]
        sizes = [int(self.index[p].array.size) for p in order]
        starts = tuple(int(s) for s in np.concatenate([[0], np.cumsum(sizes)[:-1]]))
        index = _joined_device(tuple(self.index[p] for p in order))
        signs = None
        if self.signs is not None:
            signs = _joined_device(tuple(self.signs[p] for p in order), column=True)
        weighted = None
        if self.rows is not None:
            weighted = (
                _joined_device(tuple(self.rows[p] for p in order), starts),
                self._stacked(self.cols, order),
                self.weights.take(order),
            )
        lengths, k = [], 0
        for g in groups:
            lengths.append(sum(sizes[k : k + len(g)]))
            k += len(g)
        return index, signs, weighted, np.cumsum([0] + lengths)

    def gather_groups(self, values: Any, groups: Sequence[Sequence[int]]) -> list:
        """``[gather(values, g) for g in groups]``, every group in one gather.

        One gather and one weighted scatter for the level, where each group
        was its own (a subgraph per group at every operator product of a
        solve, galerkin NOTES "One gather for every group").

        Args:
            values: The global coefficients, ``(N n_b, D)``.
            groups: Groups of patches (equal ``n_p`` within a group).

        Returns:
            Per group, ``(len(group), n_p n_b, D)``.
        """
        joined = self._joined_groups(groups)
        if joined is None:
            return [self.gather(values, g) for g in groups]
        index, signs, weighted, bounds = joined
        flat = values[index]
        if signs is not None:
            flat = flat * signs
        if weighted is not None:
            rows, cols, weights = weighted
            # in the values' precision (a float32 multigrid level)
            terms = scimba.xp.sum(
                values[cols] * weights[..., None].astype(flat.dtype), axis=-2
            )
            flat = scimba.at(flat)[rows].add(terms.reshape(-1, flat.shape[-1]))
        return [
            scimba.xp.reshape(flat[a:b], (len(g), -1, flat.shape[-1]))
            for g, a, b in zip(groups, bounds[:-1], bounds[1:])
        ]

    def scatter_add_groups(
        self, out: Any, parts: Sequence[Any], groups: Sequence[Sequence[int]]
    ) -> Any:
        """``out`` plus every group's parts, in one scatter-add (two if weighted).

        The transpose of :meth:`gather_groups`.

        Args:
            out: The global accumulator, ``(N n_b, D)``.
            parts: Per group, ``(len(group), n_p n_b, D)`` (or that size).
            groups: The groups, as given to :meth:`gather_groups`.

        Returns:
            ``out`` with every contribution added.
        """
        joined = self._joined_groups(groups)
        if joined is None:
            for g, part in zip(groups, parts):
                out = self.scatter_add(out, part, g)
            return out
        index, signs, weighted, _ = joined
        width = out.shape[-1]
        flat = scimba.xp.concatenate([scimba.xp.reshape(p, (-1, width)) for p in parts])
        signed = flat if signs is None else flat * signs
        out = scimba.at(out)[index].add(signed)
        if weighted is not None:
            rows, cols, weights = weighted
            picked = flat[rows].reshape(weights.shape[:2] + (1, width))
            out = scimba.at(out)[cols.reshape(-1)].add(
                (picked * weights[..., None].astype(picked.dtype)).reshape(-1, width)
            )
        return out

    def patch(self, values: Any, patch: int) -> Any:
        """``E_p g`` for one patch.

        Args:
            values: The global coefficients, ``(N n_b, D)``.
            patch: The patch.

        Returns:
            ``(n_p n_b, D)``.
        """
        if self.rows is not None or self.is_product:
            return self.gather(values, (patch,))[0]
        block = values[self.index[patch].device]
        if self.signs is not None:
            block = block * self.signs[patch].device[:, None]
        return block

    def scatter_add(self, out: Any, parts: Any, patches: Sequence[int]) -> Any:
        """``out + sum_p E_p^T parts_p`` for a group (the transpose of :meth:`gather`).

        Args:
            out: The global accumulator, ``(N n_b, D)``.
            parts: ``(len(patches), n_p n_b, D)``, or any shape of that size.
            patches: The patches, as given to :meth:`gather`.

        Returns:
            ``out`` with the patches' contributions added.
        """
        index_table = self._stacked(self.index, patches)
        n_members, n_p = index_table.shape
        acc = self._rows_view(out)
        width = acc.shape[-1]
        if self.factor is not None:
            d = out.shape[-1]
            parts = self._factor_axis(
                scimba.xp.reshape(parts, (n_members, n_p, self.factor.sizes[0], d)),
                d,
                transpose=True,
            )
        parts = scimba.xp.reshape(parts, (n_members, n_p, width))
        signs = self._signs_stacked(patches)
        weighted_parts = parts
        if signs is not None:
            parts = parts * signs
        acc = scimba.at(acc)[index_table.reshape(-1)].add(parts.reshape(-1, width))
        if self.rows is not None:
            rows, cols, weights = self._weighted_stacked(patches)
            offsets = scimba.xp.arange(n_members)[:, None] * n_p
            picked = weighted_parts.reshape(n_members * n_p, width)[
                (rows + offsets).reshape(-1)
            ].reshape(n_members, rows.shape[1], 1, width)
            acc = scimba.at(acc)[cols.reshape(-1)].add(
                (picked * weights[..., None].astype(picked.dtype)).reshape(-1, width)
            )
        if self.is_product:
            acc = scimba.xp.reshape(acc, out.shape)
        return acc

    def apply(self, values: Any) -> list:
        """``[E_1 g, ..., E_P g]``, one patch at a time.

        Args:
            values: ``(N n_b, D)``.

        Returns:
            One ``(n_p n_b, D)`` block per patch.
        """
        matrix = self._concrete_matrix(values)
        if matrix is not None:
            # concrete: one sparse product on the host; patch by patch every
            # patch size compiled about ten eager programs (56 in the first
            # solve of JET's wall mesh, to store the solution)
            out = matrix @ scimba.to_numpy(values).reshape(self.n_dofs, -1)
            offsets = np.concatenate([[0], np.cumsum(self.sizes)])
            return [
                scimba.xp.asarray(out[a:b].astype(scimba.to_numpy(values).dtype))
                for a, b in zip(offsets[:-1], offsets[1:])
            ]
        return [self.patch(values, p) for p in range(self.n_patches)]

    def _concrete_matrix(self, values: Any) -> Any:
        """:meth:`matrix`, cached, when it and ``values`` are concrete, else None."""
        if self.n_b != 1 or self.factor is not None or self.is_product:
            return None
        leaves = scimba.tree_util.tree_leaves((self, values))
        if any(scimba.is_tracing(leaf) for leaf in leaves):
            return None
        key = tuple(id(leaf) for leaf in scimba.tree_util.tree_leaves(self))
        cached = self.__dict__.get("_scimba_matrix")
        if cached is None or cached[0] != key:
            cached = (key, self.matrix())
            self.__dict__["_scimba_matrix"] = cached
        return cached[1]

    def transpose_apply(self, blocks: Sequence[Any], like: Any = None) -> Any:
        """``sum_p E_p^T c_p``.

        Args:
            blocks: One ``(n_p n_b, D)`` block per patch.
            like: An array of the global shape; zeros of ``(N n_b, D)`` by default.

        Returns:
            ``(N n_b, D)``.
        """
        width = blocks[0].reshape(self.patch_size(0), -1).shape[-1]
        out = (
            scimba.xp.zeros((self.n_dofs, width), dtype=blocks[0].dtype)
            if like is None
            else scimba.xp.zeros_like(like)
        )
        for p, block in enumerate(blocks):
            out = self.scatter_add(out, block[None], (p,))
        return out

    def left_inverse(self, concatenated: Any) -> Any:
        """``R c``: the global DOFs read off their masters (``R E = I``).

        Args:
            concatenated: The patches' coefficients end to end, ``(sum n_p n_b, D)``.

        Returns:
            ``(N n_b, D)``.

        Raises:
            NotImplementedError: If the operator has no determining set and no
                solved left inverse.
        """
        width = concatenated.shape[-1]
        if self.factor is None and is_concrete(concatenated, self.inverse_weights):
            # on the host: eagerly, the gathers below are a program each per size
            host = self._host_left_inverse(scimba.to_numpy(concatenated), width)
            if host is not None:
                return scimba.xp.asarray(host)
        rows = scimba.xp.reshape(concatenated, (-1, self.width_local * width))
        if self.masters is None:
            if self.inverse_cols is None:
                raise NotImplementedError(
                    "this extraction has no determining set (masters=None): "
                    "the global DOFs cannot be read back by a gather. "
                    "`with_left_inverse()` builds a left inverse by small "
                    "solves."
                )
            terms = rows[self.inverse_cols.device] * self.inverse_weights[..., None]
            owned = scimba.xp.sum(terms, axis=1)
        else:
            owned = rows[self.masters.device]
            if self.master_signs is not None:
                owned = owned * self.master_signs.device[:, None]
        if self.factor is not None:
            # R_a x R_F: the factor's masters read on the second axis.
            n_f = self.factor.sizes[0]
            owned = scimba.xp.reshape(owned, (self.n_global, n_f, width))
            owned = scimba.xp.reshape(scimba.xp.moveaxis(owned, 1, 0), (n_f, -1))
            owned = self.factor.left_inverse(owned)
            owned = scimba.xp.moveaxis(
                scimba.xp.reshape(owned, (self.factor.n_global, self.n_global, width)),
                0,
                1,
            )
        return scimba.xp.reshape(owned, (self.n_dofs, width))

    def _host_left_inverse(self, concatenated: np.ndarray, width: int) -> Any:
        """:meth:`left_inverse` in numpy (no factor); None without a reading."""
        rows = np.reshape(concatenated, (-1, self.width_local * width))
        if self.masters is None:
            if self.inverse_cols is None:
                return None
            weights = scimba.to_numpy(self.inverse_weights)
            owned = np.sum(rows[self.inverse_cols.array] * weights[..., None], axis=1)
        else:
            owned = rows[self.masters.array]
            if self.master_signs is not None:
                owned = owned * self.master_signs.array[:, None]
        return np.ascontiguousarray(np.reshape(owned, (self.n_dofs, width)))

    def row_table(self, patch: int) -> tuple:
        """Every row of ``E_p`` (section, no ``kron``) as ``k`` entries.

        Gather rows carry their sign in column 0 and zeros after it;
        weighted rows their entries. The column table is topology (numpy);
        the weights follow ``weights`` (traced when they are).

        Args:
            patch: The patch.

        Returns:
            ``(cols (n_p, k) numpy, weights (n_p, k))``.
        """
        table, base, rows = self.row_table_parts(patch)
        if self.rows is None:
            return table, scimba.xp.asarray(base)
        m = rows.shape[0]
        weights = scimba.at(scimba.xp.asarray(base))[rows].set(self.weights[patch][:m])
        return table, weights

    def row_table_parts(self, patch: int) -> tuple:
        """The topology of :meth:`row_table`, all numpy.

        Args:
            patch: The patch.

        Returns:
            ``(cols (n_p, k), base (n_p, k), rows (m,))``: the column table,
            the gather rows' signs (zeros on the weighted rows) and the
            weighted rows, whose ``k`` weights are the first ``m`` rows of
            ``weights[patch]``.
        """
        n_p = self.sizes[patch]
        index = self.index[patch].array
        sign = (
            np.ones(n_p)
            if self.signs is None
            else self.signs[patch].array.astype(float)
        )
        if self.rows is None:
            return index[:, None], sign[:, None], np.zeros(0, dtype=np.int64)
        m = self.n_weighted[patch]
        rows = self.rows[patch].array[:m]
        cols = self.cols[patch].array[:m]
        width = int(cols.shape[1])
        table = np.zeros((n_p, width), dtype=np.int64)
        table[:, 0] = index
        table[rows] = cols
        base = np.zeros((n_p, width))
        base[:, 0] = sign
        base[rows] = 0.0
        return table, base, rows

    def single_entry_rows(self, patch: int) -> tuple:
        """The weighted rows of ``E_p`` that read one global DOF: ``w g_j``.

        Args:
            patch: The patch.

        Returns:
            ``(local rows, slots, positions)`` numpy: the row, its slot in the
            weighted block and the position of its entry there.
        """
        empty = np.zeros(0, dtype=np.int64)
        if self.rows is None or self.pattern is None:
            return empty, empty, empty
        m = self.n_weighted[patch]
        nonzero = self.pattern[patch].array[:m].astype(bool)
        slots = np.flatnonzero(nonzero.sum(axis=1) == 1)
        positions = np.argmax(nonzero[slots], axis=1)
        return self.rows[patch].array[slots], slots, positions

    def patch_pattern(self, patch: int) -> Any:
        """The nonzero pattern of ``E_p`` (section), read without the weights.

        Topology only: valid on a level whose weights are traced.

        Args:
            patch: The patch.

        Returns:
            ``(n_p, N)`` scipy CSR of ones.

        Raises:
            ValueError: If the weighted block carries no pattern (built from
                traced weights without one).
        """
        import scipy.sparse as sp

        n_p = self.sizes[patch]
        index = self.index[patch].array
        live = (
            np.ones(n_p, dtype=bool)
            if self.signs is None
            else (self.signs[patch].array != 0)
        )
        r, c = [np.flatnonzero(live)], [index[live]]
        if self.rows is not None:
            if self.pattern is None:
                raise ValueError(
                    "this extraction was built from traced weights without a "
                    "`pattern`: its nonzero pattern is not known."
                )
            m = self.n_weighted[patch]
            nonzero = self.pattern[patch].array[:m].astype(bool)
            slot, position = np.nonzero(nonzero)
            r.append(self.rows[patch].array[:m][slot])
            c.append(self.cols[patch].array[:m][slot, position])
        r, c = np.concatenate(r), np.concatenate(c)
        m = sp.coo_matrix(
            (np.ones(r.size, dtype=np.int8), (r, c)), shape=(n_p, self.n_global)
        ).tocsr()
        m.data[:] = 1
        return m

    # ── numpy views (setup, tests, sparse export) ───────────────────────────

    def patch_matrix(self, patch: int) -> Any:
        """``E_p`` of the section (no ``kron``), as a scipy CSR matrix.

        Args:
            patch: The patch.

        Returns:
            ``(n_p, N)`` sparse matrix.
        """
        import scipy.sparse as sp

        n_p = self.sizes[patch]
        index = self.index[patch].array
        sign = (
            np.ones(n_p)
            if self.signs is None
            else self.signs[patch].array.astype(float)
        )
        r = [np.arange(n_p)]
        c = [index]
        v = [sign]
        if self.rows is not None:
            rows, cols = self.rows[patch].array, self.cols[patch].array
            w = np.asarray(self.weights[patch])
            r.append(np.repeat(rows, cols.shape[1]))
            c.append(cols.reshape(-1))
            v.append(w.reshape(-1))
        m = sp.coo_matrix(
            (np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
            shape=(n_p, self.n_global),
        ).tocsr()
        m.eliminate_zeros()
        return m

    def matrix(self) -> Any:
        """``E`` of the section (patches stacked), as a scipy CSR matrix.

        Returns:
            ``(sum n_p, N)`` sparse matrix.
        """
        import scipy.sparse as sp

        return sp.vstack([self.patch_matrix(p) for p in range(self.n_patches)]).tocsr()

    def block_table(self) -> BlockDofTable:
        """The :class:`BlockDofTable` of a signed permutation.

        Returns:
            The table (``n_shared`` recounted).

        Raises:
            ValueError: If the operator has weighted rows.
        """
        if not self.is_permutation or self.masters is None:
            raise ValueError(
                "this extraction has weighted rows (or no masters): it is not a "
                "block DOF table."
            )
        index = tuple(t.array for t in self.index)
        counts = np.bincount(np.concatenate(index), minlength=self.n_global)
        return BlockDofTable(
            patch_to_global=index,
            n_nodes_total=self.n_global,
            owner=self.masters.array,
            n_shared=int(np.sum(counts > 1)),
            patch_signs=None
            if self.signs is None
            else tuple(s.array for s in self.signs),
        )
