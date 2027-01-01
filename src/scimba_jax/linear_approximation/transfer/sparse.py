"""A coarse level given by a sparse prolongation, not by a coarse mesh.

For a fine mesh that no coarse mesh refines (the hexahedra Gmsh makes by
splitting tetrahedra), a coarse space can still be nested in the fine one:
P1 on the tetrahedra is contained in isoparametric Q1 on their split (an
affine function is in the span of the trilinear shape functions of any
trilinear map). The coarse level is then a matrix, ``P^T A P``, and the
transfer a sparse ``P`` acting the same on every component of a nodal space:

- :class:`SparseTransfer`: ``P`` as COO triplets on the nodes;
- :class:`MatrixLevel`: a ``Level`` holding an assembled operator (COO);
- :func:`galerkin_matrix_level`: ``P^T A P`` on the host (scipy);
- :func:`simplex_coarse_transfer`: ``P`` from the simplices of the split;
- :func:`simplex_galerkin_hierarchy`: the same coarse level as P1 element
  matrices projected cell by cell (:class:`SimplexGalerkinProjector`,
  :class:`SimplexLevel`), traceable, so a multigrid set up on each Newton
  Jacobian refreshes it.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.linear_approximation.transfer.hierarchy import Level
from scimba_jax.utils.host_graph import csr_to_ell, row_cost
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def canonical_csr(matrix: Any) -> Any:
    """``matrix`` as a CSR, duplicates summed, columns sorted in each row.

    A CSR knows whether it is canonical (a scan), so summing its duplicates is
    free when there are none; ``coo_matrix(csr).sum_duplicates()`` sorts every
    entry (2.3 s at 31M entries).

    Args:
        matrix: A ``scipy`` sparse matrix (or a dense array).

    Returns:
        The CSR; the caller's matrix is left as it is.
    """
    csr = scipy.sparse.csr_matrix(matrix)
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    return csr


def symmetric_part(matrix: Any) -> tuple:
    """``(A + A^T) / 2``, exactly symmetric, and the skew of ``A``.

    For a preconditioner built on a nearly symmetric operator (the Krylov method
    keeps ``A``): the symmetric smoothers' paths (local residuals, Cholesky
    blocks) then apply. ``(a_ij + a_ji) / 2`` is the same float both ways.

    Args:
        matrix: A square ``scipy`` sparse matrix.

    Returns:
        ``(symmetric, skew)``: the CSR, and ``max |A - A^T| / max |A|``.
    """
    csr = canonical_csr(matrix)
    transposed = csr.T.tocsr()
    scale = float(np.abs(csr.data).max()) if csr.nnz else 1.0
    # two temporaries of the matrix's size at a time (S at 306k unknowns is
    # 0.93 GB per copy): no abs() copy, the half taken in place
    gap = csr - transposed
    skew = float(np.abs(gap.data).max()) / scale if gap.nnz else 0.0
    del gap
    total = csr + transposed
    del transposed
    total.data *= 0.5
    return canonical_csr(total), skew


class CooMatvec(ScimbaPytree):
    """``v -> A v`` from COO triplets (duplicates summed), and the triplets.

    Args:
        values: ``(nnz,)`` entries.
        rows: ``(nnz,)`` row indices.
        cols: ``(nnz,)`` column indices.
        n_dofs: The size of ``A``.
        rows_sorted: The rows are sorted (a sorted segment sum).
    """

    def __init__(
        self, values: Any, rows: Any, cols: Any, n_dofs: int, rows_sorted: bool = False
    ):
        self.values = values
        self.rows = rows
        self.cols = cols
        self.n_dofs = int(n_dofs)
        # sorted rows (a canonical COO): a sorted segment sum, measured 1.4x
        # faster on the CPU (transfer NOTES)
        self.rows_sorted = bool(rows_sorted)

    def __call__(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``A v``, in the shape of ``v``."""
        flat = v.reshape(-1)
        out = scimba.ops.segment_sum(
            self.values * flat[self.cols],
            self.rows,
            num_segments=self.n_dofs,
            indices_are_sorted=self.rows_sorted,
        )
        return out.reshape(v.shape)

    def coo(self) -> tuple:
        """``(values, rows, cols)``.

        Returns:
            The triplets.
        """
        return self.values, self.rows, self.cols


class RowMatvec(ScimbaPytree):
    """``v -> A v``: each row's first ``width`` entries padded, the rest scattered.

    The padded part is one gather and one sum per row; the entries of the rows
    longer than ``width`` are a scatter-add. ``width`` is :func:`row_cost`'s
    (``n width + OVERFLOW_COST * spilled`` smallest). A COO product scatters
    every entry: 3.7 ns per entry on the CPU, 6 times this layout at 250
    entries per row (transfer NOTES, "Row-padded products"). Every index table
    is an array child (not ``aux_data``): no constant of the size of the
    matrix in a compiled program, one program for all values of one pattern.

    A padded slot repeats a column of its row with a zero value, so the
    triplets (:meth:`coo`) have the matrix's pattern, some entries repeated.

    Args:
        values: ``(n_rows, width)`` entries, zero padded.
        cols: ``(n_rows, width)`` column indices.
        tail_values: ``(n_tail,)`` the entries beyond ``width``.
        tail_rows: ``(n_tail,)`` their rows.
        tail_cols: ``(n_tail,)`` their columns.
    """

    def __init__(
        self,
        values: Any,
        cols: Any,
        tail_values: Any,
        tail_rows: Any,
        tail_cols: Any,
    ):
        self.values = values
        self.cols = cols
        self.tail_values = tail_values
        self.tail_rows = tail_rows
        self.tail_cols = tail_cols
        self.n_dofs = int(values.shape[0])

    @classmethod
    def from_matrix(cls, matrix: Any) -> "RowMatvec":
        """The layout of a square ``scipy`` matrix.

        Args:
            matrix: The sparse matrix (duplicates summed here).

        Returns:
            The product.
        """
        csr = canonical_csr(matrix)
        n = int(csr.shape[0])
        lengths = np.diff(csr.indptr)
        width, _ = row_cost(lengths)
        rows = np.repeat(np.arange(n), lengths)
        slot = np.arange(csr.nnz) - np.repeat(csr.indptr[:-1], lengths)
        head = slot < width
        # the padding reads a column of its own row (the last), an empty row
        # its diagonal: zero values, the pattern unchanged
        last = csr.indices[np.maximum(csr.indptr[1:] - 1, 0)] if csr.nnz else 0
        pad = np.where(lengths > 0, last, np.arange(n)).astype(np.int32)
        cols = np.repeat(pad[:, None], width, axis=1)
        values = np.zeros((n, width), dtype=csr.dtype)
        cols[rows[head], slot[head]] = csr.indices[head]
        values[rows[head], slot[head]] = csr.data[head]
        tail = ~head
        put = scimba.device_put
        return cls(
            put(values),
            put(cols),
            put(csr.data[tail]),
            put(rows[tail].astype(np.int32)),
            put(csr.indices[tail].astype(np.int32)),
        )

    def __call__(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``A v``, in the shape of ``v``."""
        flat = v.reshape(-1)
        out = scimba.xp.sum(self.values * flat[self.cols], axis=1)
        if self.tail_rows.shape[0]:
            terms = self.tail_values * flat[self.tail_cols]
            out = scimba.at(out)[self.tail_rows].add(terms)
        return out.reshape(v.shape)

    def coo(self) -> tuple:
        """``(values, rows, cols)``, the padded slots as zeros on their row's pattern.

        Returns:
            The triplets (some ``(row, col)`` repeated: sum them).
        """
        xp = scimba.xp
        n, width = self.values.shape
        rows = xp.broadcast_to(xp.arange(n, dtype=self.cols.dtype)[:, None], (n, width))
        return (
            xp.concatenate([self.values.reshape(-1), self.tail_values]),
            xp.concatenate([rows.reshape(-1), self.tail_rows]),
            xp.concatenate([self.cols.reshape(-1), self.tail_cols]),
        )


class EllMatvec(ScimbaPytree):
    """``v -> A v`` from rows padded to one length (ELLPACK): a gather, no scatter.

    Row ``i`` holds its entries in ``values[i]`` against ``v[cols[i]]``,
    padded with zeros (column 0). The product is one gather and one sum per
    row; the scatter of a COO product (a segment sum) is what costs on the
    CPU. For matrices whose rows have about the same length (a spline or
    Lagrange operator: :data:`ELL_MAX_FILL`).

    Args:
        values: ``(n_dofs, width)`` entries, zero padded.
        cols: ``(n_dofs, width)`` column indices.
    """

    def __init__(self, values: Any, cols: Any):
        self.values = values
        self.cols = cols
        self.n_dofs = int(values.shape[0])

    def __call__(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``A v``, in the shape of ``v``."""
        flat = v.reshape(-1)
        return scimba.xp.sum(self.values * flat[self.cols], axis=1).reshape(v.shape)

    def coo(self) -> tuple:
        """``(values, rows, cols)`` (the padding as explicit zeros).

        Returns:
            The triplets.
        """
        rows = np.repeat(np.arange(self.n_dofs), self.cols.shape[1])
        return self.values.reshape(-1), scimba.xp.asarray(rows), self.cols.reshape(-1)


class HybridEllMatvec(ScimbaPytree):
    """``V -> A V`` on ``(n, k)`` arrays: ELLPACK rows cut at one width, the rest COO.

    A full ELL reads every padded slot: a prolongation between conforming
    containers has rows of 6 entries on average and 15 at the patch sides
    (2.4 times the entries read). Cut at the width most rows hold
    (``quantile``), the longer rows' remainder is a small scatter. Measured
    on the 96^2 O-grid's finest transfer, 528 557 entries: ``P`` 1.23 ms
    (COO scatter) -> 0.86 (full ELL) -> 0.46 (cut at 9, 2 456 left), ``P^T``
    1.75 -> 0.46 -> 0.33 (cut at 25).

    The index tables are numpy (aux_data: topology), the entries children.

    Args:
        csr: A scipy sparse matrix.
        quantile: The share of rows held whole by the ELL part.
    """

    def __init__(self, csr: Any, quantile: float = 0.9):
        csr = scipy.sparse.csr_matrix(csr)
        csr.sort_indices()
        lengths = np.diff(csr.indptr)
        width = max(int(np.ceil(np.quantile(lengths, quantile))), 1)
        rows = np.repeat(np.arange(csr.shape[0]), lengths)
        head = np.arange(csr.nnz) - np.repeat(csr.indptr[:-1], lengths) < width
        part = scipy.sparse.csr_matrix(
            (csr.data[head], (rows[head], csr.indices[head])), shape=csr.shape
        )
        cols, values = csr_to_ell(part)
        self.cols = cols.astype(np.int32)
        self.values = scimba.device_put(values)
        self.tail_rows = rows[~head].astype(np.int32)
        self.tail_cols = csr.indices[~head].astype(np.int32)
        self.tail_values = scimba.device_put(csr.data[~head])
        self.n_rows = int(csr.shape[0])

    def __call__(self, v: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``A v`` for ``v`` of shape ``(n_cols, k)``, in ``v``'s dtype."""
        xp = scimba.xp
        values = self.values.astype(v.dtype)
        out = xp.sum(values[..., None] * v[xp.asarray(self.cols)], axis=1)
        if self.tail_rows.size == 0:
            return out
        terms = (
            self.tail_values.astype(v.dtype)[:, None] * v[xp.asarray(self.tail_cols)]
        )
        return scimba.at(out)[xp.asarray(self.tail_rows)].add(terms)


#: The ELLPACK layout is taken when the padded size is at most this many times
#: the nonzeros.
ELL_MAX_FILL = 1.5


def _ell(csr: Any) -> EllMatvec | None:
    """The ELLPACK form of a CSR matrix, or ``None`` above :data:`ELL_MAX_FILL`."""
    lengths = np.diff(csr.indptr)
    width = int(lengths.max()) if lengths.size else 0
    if width == 0 or width * csr.shape[0] > ELL_MAX_FILL * max(csr.nnz, 1):
        return None
    cols, values = csr_to_ell(csr)
    return EllMatvec(
        scimba.device_put(values), scimba.device_put(cols.astype(np.int32))
    )


def _row_or_coo(csr: Any, layout: str) -> Any:
    """:class:`RowMatvec` or :class:`CooMatvec` of a canonical CSR."""
    if layout == "rows":
        return RowMatvec.from_matrix(csr)
    coo = csr.tocoo()  # sorted by row: one sorted segment sum
    return CooMatvec(
        scimba.device_put(coo.data),
        scimba.device_put(coo.row.astype(np.int32)),
        scimba.device_put(coo.col.astype(np.int32)),
        int(csr.shape[0]),
        rows_sorted=True,
    )


class MatrixLevel(Level):
    """A level whose operator is an assembled matrix: no space, no scheme needed.

    The coarsest level of a :class:`~.hierarchy.Hierarchy` built from a
    :class:`SparseTransfer` (factorised by the multigrid, never smoothed nor
    relinearised).

    Also the form a set-up level is kept in once its scheme is released
    (:func:`matrix_hierarchy`): the matrix then holds the scheme's rows on
    the DOFs it imposes strongly, and ``constrained`` names them (the cycle
    zeroes its corrections there, as on the scheme's level).

    Args:
        matrix: A scipy sparse ``(n_dofs, n_dofs)`` matrix.
        shape: The level's DOF shape (``(n_nodes, n_components)``).
        constrained: The flat DOFs the level imposes strongly, or ``None``.
        ell: Store it as :class:`EllMatvec` when its rows have about one
            length (the product of a cycle); ``layout`` otherwise.
        scheme: A scheme of the matrix's numbering whose structure a smoother
            reads (a Schwarz rule: cells, spaces, constrained DOFs). Its own
            operator is never used.
        layout: ``"rows"`` (:class:`RowMatvec`) or ``"coo"`` (:class:`CooMatvec`,
            for a caller that reads its triplets as arrays).

    Raises:
        ValueError: On an unknown ``layout``.
    """

    def __init__(
        self,
        matrix: Any,
        shape: tuple,
        constrained: Any = None,
        ell: bool = False,
        scheme: Any = None,
        layout: str = "rows",
    ):
        if layout not in ("rows", "coo"):
            raise ValueError(f"layout must be 'rows' or 'coo', got {layout!r}.")
        csr = canonical_csr(matrix)
        n_dofs = int(np.prod(shape))
        # no held DOF: None, as a scheme that constrains nothing (an empty tuple
        # would be read back as a float index)
        held = None if constrained is None else np.asarray(constrained, dtype=np.int64)
        self._held = None if held is None or held.size == 0 else held
        super().__init__(
            space=None,
            scheme=scheme,
            dofsl_lin=scimba.xp.zeros(tuple(shape)),
            shape=tuple(shape),
            n_dofs=n_dofs,
            blocks=(_ell(csr) if ell else None) or _row_or_coo(csr, layout),
        )

    @property
    def residual_fn(self) -> Any:
        """The linear residual ``u -> A u`` (the scheme is a structure only).

        Returns:
            The operator.
        """
        return self.blocks

    @property
    def matvec(self) -> Any:
        """The operator, from its triplets.

        Returns:
            ``v -> A v``.
        """
        return self.blocks

    def _constrained_array(self) -> np.ndarray | None:
        """The DOFs given at construction (a Galerkin coarse matrix: none)."""
        return getattr(self, "_held", None)

    def relinearised(self, dofsl_lin: Any, scheme: Any = None) -> "MatrixLevel":
        """Itself: an assembled matrix has no linearisation point.

        Args:
            dofsl_lin: Ignored.
            scheme: Ignored.

        Returns:
            This level.
        """
        return self

    def with_blocks(
        self, blocks: Any, dofsl_lin: Any, residual_lin: Any = None
    ) -> "MatrixLevel":
        """The same level holding ``blocks`` (an assembled matrix keeps its kind).

        Args:
            blocks: The matrix's new storage.
            dofsl_lin: Ignored.
            residual_lin: Ignored.

        Returns:
            A copy.
        """
        out = copy.copy(self)
        out.blocks = blocks
        return out


def matrix_hierarchy(hierarchy: Any, finest_only: bool = False) -> Any:
    """The same hierarchy with every level as a :class:`MatrixLevel`.

    For a cycle set up once and applied many times: its smoother states and
    coarse factors are built, and the levels' schemes (per-quadrature-point
    tables of a container, about 10x the matrix's nonzeros) are no longer
    read. The matrices are the levels' own operators read off their blocks
    (bit-identical products up to the summation order) and keep each level's
    constrained DOFs. Galerkin projectors are dropped (a refresh needs the
    schemes). A level without triplets is kept as it is.

    Args:
        hierarchy: A :class:`~.hierarchy.Hierarchy`.
        finest_only: Only the finest level (Galerkin coarse levels hold
            projected blocks and no tables; reading each one's triplets is one
            program per level shape).

    Returns:
        A new ``Hierarchy`` (the transfers shared).
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import Hierarchy

    levels = []
    last = len(hierarchy.levels) - 1
    for k, level in enumerate(hierarchy.levels):
        skip = isinstance(level, MatrixLevel) or (finest_only and k < last)
        matrix = None if skip else level.csr()
        levels.append(
            level
            if matrix is None
            else MatrixLevel(matrix, level.shape, level.constrained, ell=True)
        )
    return Hierarchy(levels, hierarchy.transfers)


class SparseTransfer(AbstractTransfer):
    """``P`` given by COO triplets on the nodes, the same on every component.

    ``(P u)[i] = sum_k values[k] u[cols[k]]`` over the ``k`` with
    ``rows[k] = i``, for each column of the ``(n_nodes, n_components)`` DOF
    array. The restriction of a residual is the exact ``P^T`` (derived).

    Args:
        rows: ``(nnz,)`` fine node indices.
        cols: ``(nnz,)`` coarse node indices.
        values: ``(nnz,)`` weights.
        coarse_shape: The coarse DOF shape ``(n_coarse_nodes, n_components)``.
        fine_shape: The fine DOF shape ``(n_fine_nodes, n_components)``.
    """

    def __init__(
        self,
        rows: Any,
        cols: Any,
        values: Any,
        coarse_shape: tuple,
        fine_shape: tuple,
    ):
        super().__init__(None, None)
        rows, cols = np.asarray(rows), np.asarray(cols)
        values = np.asarray(values, dtype=float)
        self.rows = scimba.device_put(rows.astype(np.int32))
        self.cols = scimba.device_put(cols.astype(np.int32))
        self.values = scimba.device_put(values)
        self.coarse_shape = tuple(int(n) for n in coarse_shape)
        self.fine_shape = tuple(int(n) for n in fine_shape)
        # sum of the weights read by each coarse node (restrict_primal)
        mass = np.bincount(cols, weights=values, minlength=self.coarse_shape[0])
        inverse = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > 0)
        self.inv_mass = scimba.device_put(inverse)

    def matrix(self) -> scipy.sparse.csr_matrix:
        """``P`` on the nodes, as a scipy matrix.

        Returns:
            ``(n_fine_nodes, n_coarse_nodes)``.
        """
        return scipy.sparse.csr_matrix(
            (np.asarray(self.values), (np.asarray(self.rows), np.asarray(self.cols))),
            shape=(self.fine_shape[0], self.coarse_shape[0]),
        )

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``P u``, component by component.

        Args:
            dofs_coarse: ``(n_coarse_nodes, n_components)``.

        Returns:
            ``(n_fine_nodes, n_components)``.
        """
        return scimba.ops.segment_sum(
            self.values[:, None] * dofs_coarse[self.cols],
            self.rows,
            num_segments=self.fine_shape[0],
        )

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The weighted average ``(P^T u) / (P^T 1)`` (exact on constants).

        Args:
            dofs_fine: ``(n_fine_nodes, n_components)``.

        Returns:
            ``(n_coarse_nodes, n_components)``.
        """
        summed = scimba.ops.segment_sum(
            self.values[:, None] * dofs_fine[self.rows],
            self.cols,
            num_segments=self.coarse_shape[0],
        )
        return summed * self.inv_mass[:, None]

    def coarse_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """Zeros of the coarse DOF shape.

        Args:
            dtype: Element type (float by default).

        Returns:
            The zeros.
        """
        return scimba.xp.zeros(self.coarse_shape, dtype=dtype or self.values.dtype)

    def fine_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """Zeros of the fine DOF shape.

        Args:
            dtype: Element type (float by default).

        Returns:
            The zeros.
        """
        return scimba.xp.zeros(self.fine_shape, dtype=dtype or self.values.dtype)


def galerkin_matrix_level(fine_level: Level, transfer: SparseTransfer) -> MatrixLevel:
    """The coarse level ``P^T A P``, assembled on the host.

    Args:
        fine_level: A level holding its blocks (COO triplets).
        transfer: The transfer to the fine level.

    Returns:
        The coarse :class:`MatrixLevel`.

    Raises:
        ValueError: If the fine level gives no triplets.
    """
    fine = fine_level.csr()
    if fine is None:
        raise ValueError(
            "galerkin_matrix_level needs the fine operator's triplets: a level "
            "with blocks (linearization='blocks')."
        )
    n_comp = int(transfer.fine_shape[1]) if len(transfer.fine_shape) > 1 else 1
    # DOF (node, component) at node * n_comp + component: P (x) I
    prolong = scipy.sparse.kron(
        transfer.matrix(), scipy.sparse.identity(n_comp), format="csr"
    )
    return MatrixLevel(prolong.T @ fine @ prolong, transfer.coarse_shape)


def simplex_coarse_transfer(
    variables: Any, simplices: np.ndarray, tol: float = 1e-8
) -> SparseTransfer:
    """``P`` from P1 on simplices to Q1 on their split into quads or hexahedra.

    Each fine cell lies in one simplex (Gmsh's split of a tetrahedron into
    four hexahedra: every hexahedron has one vertex and the centroid of its
    tetrahedron as corners); a fine node takes the barycentric coordinates of
    its position in its cell's simplex, so ``P`` interpolates the P1 function
    (exact for nodes on straight edges and faces; a node moved onto a curved
    boundary keeps clipped coordinates). The coarse nodes are the simplex
    vertices, read through the fine DOF map (a periodic map glues them too).

    Args:
        variables: The fine ``VariablesFE``: Q1, on a mesh (of any degree)
            whose nodes include the simplex vertices.
        simplices: ``(n_simplices, dim + 1, dim)`` vertex coordinates
            (``GmshMesh.simplices``).
        tol: Match distance of a vertex to a mesh node, times the mesh extent.

    Returns:
        The transfer; its coarse shape is ``(n_coarse_nodes, n_components)``.

    Raises:
        ValueError: If the space is not Q1, or a simplex
            vertex or a cell's simplex is not found.
    """
    from scipy.spatial import cKDTree

    mesh = variables.mesh
    dim = int(mesh.dim)
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import cell_corners

    # the corners carry the Q1 DOFs, whatever the mesh's degree (curved cells:
    # a corner moved off its simplex keeps clipped coordinates)
    cells = cell_corners(np.asarray(mesh.cells), int(mesh.order), dim)
    connectivity = np.asarray(variables._scimba_dof_map.build().connectivity)
    if connectivity.shape != cells.shape:
        raise ValueError("simplex_coarse_transfer needs a Q1 space (one DOF a node).")
    nodes = np.asarray(mesh.nodes, dtype=float)[:, :dim]
    simplices = np.asarray(simplices, dtype=float)
    scale = float(np.ptp(nodes, axis=0).max())
    tree = cKDTree(nodes)

    # Simplex vertices -> mesh nodes -> fine DOFs.
    gap, vertex_node = tree.query(simplices.reshape(-1, dim))
    if gap.max() > tol * scale:
        raise ValueError("a simplex vertex is not a node of the mesh.")
    node_dof = np.full(nodes.shape[0], -1, dtype=np.int64)
    node_dof[cells] = connectivity
    vertex_dof = node_dof[vertex_node].reshape(-1, dim + 1)

    # Parent simplex of each cell: among the simplices that have the cell's
    # simplex-vertex corner, the one holding the cell centre the deepest (the
    # split nodes may have been smoothed: no exact position to match).
    is_vertex = np.zeros(nodes.shape[0], dtype=bool)
    is_vertex[vertex_node] = True
    corner_is_vertex = is_vertex[cells]
    if (corner_is_vertex.sum(axis=1) != 1).any():
        raise ValueError("a cell does not have exactly one simplex vertex corner.")
    own_vertex = cells[np.arange(cells.shape[0]), corner_is_vertex.argmax(axis=1)]
    n_near = min(4 * (dim + 1) ** 2, simplices.shape[0])
    centre = nodes[cells].mean(axis=1)
    _, near = cKDTree(simplices.mean(axis=1)).query(centre, k=n_near)
    depth = _barycentric(simplices[near], centre[:, None, None])[..., 0, :].min(-1)
    simplex_nodes = vertex_node.reshape(-1, dim + 1)
    has_vertex = (simplex_nodes[near] == own_vertex[:, None, None]).any(-1)
    if not has_vertex.any(axis=1).all():
        raise ValueError("a cell's simplex is not among its nearest simplices.")
    parent = near[
        np.arange(cells.shape[0]),
        np.where(has_vertex, depth, -np.inf).argmax(axis=1),
    ]

    # Barycentric coordinates of each cell's corners in its simplex.
    weights = _barycentric(simplices[parent], nodes[cells])
    weights = np.clip(weights, 0.0, None)
    weights /= weights.sum(-1, keepdims=True)

    # One row per fine DOF (its first cell), columns the coarse DOFs.
    coarse_ids, coarse_of = np.unique(vertex_dof, return_inverse=True)
    coarse_of = coarse_of.reshape(vertex_dof.shape)
    n_fine = int(connectivity.max()) + 1
    first = np.full(n_fine, -1, dtype=np.int64)
    flat = connectivity.reshape(-1)
    order = np.arange(flat.shape[0])[::-1]  # the first write wins: written last
    first[flat[order]] = order
    cell, corner = np.divmod(first, 2**dim)
    rows = np.repeat(np.arange(n_fine), dim + 1)
    cols = coarse_of[parent[cell]].reshape(-1)
    values = weights[cell, corner].reshape(-1)
    keep = values > 1e-14
    n_comp = int(variables.dofsl.shape[-1])
    return SimplexTransfer(
        rows[keep],
        cols[keep],
        values[keep],
        (coarse_ids.shape[0], n_comp),
        (n_fine, n_comp),
        cell_parent=parent,
        cell_weights=weights,
        simplex_nodes=coarse_of,
        coarse_fine_dofs=coarse_ids,
    )


class SimplexTransfer(SparseTransfer):
    """A :class:`SparseTransfer` from P1 on simplices, with its local form.

    Besides the global ``P``, each fine cell keeps its parent simplex and the
    barycentric coordinates of its nodes there (``P`` restricted to the
    cell), which is what a Galerkin product needs cell by cell
    (:class:`SimplexGalerkinProjector`).

    Args:
        rows: As :class:`SparseTransfer`.
        cols: As :class:`SparseTransfer`.
        values: As :class:`SparseTransfer`.
        coarse_shape: As :class:`SparseTransfer`.
        fine_shape: As :class:`SparseTransfer`.
        cell_parent: ``(n_cells,)`` the simplex of each fine cell.
        cell_weights: ``(n_cells, n_local, dim + 1)`` the barycentric
            coordinates of each cell's local nodes in its simplex.
        simplex_nodes: ``(n_simplices, dim + 1)`` coarse node of each vertex.
        coarse_fine_dofs: ``(n_coarse_nodes,)`` the fine node each coarse
            node sits on.
    """

    def __init__(
        self,
        rows: Any,
        cols: Any,
        values: Any,
        coarse_shape: tuple,
        fine_shape: tuple,
        cell_parent: np.ndarray,
        cell_weights: np.ndarray,
        simplex_nodes: np.ndarray,
        coarse_fine_dofs: np.ndarray,
    ):
        super().__init__(rows, cols, values, coarse_shape, fine_shape)
        # topology read on the host: numpy (aux_data); weights: geometry (leaf)
        self.cell_parent = np.asarray(cell_parent, dtype=np.int64)
        self.cell_weights = scimba.device_put(np.asarray(cell_weights, dtype=float))
        self.simplex_nodes = np.asarray(simplex_nodes, dtype=np.int64)
        self.coarse_fine_dofs = np.asarray(coarse_fine_dofs, dtype=np.int64)


class SimplexGalerkinProjector(ScimbaPytree):
    """Fine element matrices to the P1 element matrices of their simplices.

    ``A_s = sum_{c in s} W_c^T A_c W_c``, ``W_c`` the barycentric coordinates
    of cell ``c``'s nodes in its simplex ``s``: the element form of
    ``P^T A P``, one ``einsum`` and one ``segment_sum`` (traceable, so a cycle
    rebuilt on every Newton Jacobian projects inside the solve).

    Args:
        transfer: The :class:`SimplexTransfer`.
    """

    def __init__(self, transfer: SimplexTransfer):
        self.cell_parent = transfer.cell_parent
        self.cell_weights = transfer.cell_weights
        self.n_simplices = int(transfer.simplex_nodes.shape[0])

    def __call__(self, fine_blocks: Any) -> scimba.xp.ndarray:
        """The coarse element matrices.

        Args:
            fine_blocks: ``(n_cells, n_local, n_comp, n_local, n_comp)`` (the
                element matrices of a one-space nodal scheme), or that array
                as ``((block,),)``.

        Returns:
            ``(n_simplices, dim + 1, n_comp, dim + 1, n_comp)``.
        """
        if isinstance(fine_blocks, (tuple, list)):
            fine_blocks = fine_blocks[0][0]
        weights = self.cell_weights.astype(fine_blocks.dtype)
        local = scimba.xp.einsum("cai,caxby,cbj->cixjy", weights, fine_blocks, weights)
        return scimba.ops.segment_sum(
            local, scimba.xp.asarray(self.cell_parent), num_segments=self.n_simplices
        )


class SimplexMatvec(ScimbaPytree):
    """``v -> A v`` from P1 element matrices, the held DOFs eliminated.

    Rows and columns of the held DOFs are replaced by the identity, as the fine
    level of a scheme with strong Dirichlet conditions has them.

    Args:
        blocks: ``(n_simplices, dim + 1, n_comp, dim + 1, n_comp)``.
        simplex_nodes: ``(n_simplices, dim + 1)`` node of each vertex.
        shape: The level's DOF shape ``(n_nodes, n_comp)``.
        held: Flat held DOFs (numpy), or ``None``.
    """

    def __init__(self, blocks: Any, simplex_nodes: np.ndarray, shape: tuple, held: Any):
        self.blocks = blocks
        self.simplex_nodes = simplex_nodes
        self.shape = tuple(shape)
        self.held = held

    def _free(self) -> np.ndarray:
        free = np.ones(int(np.prod(self.shape)), dtype=bool)
        if self.held is not None:
            free[self.held] = False
        return free

    def __call__(self, v_flat: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``A v``, flat in and out."""
        free = scimba.xp.asarray(self._free())
        v = (v_flat * free).reshape(self.shape)
        table = scimba.xp.asarray(self.simplex_nodes)
        local = scimba.xp.einsum("sixjy,sjy->six", self.blocks, v[table])
        out = scimba.ops.segment_sum(
            local.reshape(-1, self.shape[1]),
            table.reshape(-1),
            num_segments=self.shape[0],
        ).reshape(-1)
        return out * free + v_flat * (1.0 - free)

    def coo(self) -> tuple:
        """``(values, rows, cols)``, duplicates to be summed.

        Returns:
            The triplets (values traced, indices numpy).
        """
        n_comp = self.shape[1]
        n_simplices, n_vertices = self.simplex_nodes.shape
        dofs = (self.simplex_nodes[:, :, None] * n_comp + np.arange(n_comp)).reshape(
            n_simplices, -1
        )
        width = dofs.shape[1]
        rows = np.repeat(dofs, width, axis=1).reshape(-1)
        cols = np.tile(dofs, (1, width)).reshape(-1)
        values = self.blocks.reshape(-1)
        free = self._free()
        if self.held is None:
            return values, rows, cols
        keep = free[rows] & free[cols]
        diag = np.asarray(self.held, dtype=np.int64)
        values = scimba.xp.concatenate(
            [
                values * scimba.xp.asarray(keep, dtype=values.dtype),
                scimba.xp.ones(diag.shape[0], dtype=values.dtype),
            ]
        )
        return values, np.concatenate([rows, diag]), np.concatenate([cols, diag])


class SimplexLevel(Level):
    """The P1 level on the simplices a split mesh came from, as element matrices.

    Refreshed through :meth:`with_blocks` by its
    :class:`SimplexGalerkinProjector` (a cycle set up on each Newton Jacobian,
    ``per_solve``); solved by the multigrid's coarse factorisation, never
    smoothed.

    Args:
        blocks: The P1 element matrices (``SimplexGalerkinProjector``'s output).
        transfer: The :class:`SimplexTransfer` to the fine level.
        held: Flat coarse DOFs held to zero (on the fine level's Dirichlet
            sides), or ``None``.
    """

    simplex_nodes: Any = None
    held: Any = None

    def __init__(self, blocks: Any, transfer: SimplexTransfer, held: Any = None):
        shape = tuple(transfer.coarse_shape)
        super().__init__(
            space=None,
            scheme=None,
            dofsl_lin=scimba.xp.zeros(shape),
            shape=shape,
            n_dofs=int(np.prod(shape)),
            blocks=blocks,
        )
        self.simplex_nodes = transfer.simplex_nodes
        self.held = None if held is None or len(held) == 0 else np.asarray(held)
        self._transfer = transfer

    @property
    def matvec(self) -> SimplexMatvec:
        """The operator.

        Returns:
            A :class:`SimplexMatvec`.
        """
        return SimplexMatvec(self.blocks, self.simplex_nodes, self.shape, self.held)

    @property
    def residual_fn(self) -> SimplexMatvec:
        """The linear residual ``u -> A u``.

        Returns:
            A :class:`SimplexMatvec`.
        """
        return self.matvec

    def _constrained_array(self) -> np.ndarray | None:
        return self.held

    def relinearised(self, dofsl_lin: Any, scheme: Any = None) -> "SimplexLevel":
        """Itself: its blocks come from the level above (:meth:`with_blocks`).

        Args:
            dofsl_lin: Ignored.
            scheme: Ignored.

        Returns:
            This level.
        """
        return self

    def with_blocks(
        self, blocks: Any, dofsl_lin: Any, residual_lin: Any = None
    ) -> "SimplexLevel":
        """The same level with projected blocks.

        Args:
            blocks: The new element matrices.
            dofsl_lin: Ignored (a linear level).
            residual_lin: Ignored.

        Returns:
            A copy holding ``blocks``.
        """
        out = copy.copy(self)
        out.blocks = blocks
        return out


def simplex_galerkin_hierarchy(fine: Any, simplices: np.ndarray) -> Any:
    """P1 on the simplices a Q1 level was split from, under that level.

    The coarse operator is the Galerkin product of the Q1 level's element
    matrices (:class:`SimplexGalerkinProjector`), so a multigrid on this
    hierarchy can be set up again on each Jacobian (``per_solve``) inside a
    trace. A coarse node is held where its fine node is (Dirichlet sides).

    Args:
        fine: The Q1 level (``level_from_scheme``, element matrices
            ``(n_cells, 2**dim, n_comp, 2**dim, n_comp)``), or a hierarchy
            whose coarsest level is one (a Q1 level under Q2, Galerkin): the
            P1 level goes under it.
        simplices: ``(n_simplices, dim + 1, dim)`` vertex coordinates
            (``GmshMesh.simplices``).

    Returns:
        A ``Hierarchy`` with its projectors.
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import Hierarchy

    if isinstance(fine, Hierarchy):
        levels, transfers, projectors = fine.levels, fine.transfers, fine.projectors
    else:
        levels, transfers, projectors = [fine], [], []
    fine_level = levels[0]
    transfer = simplex_coarse_transfer(fine_level.space, simplices)
    projector = SimplexGalerkinProjector(transfer)
    held = None
    constrained = fine_level.constrained
    if constrained is not None:
        n_comp = transfer.coarse_shape[1]
        fine_held = np.zeros(int(np.prod(transfer.fine_shape)), dtype=bool)
        fine_held[np.asarray(constrained)] = True
        coarse_flat = (
            transfer.coarse_fine_dofs[:, None] * n_comp + np.arange(n_comp)
        ).reshape(-1)
        held = np.flatnonzero(fine_held[coarse_flat])
    coarse = SimplexLevel(projector(fine_level.blocks), transfer, held)
    return Hierarchy(
        [coarse, *levels], [transfer, *transfers], [projector, *projectors]
    )


def _barycentric(simplices: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of points ``(..., m, d)`` in ``(..., d+1, d)``."""
    origin = simplices[..., :1, :]
    edges = np.swapaxes(simplices[..., 1:, :] - origin, -1, -2)  # (..., dim, dim)
    local = points - origin  # (..., m, dim)
    tail = np.linalg.solve(edges[..., None, :, :], local[..., None])[..., 0]
    return np.concatenate([1.0 - tail.sum(-1, keepdims=True), tail], axis=-1)
