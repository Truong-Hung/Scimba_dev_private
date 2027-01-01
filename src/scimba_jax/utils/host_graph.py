"""Host-side (numpy / scipy) graph helpers shared by the set-up code.

Colourings, padded group tables, side pairing and point merging: structure
computed once on concrete arrays, outside any trace.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp


def greedy_from_csr(n: int, adjacency: Any) -> np.ndarray:
    """The first-fit colouring, in vertex order, of a symmetric CSR adjacency.

    Args:
        n: Number of vertices.
        adjacency: ``(n, n)`` scipy CSR pattern; self-loops and duplicates
            are ignored.

    Returns:
        ``(n,)`` int64 colours: two adjacent vertices never share one.
    """
    neighbours, starts = adjacency.indices, adjacency.indptr
    colours = np.full(n, -1, dtype=np.int64)
    for vertex in range(n):
        taken = colours[neighbours[starts[vertex] : starts[vertex + 1]]]
        taken = taken[taken >= 0]
        colour = 0
        if taken.size:
            used = np.zeros(taken.max() + 2, dtype=bool)
            used[taken] = True
            colour = int(np.argmin(used))
        colours[vertex] = colour
    return colours


def greedy_colours(n: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """A structurally-orthogonal colouring: same colour never coupled.

    Args:
        n: Number of vertices.
        rows: Edge sources.
        cols: Edge targets (the edges are symmetrised).

    Returns:
        ``(n,)`` colour indices.
    """
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    both_rows = np.concatenate([rows, cols])
    both_cols = np.concatenate([cols, rows])
    adjacency = sp.coo_matrix(
        (np.ones(both_rows.size, dtype=np.int8), (both_rows, both_cols)),
        shape=(n, n),
    ).tocsr()
    return greedy_from_csr(n, adjacency)


def pattern_colours(incidence: Any, coupling: Any = None) -> np.ndarray:
    """Colours of the columns of ``incidence`` coupled through ``coupling``.

    Two columns share a colour only if ``P^T C P`` (``P = incidence``,
    ``C = coupling``, the identity if None) has no entry between them.

    Args:
        incidence: ``(m, n)`` scipy pattern.
        coupling: ``(m, m)`` scipy pattern, or None.

    Returns:
        ``(n,)`` colours.
    """
    p = sp.csr_matrix(incidence, dtype=np.int32)
    p.data[:] = 1
    if coupling is None:
        graph = p.T @ p
    else:
        c = sp.csr_matrix(coupling, dtype=np.int32)
        c.data[:] = 1
        graph = p.T @ (c + c.T) @ p
    return greedy_from_csr(p.shape[1], sp.csr_matrix(graph))


def table_pattern(table: np.ndarray, n_cols: int) -> Any:
    """The ``(n_rows, n_cols)`` pattern of a ``-1``-padded index table.

    Args:
        table: ``(n_rows, k)`` column indices, ``-1`` for none.
        n_cols: Number of columns.

    Returns:
        A scipy COO pattern.
    """
    row, slot = np.nonzero(table >= 0)
    return sp.coo_matrix(
        (np.ones(row.size), (row, table[row, slot])), shape=(table.shape[0], n_cols)
    )


def padded_groups(owner: np.ndarray, columns: tuple, n: int, fill: tuple) -> tuple:
    """Group values by owner into ``(n, longest)`` tables, padded with ``fill``.

    Args:
        owner: Group of every value, in ``[0, n)``.
        columns: Value arrays, each as long as ``owner``.
        n: Number of groups.
        fill: Padding value of each table.

    Returns:
        One int64 table per column; values keep their input order in a row.
    """
    owner = np.asarray(owner)
    order = np.argsort(owner, kind="stable")
    count = np.bincount(owner, minlength=n)
    rank = np.arange(owner.size) - np.repeat(np.cumsum(count) - count, count)
    longest = max(1, int(count.max()) if count.size else 1)
    out = []
    for column, value in zip(columns, fill):
        table = np.full((n, longest), value, dtype=np.int64)
        table[owner[order], rank] = np.asarray(column)[order]
        out.append(table)
    return tuple(out)


def clique_pairs(a: np.ndarray, b: np.ndarray | None = None) -> tuple:
    """Every pair ``(a[k, i], b[k, j])`` of each row ``k``, flattened.

    Args:
        a: ``(m, p)`` indices.
        b: ``(m, q)`` indices, ``a`` if None.

    Returns:
        ``(rows, cols)``, each ``(m p q,)``.
    """
    b = a if b is None else b
    rows = np.repeat(a, b.shape[1], axis=1).reshape(-1)
    return rows, np.tile(b, (1, a.shape[1])).reshape(-1)


def pair_sides(keys: np.ndarray, message: str) -> tuple:
    """Sides with equal keys paired, in order of first appearance.

    Args:
        keys: ``(n_sides, c)`` non-negative integer keys (sorted node ids).
        message: Error text, formatted with the largest multiplicity.

    Returns:
        ``(single, first, second)``: the unpaired sides and both sides of
        every pair, the first being the one met first.

    Raises:
        ValueError: If a key is shared by more than two sides.
    """
    keys = np.asarray(keys)
    n_nodes = int(keys.max()) + 1
    if float(n_nodes) ** keys.shape[1] < 2.0**62:
        flat = keys[:, 0].astype(np.int64)
        for column in range(1, keys.shape[1]):
            flat = flat * n_nodes + keys[:, column]
        _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    else:
        _, inverse, counts = np.unique(
            keys, axis=0, return_inverse=True, return_counts=True
        )
    inverse = np.asarray(inverse).reshape(-1)
    if counts.max() > 2:
        raise ValueError(message.format(int(counts.max())))
    occurrence = np.argsort(inverse, kind="stable")
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    first = occurrence[start]
    groups = np.argsort(first)
    pair = groups[counts[groups] == 2]
    return first[groups[counts[groups] == 1]], first[pair], occurrence[start[pair] + 1]


def members_of(table: np.ndarray, n: int | None = None) -> list:
    """Per value ``v < n`` of an integer table, the rows holding it, in row order."""
    table = np.asarray(table)
    owner = np.repeat(np.arange(table.shape[0]), table.shape[1])
    flat = table.reshape(-1)
    n = int(flat.max()) + 1 if n is None else n
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(n + 1))
    return [owner[order[a:b]] for a, b in zip(bounds[:-1], bounds[1:])]


def merge_points(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge points closer than ``tol`` (connected components of the pairs).

    Args:
        points: ``(n, dim)`` points.
        tol: Merge distance.

    Returns:
        ``(unique, index)``: the kept points (the first of each group) and,
        for each input point, its row in ``unique`` (groups numbered by
        first appearance).
    """
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
    n = len(points)
    graph = sp.coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    ).tocsr()
    _, label = connected_components(graph, directed=False)
    first = np.full(label.max() + 1, n)
    np.minimum.at(first, label, np.arange(n))
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return points[np.sort(first)], rank[label]


def csr_to_ell(csr: Any) -> tuple[np.ndarray, np.ndarray]:
    """A CSR matrix as fixed-width rows ``(cols, vals)``, padded by 0 / 0.0.

    Args:
        csr: A scipy CSR matrix.

    Returns:
        ``(cols, vals)``, ``(n_rows, max(1, longest row))``; cols int64.
    """
    counts = np.diff(csr.indptr)
    width = max(int(counts.max(initial=0)), 1)
    cols = np.zeros((csr.shape[0], width), dtype=np.int64)
    vals = np.zeros((csr.shape[0], width))
    position = np.arange(csr.nnz) - np.repeat(csr.indptr[:-1], counts)
    rows = np.repeat(np.arange(csr.shape[0]), counts)
    cols[rows, position] = csr.indices
    vals[rows, position] = csr.data
    return cols, vals


#: Cost of an entry of an overflow (a scatter-add) over one of the padded rows
#: (a gather), for the choice of the padded length (:func:`row_cost`): the
#: Schwarz local residuals (``patch_rows``) and ``transfer.sparse.RowMatvec``.
OVERFLOW_COST = 4


def row_cost(lengths: np.ndarray) -> tuple:
    """``(k, cost)``: the padded length of rows with an overflow, and its cost.

    The rows are padded to ``k`` entries and the longer ones spill the rest
    into an overflow: ``k`` minimises ``n k + OVERFLOW_COST * spilled`` over
    the lengths met. One long row (a pole's, read by hundreds of cells) then
    costs its own length, not that length for every slot.

    Args:
        lengths: The row length of every slot (padded slots 0).

    Returns:
        The length and the cost.
    """
    flat = np.sort(lengths.reshape(-1))
    n = flat.size
    candidates = np.unique(np.maximum(flat, 1))
    # entries above k: sum(max(L - k, 0)), from the sorted lengths
    tail = np.concatenate([np.cumsum(flat[::-1])[::-1], [0]])
    above = np.searchsorted(flat, candidates, side="right")
    spilled = tail[above] - (n - above) * candidates
    cost = n * candidates + OVERFLOW_COST * spilled
    best = int(np.argmin(cost))
    return int(candidates[best]), int(cost[best])
