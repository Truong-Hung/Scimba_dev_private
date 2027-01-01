"""Block-tridiagonal LU on a level-set ordering of a graph, batched.

Numbering the nodes of a mesh graph by breadth-first levels (Cuthill-McKee)
makes any operator whose couplings follow the graph block-tridiagonal: an
edge joins two nodes of the same level or of adjacent ones. The LU of a
block-tridiagonal matrix is a recurrence over the levels with dense blocks
(``S_0 = D_0``, ``L_i = B_i S_{i-1}^-1``, ``S_i = D_i - L_i C_{i-1}``), its
storage the sum of the levels' squares instead of the square of their sum.
Every array carries a leading batch axis (one matrix per toroidal mode, for
``ModeBlocks``); each level keeps its own width (no padding to the widest).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

import scimba


def level_sets(graph: Any) -> np.ndarray:
    """Breadth-first levels from a pseudo-peripheral node, per component.

    Args:
        graph: A symmetric ``scipy.sparse`` adjacency.

    Returns:
        ``(n_nodes,)`` level of each node; an edge joins levels differing by
        at most one.
    """
    graph = scipy.sparse.csr_matrix(graph)
    n_comp, labels = scipy.sparse.csgraph.connected_components(graph, directed=False)
    levels = np.zeros(graph.shape[0], dtype=np.int64)
    offset = 0
    for comp in range(n_comp):
        nodes = np.flatnonzero(labels == comp)
        start = int(nodes[0])
        # a few sweeps to the farthest node: the levels are then narrow
        for _ in range(3):
            dist = scipy.sparse.csgraph.shortest_path(
                graph, unweighted=True, indices=start
            )
            far = nodes[np.argmax(dist[nodes])]
            if far == start:
                break
            start = int(far)
        dist = scipy.sparse.csgraph.shortest_path(graph, unweighted=True, indices=start)
        levels[nodes] = dist[nodes].astype(np.int64) + offset
        offset = int(levels[nodes].max()) + 1
    return levels


def _ops(*arrays):
    """Numpy while every array is concrete (no op-by-op compile), else the backend."""
    return scimba.xp if any(scimba.is_tracing(a) for a in arrays) else np


def factor(diag: list, lower: list, upper: list) -> tuple:
    """The block LU of ``tridiag(B_i, D_i, C_i)``, batched.

    ``diag`` and ``lower`` are consumed (their entries set to None as the
    recurrence passes them), so the peak memory is that of the factors.

    Args:
        diag: ``D_i``, ``(batch, w_i, w_i)``.
        lower: ``B_i = A_{i, i-1}``, ``(batch, w_i, w_{i-1})``, for ``i >= 1``.
        upper: ``C_i = A_{i, i+1}``, ``(batch, w_i, w_{i+1})``, for ``i < L - 1``.

    Returns:
        ``(inverses, multipliers, upper)``: ``S_i^-1``, ``L_i`` (``i >= 1``)
        and the ``C_i``.
    """
    xp = _ops(*diag, *lower, *upper)
    inverses = [xp.linalg.inv(diag[0])]
    diag[0] = None
    multipliers = []
    for i in range(1, len(diag)):
        mult = xp.matmul(lower[i - 1], inverses[-1])
        lower[i - 1] = None
        inverses.append(xp.linalg.inv(diag[i] - xp.matmul(mult, upper[i - 1])))
        diag[i] = None
        multipliers.append(mult)
    return inverses, multipliers, list(upper)


def _mv(a: Any, x: Any, transpose: bool = False) -> Any:
    spec = "bji,bj->bi" if transpose else "bij,bj->bi"
    return scimba.xp.einsum(spec, a, x)


def solve(data: tuple, r: list, transpose: bool = False) -> list:
    """``A^-1 r`` (or ``A^-T r``) from :func:`factor`, level by level.

    Args:
        data: What :func:`factor` returned.
        r: ``(batch, w_i)`` per level.
        transpose: Solve with ``A^T = U^T L^T``.

    Returns:
        ``(batch, w_i)`` per level.
    """
    inverses, multipliers, upper = data
    n = len(inverses)
    if not transpose:
        y = [r[0]]
        for i in range(1, n):
            y.append(r[i] - _mv(multipliers[i - 1], y[-1]))
        x = [None] * n
        x[-1] = _mv(inverses[-1], y[-1])
        for i in range(n - 2, -1, -1):
            x[i] = _mv(inverses[i], y[i] - _mv(upper[i], x[i + 1]))
        return x
    z = [_mv(inverses[0], r[0], transpose=True)]
    for i in range(1, n):
        z.append(_mv(inverses[i], r[i] - _mv(upper[i - 1], z[-1], True), True))
    x = [None] * n
    x[-1] = z[-1]
    for i in range(n - 2, -1, -1):
        x[i] = z[i] - _mv(multipliers[i], x[i + 1], transpose=True)
    return x
