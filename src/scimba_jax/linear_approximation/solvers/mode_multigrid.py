"""Multigrid of one mode's matrix, on a hierarchy of sections.

The fine operator is an assembled matrix (it may hold projections: no cell
matrices, no rediscretisation); the levels are Galerkin products with the exact
prolongation of the spaces, block by block, and each level carries the scheme
(``ProductDeRham.carrier``) whose structure the smoother's patches are read off.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse

from scimba_jax.linear_approximation.basis.product_derham import coupled_carrier
from scimba_jax.linear_approximation.solvers.mode_solvers import (
    FrozenInverse,
    on_matrices,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    constrained_flat_dofs,
    transfer_between_spaces,
)
from scimba_jax.linear_approximation.transfer.sparse import (
    MatrixLevel,
    SparseTransfer,
)


def _space_prolongation(coarse: Any, fine: Any, children: Any) -> Any:
    """The 2D prolongation of one space as a matrix (shared rows averaged)."""
    local, parent = transfer_between_spaces(coarse, fine, children).local_prolongation()
    local = np.asarray(local)[:, 0]
    rows = np.asarray(fine.connectivity)
    cols = np.asarray(coarse.connectivity)[np.asarray(parent)]
    n_rows, n_cols = int(fine.dofsl.shape[0]), int(coarse.dofsl.shape[0])
    share = 1.0 / np.bincount(rows.reshape(-1), minlength=n_rows)
    values = local * share[rows][:, :, None]
    matrix = scipy.sparse.csr_matrix(
        (
            values.reshape(-1),
            (
                np.repeat(rows, cols.shape[1], axis=1).reshape(-1),
                np.tile(cols, (1, rows.shape[1])).reshape(-1),
            ),
        ),
        shape=(n_rows, n_cols),
    )
    matrix.sum_duplicates()
    matrix.data[np.abs(matrix.data) < 1e-13] = 0.0
    matrix.eliminate_zeros()
    return matrix


class SectionHierarchy:
    """The carriers and prolongations of a member on nested sections.

    The same for every mode and every operator of the member: built once.

    A coupled system (several members end to end, ``coupled_carrier``): ``kind`` and
    ``essential`` tuples, each level's entry of ``sequences`` a tuple of sequences
    (one per member, on the same mesh); the prolongation is block diagonal.

    Args:
        sequences: The ``ProductDeRham`` of each level, coarse first (tuples for a
            coupled system).
        children: Per pair of consecutive levels, the children table.
        kind: The member (a tuple for a coupled system).
        essential: Whether the operators hold the member's boundary trace
            (``ProductDeRham.carrier``; a tuple for a coupled system).

    Raises:
        ValueError: With fewer than two levels.
    """

    def __init__(
        self, sequences: list, children: list, kind: Any, essential: Any = True
    ):
        if len(sequences) < 2:
            raise ValueError(
                "a section multigrid needs at least two nested levels, got "
                f"{len(sequences)}."
            )
        self.kind = kind
        if isinstance(kind, tuple):
            essentials = (
                essential if isinstance(essential, tuple) else (essential,) * len(kind)
            )
            self.carriers = [
                coupled_carrier(list(zip(level, kind, essentials)))
                for level in sequences
            ]
            sequences = [level[0] for level in sequences]
        else:
            self.carriers = [s.carrier(kind, essential) for s in sequences]
        self.held, self.prolongations = [], []
        for carrier in self.carriers:
            held = constrained_flat_dofs(carrier)
            self.held.append(np.zeros(0, dtype=int) if held is None else held)
        width = sequences[-1].factor.n_fields
        for level, table in enumerate(children):
            blocks = [
                _space_prolongation(c, f, table)
                for c, f in zip(
                    self.carriers[level].variables_list,
                    self.carriers[level + 1].variables_list,
                )
            ]
            flat = scipy.sparse.kron(
                scipy.sparse.block_diag(blocks), scipy.sparse.identity(width)
            )
            keep_f = self._mask(level + 1, flat.shape[0])
            keep_c = self._mask(level, flat.shape[1])
            kept = (keep_f @ flat @ keep_c).tocsr()
            kept.eliminate_zeros()
            self.prolongations.append(kept)

    def _mask(self, level: int, n: int) -> Any:
        free = np.ones(n)
        free[self.held[level]] = 0.0
        return scipy.sparse.diags(free)

    def matrices(self, matrix: Any) -> list:
        """The Galerkin operators of every level, coarse first.

        Args:
            matrix: The finest matrix (identity on its held rows).

        Returns:
            One ``scipy`` matrix per level, identity on the held rows.
        """
        out = [scipy.sparse.csr_matrix(matrix)]
        for level in reversed(range(len(self.prolongations))):
            p = self.prolongations[level]
            coarse = (p.T @ out[0] @ p).tocsr()
            held = np.zeros(coarse.shape[0])
            held[self.held[level]] = 1.0
            out.insert(0, (coarse + scipy.sparse.diags(held)).tocsr())
        return out

    def multigrid(
        self, matrix: Any, smoother: Any, matrix_colours: bool = True, **options: Any
    ) -> MG:
        """A cycle on a matrix of the finest level.

        Args:
            matrix: The matrix.
            smoother: An ``AbstractSmoother`` (``Schwarz(VertexStars())``...).
            matrix_colours: Colour a multiplicative sweep on each level's matrix
                (``schwarz_inverse``).
            **options: Options of :class:`~.multigrid.MG`.

        Returns:
            The set-up cycle.
        """
        matrices = self.matrices(matrix)
        if matrix_colours:
            smoother = on_matrices(smoother, matrices)
        levels = [
            MatrixLevel(a, (a.shape[0], 1), constrained=held, scheme=carrier)
            for a, held, carrier in zip(matrices, self.held, self.carriers)
        ]
        transfers = []
        for p in self.prolongations:
            coo = p.tocoo()
            transfers.append(
                SparseTransfer(
                    coo.row, coo.col, coo.data, (p.shape[1], 1), (p.shape[0], 1)
                )
            )
        return MG(Hierarchy(levels, transfers), smoother, **options)

    def inverse(self, matrix: Any, smoother: Any, **options: Any) -> FrozenInverse:
        """One cycle as a preconditioner ``r -> e``.

        Args:
            matrix: The matrix.
            smoother: The smoother.
            **options: ``matrix_colours`` and the options of
                :class:`~.multigrid.MG`.

        Returns:
            The preconditioner.
        """
        return FrozenInverse(self.multigrid(matrix, smoother, **options))
