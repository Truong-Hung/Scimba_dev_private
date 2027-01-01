"""The sparse matrices of a weak form on given spaces, block by block.

A reading of ``EllipticFEscheme.sparse_jacobian`` (multi-space: the weighted
and mixed masses of a sequence, a matrix weight, two different spaces), without
boundary condition, as :class:`~...basis.derham.SparseIncidence` on the spaces'
own numberings.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse

from scimba_jax.linear_approximation.basis.derham import SparseIncidence
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)


def form_matrices(
    form: Any, spaces: list, tol: float = 1e-13
) -> list[list[SparseIncidence]]:
    """Every block ``a(u_j, v_i)`` of a bilinear form, as sparse matrices.

    Args:
        form: The weak form; with several spaces it reads tuples of functions
            and returns the rows of the spaces end to end
            (``ParamVecFunction.cat``).
        spaces: One-field spaces on one mesh.
        tol: Entries below ``tol`` times the largest of their block are dropped.

    Returns:
        ``matrices[i][j]``, ``(n_dofs_i, n_dofs_j)``.
    """
    model = AbstractPhysicalWeakModel(dim=int(spaces[0].mesh.dim))
    model.add_weak_form("main", form)
    scheme = EllipticFEscheme(model, list(spaces))
    values, indices, indptr = scheme.sparse_jacobian(scheme._initial_dofs())
    n = len(indptr) - 1
    matrix = scipy.sparse.csr_matrix(
        (np.asarray(values), np.asarray(indices), np.asarray(indptr)), shape=(n, n)
    )
    cuts = np.cumsum([0] + [int(s.dofsl.shape[0]) for s in spaces])
    return [
        [
            sparse_incidence(matrix[cuts[i] : cuts[i + 1], cuts[j] : cuts[j + 1]], tol)
            for j in range(len(spaces))
        ]
        for i in range(len(spaces))
    ]


def sparse_incidence(matrix: Any, tol: float = 0.0) -> SparseIncidence:
    """A scipy matrix (or a :class:`SparseIncidence`) without its small entries.

    Args:
        matrix: The matrix, concrete values.
        tol: Entries at most ``tol`` times the largest are dropped.

    Returns:
        The :class:`SparseIncidence`.
    """
    if isinstance(matrix, SparseIncidence):
        matrix = scipy.sparse.coo_matrix(
            (np.asarray(matrix.values), (matrix.rows, matrix.cols)), shape=matrix.shape
        )
    coo = scipy.sparse.coo_matrix(matrix)
    largest = np.abs(coo.data).max() if coo.nnz else 0.0
    keep = np.abs(coo.data) > tol * largest
    return SparseIncidence(coo.data[keep], coo.row[keep], coo.col[keep], coo.shape)
