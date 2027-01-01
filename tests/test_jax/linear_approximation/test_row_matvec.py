"""Row-padded sparse products (``transfer.sparse.RowMatvec``) and their users."""

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.solvers.mode_solvers import coo_operator
from scimba_jax.linear_approximation.transfer.sparse import (
    CooMatvec,
    MatrixLevel,
    RowMatvec,
    canonical_csr,
    symmetric_part,
)

xp = scimba.xp


def _matrix(n=40, seed=0):
    """Short rows, one long row (spilled into the tail), an empty row, duplicates."""
    rng = np.random.default_rng(seed)
    rows = np.concatenate([rng.integers(0, n, 6 * n), np.full(n, 3)])
    cols = np.concatenate([rng.integers(0, n, 6 * n), np.arange(n)])
    keep = rows != 7  # row 7 empty
    values = rng.standard_normal(keep.sum())
    return scipy.sparse.coo_matrix((values, (rows[keep], cols[keep])), (n, n))


def _numpy(x):
    return np.asarray(scimba.to_numpy(x))


def test_the_row_product_is_the_matrix_product():
    a = _matrix()
    row = RowMatvec.from_matrix(a)
    assert row.tail_rows.shape[0] > 0  # the long row spills
    x = np.random.default_rng(1).standard_normal((a.shape[0] // 2, 2))
    y = _numpy(scimba.jit(lambda m, v: m(v))(row, xp.asarray(x)))
    assert y.shape == x.shape
    np.testing.assert_allclose(y.reshape(-1), a @ x.reshape(-1), atol=1e-13)


def test_the_triplets_sum_to_the_matrix_on_its_pattern():
    a = canonical_csr(_matrix())
    values, rows, cols = (_numpy(t) for t in RowMatvec.from_matrix(a).coo())
    summed = scipy.sparse.csr_matrix((values, (rows, cols)), a.shape)
    summed.sum_duplicates()
    empty = np.diff(a.indptr) == 0
    assert summed.nnz == a.nnz + int(empty.sum())  # an empty row: its diagonal
    np.testing.assert_allclose(summed.toarray(), a.toarray(), atol=1e-15)


def test_new_values_on_one_pattern_compile_nothing():
    a = _matrix()
    traces = []

    def product(m, v):
        traces.append(1)
        return m(v)

    f = scimba.jit(product)
    x = xp.asarray(np.ones(a.shape[0]))
    first, second = RowMatvec.from_matrix(a), RowMatvec.from_matrix(2.0 * a)
    np.testing.assert_allclose(2 * _numpy(f(first, x)), _numpy(f(second, x)))
    # torch runs a jit eagerly unless asked (scimba.jit): one call, one run
    assert len(traces) == (1 if scimba.get_backend() == "jax" else 2)


def test_a_matrix_level_and_coo_operator_read_the_rows():
    a = _matrix()
    x = xp.asarray(np.random.default_rng(2).standard_normal(a.shape[0]))
    rows = MatrixLevel(a, (a.shape[0], 1))
    coo = MatrixLevel(a, (a.shape[0], 1), layout="coo")
    assert isinstance(rows.matvec, RowMatvec) and isinstance(coo.matvec, CooMatvec)
    assert isinstance(coo_operator(a), RowMatvec)
    expected = a @ _numpy(x)
    for product in (rows.matvec, coo.matvec, coo_operator(a)):
        np.testing.assert_allclose(_numpy(product(x)), expected, atol=1e-13)


def test_the_canonical_csr_leaves_the_callers_matrix_as_it_is():
    """A CSR with duplicates: summed in the copy only."""
    csr = scipy.sparse.csr_matrix(
        (np.ones(3), np.array([1, 1, 0]), np.array([0, 3, 3])), shape=(2, 2)
    )
    out = canonical_csr(csr)
    assert csr.nnz == 3 and out.nnz == 2
    np.testing.assert_allclose(out.toarray(), [[1.0, 2.0], [0.0, 0.0]])


def test_the_symmetric_part_is_exactly_symmetric_with_its_skew():
    a = canonical_csr(_matrix())
    sym, skew = symmetric_part(a)
    assert abs(sym - sym.T).max() == 0.0
    np.testing.assert_allclose(sym.toarray(), 0.5 * (a + a.T).toarray(), atol=1e-15)
    assert skew == abs(a - a.T).max() / abs(a).max()
    assert symmetric_part(sym)[1] == 0.0
