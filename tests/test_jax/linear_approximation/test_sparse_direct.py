"""The native sparse direct (scimba-native): FFI solve against scipy's SuperLU.

Same-run invariants only: the FFI and the callback backends agree, a new
factor compiles nothing, ``vmap`` equals the loop, gradients equal the dense
solve, released factors are freed. On the CPU (SuperLU, the callback's own
factor) the agreement is bitwise; on a GPU (cuDSS, its own ordering) it is
round-off.
"""

import gc

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.solvers import mode_solvers, sparse_direct
from scimba_jax.linear_approximation.solvers.mode_solvers import SparseDirect

pytestmark = pytest.mark.skipif(
    sparse_direct.native() is None
    or (sparse_direct.platform() == "gpu" and sparse_direct.cudss() is None),
    reason="scimba-native (and its cuDSS library on a GPU) is not installed",
)
#: Bitwise against scipy on the CPU (one SuperLU, one ordering); cuDSS orders
#: and pivots its own way: round-off.
EXACT = sparse_direct.platform() == "cpu"
TOL = 0.0 if EXACT else 1e-10


def _matrix(n1d=6, skew=0.3):
    """A 2D tensor stencil with a convection part: non-symmetric values, symmetric
    pattern."""
    t = scipy.sparse.diags([-1.0 - skew, 2.5, -1.0 + skew], [-1, 0, 1], (n1d, n1d))
    eye = scipy.sparse.eye(n1d)
    return (scipy.sparse.kron(t, eye) + scipy.sparse.kron(eye, 2.0 * t)).tocsr()


@pytest.fixture(scope="module")
def matrix():
    return _matrix()


@pytest.fixture(scope="module")
def rhs(matrix):
    return np.random.default_rng(0).standard_normal((3, matrix.shape[0]))


def test_the_ffi_solve_is_the_callback_one(matrix, rhs):
    ffi = SparseDirect(matrix, backend="ffi")
    callback = SparseDirect(matrix, backend="callback")
    b = scimba.xp.asarray(rhs[0])
    apply = scimba.jit(lambda p, r: p(r))
    gap = jnp.abs(apply(ffi, b) - apply(callback, b)).max()
    assert gap <= max(TOL, 1e-14) * jnp.abs(apply(callback, b)).max()
    lu = sparse_direct.host_lu(matrix)
    factor = sparse_direct.factor_matrix(matrix)
    transposed = scimba.jit(lambda r: factor(r, transpose=True))(b)
    assert np.abs(np.asarray(transposed) - lu.solve(rhs[0], trans="T")).max() < 1e-10
    # float32 data: the float64 factor, one rounding
    single = scimba.jit(factor)(b.astype(jnp.float32))
    assert single.dtype == jnp.float32
    assert np.abs(np.asarray(single) - lu.solve(rhs[0])).max() < 1e-5


def test_a_new_factor_compiles_nothing(matrix, rhs):
    b = scimba.xp.asarray(rhs[0])
    first = SparseDirect(matrix, backend="ffi")
    first(b)
    before = mode_solvers._ffi_direct._cache_size()
    second = SparseDirect(2.0 * matrix, backend="ffi")
    x = second(b)
    assert mode_solvers._ffi_direct._cache_size() == before
    assert jnp.abs(2.0 * x - first(b)).max() < 1e-14


def test_vmap_over_right_hand_sides_and_factors_is_the_loop(matrix, rhs):
    factor = sparse_direct.factor_matrix(matrix)
    b = scimba.xp.asarray(rhs)
    loop = jnp.stack([factor(row) for row in b])
    assert jnp.abs(scimba.jit(scimba.vmap(factor))(b) - loop).max() <= TOL
    assert jnp.abs(factor(b) - loop).max() <= TOL  # (k, n): one call
    # a batch of matrices on one pattern, factored in threads
    pattern = sparse_direct.SparsePattern(matrix)
    values = pattern.values * np.array([[1.0], [2.0], [4.0]])
    batch = pattern.factor(values, n_threads=3)
    assert batch.handles.shape == (3,)
    single = pattern.factor(values, n_threads=1)
    each = scimba.jit(scimba.vmap(sparse_direct.lu_solve))(batch.handles, b)
    # bitwise on the CPU (SuperLU); cuDSS is not bitwise reproducible (5.6e-17
    # on the V100), hence TOL there
    assert (
        jnp.abs(each - scimba.vmap(sparse_direct.lu_solve)(single.handles, b)).max()
        <= TOL
    )
    assert jnp.abs(each * np.array([[1.0], [2.0], [4.0]]) - loop).max() < 1e-13
    # broadcast: each factor of the batch against two right-hand sides
    pairs = jnp.stack([b, 2.0 * b], axis=1)
    out = sparse_direct.lu_solve(batch.handles[:, None], pairs)
    assert jnp.abs(out[:, 1] - 2.0 * each).max() < 1e-13


def test_the_gradients_are_the_dense_ones(matrix, rhs):
    factor = sparse_direct.factor_matrix(matrix)
    dense = matrix.toarray()
    b, w = (scimba.xp.asarray(r) for r in rhs[:2])

    def loss(r):
        return jnp.dot(w, factor(r)) ** 2

    def dense_loss(r):
        return jnp.dot(w, jnp.linalg.solve(dense, r)) ** 2

    grad = scimba.jit(scimba.grad(loss))(b)
    assert (
        jnp.abs(grad - scimba.grad(dense_loss)(b)).max() < 1e-12 * jnp.abs(grad).max()
    )
    tangent = scimba.jvp(factor, (b,), (w,))[1]
    assert jnp.abs(tangent - jnp.linalg.solve(dense, w)).max() < 1e-13
    hessian = scimba.hessian(loss)(b)
    assert jnp.abs(hessian - scimba.hessian(dense_loss)(b)).max() < 1e-12


def test_released_factors_are_freed_and_refused(matrix, rhs):
    factor = sparse_direct.factor_matrix(matrix)
    module = factor.owner.library  # SuperLU's or cuDSS's
    factor.release()
    before = module.live_factors()
    factor = sparse_direct.factor_matrix(matrix)
    handles = np.asarray(factor.handles)
    assert module.live_factors() == before + 1
    factor.release()
    assert module.live_factors() == before
    with pytest.raises(Exception, match="released factor handle"):
        scimba.block_until_ready(sparse_direct.lu_solve(jnp.asarray(handles), rhs[0]))
    # collected with its last pytree copy
    copy = sparse_direct.factor_matrix(matrix)
    assert module.live_factors() == before + 1
    del copy
    gc.collect()
    assert module.live_factors() == before


def test_the_analysis_refuses_duplicates_and_takes_any_column_order():
    module = sparse_direct.native()
    with pytest.raises(ValueError, match="twice"):
        module.analyse(2, np.array([0, 2, 3]), np.array([1, 1, 1]))
    module.release_analysis(module.analyse(2, np.array([0, 2, 3]), np.array([1, 0, 1])))


def test_an_augmented_ffi_factor_applies_the_schur_inverse(matrix, rhs):
    keep = matrix.shape[0] // 2
    b = scimba.xp.asarray(rhs[0][:keep])
    ffi = SparseDirect(matrix, keep=keep, backend="ffi")
    callback = SparseDirect(matrix, keep=keep, backend="callback")
    assert jnp.abs(ffi(b) - callback(b)).max() < 1e-13


def test_a_csr_plan_sums_triplets_without_sorting_again(matrix):
    """The plan of a COO operator (duplicates) gives its CSR; new values on the
    same triplets compile nothing; a principal block is a gather."""
    from scimba_jax.linear_approximation.transfer.sparse import CooMatvec

    coo = scipy.sparse.coo_matrix(matrix)
    rows = np.concatenate([coo.row, coo.row[:5]])  # duplicates
    cols = np.concatenate([coo.col, coo.col[:5]])
    values = np.concatenate([coo.data, coo.data[:5]])
    operator = CooMatvec(scimba.xp.asarray(values), rows, cols, matrix.shape[0])
    plan = sparse_direct.CsrPlan.from_operator(operator)
    reference = scipy.sparse.csr_matrix((values, (rows, cols)), shape=matrix.shape)
    assert abs(plan.matrix(values) - reference).max() == 0.0
    plan.matrix(2.0 * values)
    before = sparse_direct._csr_values._cache_size()
    assert abs(plan.matrix(3.0 * values) - 3.0 * reference).max() < 1e-14
    assert sparse_direct._csr_values._cache_size() == before
    idx = np.array([7, 3, 11, 4, 20])
    block = plan.block(idx)
    sub = scipy.sparse.csr_matrix(
        (np.asarray(block.values(plan.values(scimba.xp.asarray(values)))),
         block.pattern.indices, block.pattern.indptr),
        shape=(idx.shape[0], idx.shape[0]),
    )  # fmt: skip
    assert abs(sub - reference[idx][:, idx]).max() == 0.0
    # a factor of the block's values on its analysed pattern
    pattern = sparse_direct.pattern_of(block)
    factor = pattern.factor(np.asarray(sub.data))
    rhs = np.arange(1.0, 6.0)
    x = np.asarray(factor(scimba.xp.asarray(rhs)))
    assert np.abs(sub @ x - rhs).max() < 1e-12


def test_a_refresh_on_the_pattern_is_a_fresh_factor(matrix, rhs):
    direct = SparseDirect(matrix, backend="ffi")
    b = scimba.xp.asarray(rhs[0])
    direct(b)
    before = mode_solvers._ffi_direct._cache_size()
    twice = direct.refreshed(2.0 * matrix)
    fresh = SparseDirect(2.0 * matrix, backend="ffi")
    assert jnp.abs(twice(b) - fresh(b)).max() <= TOL
    assert jnp.abs(direct(b) - 2.0 * twice(b)).max() < 1e-13  # the old one stays
    assert mode_solvers._ffi_direct._cache_size() == before


# -- phase 2: factors of traced values (CPU)

cpu_only = pytest.mark.skipif(not EXACT, reason="traced factors: SuperLU (CPU) only")


@pytest.fixture(scope="module")
def traced(matrix):
    pattern = sparse_direct.SparsePattern(matrix)
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(pattern.indptr))
    return pattern.device(), sparse_direct.FactorSlot(), pattern, rows


def _dense(values, pattern, rows, n):
    return scimba.at(jnp.zeros((n, n)))[rows, pattern.indices].add(values)


@cpu_only
def test_a_factor_in_a_jit_is_the_host_one_and_new_values_compile_nothing(
    matrix, rhs, traced
):
    device, slot, pattern, _ = traced
    values = scimba.xp.asarray(pattern.values)
    b = scimba.xp.asarray(rhs[0])
    solve = scimba.jit(lambda d, s, v, r: sparse_direct.factor_traced(d, s, v)(r))
    host = pattern.factor()(b)
    assert jnp.abs(solve(device, slot, values, b) - host).max() == 0.0
    before = solve._cache_size()
    assert jnp.abs(2.0 * solve(device, slot, 2.0 * values, b) - host).max() < 1e-14
    assert solve._cache_size() == before


@cpu_only
def test_a_batch_of_matrices_is_the_loop(matrix, rhs, traced):
    device, slot, pattern, _ = traced
    scales = scimba.xp.asarray([1.0, 2.0, 4.0])
    values = scales[:, None] * scimba.xp.asarray(pattern.values)[None, :]
    b = scimba.xp.asarray(rhs[0])
    batched = scimba.jit(
        scimba.vmap(lambda v: sparse_direct.factor_traced(device, slot, v)(b))
    )
    loop = jnp.stack([sparse_direct.factor_traced(device, slot, v)(b) for v in values])
    assert jnp.abs(batched(values) - loop).max() == 0.0
    # one call with a (3, nnz) batch: three factors, then three solves
    factors = sparse_direct.factor_traced(device, slot, values)
    assert factors.handles.shape == (3,)
    assert jnp.abs(factors(jnp.stack([b] * 3)) - loop).max() == 0.0


@cpu_only
def test_the_gradient_in_the_values_is_the_dense_one(matrix, rhs, traced):
    device, slot, pattern, rows = traced
    n = matrix.shape[0]
    values = scimba.xp.asarray(pattern.values)
    b, w = (scimba.xp.asarray(r) for r in rhs[:2])

    def loss(v, r, transpose=False):
        return (
            jnp.dot(w, sparse_direct.factor_traced(device, slot, v)(r, transpose)) ** 2
        )

    def dense_loss(v, r, transpose=False):
        a = _dense(v, pattern, rows, n)
        return jnp.dot(w, jnp.linalg.solve(a.T if transpose else a, r)) ** 2

    for transpose in (False, True):
        grads = scimba.jit(scimba.grad(loss, argnums=(0, 1)), static_argnums=2)(
            values, b, transpose
        )
        dense = scimba.grad(dense_loss, argnums=(0, 1))(values, b, transpose)
        for g, d in zip(grads, dense):
            assert jnp.abs(g - d).max() < 1e-12 * jnp.abs(d).max()
    # a finite difference along a random direction of the values
    direction = scimba.xp.asarray(
        np.random.default_rng(3).standard_normal(values.shape)
    )
    step = 1e-6
    fd = (loss(values + step * direction, b) - loss(values - step * direction, b)) / (
        2 * step
    )
    grad = scimba.grad(loss)(values, b)
    assert abs(float(jnp.dot(grad, direction)) - float(fd)) < 1e-6 * abs(float(fd))


@cpu_only
def test_a_stale_handle_refactors_its_values(matrix, rhs, traced):
    """The slot's next factorisation replaces the old one: a solve that still
    names it refactors its values (once: the exact-value cache keeps it)."""
    device, slot, pattern, _ = traced
    module = sparse_direct.native()
    values = scimba.xp.asarray(pattern.values)
    b = scimba.xp.asarray(rhs[0])
    make = scimba.jit(lambda v: sparse_direct.factor_traced(device, slot, v))
    apply = scimba.jit(lambda f, r: f(r))
    old = make(values)
    reference = apply(old, b)
    make(3.0 * values)  # the slot now holds another factor
    before = module.refactors()
    assert jnp.abs(apply(old, b) - reference).max() == 0.0
    assert jnp.abs(apply(old, b) - reference).max() == 0.0
    assert module.refactors() == before + 1


@cpu_only
def test_the_gradient_through_a_loop_of_factors_is_the_dense_one(matrix, rhs, traced):
    """A factor per step of a ``scan``: the backward pass reads the steps'
    factors, replaced in the slot by later steps (stale, refactored)."""
    device, slot, pattern, rows = traced
    n = matrix.shape[0]
    values = scimba.xp.asarray(pattern.values)
    b = scimba.xp.asarray(rhs[0])

    def run(scales, solve):
        def step(x, s):
            return solve(values * s, x), None

        return jnp.sum(scimba.lax.scan(step, b, scales)[0] ** 2)

    def native(v, x):
        return sparse_direct.factor_traced(device, slot, v)(x)

    def dense(v, x):
        return jnp.linalg.solve(_dense(v, pattern, rows, n), x)

    scales = scimba.xp.asarray([1.0, 1.5, 2.0])
    grad = scimba.jit(scimba.grad(lambda s: run(s, native)))(scales)
    reference = scimba.grad(lambda s: run(s, dense))(scales)
    assert jnp.abs(grad - reference).max() < 1e-12 * jnp.abs(reference).max()


@cpu_only
def test_a_released_slot_frees_its_factors(matrix, traced):
    _, _, pattern, _ = traced
    module = sparse_direct.native()
    device = pattern.device()
    before = module.live_factors()
    slot = sparse_direct.FactorSlot()
    values = scimba.xp.stack([scimba.xp.asarray(pattern.values)] * 2)
    scimba.block_until_ready(sparse_direct.factor_traced(device, slot, values).handles)
    assert module.live_factors() == before + 2
    del slot
    gc.collect()
    assert module.live_factors() == before
