"""The banded local solver of the Schwarz methods (``BandedLU``).

Block-tridiagonal LU in reverse Cuthill-McKee order: the same solves as the
dense inverse (and transposes), from dense or sparse blocks, the sparse
blocks of the triplets, and ``local_solver="auto"`` picking it on wide
strip-shaped patches.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains
from scimba_jax.linear_approximation.solvers.schwarz import local as local_module
from scimba_jax.linear_approximation.solvers.schwarz import schwarz as schwarz_module
from scimba_jax.linear_approximation.solvers.schwarz.local import BandedLU

from .test_schwarz import _matvec, _poisson

jax.config.update("jax_enable_x64", True)


def _strip(rng, nx, ny, width):
    """A shuffled SPD 9-point operator on an ``nx x ny`` strip, padded to ``width``."""
    n = nx * ny
    a = np.zeros((n, n))
    index = np.arange(n).reshape(nx, ny)
    for i in range(nx):
        for j in range(ny):
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if 0 <= i + di < nx and 0 <= j + dj < ny:
                        a[index[i, j], index[i + di, j + dj]] = -1 + 0.1 * rng.random()
    a = a + a.T
    a += np.diag(np.abs(a).sum(1) + 1)
    p = rng.permutation(n)
    out = np.eye(width)
    out[:n, :n] = a[p][:, p]
    return out


@pytest.mark.parametrize(
    "sparse,symmetric", [(False, True), (True, True), (True, False)]
)
def test_banded_solves_are_the_dense_solves(monkeypatch, sparse, symmetric):
    import scipy.sparse

    monkeypatch.setattr(local_module, "BANDED_KEEP_BYTES", 0)  # drop the L_k

    rng = np.random.default_rng(0)
    blocks = np.stack([_strip(rng, 40, 5, 260), _strip(rng, 20, 3, 260)])
    if not symmetric:  # the same pattern, a skew part: the L_k are stored
        blocks += 0.05 * (blocks != 0) * rng.standard_normal(blocks.shape)
    if sparse:
        data = BandedLU.factor([scipy.sparse.csr_matrix(b) for b in blocks])
    else:
        data = BandedLU.factor(blocks)
    # a strip's band is narrow: the LU holds a fraction of the inverses
    assert BandedLU.storage(data) < 0.25 * blocks.size
    assert (data[4].shape[1] == 0) == symmetric
    r = rng.standard_normal((2, 260))
    for transpose in (False, True):
        a = np.swapaxes(blocks, 1, 2) if transpose else blocks
        expected = np.linalg.solve(a, r[..., None])[..., 0]
        got = BandedLU.solve(data, scimba.xp.asarray(r), transpose=transpose)
        np.testing.assert_allclose(np.asarray(got), expected, atol=1e-12)
    jitted = scimba.jit(lambda d, v: BandedLU.solve(d, v))
    part = BandedLU.take(data, np.array([1]))
    np.testing.assert_allclose(
        np.asarray(jitted(part, scimba.xp.asarray(r[1:]))),
        np.linalg.solve(blocks[1:], r[1:, :, None])[..., 0],
        atol=1e-12,
    )


@pytest.mark.parametrize("combine", ["additive", "multiplicative"])
def test_auto_takes_the_banded_lu_on_wide_patches(monkeypatch, combine):
    scheme = _poisson(12)
    matvec = _matvec(scheme)
    dofs = scheme._initial_dofs().reshape(-1)
    r = scimba.xp.asarray(np.random.default_rng(1).normal(size=scimba.xp.size(dofs)))
    rule = Subdomains(parts=(1, 3), overlap=1)  # strips of 12 x 5 cells

    def apply(solver, chunk=None):
        smoother = Schwarz(
            patches=rule, combine=combine, local_solver=solver, chunk=chunk
        )
        return smoother.build(scheme, dofs, None, None, operator=matvec)(r)

    expected = apply("inverse")
    monkeypatch.setattr(schwarz_module, "BANDED_MIN_WIDTH", 16)
    seen = []
    factor = local_module.BandedLU.factor
    monkeypatch.setattr(
        local_module.BandedLU,
        "factor",
        staticmethod(lambda *a, **k: seen.append(len(a[0])) or factor(*a, **k)),
    )
    np.testing.assert_allclose(apply("auto", chunk=1), expected, atol=1e-11)
    assert seen == [3]  # the three strips
    np.testing.assert_allclose(apply("banded"), expected, atol=1e-11)


def test_sparse_blocks_are_the_dense_blocks():
    rng = np.random.default_rng(2)
    n_dofs, width = 30, 8
    rows = rng.integers(0, n_dofs, 200)
    cols = rng.integers(0, n_dofs, 200)
    triplets = (rng.standard_normal(200), rows, cols)
    idx = np.stack([rng.permutation(n_dofs)[:width] for _ in range(3)])
    idx[1, 5:] = n_dofs  # a padded patch
    mask = idx < n_dofs
    dense = local_module.dense_blocks_from_coo(triplets, idx, width, n_dofs, (0, 3))
    dense = schwarz_module._pad_identity(dense, mask)
    sparse = local_module.sparse_blocks_from_coo(triplets, idx, mask, n_dofs, (0, 3))
    np.testing.assert_allclose(np.stack([s.toarray() for s in sparse]), dense)
