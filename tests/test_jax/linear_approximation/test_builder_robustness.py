"""The continuity builder does not depend on the order of the patches, and
survives the LAPACK failure that once made it depend on it.

Found on scimba-plasma-dev's flux-aligned meshes: with one order of the
glued patches the builder stopped with "SVD did not converge", with another
it did not. Cause (basis NOTES): ``np.linalg.svd`` (``gesdd``) fails on some
small finite blocks whose singular values form a large cluster at rounding
level (a 37 x 32 block of implied rows, rank 16, the rest from 1e-11 to
3e-16); which block hits it depends on the rounding, hence on the order.
``robust_svd`` falls back to ``gesvd``. Checked: a permuted patch order
gives the same space (C^1 annulus in four sectors, cubic B-splines), and a
failing ``gesdd`` (simulated) gives the same operator.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

from scimba_jax.linear_approximation.basis import continuity
from scimba_jax.linear_approximation.basis.continuity import (
    InterfaceSpec,
    VariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.mapping.macro_mesh import (
    macro_mesh_annulus_sectors,
    macro_mesh_rectilinear,
)


def _annulus():
    macro = macro_mesh_annulus_sectors(1.0, 2.0, g1.RING)
    block = g1._block(macro, 3, 4)
    patches = [VariablesPatchSpace(g1._space(m, "bs")) for m in block.meshes]
    return patches, block_interfaces(block, 1)


def _block_matrix(extraction, order):
    """``E`` with its patch blocks put back in the original patch order."""
    import scipy.sparse as sp

    blocks = [None] * len(order)
    for position, patch in enumerate(order):
        blocks[patch] = extraction.patch_matrix(position)
    return sp.vstack([sp.csr_matrix(b) for b in blocks]).toarray()


def test_a_permuted_patch_order_gives_the_same_space():
    patches, interfaces = _annulus()
    reference, _ = continuity_extraction(patches, interfaces)
    order = [2, 0, 3, 1]
    where = {p: i for i, p in enumerate(order)}
    permuted = [
        InterfaceSpec(
            where[s.patch_a], s.side_a, where[s.patch_b], s.side_b, s.order, s.kind
        )
        for s in interfaces
    ]
    other, _ = continuity_extraction([patches[p] for p in order], permuted)
    a = _block_matrix(reference, range(4))
    b = _block_matrix(other, order)
    assert reference.n_global == other.n_global
    rank = np.linalg.matrix_rank(np.hstack([a, b]), tol=1e-8)
    assert rank == reference.n_global


def test_a_failing_gesdd_falls_back(monkeypatch):
    patches, interfaces = _annulus()
    reference, _ = continuity_extraction(patches, interfaces)
    real = np.linalg.svd
    calls = {"n": 0}

    def flaky(a, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise np.linalg.LinAlgError("SVD did not converge")
        return real(a, *args, **kwargs)

    monkeypatch.setattr(continuity.np.linalg, "svd", flaky)
    other, _ = continuity_extraction(patches, interfaces)
    monkeypatch.undo()
    assert calls["n"] > 3
    a, b = reference.matrix().toarray(), other.matrix().toarray()
    assert a.shape == b.shape
    assert np.abs(a - b).max() < 1e-9


def test_robust_svd_is_the_svd():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(7, 5))
    u, s, vt = continuity.robust_svd(m, full_matrices=False)
    assert np.abs(u * s @ vt - m).max() < 1e-12
    with pytest.raises(ValueError):
        continuity.robust_svd(np.full((2, 2), np.nan))


def test_a_separator_cut_by_graph_bisection_gives_the_same_space(monkeypatch):
    """Separators above ``MAX_SEPARATOR`` are dissected again, the space unchanged.

    A 4 x 4 grid of square patches of 1 x 3 cells (cubic C^2 B-splines,
    glued C^1): the vertex separators join along the one-cell sides into
    clusters of 48 DOFs. With ``max_cluster=8`` and a threshold of 16 they
    go through the graph bisection: measured the same dimension (180),
    ``rank [E, E'] = N``, largest dense cluster 48 -> 16, the residual at
    random points 6e-15 and 1e-14.
    """
    corners = [(float(i), 0.0) for i in range(4)] + [(4.0, float(j)) for j in range(4)]
    corners += [(float(4 - i), 4.0) for i in range(4)]
    corners += [(0.0, float(4 - j)) for j in range(4)]
    macro = macro_mesh_rectilinear(np.array(corners))
    block = g1._block(macro, [(1, 3)] * macro.n_cells)
    patches = [VariablesPatchSpace(g1._space(m, "bs")) for m in block.meshes]
    interfaces = block_interfaces(block, 1)
    reference, report = continuity_extraction(patches, interfaces, max_cluster=8)
    monkeypatch.setattr(continuity, "MAX_SEPARATOR", 16)
    other, cut = continuity_extraction(patches, interfaces, max_cluster=8)
    assert cut.largest_cluster < report.largest_cluster
    assert reference.n_global == other.n_global
    a, b = reference.matrix().toarray(), other.matrix().toarray()
    assert np.linalg.matrix_rank(np.hstack([a, b]), tol=1e-8) == reference.n_global
    assert cut.residual < 1e-12
