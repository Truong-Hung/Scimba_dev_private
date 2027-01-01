# ruff: noqa: E402
# ruff: noqa: F821
"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_continuity_g1 import (
    _block,
    _glued,
    _jets,
    _side,
    _solve,
    _two_patches,
    xp,
)


def bench_a_kinked_interface_is_refused_then_kept_as_a_diagnostic():
    """Gluing data far from analysis-suitable: refused, unless asked for.

    Kept on request, the exact C^1 subspace locks: on bicubic HB its trace
    on the interface is reduced to the constants (32 interface DOFs, rank 31),
    15 DOFs fewer than on the same patches made G^1 by ``glue_g1``.
    """
    kinked = _block(_two_patches(glued=False), 3)
    with pytest.raises(ValueError, match="glue_g1"):
        _glued(kinked, "hb1")
    spaces, patches, extraction, report = _glued(kinked, "hb1", gluing="exact")
    assert report.flagged == [0]
    assert report.gluing[0].kind == "general"
    assert report.residual < 1e-12  # the exact subspace, not a sampled one
    *_, glued_report = _glued(_block(_two_patches(glued=True), 3), "hb1")
    assert glued_report.flagged == []
    assert report.n_global == glued_report.n_global - 15
    g = np.random.default_rng(0).standard_normal((extraction.n_global, 1))
    part = np.asarray(extraction.apply(xp.asarray(g))[0])[:, 0]
    _, gradient, _ = _jets(spaces[0], part, _side((0, True), np.linspace(0, 1, 50)))
    assert np.abs(gradient).max() < 1e-12  # locked: no gradient along it


def bench_a_c1_biharmonic_converges_where_c0_does_not():
    """Simply supported plate on the annulus, cubic C^2 B-splines per sector.

    Glued C^1 (H^2-conforming): L2 9.9e-3, 6.3e-4 on 4 / 8 cells (rate 3.98),
    H1 rate 2.93. Glued C^0 only, ``Delta u Delta v`` misses the gradient
    jumps across the interfaces: the error grows under refinement (L2 3.9,
    then 60).
    """
    coarse, fine = _solve("bs", 4, "plate"), _solve("bs", 8, "plate")
    rates = np.log2(np.array(coarse) / np.array(fine))
    assert rates[0] > 3.5 and rates[1] > 2.5, (coarse, fine, rates)
    c0 = [_solve("bs", n, "plate", order=0)[0] for n in (4, 8)]
    assert c0[1] > c0[0] > 10.0 * coarse[0], c0


import pytest
import test_jax.linear_approximation.test_continuity_g1 as _src
from test_jax.linear_approximation.test_continuity_g1 import (
    _block,
    _glued,
    _jumps,
    _two_patches,
)

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def bench_c1_poisson_converges_at_order_four_on_the_annulus(kind):
    """4 then 8 cells per sector side.

    Measured L2 1.2e-3, 9.8e-5 (HB, rate 3.61) and 3.5e-3, 1.4e-4 (B-splines,
    4.66); H1 rates 2.81 and 3.24. The boundary rows of the second sector at
    each vertex are weighted (the angular speeds differ): their Dirichlet
    datum follows from the first sector's.
    """
    coarse, fine = _solve(kind, 4, "poisson"), _solve(kind, 8, "poisson")
    rates = np.log2(np.array(coarse) / np.array(fine))
    assert rates[0] > 3.3 and rates[1] > 2.5, (coarse, fine, rates)


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def bench_patches_glued_by_glue_g1_carry_a_c1_space(kind):
    block = _block(_two_patches(glued=True), 3)
    spaces, patches, extraction, report = _glued(block, kind)
    assert [g.kind for g in report.gluing] == ["trivial"]
    assert not extraction.is_permutation
    grad, hess = _jumps(block, spaces, patches, extraction)
    # Measured 1.2e-14 (HB) and 7e-15 (B-splines); the Hessian jumps (O(1)).
    assert grad < 1e-12, grad
    assert hess > 1e-2
