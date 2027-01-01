"""Slow runs moved from tests/test_jax/linear_approximation/test_fast_assembly_dg_multi_space.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_fast_assembly_dg_multi_space import (
    _ORDERS,
    _relative,
    _system,
)

import scimba


@pytest.mark.parametrize("flux_kind", ["sipg", "coupled"])
@pytest.mark.parametrize("orders", _ORDERS, ids=[f"Q{a}+Q{b}" for a, b in _ORDERS])
def bench_faces_by_jets_match_the_general_path(orders, flux_kind):
    """Residual, cell blocks and couplings, fast faces against general ones.

    Measured: 1.4e-15 relative at worst (block by block).
    """
    general = _system(orders, flux_kind, "general")
    fast = _system(orders, flux_kind)
    cls = type(fast)
    n = int(sum(scimba.xp.size(v.dofsl) for v in fast.variables_list))
    dofsl = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    residual = scimba.jit(cls._assembly_scheme_pure)
    blocks = scimba.jit(cls.element_matrices_and_residual)

    res_g, res_f = residual(general, dofsl), residual(fast, dofsl)
    (cells_g, couplings_g), res2_g = blocks(general, dofsl)
    (cells_f, couplings_f), res2_f = blocks(fast, dofsl)
    # The engine, not a fallback: the face tables exist on the default scheme.
    assert fast._fast_plan is not None and fast._face_refs is not None
    assert general._face_refs is None
    assert _relative(res_f, res_g) <= 1e-12
    assert _relative(res2_f, res2_g) <= 1e-12
    for row_g, row_f in zip(cells_g, cells_f):
        for block_g, block_f in zip(row_g, row_f):
            assert _relative(block_f, block_g) <= 1e-12
    for row_g, row_f in zip(couplings_g, couplings_f):
        for pairs_g, pairs_f in zip(row_g, row_f):
            for (_, _, block_g), (_, _, block_f) in zip(pairs_g, pairs_f):
                assert float(
                    scimba.xp.max(scimba.xp.abs(block_f - block_g))
                ) <= 1e-12 * float(scimba.xp.max(scimba.xp.abs(cells_g[0][0])))
