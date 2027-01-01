"""Slow runs moved from tests/test_jax/linear_approximation/test_multi_space_block_linearization.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.linear_approximation.test_multi_space_block_linearization import (
    _dg_system,
)

import scimba


@pytest.mark.parametrize("orders, n_cells", [((1, 1), 3), ((1, 2), 2)])
def bench_dg_system_blocks_residual_and_triplets(orders, n_cells):
    """The DG system in blocks: per cell/face via a test FIELD and jacfwd.

    Volume, interior faces (couplings both ways), boundary faces; Q1+Q2 is the
    rectangular case. Blocks, triplets and the residual out of the same trace
    are checked against the scheme's own dense Jacobian and residual --
    1e-16 measured.

    ⚠ Every assembly is called under ``scimba.jit``: called eagerly, the residual
    alone took 15 s and the blocks 20 s on 52 dofs (one XLA kernel per op),
    against 2 s each jitted -- the whole cost of this test was that, not the
    problem. The solve itself (blocks against jvp) is a whole-solve property,
    `test_multi_space_dg` covers it.
    """
    scheme = _dg_system(orders, n_cells, "blocks")
    cls = type(scheme)
    n = int(sum(scimba.xp.size(v.dofsl) for v in scheme.variables_list))
    dofsl = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    dense = scimba.jit(cls._jacobian_scheme)(scheme, dofsl).reshape(n, n)
    reference = scimba.jit(cls._assembly_scheme_pure)(scheme, dofsl)
    blocks, residual = scimba.jit(cls.element_matrices_and_residual)(scheme, dofsl)

    # The interior faces went through the jets (see
    # test_fast_assembly_dg_multi_space.py); the dense Jacobian did not.
    assert scheme._face_refs is not None
    assert float(scimba.xp.max(scimba.xp.abs(residual - reference))) < 1e-14
    from_blocks = scimba.jit(
        lambda s, b: scimba.vmap(lambda e: cls._block_apply(s, b, e))(
            scimba.xp.eye(n)
        ).T
    )(scheme, blocks)
    assert float(scimba.xp.max(scimba.xp.abs(from_blocks - dense))) < 1e-13
    values, rows, cols = cls.coo_from_blocks(scheme, blocks)
    from_coo = scimba.at(scimba.xp.zeros((n, n)))[
        scimba.xp.asarray(rows), scimba.xp.asarray(cols)
    ].add(values)
    assert float(scimba.xp.max(scimba.xp.abs(from_coo - dense))) < 1e-13
