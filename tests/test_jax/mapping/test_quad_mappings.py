"""Unit tests for scimba_jax.mapping.quad_mappings (no GMSH needed)."""

import scimba
from scimba_jax.mapping.quad_mappings import (
    LagrangeQuadMapping,
    Q2QuadMapping,
)


def _tensor_ref_nodes(order: int) -> scimba.xp.ndarray:
    """The (p+1)^2 reference nodes in tensor order i*(p+1)+j."""
    t = scimba.xp.linspace(0.0, 1.0, order + 1)
    ii, jj = scimba.xp.meshgrid(
        scimba.xp.arange(order + 1), scimba.xp.arange(order + 1), indexing="ij"
    )
    return scimba.xp.stack([t[ii.ravel()], t[jj.ravel()]], -1)


def _curved(p):
    """A smooth, strongly non-affine deformation of the unit square."""
    u, v = p[0], p[1]
    return scimba.xp.array(
        [
            u + 0.2 * scimba.xp.sin(scimba.xp.pi * v) + 0.3 * v,
            v + 0.2 * scimba.xp.sin(scimba.xp.pi * u),
        ]
    )


_GRID = scimba.xp.stack(
    scimba.xp.meshgrid(scimba.xp.linspace(0, 1, 8), scimba.xp.linspace(0, 1, 8)),
    axis=-1,
).reshape(-1, 2)  # includes the boundary


def test_q2_matches_lagrange_order2():
    """Q2QuadMapping and LagrangeQuadMapping(order=2) agree (GMSH vs tensor order)."""
    # tensor-order nodes for order 2, then permute to Q2 (GMSH) order.
    ref = _tensor_ref_nodes(2)  # i*3+j
    coords_t = scimba.vmap(_curved)(ref)
    # GMSH quad9 order [P0,P1,P2,P3,m01,m12,m23,m30,C] from tensor (i,j):
    # (0,0)->0 (1,0)->6 (1,1)->8 (0,1)->2 (.5,0)->3 (1,.5)->7 (.5,1)->5 (0,.5)->1
    # (.5,.5)->4
    gmsh_from_tensor = scimba.xp.array([0, 6, 8, 2, 3, 7, 5, 1, 4])
    m_lag = LagrangeQuadMapping(coords_t, 2)
    m_q2 = Q2QuadMapping(coords_t[gmsh_from_tensor])
    diff = scimba.vmap(lambda p: m_lag.forward(p) - m_q2.forward(p))(_GRID)
    assert float(scimba.xp.max(scimba.xp.abs(diff))) < 1e-13
