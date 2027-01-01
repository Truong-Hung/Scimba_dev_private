"""A periodic Lagrange factor: ``PeriodicLagrangeDofMap`` and its products.

The 1D numbering closed on itself, and a section times Lagrange in a
periodic angle (``glued_tensor_dof_map(section, periodic_lagrange_dof_map())``):
the L2 projection factor by factor (``_tensor_projection``), continuity
across the seam, the sum-factorised assembly against the cell-by-cell path.
"""

import numpy as np

from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    periodic_lagrange_dof_map,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (
    _affine_mapping,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import Mapping

TWO_PI = 2.0 * np.pi
ORDER = 2
QUAD = ORDER + 2


def _angle(n_phi):
    return Mesh(
        dim=1,
        n_cells=(n_phi,),
        ref_quad=UnitSquareTensorized(dim=1, order=QUAD),
        mapping=Mapping([_affine_mapping(((0.0, TWO_PI),))]),
        is_identity_mapping=False,
    )


def test_the_numbering_wraps_and_has_no_boundary():
    """4 Q2 cells: 8 nodes, the last cell ends on node 0, no boundary node."""
    space = lagrange_space(
        _angle(4), ORDER, dof_map=periodic_lagrange_dof_map((0,)), value_equal=True
    )
    table = np.asarray(space._connectivity_static.array)
    assert space.n_nodes_total == 8
    np.testing.assert_array_equal(table[-1], [6, 7, 0])
    assert space.boundary_dofs("boundary").size == 0
