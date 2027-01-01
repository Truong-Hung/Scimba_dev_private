"""LagrangeDofMap must reproduce the table VariablesFE used to build inline.

The extraction is meant to change nothing at all, so the test pins it against
an independent reimplementation of the *previous* code rather than against a
recorded fixture: a fixture would be regenerated from the new code the first
time it disagreed, which is exactly when it should fail.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping


def _legacy_connectivity(mesh, nb_basis):
    """The connectivity VariablesFE.__init__ built before the extraction."""
    dim = mesh.dim
    n_cells = tuple(int(x) for x in np.atleast_1d(mesh.n_cells))
    order = round(nb_basis ** (1.0 / dim)) - 1
    n_nodes = tuple(n * order + 1 for n in n_cells)
    offsets = np.array(list(itertools.product(range(order + 1), repeat=dim)))
    all_cell_midx = np.array(np.unravel_index(np.arange(mesh.n_cells_total), n_cells)).T
    node_midx = all_cell_midx[:, None, :] * order + offsets[None, :, :]
    connectivity = scimba.xp.array(
        np.ravel_multi_index(tuple(node_midx[:, :, d] for d in range(dim)), n_nodes)
    )
    return connectivity, int(np.prod(n_nodes))


def _mesh(dim, n):
    quad = UnitSquareTensorized(dim=dim, order=3)
    return Mesh(
        dim=dim,
        n_cells=(n,) * dim,
        ref_quad=quad,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


@pytest.mark.parametrize("dim, n_cells", [(1, 9), (2, 5)])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_matches_legacy_table(dim, n_cells, order):
    mesh = _mesh(dim, n_cells)
    basis = lagrange_basis(mesh, order, by_logical=False)

    table = LagrangeDofMap(basis).build()
    legacy_conn, legacy_n = _legacy_connectivity(mesh, basis.nb_basis)

    assert table.connectivity.shape == legacy_conn.shape
    assert scimba.xp.array_equal(table.connectivity, legacy_conn)
    assert table.n_dofs_total == legacy_n


@pytest.mark.parametrize("dim, n_cells", [(1, 6), (2, 4)])
@pytest.mark.parametrize("order", [2])
def test_variables_fe_uses_it(dim, n_cells, order):
    """VariablesFE must expose exactly what the map produced."""
    mesh = _mesh(dim, n_cells)
    basis = lagrange_basis(mesh, order, by_logical=False)
    variables = VariablesFE(basis=basis, nb_variables=1)
    table = LagrangeDofMap(basis).build()

    assert scimba.xp.array_equal(variables.connectivity, table.connectivity)
    assert variables.n_nodes_total == table.n_dofs_total
    assert variables.dofsl.shape == (table.n_dofs_total, 1)


@pytest.mark.parametrize("dim, n_cells, order", [(1, 5, 2), (2, 4, 2)])
def test_nodal_dofs_are_shared_and_unsigned(dim, n_cells, order):
    """The two properties RT will *not* have, pinned here for contrast.

    Continuous gluing means the count is strictly below cells x local DOFs
    (interfaces are shared), and nodal DOFs carry no orientation, which is what
    lets the gather stay a bare index with no sign multiply.
    """
    mesh = _mesh(dim, n_cells)
    basis = lagrange_basis(mesh, order, by_logical=False)
    table = LagrangeDofMap(basis).build()

    assert table.signs is None
    assert table.n_coeff_per_dof == basis.out_dim
    assert table.n_dofs_total < mesh.n_cells_total * basis.nb_basis
    # every global DOF is reached by at least one cell, and none is out of range
    reached = np.unique(np.asarray(table.connectivity))
    assert reached.min() == 0
    assert reached.max() == table.n_dofs_total - 1
    assert scimba.xp.size(reached) == table.n_dofs_total


def test_a_face_dof_index_is_not_a_face_index_at_high_order():
    """``boundary_dof_positions`` takes DOFs; ``face_midpoints`` takes faces.

    They coincide at RT_0, where a face carries exactly one DOF, and diverge
    from RT_1 on: DOF ``m`` of face ``f`` is index ``f * per_face + m``, so
    handing the DOF list straight to ``face_midpoints`` reads face ``f *
    per_face + m`` instead -- a different face, silently, with no index ever
    out of range to raise.

    ``VariablesVectorElement`` used to do exactly that. It was harmless only
    because the sole caller is ``check_strong_constraint``, which samples a
    datum this space accepts only when it is identically zero -- and zero
    sampled at the wrong points is still zero. Pinned so the fix cannot be
    undone by a future reader who sees the two names as synonyms.
    """
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_rt_basis,
        rt_dof_layout,
    )
    from scimba_jax.linear_approximation.basis.dof_map import FaceDofMap
    from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
    from scimba_jax.linear_approximation.meshes.mesh import Mesh
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

    order = 1  # RT_1: two DOFs per face, so the two indexings must differ
    mesh = Mesh(
        dim=2,
        n_cells=(4, 4),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    basis = AnalyticBasis(
        nb_basis=rt_dof_layout(order).nb_local_dofs(2),
        out_dim=2,
        mesh=mesh,
        local_basis=lambda y, i, m: local_rt_basis(y, i, m, order=order, out_dim=2),
        basis_type="field",
        dof_layout=rt_dof_layout(order),
    )
    dof_map = FaceDofMap(basis)
    dofs = dof_map.boundary_dofs("west")
    per_face = dof_map.layout.per_face
    assert per_face == 2

    positions = np.asarray(dof_map.boundary_dof_positions(dofs))
    # The two DOFs of one face share its midpoint; the wrong indexing would give
    # them two different ones, and would also walk off the west boundary.
    assert np.allclose(positions[0], positions[1])
    assert np.allclose(positions[:, 0], 0.0)
    assert not np.allclose(positions, np.asarray(dof_map.face_midpoints(dofs)))
