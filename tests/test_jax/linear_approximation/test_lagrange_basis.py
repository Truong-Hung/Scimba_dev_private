import numpy as np
import pytest

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping


def _make_mesh(dim, n_cells, quad_order=1):
    mapping_id = InvertibleFunction(lambda x: x, lambda y: y)
    return Mesh(
        dim=dim,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=Mapping(mappings=[mapping_id]),
    )


def _make_lagrange_basis(mesh, dim, order, out_dim):
    assert int(mesh.dim) == dim
    basis_type = "vec" if out_dim > 1 else "scalar"
    return lagrange_basis(mesh, order, out_dim, basis_type, by_logical=False)


CASES = [(1, [10], 1, 5), (2, [5, 5], 1, 1), (1, [10], 2, 5), (2, [5, 5], 2, 1)]


@pytest.mark.parametrize("dim,n_cells,order,out_dim", CASES)
def test_lagrange_basis_partition_of_unity(dim, n_cells, order, out_dim):
    mesh = _make_mesh(dim, n_cells)
    basis = _make_lagrange_basis(mesh, dim, order, out_dim)
    y = scimba.vmap(basis, in_axes=(0, 0))(mesh.cells_idx, mesh.evaluate_mesh_points())
    assert scimba.xp.allclose(scimba.xp.sum(y, axis=2), 1.0)


@pytest.mark.parametrize("dim,n_cells,order,out_dim", CASES[:2])
def test_lagrange_basis_q1_values_in_unit_interval(dim, n_cells, order, out_dim):
    mesh = _make_mesh(dim, n_cells)
    basis = _make_lagrange_basis(mesh, dim, order, out_dim)
    y = scimba.vmap(basis, in_axes=(0, 0))(mesh.cells_idx, mesh.evaluate_mesh_points())
    assert scimba.xp.all(y >= -1e-6)
    assert scimba.xp.all(y <= 1.0 + 1e-6)


@pytest.mark.parametrize("dim,n_cells,order,out_dim", CASES)
def test_lagrange_basis_at_the_cell_centre(dim, n_cells, order, out_dim):
    """One quadrature point per cell (the centre): the core's tensor rows there."""
    mesh = _make_mesh(dim, n_cells)
    basis = _make_lagrange_basis(mesh, dim, order, out_dim)
    y = scimba.vmap(basis, in_axes=(0, 0))(mesh.cells_idx, mesh.evaluate_mesh_points())
    assert mesh.ref_quad.n_points == 1
    centre = lagrange.tensor_rows(order, np.full((1, dim), 0.5))[0]
    assert np.allclose(np.asarray(y), centre[None, None, :, None])


@pytest.mark.parametrize("dim,n_cells,order,out_dim", CASES)
def test_lagrange_basis_derivative(dim, n_cells, order, out_dim):
    """Shape ``(cells, points, basis, out_dim, dim)`` and zero sum over the basis."""
    mesh = _make_mesh(dim, n_cells)
    basis = _make_lagrange_basis(mesh, dim, order, out_dim)
    dy = scimba.vmap(basis.derivative, in_axes=(0, 0))(
        mesh.cells_idx, mesh.evaluate_mesh_points()
    )
    nb_basis = (order + 1) ** dim
    shape = (mesh.n_cells_total, mesh.ref_quad.n_points, nb_basis, out_dim, dim)
    assert dy.shape == shape
    assert scimba.xp.allclose(scimba.xp.sum(dy, axis=2), 0.0, atol=1e-5)
