import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from tests.test_jax.helpers.linear_approximation import identity_mapping

xp = scimba.xp


@pytest.mark.parametrize("dim, n, order", [(1, 10, 2), (2, 3, 1)])
def test_taylor_basis_values_and_derivatives(dim, n, order):
    """``phi_0 = 1`` and the monomials are scaled by the cell size
    (``phi_(1,0) = (x - xc) / h``): first derivatives are ``1/h``, which keeps
    the matrix conditioned under refinement. 2D ordering: (0,0), (0,1), (1,0)..."""
    out_dim = 5
    mesh = Mesh(
        dim=dim,
        n_cells=[n] * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=1),
        mapping=identity_mapping(),
    )
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=out_dim,
        mesh=mesh,
        local_basis=lambda coords, i, m: local_taylor_basis(
            coords, i, m, order=order, out_dim=out_dim
        ),
        basis_type="vec",
    )
    points = mesh.evaluate_mesh_points()
    y = scimba.vmap(basis)(mesh.cells_idx, points)
    dy = scimba.vmap(basis.derivative)(mesh.cells_idx, points)
    shape = (mesh.n_cells_total, mesh.ref_quad.n_points, (order + 1) ** dim, out_dim)
    assert y.shape == shape and dy.shape == shape + (dim,)
    assert xp.allclose(y[:, :, 0], 1.0)
    assert xp.allclose(dy[:, :, 0], 0.0)
    # the first-order monomial along direction d is the (dim - d)-th mode
    for d in range(dim):
        mode = 1 if dim == 1 else 2 - d
        expected = scimba.at(xp.zeros(dim))[d].set(n)
        assert xp.allclose(dy[:, :, mode], expected)
