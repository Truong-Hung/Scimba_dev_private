"""``TensorBasis``: a basis in ``x`` times a basis in ``v`` on a ``tensor_mesh``."""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

jax.config.update("jax_enable_x64", True)


def _mesh_1d(n, lo, hi, quad_order=4):
    return Mesh(
        dim=1,
        n_cells=(n,),
        ref_quad=UnitSquareTensorized(dim=1, order=quad_order),
        mapping=Mapping(
            mappings=[
                InvertibleFunction(
                    lambda x: lo + (hi - lo) * x, lambda y: (y - lo) / (hi - lo)
                )
            ]
        ),
    )


def _lagrange(mesh, order):
    return lagrange_basis(mesh, order)


def _taylor(mesh, order):
    return AnalyticBasis(
        nb_basis=(order + 1) ** mesh.dim,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda c, i, m: local_taylor_basis(c, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )


def _product(order=2, nx=3, nv=2):
    mesh_x, mesh_v = _mesh_1d(nx, 0.0, 2.0), _mesh_1d(nv, -1.0, 1.0)
    mesh = tensor_mesh(mesh_x, mesh_v, names=("x", "v"))
    return mesh_x, mesh_v, mesh


def test_cell_split_and_factor_order():
    """K = (K_x, K_v) with K = K_x * n_v + K_v; phi_i psi_j sits at i * nb_v + j."""
    mesh_x, mesh_v, mesh = _product(order=1, nx=3, nv=2)
    bx, bv = _lagrange(mesh_x, 1), _lagrange(mesh_v, 1)
    tensor = TensorBasis(bx, bv, mesh)
    k = 4  # -> (2, 0)
    kx, kv = tensor._split_cell(scimba.xp.asarray(k))
    assert (int(kx), int(kv)) == (2, 0)
    z = scimba.xp.array([[1.5, -0.7]])  # in cell x=2 ([4/3, 2]) and v=0 ([-1, 0])
    vals = tensor(k, z)[0, :, 0]
    phi, psi = bx(kx, z[:, :1])[0, :, 0], bv(kv, z[:, 1:])[0, :, 0]
    np.testing.assert_allclose(
        np.asarray(vals), np.asarray(scimba.xp.outer(phi, psi).reshape(-1))
    )


def test_different_kinds_per_factor_and_preimage_path():
    """Lagrange in x, Taylor in v; the preimage path agrees with the direct one."""
    mesh_x, mesh_v, mesh = _product(order=2)
    tensor = TensorBasis(_lagrange(mesh_x, 2), _taylor(mesh_v, 1), mesh)
    assert tensor.nb_basis == 3 * 2
    assert tensor.local_basis_by_logical is None  # Taylor has no logical evaluation
    both = TensorBasis(_lagrange(mesh_x, 2), _lagrange(mesh_v, 1), mesh)
    assert both.local_basis_by_logical is not None
    k = 3
    x_hat = scimba.xp.array([0.3, 0.6])
    # the forward cell map: unit cube -> logical cell -> mapping
    z = mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(k, x_hat[None, :]))[0]
    direct = both(k, z[None, :])[0]
    via = both.at_unit_cell_point(k, x_hat)(z)
    np.testing.assert_allclose(np.asarray(via), np.asarray(direct), atol=1e-12)


def test_derivative_is_the_product_rule():
    mesh_x, mesh_v, mesh = _product(order=2)
    tensor = TensorBasis(_lagrange(mesh_x, 2), _lagrange(mesh_v, 2), mesh)
    z = scimba.xp.array([[0.4, 0.3], [1.7, -0.2]])
    k = 1
    d = tensor.derivative(k, z)
    assert d.shape == (2, 9, 1, 2)
    fd = scimba.vmap(scimba.jacobian(lambda p: tensor(k, p[None, :])[0]))(z)
    np.testing.assert_allclose(np.asarray(d), np.asarray(fd))


def test_rejects_a_mismatched_product():
    mesh_x, mesh_v, mesh = _product()
    other = _mesh_1d(5, 0.0, 1.0)
    with pytest.raises(ValueError):
        TensorBasis(_lagrange(mesh_x, 1), _lagrange(other, 1), mesh)
