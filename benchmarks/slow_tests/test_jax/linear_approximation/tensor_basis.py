"""Slow runs moved from tests/test_jax/linear_approximation/test_tensor_basis.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_tensor_basis import _lagrange, _product

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG


def bench_lagrange_x_lagrange_spans_the_2d_lagrange_space():
    """Products of 1D Lagrange = the 2D Lagrange space: same projection."""
    order = 2
    mesh_x, mesh_v, mesh = _product(order)
    tensor = TensorBasis(_lagrange(mesh_x, order), _lagrange(mesh_v, order), mesh)
    full = lagrange_basis(mesh, order, by_logical=False)
    assert tensor.nb_basis == full.nb_basis == 9

    def g(pts):
        return scimba.xp.sin(pts[:, :1]) * scimba.xp.exp(pts[:, 1:2])

    var_t, var_f = (
        VariablesDG(basis=tensor, nb_variables=1),
        VariablesDG(basis=full, nb_variables=1),
    )
    var_t.dofsl, var_f.dofsl = var_t.projector(g), var_f.projector(g)
    pts = scimba.random.uniform(scimba.random.key(0), (50, 2)) * scimba.xp.array(
        [2.0, 2.0]
    ) + scimba.xp.array([0.0, -1.0])
    np.testing.assert_allclose(
        np.asarray(var_t.evaluate(pts)), np.asarray(var_f.evaluate(pts)), rtol=1e-10
    )
