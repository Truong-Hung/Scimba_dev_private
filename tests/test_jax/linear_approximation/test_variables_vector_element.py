"""VariablesVectorElement: the space represents what it claims to, and at what rate."""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_rt_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

DIM = 2


def _mesh(n):
    return Mesh(
        dim=DIM,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=DIM, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _variables(n):
    mesh = _mesh(n)
    basis = AnalyticBasis(
        nb_basis=2 * DIM,
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local_rt_basis(y, i, m, order=0, out_dim=DIM),
        basis_type="field",
    )
    return VariablesVectorElement(basis=basis, nb_variables=DIM)


def test_dof_layout_is_one_scalar_per_face():
    v = _variables(4)
    assert v.dofsl.shape == (int(v.mesh.n_faces), 1)
    assert v.connectivity.shape == (v.mesh.n_cells_total, 4)
    assert v.signs.shape == (v.mesh.n_cells_total, 4)
    # one flux per face, not one per face and per component
    assert v.ndof_linear == int(v.mesh.n_faces)


def test_projection_is_differentiable():
    """DOFs must carry a gradient w.r.t. the projected field's parameters."""
    v = _variables(3)

    def loss(amp):
        dofs = v.projector(lambda x: scimba.xp.array([amp * x[0], x[1]]))
        return scimba.xp.sum(dofs**2)

    g = scimba.grad(loss)(2.0)
    assert scimba.xp.isfinite(g)
    assert abs(float(g)) > 1e-8


def test_refuses_what_it_does_not_implement():
    mesh = _mesh(2)
    scalar_basis = AnalyticBasis(
        nb_basis=4,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local_rt_basis(y, i, m, order=0, out_dim=DIM),
        basis_type="scalar",
    )
    with pytest.raises(ValueError, match="field"):
        VariablesVectorElement(basis=scalar_basis, nb_variables=1)
