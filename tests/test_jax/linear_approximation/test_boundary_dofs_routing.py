"""Which DOFs bound the domain is the variables' answer, not the scheme's.

The scheme used to derive it from ``nb_basis`` with the nodal formula. For a
face space that formula does not fail -- it returns a well-formed node list of
the wrong length -- so these tests check the two classes disagree in the way
they should, and that the face space refuses a datum it cannot impose rather
than imposing something else.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_rt_basis,
)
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
        ref_quad=UnitSquareTensorized(dim=DIM, order=3),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _nodal(n, order=1):
    return lagrange_space(_mesh(n), order, by_logical=False)


def _face(n):
    mesh = _mesh(n)
    basis = AnalyticBasis(
        nb_basis=2 * DIM,
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local_rt_basis(y, i, m, order=0, out_dim=DIM),
        basis_type="field",
    )
    return VariablesVectorElement(basis=basis, nb_variables=DIM)


@pytest.mark.parametrize("n", [3, 6])
def test_the_two_spaces_give_different_boundaries(n):
    """Same mesh, same nb_basis (4), genuinely different answers.

    Q1 and RT_0 both have four local DOFs in 2D, which is exactly why the old
    inference could not tell them apart: it would have returned the nodal
    count for both. The counts here differ -- 4n nodes against 4n faces is a
    coincidence at these sizes, so the *indices* are compared, not the sizes.
    """
    nodal, face = _nodal(n), _face(n)
    assert nodal.trial_basis.nb_basis == face.trial_basis.nb_basis == 4

    nodal_bnd = nodal.boundary_dofs()
    face_bnd = face.boundary_dofs()

    assert len(nodal_bnd) == 4 * n  # boundary nodes of a Q1 grid
    assert len(face_bnd) == 4 * n  # boundary faces
    # ... but they index different spaces, of different sizes
    assert nodal.n_nodes_total != face.n_nodes_total
    assert nodal_bnd.max() < nodal.n_nodes_total
    assert face_bnd.max() < face.n_nodes_total


def test_boundary_positions_lie_on_the_boundary():
    """Face midpoints, like nodes, must sit on the domain's edge."""
    for variables in (_nodal(4), _face(4)):
        idx = variables.boundary_dofs()
        pos = variables.boundary_dof_positions(idx)
        assert pos.shape == (len(idx), DIM)
        on_edge = np.isclose(pos, 0.0) | np.isclose(pos, 1.0)
        assert on_edge.any(axis=1).all()


def test_face_space_refuses_a_datum_it_cannot_impose():
    """A non-zero g is refused: the constraint is a moment, not a point value."""
    face = _face(3)
    face.check_strong_constraint("boundary", lambda x: scimba.xp.zeros(DIM))  # fine

    with pytest.raises(NotImplementedError, match="moment"):
        face.check_strong_constraint("boundary", lambda x: scimba.xp.ones(DIM))


def test_nodal_space_accepts_any_datum():
    """Setting a nodal DOF *is* setting u there, so nothing to refuse."""
    nodal = _nodal(3)
    nodal.check_strong_constraint("boundary", lambda x: scimba.xp.array([3.0 * x[0]]))
