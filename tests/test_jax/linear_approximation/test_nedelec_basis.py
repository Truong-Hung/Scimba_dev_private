"""Lowest-order Nédélec, 2D: same DOFs as RT, the other conformity.

The point of these tests is as much the element as the abstraction: Nédélec
goes through the very same FaceDofMap and the very same VariablesVectorElement
as Raviart-Thomas, with only ``local_basis`` swapped. Anything that needed a
new class here would mean the DOF/expansion split was drawn in the wrong place.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_nedelec_basis,
    local_rt_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import FaceDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

DIM = 2
# Tangent of each local edge, R applied to the outward normal: R(a,b) = (-b,a)
TANGENT = np.array([[0.0, -1.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])


def _mesh(n, mapping=None):
    if mapping is None:
        mapping = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])
    return Mesh(
        dim=DIM,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=DIM, order=4),
        mapping=mapping,
    )


def _stretch():
    return Mapping(
        mappings=[
            InvertibleFunction(
                lambda x: scimba.xp.array([3.0 * x[0], 0.5 * x[1]]),
                lambda y: scimba.xp.array([y[0] / 3.0, 2.0 * y[1]]),
            )
        ]
    )


def _basis(mesh, local):
    return AnalyticBasis(
        nb_basis=2 * DIM,
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local(y, i, m, order=0, out_dim=DIM),
        basis_type="field",
    )


def _edge_circulation(mesh, cell, edge, n_quad=40):
    """Circulation of each shape function along one edge of one cell."""
    t = (np.arange(n_quad) + 0.5) / n_quad
    ref = np.zeros((n_quad, DIM))
    axis, side = edge // 2, edge % 2
    ref[:, axis] = float(side)
    ref[:, 1 - axis] = t
    phys = np.asarray(
        mesh.mapping.local_mapping(
            mesh._unit_hypercube_to_cell(cell, scimba.xp.asarray(ref))
        )
    )

    ends = np.zeros((2, DIM))
    ends[:, axis] = float(side)
    ends[:, 1 - axis] = [0.0, 1.0]
    ends_phys = np.asarray(
        mesh.mapping.local_mapping(
            mesh._unit_hypercube_to_cell(cell, scimba.xp.asarray(ends))
        )
    )
    length = np.linalg.norm(ends_phys[1] - ends_phys[0])
    tangent = (ends_phys[1] - ends_phys[0]) / length
    if np.dot(tangent, TANGENT[edge]) < 0:
        tangent = -tangent

    vals = scimba.vmap(
        lambda p: local_nedelec_basis(p, cell, mesh, order=0, out_dim=DIM)
    )(scimba.xp.asarray(phys))
    return (np.asarray(vals) @ tangent * length / n_quad).sum(axis=0)


@pytest.mark.parametrize("mapped", [False, True])
def test_unisolvence_in_circulation(mapped):
    """N_j has unit circulation along edge j and none along the others."""
    mesh = _mesh(3, _stretch() if mapped else None)
    cell = mesh.n_cells_total // 2
    circ = np.stack([_edge_circulation(mesh, cell, e) for e in range(4)])
    np.testing.assert_allclose(circ, np.eye(4), atol=1e-6)


@pytest.mark.parametrize("mapped", [False, True])
def test_is_the_quarter_turn_of_rt_under_any_mapping(mapped):
    """Nédélec = R applied to RT, mapped or not -- and that checks both Piolas.

    The two transforms are genuinely different formulas, yet in 2D they commute
    with the quarter turn: for any 2x2 J,

        J^{-T} R = (1/det J) R J

    (from adj(J) = R^T J^T R and R^T = -R), which is the rot/div duality of the
    plane. So "rotate the contravariant push-forward" and "covariantly push
    forward the rotated reference function" agree identically. Get either Piola
    wrong -- swap them, drop the determinant, transpose the wrong factor -- and
    the two sides part company, under the stretched mapping if not the
    identity. The equality is therefore a much sharper check than either basis
    alone, which is why it is asserted rather than the inequality one might
    expect from two different formulas.
    """
    mesh = _mesh(2, _stretch() if mapped else None)
    cell = 1
    pt = mesh.mapping.local_mapping(
        mesh._unit_hypercube_to_cell(cell, scimba.xp.array([[0.3, 0.7]]))
    )[0]
    rt = np.asarray(local_rt_basis(pt, cell, mesh, order=0, out_dim=DIM))
    ned = np.asarray(local_nedelec_basis(pt, cell, mesh, order=0, out_dim=DIM))
    rotated = np.stack([-rt[:, 1], rt[:, 0]], axis=1)
    np.testing.assert_allclose(ned, rotated, atol=1e-6)


def test_tangential_component_is_single_valued():
    """Two cells sharing an edge agree on u.t -- the H(curl) property.

    The RT counterpart of this test checks the *normal* component. Same DOFs,
    same signs, different thing kept continuous.
    """
    mesh = _mesh(3)
    table = FaceDofMap(_basis(mesh, local_nedelec_basis)).build()
    conn, signs = np.asarray(table.connectivity), np.asarray(table.signs)

    left, right = 1 * 3 + 1, 2 * 3 + 1
    shared = conn[left, 1]
    assert shared == conn[right, 0]

    dofs = np.zeros(table.n_dofs_total)
    dofs[shared] = 1.0

    pt = mesh.mapping.local_mapping(
        mesh._unit_hypercube_to_cell(left, scimba.xp.array([[1.0, 0.5]]))
    )[0]

    def u_from(cell):
        phi = local_nedelec_basis(pt, cell, mesh, order=0, out_dim=DIM)
        return scimba.xp.einsum(
            "i,iv->v", scimba.xp.asarray(dofs[conn[cell]] * signs[cell]), phi
        )

    tangent = np.array([0.0, 1.0])  # the shared edge is vertical
    u_left, u_right = u_from(left), u_from(right)
    np.testing.assert_allclose(
        float(scimba.xp.dot(u_left, tangent)),
        float(scimba.xp.dot(u_right, tangent)),
        atol=1e-6,
    )
    assert abs(float(scimba.xp.dot(u_left, tangent))) > 0.1


def test_differentiable_through_a_learnable_mapping():
    def basis_sum(scale):
        mapping = Mapping(
            mappings=[
                InvertibleFunction(
                    lambda x, _s=scale: scimba.xp.array([_s * x[0], x[1]]),
                    lambda y, _s=scale: scimba.xp.array([y[0] / _s, y[1]]),
                )
            ]
        )
        mesh = _mesh(2, mapping)
        pt = mesh.mapping.local_mapping(
            mesh._unit_hypercube_to_cell(1, scimba.xp.array([[0.3, 0.7]]))
        )[0]
        return scimba.xp.sum(
            local_nedelec_basis(pt, 1, mesh, order=0, out_dim=DIM) ** 2
        )

    grad = scimba.grad(basis_sum)(2.0)
    assert scimba.xp.isfinite(grad)
    assert abs(float(grad)) > 1e-8
