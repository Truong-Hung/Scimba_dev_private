"""Lowest-order Raviart-Thomas: the properties that make the space conforming.

Nothing here checks a recorded value. Each test states a property RT_0 must
have -- unit flux on its own face, zero on the others, one normal component
seen identically by two neighbouring cells -- so a wrong Piola or a wrong sign
fails on meaning rather than on a digit.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_rt_basis,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import FaceDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

DIM = 2
# Local face order of local_rt_basis / FaceDofMap: (-x, +x, -y, +y)
OUTWARD = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])


def _identity_mapping():
    return Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def _stretch_mapping():
    """Affine, anisotropic: Piola matters here, plain evaluation would not."""
    return Mapping(
        mappings=[
            InvertibleFunction(
                lambda x: scimba.xp.array([3.0 * x[0], 0.5 * x[1]]),
                lambda y: scimba.xp.array([y[0] / 3.0, 2.0 * y[1]]),
            )
        ]
    )


def _mesh(n, mapping=None):
    return Mesh(
        dim=DIM,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=DIM, order=4),
        mapping=mapping if mapping is not None else _identity_mapping(),
    )


def _basis(mesh):
    return AnalyticBasis(
        nb_basis=2 * DIM,
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local_rt_basis(y, i, m, order=0, out_dim=DIM),
        basis_type="field",
    )


def _face_flux(mesh, cell, face, n_quad=40, order=0):
    """Flux of each shape function through one face of one cell.

    Integrated in the physical domain: points are placed along the physical
    face, and the length element comes from the physical endpoints, so a wrong
    Piola shows up as a wrong flux.
    """
    # Reference-square parametrisation of the face, then push to physical
    t = (np.arange(n_quad) + 0.5) / n_quad
    ref = np.zeros((n_quad, DIM))
    axis, side = face // 2, face % 2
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
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(normal, OUTWARD[face]) < 0:  # orient outward
        normal = -normal

    vals = scimba.vmap(
        lambda p: local_rt_basis(p, cell, mesh, order=order, out_dim=DIM)
    )(scimba.xp.asarray(phys))  # (n_quad, 4, dim)
    return np.asarray(vals) @ normal * length / n_quad  # (n_quad, 4) -> sum below


@pytest.mark.parametrize("n_cells", [1, 3])
@pytest.mark.parametrize("mapped", [False, True])
def test_unisolvence(n_cells, mapped):
    """phi_j has unit outward flux through face j and none through the others."""
    mesh = _mesh(n_cells, _stretch_mapping() if mapped else None)
    cell = mesh.n_cells_total // 2
    fluxes = np.stack(
        [_face_flux(mesh, cell, f).sum(axis=0) for f in range(4)]
    )  # (face, basis)
    np.testing.assert_allclose(fluxes, np.eye(4), atol=1e-6)


@pytest.mark.parametrize("mapped", [False, True])
def test_normal_component_is_single_valued(mapped):
    """Two cells sharing a face must agree on u.n once signs are applied.

    Give the shared face DOF the value 1 and every other DOF 0; the normal
    component seen from the left cell and from the right cell must coincide.
    This is the property the whole construction exists for, and it is exactly
    what a dropped sign destroys.
    """
    mesh = _mesh(3, _stretch_mapping() if mapped else None)
    table = FaceDofMap(_basis(mesh)).build()
    conn = np.asarray(table.connectivity)
    signs = np.asarray(table.signs)

    left, right = 1 * 3 + 1, 2 * 3 + 1  # cells (1,1) and (2,1)
    shared = conn[left, 1]  # +x face of the left cell
    assert shared == conn[right, 0]  # is the -x face of the right cell

    dofs = np.zeros(table.n_dofs_total)
    dofs[shared] = 1.0

    # A point in the middle of the shared face, in physical coordinates
    ref_mid = scimba.xp.array([[1.0, 0.5]])
    pt = mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(left, ref_mid))[0]

    def u_from(cell):
        phi = local_rt_basis(pt, cell, mesh, order=0, out_dim=DIM)  # (4, dim)
        theta = dofs[conn[cell]] * signs[cell]  # (4,)
        return scimba.xp.einsum("i,iv->v", scimba.xp.asarray(theta), phi)

    normal = np.array([1.0, 0.0])  # face normal to x, any orientation will do
    u_left, u_right = u_from(left), u_from(right)
    np.testing.assert_allclose(
        float(scimba.xp.dot(u_left, normal)),
        float(scimba.xp.dot(u_right, normal)),
        atol=1e-6,
    )
    # The shared value is the DOF itself, not merely equal on both sides: a
    # pair of signs both wrong would keep the two sides equal to each other.
    assert abs(float(scimba.xp.dot(u_left, normal))) > 0.1


def test_dof_map_agrees_with_mesh_neighbours():
    """connectivity must match the face->cells table the DG assembly uses."""
    mesh = _mesh(4)
    table = FaceDofMap(_basis(mesh)).build()
    conn = np.asarray(table.connectivity)

    all_faces = np.arange(int(mesh.n_faces))
    left, right = mesh.face_neighbors_numpy(all_faces)

    for cell in range(mesh.n_cells_total):
        # the cell's -x / -y faces have it as their RIGHT neighbour, its
        # +x / +y faces have it as their LEFT one
        assert right[conn[cell, 0]] == cell
        assert left[conn[cell, 1]] == cell
        assert right[conn[cell, 2]] == cell
        assert left[conn[cell, 3]] == cell


@pytest.mark.parametrize("n_cells", [2, 5])
def test_boundary_dofs_are_the_faces_with_a_single_neighbour(n_cells):
    """Cross-checked against the mesh, not against the same tensor arithmetic.

    A face bounds the domain exactly when one of its two neighbours is outside,
    which the mesh already knows; deriving the boundary list a second way from
    ``faces_stride`` and agreeing with it is what makes the check worth
    anything.
    """
    mesh = _mesh(n_cells)
    dof_map = FaceDofMap(_basis(mesh))
    bnd = dof_map.boundary_dofs()

    left, right = mesh.face_neighbors_numpy(np.arange(int(mesh.n_faces)))
    n_cells_total = mesh.n_cells_total
    outside = (
        (left < 0) | (right < 0) | (left >= n_cells_total) | (right >= n_cells_total)
    )
    np.testing.assert_array_equal(np.sort(bnd), np.sort(np.where(outside)[0]))


def test_the_four_sides_partition_the_boundary():
    """No DOF on two sides at once -- unlike nodal corners, which are on both.

    A consequence of the DOF being attached to a face rather than to a point:
    there are no corners in a face space, so a per-side constraint cannot
    conflict with another side's.
    """
    mesh = _mesh(4)
    dof_map = FaceDofMap(_basis(mesh))
    sides = [dof_map.boundary_dofs(s) for s in ("west", "east", "south", "north")]
    union = np.concatenate(sides)

    assert len(np.unique(union)) == len(union)  # no DOF counted twice
    np.testing.assert_array_equal(np.sort(union), np.sort(dof_map.boundary_dofs()))


def test_signs_are_opposite_across_a_shared_face():
    mesh = _mesh(3)
    table = FaceDofMap(_basis(mesh)).build()
    conn, signs = np.asarray(table.connectivity), np.asarray(table.signs)
    for cell in range(mesh.n_cells_total):
        for local, other_local in ((1, 0), (3, 2)):  # +x/-x, +y/-y
            face = conn[cell, local]
            nb = np.where(conn[:, other_local] == face)[0]
            if scimba.xp.size(nb):  # interior face
                assert signs[cell, local] == -signs[nb[0], other_local]


def test_differentiable_through_a_learnable_mapping():
    """The gradient must reach the mapping's parameters.

    A Piola built from a host-side determinant would still return the right
    values here and a gradient of zero -- which is why this asserts a nonzero,
    finite gradient rather than merely that no exception is raised.
    """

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
        return scimba.xp.sum(local_rt_basis(pt, 1, mesh, order=0, out_dim=DIM) ** 2)

    grad = scimba.grad(basis_sum)(2.0)
    assert scimba.xp.isfinite(grad)
    assert abs(float(grad)) > 1e-8


def test_rejects_unsupported_configurations():
    mesh = _mesh(2)
    pt = scimba.xp.array([0.25, 0.25])
    # A field basis must have as many components as the space has dimensions
    with pytest.raises(ValueError):
        local_rt_basis(pt, 0, mesh, order=0, out_dim=1)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_higher_order_keeps_unit_flux_on_its_own_face(order):
    """The k+1 face DOFs of face j integrate to delta on the FIRST moment.

    Only the constant moment is checked here, which is what a flux through the
    face means; the full duality (every moment against every shape function) is
    tested on the reference cell, where it is defined, in
    ``test_rt_reference_element.py``.
    """
    mesh = _mesh(3)
    cell = mesh.n_cells_total // 2
    n_dofs = rt_dof_layout(order).nb_local_dofs(DIM)
    per_face = order + 1

    for face in range(4):
        flux = _face_flux(mesh, cell, face, order=order).sum(axis=0)
        assert flux.shape == (n_dofs,)
        # the constant-moment DOF of this face carries the whole flux
        np.testing.assert_allclose(flux[face * per_face], 1.0, atol=1e-6)
        # the other faces' constant-moment DOFs carry none
        for other in range(4):
            if other != face:
                np.testing.assert_allclose(flux[other * per_face], 0.0, atol=1e-6)
