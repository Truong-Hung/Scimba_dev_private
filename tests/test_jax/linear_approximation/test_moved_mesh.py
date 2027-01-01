"""Meshes moved by a displacement or a velocity: exact on affine motions, reusable."""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.moved_mesh import flowed_mesh, moved_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_rectangle
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
A = np.array([[0.1, 0.2], [-0.05, 0.15]])
B = np.array([0.3, -0.2])
AREA = 25.0 * np.linalg.det(np.eye(2) + A)
QUAD = UnitSquareTensorized(dim=2, order=5)


def affine(x):
    """``A x + b``, on one point or a batch."""
    return x @ xp.asarray(A).T + xp.asarray(B)


def to_block(y):
    return 5.0 * y


def from_block(x):
    return x / 5.0


def area(mesh):
    if isinstance(mesh, BlockStructuredMesh):
        return sum(area(m) for m in mesh.meshes)
    return float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())


def structured(n=3):
    return Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=QUAD,
        mapping=Mapping([InvertibleFunction(to_block, from_block)]),
        is_identity_mapping=False,
    )


def unstructured(order=2):
    mesh = UnstructuredMesh.from_macro_mesh(
        macro_mesh_rectangle((0.0, 5.0), (0.0, 5.0), (3, 3), order=order), QUAD
    )
    mesh.label_boundary("south", lambda x: x[:, 1] < 1e-9)
    return mesh


def block():
    return BlockStructuredMesh(
        macro_mesh_rectangle((0.0, 5.0), (0.0, 5.0), (2, 2), order=1), 3, QUAD
    )


def projected(space):
    space.project(affine)
    return space


@pytest.mark.parametrize("build", [structured, unstructured, block])
def test_an_affine_callable_moves_every_mesh_class_exactly(build):
    mesh = build()
    moved = moved_mesh(mesh, affine)
    assert type(moved) is type(mesh)
    assert abs(area(moved) - AREA) < 1e-11 * AREA


def test_a_lagrange_field_moves_a_structured_mesh_exactly_and_inverts():
    mesh = structured()
    moved = moved_mesh(mesh, projected(lagrange_space(mesh, 2, 2, "field")))
    y = xp.asarray(np.random.default_rng(0).random((6, 2)))
    x0 = np.asarray(mesh.mapping.local_mapping(y))
    x1 = moved.mapping.local_mapping(y)
    assert (
        np.abs(np.asarray(x1) - x0 - np.asarray(affine(xp.asarray(x0)))).max() < 1e-13
    )
    assert np.abs(np.asarray(moved.mapping.local_inverse_mapping(x1) - y)).max() < 1e-12


def test_a_spline_field_moves_a_structured_mesh():
    mesh = structured(4)
    space = projected(spline_derham_space(mesh, "h1", 2, out_dim=2))
    assert abs(area(moved_mesh(mesh, space)) - AREA) < 1e-10 * AREA


@pytest.mark.parametrize("degree", [2, 3])
def test_a_lagrange_field_moves_an_unstructured_mesh(degree):
    """Degree 3 on a Q2 mesh raises the geometry to Q3; the side names follow."""
    mesh = unstructured()
    space = lagrange_space(mesh, degree, 2, "field", dof_map=UnstructuredNodalDofMap)
    moved = moved_mesh(mesh, projected(space))
    assert moved.order == degree
    assert abs(area(moved) - AREA) < 1e-11 * AREA
    assert set(moved.boundary_groups) == {"south"}
    south = np.asarray(moved.boundary_groups["south"])
    assert len(south) == len(mesh.boundary_groups["south"])
    if degree == 2:
        nodes = np.asarray(mesh.nodes)
        expected = nodes + np.asarray(affine(xp.asarray(nodes)))
        assert np.abs(np.asarray(moved.nodes) - expected).max() < 1e-12


def test_a_block_mesh_moves_patch_by_patch_with_its_fields():
    mesh = block()
    fields = [projected(lagrange_space(m, 2, 2, "field")) for m in mesh.meshes]
    moved = moved_mesh(mesh, fields)
    assert moved != mesh  # another geometry, another key
    assert abs(area(moved) - AREA) < 1e-11 * AREA


def _linear(x):
    return x[..., 0:1] + 2.0 * x[..., 1:2]


def test_a_moved_mesh_is_solved_on():
    """Q1 reproduces a linear harmonic function on the moved (sheared) grid."""
    moved = moved_mesh(structured(4), affine)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2))
    model.add_boundary_condition("boundary", Dirichlet(_linear))
    scheme = EllipticFEscheme(model, lagrange_space(moved, 1, 1, "scalar"))
    scheme = EllipticFEscheme.solve(scheme, max_iter=1)
    assert float(l2_error(scheme, _linear, relative=True)) < 1e-10


OMEGA = 0.3


def rotation(x):
    return OMEGA * xp.stack([-x[..., 1], x[..., 0]], -1)


@pytest.mark.parametrize("build", [structured, unstructured, block])
def test_the_rk4_flow_of_a_rotation_keeps_the_area(build):
    mesh = build()
    flowed = flowed_mesh(mesh, rotation, dt=0.1, n_steps=10)
    assert abs(area(flowed) - 25.0) < 1e-8


def test_the_flow_of_a_rotation_rotates_the_nodes_and_inverts():
    mesh = structured()
    flowed = flowed_mesh(mesh, rotation, dt=0.1, n_steps=10)
    y = xp.asarray([[0.4, 0.9]])
    x0 = np.asarray(mesh.mapping.local_mapping(y))[0]
    c, s = np.cos(OMEGA), np.sin(OMEGA)
    expected = np.array([[c, -s], [s, c]]) @ x0
    x1 = flowed.mapping.local_mapping(y)
    assert np.abs(np.asarray(x1)[0] - expected).max() < 1e-7
    assert np.abs(np.asarray(flowed.mapping.local_inverse_mapping(x1) - y)).max() < 1e-7


def test_a_fe_velocity_field_drives_the_flow():
    """A Lagrange field holding the rotation, evaluated by point location."""
    mesh = structured()
    velocity = lagrange_space(mesh, 1, 2, "field")
    velocity.project(rotation)
    flowed = flowed_mesh(mesh, velocity, dt=0.02, n_steps=5)
    assert abs(area(flowed) - 25.0) < 1e-8
