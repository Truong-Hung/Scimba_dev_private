"""Unstructured quadrilateral meshes: the same answers as the Cartesian ones.

The first test is the one that matters. A regular grid *described as
unstructured* must reproduce the Cartesian mesh exactly -- same points, same
weights, same solution, to machine precision. Anything mistranslated in the
reference-to-cell map, the Newton inverse, the quadrature or the DOF gluing
shows up there, on a case where the right answer is known independently.

The rest checks what only an unstructured mesh can do: curved cells, and a
domain that is not a box.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
    UnstructuredLagrangeDofMap,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

DIM = 2


def _cartesian(n_cells, quad):
    return Mesh(
        dim=DIM,
        n_cells=(n_cells, n_cells),
        ref_quad=quad,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _same_grid_unstructured(n_cells, quad, order=1, **kwargs):
    """The very same grid, written as a node list and a connectivity.

    Cell ordering follows ``unravel_index(idx, (n, n))`` and node ordering the
    tensor convention the Lagrange basis uses, so the two meshes agree cell for
    cell -- without which "identical results" would not be testable.
    """
    side = n_cells * order + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    cells = [
        [
            (r * order + a) * side + (c * order + b)
            for a, b in itertools.product(range(order + 1), repeat=2)
        ]
        for r in range(n_cells)
        for c in range(n_cells)
    ]
    return UnstructuredMesh(
        nodes=nodes, cells=np.array(cells), ref_quad=quad, order=order, **kwargs
    )


@pytest.mark.parametrize("n_cells", [2, 3])
@pytest.mark.parametrize("order", [1, 2])
def test_reproduces_the_cartesian_geometry(n_cells, order):
    """Maps, quadrature and geometry agree to machine precision."""
    quad = UnitSquareTensorized(dim=DIM, order=4)
    cartesian = _cartesian(n_cells, quad)
    unstructured = _same_grid_unstructured(n_cells, quad, order)

    reference = scimba.xp.asarray([[0.25, 0.75], [0.5, 0.5], [0.0, 1.0]])
    for cell in range(cartesian.n_cells_total):
        np.testing.assert_allclose(
            unstructured._unit_hypercube_to_cell(cell, reference),
            cartesian._unit_hypercube_to_cell(cell, reference),
            atol=1e-14,
        )
        weights_u, points_u = unstructured._local_weights_points(cell)
        weights_c, points_c = cartesian._local_weights_points(cell)
        np.testing.assert_allclose(weights_u, weights_c, atol=1e-14)
        np.testing.assert_allclose(points_u, points_c, atol=1e-14)
        np.testing.assert_allclose(
            unstructured.cell_centroid(cell), cartesian.cell_centroid(cell), atol=1e-14
        )
        np.testing.assert_allclose(
            unstructured.cell_extent(cell), cartesian.cell_extent(cell), atol=1e-14
        )


def test_newton_inverse_round_trips():
    """The inverse map is an inverse, on the points the assembly uses."""
    quad = UnitSquareTensorized(dim=DIM, order=4)
    mesh = _same_grid_unstructured(3, quad, order=1)
    for cell in (0, 4, 8):
        _, points = mesh._local_weights_points(cell)
        reference = mesh._cell_to_unit_hypercube(cell, points)
        np.testing.assert_allclose(
            mesh._unit_hypercube_to_cell(cell, reference), points, atol=1e-13
        )
        assert np.all(np.asarray(reference) >= -1e-12)
        assert np.all(np.asarray(reference) <= 1.0 + 1e-12)


def test_boundary_is_found_from_the_topology():
    """A boundary face is one belonging to a single cell -- no geometry used."""
    quad = UnitSquareTensorized(dim=DIM, order=3)
    n_cells = 4
    mesh = _same_grid_unstructured(n_cells, quad, order=1)
    variables = lagrange_space(
        mesh, 1, by_logical=False, dof_map=UnstructuredLagrangeDofMap
    )
    boundary = variables.boundary_dofs()
    positions = variables.boundary_dof_positions(boundary)

    assert len(boundary) == 4 * n_cells  # the perimeter of a (n+1)^2 node grid
    on_edge = np.isclose(positions, 0.0) | np.isclose(positions, 1.0)
    assert on_edge.any(axis=1).all()


def test_orphan_nodes_are_renumbered_away():
    """A node no cell uses must not become a DOF.

    Mesh files carry them -- the O-grid disk keeps its centre point that way --
    and giving one a DOF yields an empty row AND column, i.e. an exactly
    singular matrix. Nothing raises: the assembly is fine and only the solve
    returns NaN, far from the cause.
    """
    quad = UnitSquareTensorized(dim=DIM, order=3)
    mesh = _same_grid_unstructured(2, quad, order=1)
    # Append a node no cell references
    nodes = np.vstack([np.asarray(mesh.nodes), [[0.5, 0.5]]])
    polluted = UnstructuredMesh(
        nodes=nodes, cells=np.asarray(mesh.cells), ref_quad=quad, order=1
    )
    variables = lagrange_space(
        polluted, 1, by_logical=False, dof_map=UnstructuredLagrangeDofMap
    )
    assert variables.n_nodes_total == nodes.shape[0] - 1


def test_curved_cells_integrate_their_true_area():
    """A quarter disk as one Q2 cell: the curved edge is really curved.

    Straight-edged the cell would be a triangle of area 1/2; curved it is a
    quarter disk, pi/4. The measured area lands within a percent of pi/4 and
    nowhere near 1/2, which is what the isoparametric geometry buys.

    That remaining percent is not slack in the test: a Q2 edge is a *parabola*
    through three points, and a parabola through (1,0), (cos45, sin45), (0,1)
    is not the circle. Approximating the boundary to the element's own degree
    is the whole idea; degree 3 would tighten it and degree 1 would give 1/2.
    """
    quad = UnitSquareTensorized(dim=DIM, order=8)
    corner = np.array([0.0, 0.0])

    # Q2 nodes of a quarter disk, tensor order (i, j) -> i*(3)+j
    def arc(t):
        angle = 0.5 * np.pi * t
        return np.array([np.cos(angle), np.sin(angle)])

    nodes = []
    for i, s in enumerate((0.0, 0.5, 1.0)):
        for j, t in enumerate((0.0, 0.5, 1.0)):
            nodes.append((1 - s) * corner + s * arc(t))
    mesh = UnstructuredMesh(
        nodes=np.array(nodes), cells=np.arange(9)[None, :], ref_quad=quad, order=2
    )
    area = float(scimba.xp.sum(mesh._local_weights_points(0)[0]))
    assert abs(area - np.pi / 4) < 0.01, area
    assert abs(area - 0.5) > 0.2  # and nowhere near the straight-edged answer


def test_find_cell_index_matches_the_cartesian_one():
    """Point location agrees with the Cartesian one; without faces it refuses."""
    quad = UnitSquareTensorized(dim=DIM, order=3)
    expected = _cartesian(3, quad)
    points = scimba.xp.asarray([[0.1, 0.1], [0.5, 0.83], [0.99, 0.4], [0.34, 0.66]])
    mesh = _same_grid_unstructured(3, quad, order=1, build_faces=True)
    np.testing.assert_array_equal(
        np.asarray(mesh.find_cell_index(points)[1]).ravel(),
        np.asarray(expected.find_cell_index(points)[1]).ravel(),
    )
    faceless = _same_grid_unstructured(3, quad, order=1, build_faces=False)
    with pytest.raises(ValueError, match="build_faces=True"):
        faceless.find_cell_index(points)


# ── The operator, not the solution ───────────────────────────────────────────


def _laplacian_operator(mesh, order, dof_map):
    """The assembled Laplacian and its load, dense, from the blocks -- no solve."""
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(
            dim=DIM, f=lambda x: 2 * (x[0] * (1 - x[0]) + x[1] * (1 - x[1]))
        ),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    scheme = EllipticFEscheme(model, lagrange_space(mesh, order, dof_map=dof_map))
    dofsl = scheme._initial_dofs()
    blocks, residual = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        scheme, dofsl
    )
    values, rows, cols = EllipticFEscheme.coo_from_blocks(scheme, blocks)
    n = scimba.xp.size(dofsl)
    matrix = np.zeros((n, n))
    np.add.at(matrix, (np.asarray(rows), np.asarray(cols)), np.asarray(values))
    return matrix, np.asarray(residual).reshape(-1)


@pytest.mark.parametrize("order", [1, 2])
def test_the_assembled_operator_is_the_cartesian_one_up_to_numbering(order):
    """Same grid, same discrete operator: the DOF numbering differs, so what is
    compared is numbering-invariant -- the sorted spectrum of the stiffness
    matrix and its sorted diagonal, and the sorted load vector. (The solve this
    replaces compared the two solutions at points; the operator says the same
    thing before Newton and Krylov, to 1e-11.)
    """
    quad = UnitSquareTensorized(dim=DIM, order=4)
    a_c, b_c = _laplacian_operator(_cartesian(3, quad), order, LagrangeDofMap)
    a_u, b_u = _laplacian_operator(
        _same_grid_unstructured(3, quad, order), order, UnstructuredLagrangeDofMap
    )
    assert a_c.shape == a_u.shape
    np.testing.assert_allclose(np.sort(np.diag(a_u)), np.sort(np.diag(a_c)), atol=1e-11)
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvals(a_u).real),
        np.sort(np.linalg.eigvals(a_c).real),
        atol=1e-10,
    )
    np.testing.assert_allclose(np.sort(b_u), np.sort(b_c), atol=1e-12)
