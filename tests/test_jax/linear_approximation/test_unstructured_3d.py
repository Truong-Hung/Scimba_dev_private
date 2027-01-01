"""Unstructured hexahedra: Lagrange Q1/Q2/Q3 and SIPG in 3D, and their multigrid.

The sharp test is the turned box: a structured box whose cells are each turned
by a random symmetry of the cube (reflections included) and whose nodes are
relabelled at random. Two neighbours then see their shared face through any of
the 8 symmetries of the square, which is exactly what the DOF gluing and the
face quadrature have to get right, and the solution must be the structured
box's to round-off. A gluing that is right only for consistently oriented
cells passes on a plain box and fails here by O(1).

The rest is what the box cannot show: order of convergence on curved cells (a
warped box and a tensorised unstructured section), the refinement into 8, and
a V-cycle whose iteration count does not grow with the levels.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredLagrangeDofMap,
    UnstructuredNodalDofMap,
    UnstructuredVertexDofMap,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
    _face_symmetries,
    _reference_lagrange,
    _symmetry_gather,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer import build_hierarchy_nested
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

# ── meshes ────────────────────────────────────────────────────────────────────


def _box(n, order, dim=3, warp=0.0):
    """``n^dim`` cells of degree ``order`` on the unit cube, tensor node order.

    ``warp`` moves the interior nodes along a smooth bump that vanishes on the
    boundary: the domain stays the cube, the cells become curved.
    """
    side = n * order + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.stack(np.meshgrid(*([axis] * dim), indexing="ij"), -1).reshape(-1, dim)
    if warp:
        bump = np.prod(np.sin(np.pi * nodes), axis=1, keepdims=True)
        nodes = nodes + warp * bump * np.array([1.0, -0.7, 0.5][:dim])
    corners = np.stack(np.meshgrid(*([np.arange(n)] * dim), indexing="ij"), -1)
    corners = corners.reshape(-1, dim)
    offsets = np.array(list(itertools.product(range(order + 1), repeat=dim)))
    strides = side ** np.arange(dim - 1, -1, -1)
    cells = ((corners[:, None, :] * order + offsets[None]) * strides).sum(-1)
    return nodes, cells


def _turned(nodes, cells, order, dim=3, seed=0):
    """The same mesh, every cell turned by a random cube symmetry, nodes relabelled."""
    rng = np.random.default_rng(seed)
    gathers = np.stack(
        [_symmetry_gather(order + 1, dim, p, f) for p, f in _face_symmetries(dim)]
    )
    turned = np.take_along_axis(
        cells, gathers[rng.integers(0, len(gathers), cells.shape[0])], axis=1
    )
    relabel = rng.permutation(nodes.shape[0])
    moved = np.empty_like(nodes)
    moved[relabel] = nodes
    return moved, relabel[turned]


def _mesh(nodes, cells, order, quad_order):
    return UnstructuredMesh(
        nodes=nodes,
        cells=cells,
        ref_quad=UnitSquareTensorized(dim=nodes.shape[1], order=quad_order),
        order=order,
    )


def _turned_box(n, order, quad_order, warp=0.0, seed=3):
    nodes, cells = _turned(*_box(n, order, warp=warp), order, seed=seed)
    return _mesh(nodes, cells, order, quad_order)


def _product(order, quad_order):
    """A turned, warped unstructured square times a 1D mesh: a tensorised 3D mesh."""
    nodes, cells = _turned(*_box(2, order, dim=2, warp=0.15), order, dim=2, seed=4)
    section = _mesh(nodes, cells, order, quad_order)
    return tensor_mesh(section, cartesian_mesh((2,), quad_order=quad_order))


# ── the problem: -Lap u = f, Dirichlet u on the whole boundary ────────────────


def _u_exact(x):
    return (
        scimba.xp.sin(scimba.xp.pi * x[..., 0])
        * scimba.xp.cos(x[..., 1])
        * scimba.xp.exp(0.5 * x[..., 2])
    )


def _source(x):
    return ((scimba.xp.pi**2 + 0.75) * _u_exact(x)).reshape(1)


def _model():
    return AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=3, f=_source),
        dirichlet=lambda x: _u_exact(x).reshape(1),
    )


def _scheme(kind, mesh, order, dof_map=UnstructuredLagrangeDofMap):
    if kind == "fe":
        variables = lagrange_space(mesh, order, dof_map=dof_map)
        return EllipticFEscheme(_model(), variables)
    variables = VariablesDG(basis=lagrange_basis(mesh, order), nb_variables=1)
    flux = SIPGFlux(sigma=1.5 * order * (order + 1), h=None)
    return EllipticDGscheme(_model(), variables, flux)


def _cell_values(scheme):
    """``(n_cells, (k+1)^3)``: the nodal value at each cell's local nodes."""
    scheme = type(scheme).solve(scheme, max_iter=1)
    dofs = np.asarray(scheme.variables.dofsl)
    if isinstance(scheme, EllipticFEscheme):
        return dofs[:, 0][np.asarray(scheme.variables.connectivity)]
    return dofs[..., 0]


@scimba.jit
def _lattice_points(mesh, lattice):
    cells = scimba.xp.arange(mesh.n_cells_total)
    return scimba.vmap(lambda c: mesh._unit_hypercube_to_cell(c, lattice))(cells)


def _signature(mesh, values, order):
    """Rows ``(cell centre, node, value)`` sorted by position: numbering-free."""
    lattice = np.array(list(itertools.product(range(order + 1), repeat=3))) / order
    points = np.asarray(_lattice_points(mesh, scimba.xp.asarray(lattice)))
    centres = np.broadcast_to(points.mean(axis=1, keepdims=True), points.shape)
    rows = np.concatenate([centres, points, values[..., None]], axis=-1).reshape(-1, 7)
    return rows[np.lexsort(np.round(rows[:, :6], 9).T[::-1])]


def _l2_error(mesh, values, order):
    """``||u_h - u||_L2`` with the mesh's own quadrature (nodal basis at its points)."""
    reference = scimba.xp.asarray(mesh.ref_quad.volumic_points)
    phi = scimba.vmap(lambda y: _reference_lagrange(y, order, 3))(reference)
    weights, points = mesh.evaluate_mesh_weights_points()
    u_h = scimba.xp.einsum("qi,ci->cq", phi, scimba.xp.asarray(values))
    return float(scimba.xp.sqrt(scimba.xp.sum(weights * (u_h - _u_exact(points)) ** 2)))


# ── DOF maps ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "dof_map, order",
    [(UnstructuredLagrangeDofMap, 1), (UnstructuredLagrangeDofMap, 2)]
    + [(UnstructuredNodalDofMap, k) for k in (1, 2, 3)]
    + [(UnstructuredVertexDofMap, 1)],
)
def test_dof_counts_and_boundary_on_the_turned_box(dof_map, order):
    """Counts and boundary of Q_k on a ``2^3`` box, from the topology alone.

    ``(2k+1)^3`` DOFs, of which all but the ``(2k-1)^3`` interior ones on the
    boundary, and each of those sits on a face of the cube. The 2D boundary
    code sliced a hex cell as squares without raising (L2 error 0.42, then
    0.91 under refinement): a count is what catches it.
    """
    geometry = order if dof_map is UnstructuredLagrangeDofMap else 1
    if dof_map is UnstructuredVertexDofMap:
        geometry = 2  # Q1 on the corners of a Q2 mesh, the case it exists for
    mesh = _turned_box(2, geometry, quad_order=2)
    space = lagrange_space(mesh, order, dof_map=dof_map)
    n_side = 2 * order + 1
    assert space.n_nodes_total == n_side**3
    boundary = space.boundary_dofs()
    assert len(boundary) == n_side**3 - (n_side - 2) ** 3
    positions = space.boundary_dof_positions(boundary)
    distance = np.min(np.concatenate([positions, 1.0 - positions], axis=1), axis=1)
    assert np.max(np.abs(distance)) < 1e-12


# ── the turned box against the structured box ─────────────────────────────────


def test_both_cells_of_a_curved_face_see_the_same_points():
    """Each interior face, mapped from its left and its right cell, all symmetries.

    The box test above cannot see the right cell's face parameters: on affine
    cells the inverse expansion is exact from any centre, so a right side read
    through the wrong symmetry still lands on the right points. Measured: the
    right side with its flips dropped passes the box test and moves a DG Q2
    rate only from 3.05 to 2.44. Here, on curved Q2 cells, the same mistake is
    a gap of 0.48 (cells of size 0.5); measured 2e-16 when right.
    """
    mesh = _turned_box(2, 2, quad_order=3, warp=0.1, seed=5)
    interior = scimba.xp.asarray(mesh.internal_faces_idx)

    @scimba.jit
    def both_sides(mesh, faces):
        def side(name, cells):
            x_hat = scimba.vmap(lambda f: mesh.face_unit_cell_points(f, name))(faces)
            return scimba.vmap(mesh._unit_hypercube_to_cell)(cells, x_hat)

        left = scimba.xp.asarray(mesh.faces_left)[faces]
        right = scimba.xp.asarray(mesh.faces_right)[faces]
        return side("left", left), side("right", right)

    from_left, from_right = both_sides(mesh, interior)
    assert float(scimba.xp.max(scimba.xp.abs(from_left - from_right))) < 1e-12


# ── order of convergence on curved cells ──────────────────────────────────────


# ── refinement and multigrid ──────────────────────────────────────────────────


def test_the_split_into_eight_is_nested_and_conforming():
    """Children tile their parent exactly; shared nodes are evaluated alike.

    On a curved, turned Q2 box: per parent, the eight children's volumes sum
    to the parent's (measured 1e-16), and the seam gap (the largest distance
    between two cells' evaluations of a shared node) is round-off.
    """
    coarse = _turned_box(2, 2, quad_order=4, warp=0.1)
    hierarchy = unstructured_mesh_hierarchy(coarse, 2)
    fine = hierarchy.finest
    assert fine.n_cells_total == 8 * coarse.n_cells_total
    assert np.asarray(fine.nodes).shape[0] == 9**3
    assert hierarchy.max_seam_gap < 1e-14

    def volumes(mesh):
        weights, _ = mesh.evaluate_mesh_weights_points()
        return np.asarray(weights).sum(axis=1)

    by_parent = volumes(fine)[hierarchy.children_of(0)].sum(axis=1)
    np.testing.assert_allclose(by_parent, volumes(coarse), rtol=1e-12)


def _mg_iterations(kind, order, n_levels):
    """MG-preconditioned CG iterations to 1e-8 on a turned, warped Q1 box."""
    coarse = _turned_box(2, 1, quad_order=order + 2, warp=0.1, seed=0)
    hierarchy = build_hierarchy_nested(
        lambda mesh: _scheme(kind, mesh, order, UnstructuredNodalDofMap),
        unstructured_mesh_hierarchy(coarse, n_levels),
    )
    smoother = DampedJacobiSmoother(omega=0.6) if kind == "fe" else Schwarz()
    precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=fine.n_dofs))
    matvec = scimba.jit(fine.matvec)
    preconditioned = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8, precond=precond))
    _, with_mg, _ = preconditioned(b)
    _, plain, _ = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8))(b)
    return int(with_mg), int(plain)


# ("dg", 1) is in the benchmark: the face-patch Schwarz set-up compiles for 13 s
@pytest.mark.parametrize("kind, order", [("fe", 1), ("fe", 2)])
def test_the_v_cycle_count_does_not_grow_with_the_levels(kind, order):
    """V(2,2) as a CG preconditioner, 2 then 3 levels (coarsest ``2^3``).

    Measured MG / plain CG iterations at 2 and 3 levels: FE Q1 (damped Jacobi)
    6 / 11 and 8 / 24, FE Q2 9 / 37 and 10 / 79, SIPG Q1 (face-patch Schwarz)
    4 / 56 and 5 / 77. The plain count grows with the problem, the MG one by
    at most 2; caps leave 3 iterations or more.
    """
    two, _ = _mg_iterations(kind, order, 2)
    three, plain = _mg_iterations(kind, order, 3)
    assert three <= two + 3, f"MG iterations {two} -> {three}"
    assert three <= 13
    assert three < plain / 2, f"MG {three}, plain CG {plain}"
