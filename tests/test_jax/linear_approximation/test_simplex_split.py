"""Simplices split into hexahedra, their P1 coarse level, and a surface filled by Gmsh.

Tiny cases: the Kuhn tetrahedra of one or two cubes (6 or 12 tetrahedra), two
triangles in 2D. The liver example is the full-size use
(``examples/.../elasticity/solve_3d_hyperelasticity_liver.py``).
"""

import copy
import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cell_maps import cell_quality
from scimba_jax.linear_approximation.meshes.gmsh_io import (
    _TET10_EDGES,
    closest_points_on_surface,
    curve_split,
    elevate_order,
    split_simplices,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov, NewtonKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    assemble_level_operator,
    build_hierarchy_nested,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.sparse import (
    galerkin_matrix_level,
    simplex_galerkin_hierarchy,
)
from scimba_jax.mapping.mesh_hierarchy import MeshHierarchy, Refinement
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField

try:
    import gmsh  # noqa: F401

    from scimba_jax.linear_approximation.meshes.gmsh_shapes import (
        gmsh_hex_from_surface,
    )

    HAVE_GMSH = True
except ImportError:  # pragma: no cover - optional extra
    HAVE_GMSH = False
needs_gmsh = pytest.mark.skipif(not HAVE_GMSH, reason="needs the optional gmsh")

xp = scimba.xp


def _kuhn(n_cubes=1):
    """The Kuhn tetrahedra of ``n_cubes`` unit cubes along x, and the boundary."""
    grid = np.stack(
        np.meshgrid(np.arange(n_cubes + 1), [0, 1], [0, 1], indexing="ij"), -1
    ).reshape(-1, 3)
    index = {tuple(p): i for i, p in enumerate(grid)}
    tets = []
    for cube in range(n_cubes):
        for perm in itertools.permutations(range(3)):
            path = [np.array([cube, 0, 0])]
            for axis in perm:
                path.append(path[-1] + np.eye(3, dtype=int)[axis])
            tets.append([index[tuple(p)] for p in path])
    tets = np.array(tets)
    faces = np.sort(tets[:, list(itertools.combinations(range(4), 3))], axis=2)
    keys, counts = np.unique(faces.reshape(-1, 3), axis=0, return_counts=True)
    return grid.astype(float), tets, keys[counts == 1]


def _volume(mesh):
    return float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())


def test_split_tetrahedra_into_hexahedra():
    """Two cubes of Kuhn tetrahedra: 48 hexahedra, conforming (one node per
    vertex, edge, face and tetrahedron), positive, the volume kept, the
    boundary triangles turned into boundary quads of the mesh."""
    points, tets, boundary = _kuhn(2)
    x_low = boundary[(points[boundary][:, :, 0] == 0.0).all(axis=1)]
    split = split_simplices(points, tets, {"west": x_low})
    edges = {tuple(sorted(e)) for t in tets for e in itertools.combinations(t, 2)}
    faces = {tuple(sorted(f)) for t in tets for f in itertools.combinations(t, 3)}
    assert split.n_cells == 4 * len(tets)
    assert len(split.nodes) == len(points) + len(edges) + len(faces) + len(tets)
    np.testing.assert_allclose(split.simplices, points[tets])
    mesh = split.unstructured_mesh(UnitSquareTensorized(dim=3, order=2))
    assert len(mesh.external_faces_idx) == 3 * len(boundary)
    assert np.isclose(_volume(mesh), 2.0, atol=1e-13)
    assert len(cell_quality(mesh)["folded"]) == 0
    assert len(mesh.boundary_groups["west"]) == 3 * len(x_low)


def test_split_triangles_into_quadrilaterals():
    """The unit square as two triangles: six quads of total area 1."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    split = split_simplices(points, np.array([[0, 1, 2], [0, 2, 3]]))
    mesh = split.unstructured_mesh(UnitSquareTensorized(dim=2, order=2))
    assert split.n_cells == 6 and len(split.nodes) == 4 + 5 + 2
    assert np.isclose(_volume(mesh), 1.0, atol=1e-14)
    assert len(cell_quality(mesh)["folded"]) == 0


def test_cell_quality_in_3d():
    """A unit cube hexahedron has scaled Jacobian 1; stretched along one axis
    its aspect is the stretch, and a cell turned inside out is folded."""
    cube = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
    cells = np.arange(8)[None]
    quad = UnitSquareTensorized(dim=3, order=2)
    split = split_simplices(cube, np.array([[0, 1, 3, 7]]))  # any mesh class
    mesh = type(split.unstructured_mesh(quad))(
        nodes=cube * [3.0, 1.0, 1.0], cells=cells, ref_quad=quad, order=1
    )
    quality = cell_quality(mesh)
    np.testing.assert_allclose(quality["scaled"], 1.0, atol=1e-13)
    np.testing.assert_allclose(quality["aspect"], 3.0, atol=1e-13)
    pinched = cube.copy()
    pinched[7] = [-1.0, -1.0, -1.0]  # the far corner pulled through the cell
    mesh = type(mesh)(nodes=pinched, cells=cells, ref_quad=quad, order=1)
    assert list(cell_quality(mesh)["folded"]) == [0]


def test_closest_points_on_a_triangulated_surface():
    """The octahedron |x|_1 = 1: the closest point of a point outside a face
    is its projection on the face plane when it falls inside the face, a
    vertex beyond a corner; the nearest-centroid candidates agree with all
    triangles tested."""
    vertices, triangles = _octahedron()
    points = np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 0.0], [0.2, 0.2, 0.2]])
    closest, distance = closest_points_on_surface(points, vertices, triangles)
    np.testing.assert_allclose(closest[0], [1 / 3, 1 / 3, 1 / 3], atol=1e-14)
    np.testing.assert_allclose(closest[1], [1.0, 0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(distance[2], (1 - 0.6) / np.sqrt(3.0), atol=1e-14)
    cloud = np.random.default_rng(1).normal(size=(50, 3))
    few = closest_points_on_surface(cloud, vertices, triangles, candidates=3)[1]
    every = closest_points_on_surface(cloud, vertices, triangles, candidates=8)[1]
    assert np.all(every <= few + 1e-14)
    assert np.all(np.abs(np.abs(cloud).sum(1) - 1.0) / np.sqrt(3.0) <= every + 1e-12)


def _bend(x):
    """A quadratic map of space."""
    return x + 0.1 * np.stack(
        [x[..., 1] ** 2, x[..., 0] * x[..., 2], x[..., 0] ** 2], -1
    )


def test_elevated_and_curved_split():
    """Two Kuhn cubes elevated to degree 2 keep their volume and face group;
    moved through quadratic tetrahedra that interpolate a quadratic map, every
    node of the curved cells is that map's image (P2 reproduces it), and the
    volume is the image's (det of the map integrated)."""
    points, tets, boundary = _kuhn(2)
    x_low = boundary[(points[boundary][:, :, 0] == 0.0).all(axis=1)]
    split = split_simplices(points, tets, {"west": x_low})
    straight = elevate_order(split, 2)
    assert straight.order == 2 and straight.cells.shape == (48, 27)
    mesh = straight.unstructured_mesh(UnitSquareTensorized(dim=3, order=3))
    assert np.isclose(_volume(mesh), 2.0, atol=1e-13)
    assert len(mesh.boundary_groups["west"]) == 3 * len(x_low)
    corners = points[tets]
    mids = np.stack([0.5 * (corners[:, i] + corners[:, j]) for i, j in _TET10_EDGES], 1)
    curved = curve_split(split, _bend(np.concatenate([corners, mids], axis=1)))
    np.testing.assert_allclose(curved.nodes, _bend(straight.nodes), atol=1e-13)
    bent = curved.unstructured_mesh(UnitSquareTensorized(dim=3, order=3))
    # det(I + 0.1 G) of the map, integrated exactly by hand over [0,2]x[0,1]^2
    x, w = np.polynomial.legendre.leggauss(4)
    g = [(2 * (x + 1) / 2, 2 / 2 * w), ((x + 1) / 2, w / 2), ((x + 1) / 2, w / 2)]
    grid = np.stack(np.meshgrid(*[p for p, _ in g], indexing="ij"), -1)
    weight = np.einsum("i,j,k->ijk", *[q for _, q in g])
    jac = np.zeros(grid.shape[:-1] + (3, 3)) + np.eye(3)
    jac[..., 0, 1] += 0.2 * grid[..., 1]
    jac[..., 1, 0] += 0.1 * grid[..., 2]
    jac[..., 1, 2] += 0.1 * grid[..., 0]
    jac[..., 2, 0] += 0.2 * grid[..., 0]
    assert np.isclose(_volume(bent), np.sum(weight * np.linalg.det(jac)), rtol=1e-12)


@needs_gmsh
def test_tet10_edge_order_is_gmsh_s():
    """The edge nodes of Gmsh's 10-node tetrahedron sit at the midpoints of
    the vertex pairs of ``_TET10_EDGES``."""
    gmsh.initialize()
    try:
        reference = np.asarray(gmsh.model.mesh.getElementProperties(11)[4])
    finally:
        gmsh.finalize()
    nodes = reference.reshape(10, 3)
    for k, (i, j) in enumerate(_TET10_EDGES):
        np.testing.assert_allclose(nodes[4 + k], 0.5 * (nodes[i] + nodes[j]))


def _zero(x):
    return xp.zeros(3)


def _pull(params, x):
    return params["t"] * xp.array([1.0, 0.0, 0.0])


def _model(t):
    model = AbstractPhysicalWeakModel(dim=3)
    model.weak_forms = {
        "interior": LinearElasticityWeakForm(dim=3, f=_zero, mu=1.0, lam=1.5)
    }
    model.boundary_conditions = {
        "west": Dirichlet(_zero),
        "east": Neumann(ParametricField(_pull, {"t": t}), dim=3),
    }
    return model


@pytest.fixture(scope="module")
def bar():
    """Two cubes of Kuhn tetrahedra split, clamped at x = 0, pulled at x = 2."""
    points, tets, _ = _kuhn(2)
    split = split_simplices(points, tets)
    mesh = split.unstructured_mesh(UnitSquareTensorized(dim=3, order=2))
    mesh.label_boundary("west", lambda x: x[:, 0] < 1e-9)
    mesh.label_boundary("east", lambda x: x[:, 0] > 2.0 - 1e-9)
    space = lagrange_space(mesh, 1, 3, "field", dof_map=UnstructuredNodalDofMap)
    scheme = EllipticFEscheme(_model(1.0), space, linearization="blocks")
    return split, scheme


def test_simplex_galerkin_level_is_the_galerkin_product(bar):
    """The P1 element matrices summed equal ``P^T A P`` on the host, off the
    held DOFs; a held coarse DOF has the identity row and column."""
    split, scheme = bar
    level = level_from_scheme(scheme)
    hierarchy = simplex_galerkin_hierarchy(level, split.simplices)
    coarse = hierarchy.levels[0]
    held = np.asarray(coarse.held)
    assert held.size == 3 * 4  # the four vertices of x = 0, three components
    dense = np.asarray(assemble_level_operator(coarse))
    host = galerkin_matrix_level(level, hierarchy.transfers[0]).csr().toarray()
    free = np.setdiff1d(np.arange(coarse.n_dofs), held)
    np.testing.assert_allclose(
        dense[np.ix_(free, free)], host[np.ix_(free, free)], atol=1e-12
    )
    np.testing.assert_allclose(dense[np.ix_(held, held)], np.eye(held.size))
    assert np.abs(dense[np.ix_(held, free)]).max() == 0.0
    vector = np.random.default_rng(0).standard_normal(coarse.n_dofs)
    np.testing.assert_allclose(
        np.asarray(coarse.matvec(xp.asarray(vector))), dense @ vector, atol=1e-12
    )


def _elastic_model(mu):
    """The bar's model with the shear modulus a leaf (a refresh reads leaves)."""
    model = AbstractPhysicalWeakModel(dim=3)
    model.weak_forms = {
        "interior": LinearElasticityWeakForm(
            dim=3, f=_zero, mu=xp.asarray(mu), lam=xp.asarray(1.5)
        )
    }
    model.boundary_conditions = {
        "west": Dirichlet(_zero),
        "east": Neumann(ParametricField(_pull, {"t": 1.0}), dim=3),
    }
    return model


def test_refreshed_cycle_on_the_simplex_level_is_a_fresh_one(bar):
    """``MG.refreshed`` on the P1 / Q1 hierarchy (new values, same structure)
    gives the cycle set up from scratch on the new operator, and a second
    refresh compiles nothing."""
    split, scheme = bar
    space = scheme.variables

    def cycle_of(mu):
        stiff = EllipticFEscheme(_elastic_model(mu), space, linearization="blocks")
        hierarchy = simplex_galerkin_hierarchy(
            level_from_scheme(stiff), split.simplices
        )
        return MG(hierarchy, ChebyshevSmoother(lower_fraction=0.1)), stiff

    template, _ = cycle_of(1.0)
    fresh, stiffer = cycle_of(3.0)
    plan = template.refresh_plan()
    refreshed = template.refreshed(plan, stiffer)
    residual = xp.asarray(np.random.default_rng(0).standard_normal(space.dofsl.size))
    np.testing.assert_allclose(
        np.asarray(refreshed.cycle(None, residual)),
        np.asarray(fresh.cycle(None, residual)),
        atol=1e-12,
    )
    assert isinstance(refreshed.hierarchy.levels[0], type(template.hierarchy.levels[0]))
    again = scimba.count_compilations(lambda: template.refreshed(plan, stiffer))
    assert again == 0


def test_per_solve_cycle_on_the_simplex_level_batches(bar):
    """A cycle set up in each solve (its coarse level projected inside the
    trace): two loads in one batch equal the two solves, the displacement is
    linear in the load, and the count is small: measured 10 (13 on four
    cubes), 71 for plain CG; bound 14."""
    split, scheme = bar
    hierarchy = simplex_galerkin_hierarchy(level_from_scheme(scheme), split.simplices)
    cycle = MG(
        hierarchy,
        ChebyshevSmoother(lower_fraction=0.1),
        nu_pre=3,
        nu_post=3,
        setup=False,
    )
    solver = LinearKrylov(
        tol=1e-10,
        cg_solver="lax",
        preconditioner=per_solve(cycle),
        max_iter_linear=100,
    )

    def at(scheme, t):
        member = copy.copy(scheme)
        member.pde = _model(t)
        return member

    loads = xp.array([1.0, 2.0])
    batch, report = EllipticFEscheme.solve_pure_batch(at, scheme, loads, solver=solver)
    assert bool(np.all(np.asarray(report.converged)))
    assert int(np.max(np.asarray(report.n_linear))) <= 14
    single, _ = EllipticFEscheme.solve_pure(at(scheme, 1.0), solver=solver)
    np.testing.assert_allclose(np.asarray(batch[0]), np.asarray(single), atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(batch[1]), 2.0 * np.asarray(batch[0]), atol=1e-9
    )


def test_q2_over_q1_over_p1_in_a_newton_solve():
    """Q2 on the split, a Q1 level on the same cells, P1 on the tetrahedra:
    the cycle set up on the Newton Jacobian inside the solve (the degree
    transfer restricts the point under the trace) and the solve converges in
    one Newton step (linear problem). Measured 15 FGMRES iterations (17 on
    four cubes), 2 894 without preconditioner; bound 22."""
    points, tets, _ = _kuhn(2)
    split = split_simplices(points, tets)
    mesh = split.unstructured_mesh(UnitSquareTensorized(dim=3, order=3))
    mesh.label_boundary("west", lambda x: x[:, 0] < 1e-9)
    mesh.label_boundary("east", lambda x: x[:, 0] > 2.0 - 1e-9)

    def scheme_of(order):
        space = lagrange_space(mesh, order, 3, "field", dof_map=UnstructuredNodalDofMap)
        return EllipticFEscheme(_model(1.0), space, linearization="blocks")

    q1, q2 = scheme_of(1), scheme_of(2)
    cells = np.arange(mesh.n_cells_total)
    same = MeshHierarchy(
        [mesh, mesh], [Refinement(mesh.nodes, mesh.cells, cells, cells[:, None], 0.0)]
    )
    hierarchy = simplex_galerkin_hierarchy(
        build_hierarchy_nested(
            lambda m: q2, same, coarse_blocks="galerkin", coarse_factory=lambda m: q1
        ),
        split.simplices,
    )
    assert [level.n_dofs for level in hierarchy.levels][:2] == [
        3 * 12,
        q1.variables.dofsl.size,
    ]
    cycle = MG(
        hierarchy,
        ChebyshevSmoother(lower_fraction=0.1),
        nu_pre=3,
        nu_post=3,
        setup=False,
    )
    solver = NewtonKrylov(
        tol=1e-9,
        cg_solver="fgmres:30",
        preconditioner=per_solve(cycle),
        rebuild_preconditioner=True,
        max_iter=3,
        max_iter_linear=100,
    )
    _, report = EllipticFEscheme.solve_pure(q2, solver=solver)
    assert bool(report.converged) and int(report.n_iter) == 1
    assert int(report.n_linear) <= 22, int(report.n_linear)


def _octahedron():
    vertices = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float
    )
    triangles = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ]
    )
    return vertices, triangles


@needs_gmsh
def test_a_closed_surface_is_filled_with_hexahedra():
    """The octahedron (volume 4/3) at a size of half its edge: every cell
    positive, the volume exact (flat faces), the group ``surface`` the whole
    boundary; an open surface is refused."""
    vertices, triangles = _octahedron()
    split = gmsh_hex_from_surface(vertices, triangles, mesh_size=0.7)
    mesh = split.unstructured_mesh(UnitSquareTensorized(dim=3, order=2))
    assert split.n_cells == 4 * split.simplices.shape[0]
    assert np.isclose(_volume(mesh), 4.0 / 3.0, rtol=1e-10)
    assert len(cell_quality(mesh)["folded"]) == 0
    assert len(mesh.boundary_groups["surface"]) == len(mesh.external_faces_idx)
    curved = gmsh_hex_from_surface(vertices, triangles, mesh_size=0.7, order=2)
    mesh = curved.unstructured_mesh(UnitSquareTensorized(dim=3, order=3))
    assert np.isclose(_volume(mesh), 4.0 / 3.0, rtol=1e-10)
    assert len(cell_quality(mesh)["folded"]) == 0
    with pytest.raises(ValueError, match="not closed"):
        gmsh_hex_from_surface(vertices, triangles[:-1], mesh_size=0.7)
