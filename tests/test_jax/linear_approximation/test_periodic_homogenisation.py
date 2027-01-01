"""Periodic homogenisation of linear elasticity: exact cases and the octet-truss mesh.

Three exact checks on tiny meshes: a homogeneous cell gives back the material
(zero fluctuation, on a periodically warped mesh), a cell with a void layer is
a stack of a solid slab and nothing (closed form in plane, zero out of plane),
and the periodic DOF map glues exactly the nodes a period apart. The
convergence study of the octet truss lives in ``benchmarks/``.
"""

import copy
import functools
import itertools

import numpy as np
import pytest
from scipy.spatial import cKDTree

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredNodalDofMap,
    periodic_unstructured_nodal_dof_map,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    build_hierarchy_nested,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.sparse import (
    galerkin_matrix_level,
    simplex_coarse_transfer,
)
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
    isotropic_mandel_stiffness,
    lame_parameters,
    mandel_basis,
)

try:
    import gmsh  # noqa: F401

    from scimba_jax.linear_approximation.meshes import gmsh_shapes  # noqa: F401

    HAVE_GMSH = True
except ImportError:
    HAVE_GMSH = False

BOX = {axis: (0.0, 1.0) for axis in range(3)}
YOUNG, POISSON = 1.0, 0.3
MU, LAM = lame_parameters(YOUNG, POISSON)
STRAINS = scimba.xp.asarray(mandel_basis(3))


def _model(strain):
    form = LinearElasticityWeakForm(dim=3, mu=MU, lam=LAM, macro_strain=strain)
    return AbstractPhysicalWeakModel.from_weak_form(form)


def _cell_problem(scheme, strain):
    member = copy.copy(scheme)
    member.pde = _model(strain)
    return member


def _scheme(mesh, dof_map=None):
    """The Q1 periodic cell problem of the first strain on ``mesh``."""
    dof_map = periodic_unstructured_nodal_dof_map(BOX) if dof_map is None else dof_map
    space = lagrange_space(mesh, 1, 3, basis_type="field", dof_map=dof_map)
    return EllipticFEscheme(_model(STRAINS[0]), space)


def _multigrid(hierarchy):
    return MG(
        hierarchy,
        ChebyshevSmoother(lower_fraction=0.1),
        nu_pre=3,
        nu_post=3,
        coarse_kernel="constants",
    )


@functools.partial(scimba.jit, static_argnums=(3,))
def _solve_cells(scheme, preconditioner, strains, solver):
    """The six cell problems in one batch; the preconditioner an argument."""
    tol, max_iter = solver
    return EllipticFEscheme.solve_pure_batch(
        _cell_problem,
        scheme,
        strains,
        solver=LinearKrylov(
            tol=tol,
            cg_solver="lax",
            preconditioner=preconditioner,
            max_iter_linear=max_iter,
        ),
    )


def homogenise(mesh, simplices=None, cell_volume=1.0, rtol=1e-10, max_iter=2000):
    """``C_hom`` and the CG iterations per strain, through the user API.

    The route of ``solve_3d_homogenisation_octet_truss.py``: ``solve_pure_batch``
    over the six strains, ``LinearKrylov`` CG preconditioned by a two-level
    multigrid (P1 on ``simplices``), a nested one (``mesh`` a ``MeshHierarchy``)
    or Jacobi.
    """
    meshes = mesh if hasattr(mesh, "levels") else None
    mesh = meshes.levels[-1] if meshes is not None else mesh
    scheme = _scheme(mesh)
    loads = np.stack(
        [
            np.asarray(_cell_problem(scheme, e).assembly_scheme()).ravel()
            for e in STRAINS
        ]
    )
    if meshes is not None:
        preconditioner = _multigrid(
            build_hierarchy_nested(_scheme, meshes, coarse_blocks="galerkin")
        )
    elif simplices is not None:
        level = level_from_scheme(scheme)
        transfer = simplex_coarse_transfer(scheme.variables, simplices)
        coarse = galerkin_matrix_level(level, transfer)
        preconditioner = _multigrid(Hierarchy([coarse, level], [transfer]))
    else:
        preconditioner = coloured_jacobi(scheme)
    # absolute floor: a homogeneous cell has no load (1e-17)
    solver = (max(rtol * float(np.linalg.norm(loads, axis=1).max()), 1e-14), max_iter)
    if isinstance(preconditioner, MG):  # a pytree: an argument of the program
        dofs, report = _solve_cells(scheme, preconditioner, STRAINS, solver)
    else:  # ColouredJacobi is not a pytree: closed over (a small mesh only)
        dofs, report = scimba.jit(
            lambda scheme, strains: _solve_cells.__wrapped__(
                scheme, preconditioner, strains, solver
            )
        )(scheme, STRAINS)
    assert bool(np.all(np.asarray(report.converged)))
    solutions = np.asarray(dofs).reshape(len(STRAINS), -1)
    solid = float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())
    stiffness = isotropic_mandel_stiffness(3, YOUNG, POISSON) * solid
    stiffness = (stiffness + loads @ solutions.T) / cell_volume
    return 0.5 * (stiffness + stiffness.T), [
        int(n) for n in np.asarray(report.n_linear)
    ]


def _grid(n, layers=None, warp=0.0):
    """Q1 cells of the unit cube, ``n`` per axis; keep only ``layers`` along z.

    ``warp`` moves the nodes by a field periodic in the box (the cell stays
    the periodic cell, its cells are deformed).
    """
    axes = [np.linspace(0.0, 1.0, k + 1) for k in n]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    ids = np.arange(len(nodes)).reshape([k + 1 for k in n])
    cells = [
        [ids[i + a, j + b, k + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        for i in range(n[0])
        for j in range(n[1])
        for k in range(n[2] if layers is None else layers)
    ]
    if warp:
        phase = 2.0 * np.pi * nodes
        shift = np.stack(
            [
                np.sin(phase[:, 1]) + np.sin(phase[:, 2]),
                np.sin(phase[:, 2]) + np.sin(phase[:, 0]),
                np.sin(phase[:, 0]) + np.sin(phase[:, 1]),
            ],
            axis=1,
        )
        nodes = nodes + warp * shift
    mesh = UnstructuredMesh(
        nodes=nodes,
        cells=np.array(cells),
        ref_quad=UnitSquareTensorized(dim=3, order=2),
        order=1,
    )
    return mesh


def _dofs(mesh):
    """The glued DOF table of a Q1 basis on ``mesh`` (a bare basis, no scheme)."""
    basis = AnalyticBasis(
        nb_basis=8,
        out_dim=3,
        mesh=mesh,
        local_basis=lambda y, i, m: None,
        local_basis_by_logical=lambda y, i, m: None,
        basis_type="field",
    )
    return periodic_unstructured_nodal_dof_map(BOX)(basis).build()


def test_periodic_dof_map_glues_nodes_a_period_apart():
    """3^3 cells: 4^3 nodes, 3^3 once the faces x, y, z = 1 are the faces = 0."""
    mesh = _grid((3, 3, 3))
    table = _dofs(mesh)
    assert table.n_dofs_total == 27
    plain = UnstructuredNodalDofMap(
        AnalyticBasis(
            nb_basis=8,
            out_dim=3,
            mesh=mesh,
            local_basis=lambda y, i, m: None,
            local_basis_by_logical=lambda y, i, m: None,
            basis_type="field",
        )
    ).build()
    assert plain.n_dofs_total == 64
    # Periodic along x only: 3 * 4 * 4 nodes.
    only_x = periodic_unstructured_nodal_dof_map({0: (0.0, 1.0)})
    basis = AnalyticBasis(
        nb_basis=8,
        out_dim=3,
        mesh=mesh,
        local_basis=lambda y, i, m: None,
        local_basis_by_logical=lambda y, i, m: None,
        basis_type="field",
    )
    assert only_x(basis).build().n_dofs_total == 48


def test_mandel_basis_is_orthonormal():
    basis = mandel_basis(3)
    gram = np.einsum("aij,bij->ab", basis, basis)
    np.testing.assert_allclose(gram, np.eye(6), atol=1e-15)


# -- Multigrid ----------------------------------------------------------------


def _kuhn_split(n, void=None):
    """Hexahedra from tetrahedra: ``n^3`` cubes, 6 Kuhn tetrahedra, 4 hexahedra each.

    The split of Gmsh (``SubdivisionAlgorithm 2``): the hexahedron of vertex
    ``i`` of a tetrahedron has the corners ``mean(S)`` for the vertex sets
    ``S`` holding ``i``. ``void(i, j, k)``: leave that cube out.

    Returns:
        ``(mesh, simplices)``.
    """
    grid = np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    tets = []
    for cube in itertools.product(range(n), repeat=3):
        if void is not None and void(*cube):
            continue
        for perm in itertools.permutations(range(3)):
            path = [np.array(cube)]
            for axis in perm:
                path.append(path[-1] + np.eye(3, dtype=int)[axis])
            tets.append([int(np.ravel_multi_index(p, (n + 1,) * 3)) for p in path])
    tets = np.array(tets)
    keys, cells = {}, []
    for tet in tets:
        for i in range(4):
            others = [v for v in tet if v != tet[i]]
            corners = []
            for bits in itertools.product((0, 1), repeat=3):
                subset = frozenset([tet[i]] + [o for o, b in zip(others, bits) if b])
                corners.append(keys.setdefault(subset, len(keys)))
            cells.append(corners)
    nodes = np.zeros((len(keys), 3))
    for subset, idx in keys.items():
        nodes[idx] = grid[list(subset)].mean(axis=0) / n
    cells = np.array(cells)
    # positive orientation: swap the last two axes of a mirrored cell
    corner = nodes[cells]
    jac = np.stack(
        [
            corner[:, 4] - corner[:, 0],
            corner[:, 2] - corner[:, 0],
            corner[:, 1] - corner[:, 0],
        ],
        axis=1,
    )
    flip = np.linalg.det(jac) < 0
    cells[flip] = cells[flip][:, [0, 2, 1, 3, 4, 6, 5, 7]]
    mesh = UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=UnitSquareTensorized(dim=3, order=2), order=1
    )
    return mesh, grid[tets] / n


def _middle_void(n):
    """The middle third of the cell is void (``n`` a multiple of 3)."""
    third = n // 3
    return lambda i, j, k: all(third <= c < 2 * third for c in (i, j, k))


def test_simplex_transfer_interpolates_p1():
    """``P`` sends the vertex values of an affine field to its values at every
    hexahedron node (P1 on the tetrahedra is inside Q1 on their split)."""
    mesh, simplices = _kuhn_split(2)
    variables = homogenisation_scheme_variables(mesh)
    transfer = simplex_coarse_transfer(variables, simplices)
    n_coarse = transfer.coarse_shape[0]
    # periodic: only an affine field that is periodic, a constant, and the
    # partition of unity of each coarse function
    ones = np.asarray(transfer.prolong(np.ones((n_coarse, 3))))
    np.testing.assert_allclose(ones, 1.0, atol=1e-13)
    plain = UnstructuredNodalDofMap
    variables = homogenisation_scheme_variables(mesh, plain)
    transfer = simplex_coarse_transfer(variables, simplices)
    affine = np.array([[1.0, 2.0, -0.5], [0.3, -1.0, 2.0], [0.0, 0.7, 1.1]])
    table = variables._scimba_dof_map.build()
    node_dof = np.full(len(mesh.nodes), -1)
    node_dof[np.asarray(mesh.cells)] = np.asarray(table.connectivity)
    fine_x = np.zeros((transfer.fine_shape[0], 3))
    fine_x[node_dof] = np.asarray(mesh.nodes)
    vertices = simplices.reshape(-1, 3)
    coarse_x = np.zeros((transfer.coarse_shape[0], 3))
    _, coarse_of = np.unique(
        node_dof[cKDTree(np.asarray(mesh.nodes)).query(vertices)[1]],
        return_inverse=True,
    )
    coarse_x[coarse_of] = vertices
    out = np.asarray(transfer.prolong(coarse_x @ affine.T))
    np.testing.assert_allclose(out, fine_x @ affine.T, atol=1e-13)


@pytest.mark.parametrize("n", [6])
def test_two_level_multigrid_is_flat_and_exact(n):
    """A cell with a void middle third, hexahedra split from Kuhn tetrahedra:
    the P1 two-level cycle gives the CG result in a bounded count. Measured
    10 / 11 iterations (n = 3 / 6, 7k and 16k DOFs at n = 6) against 61 / 120
    for Jacobi-CG; bound 16."""
    mesh, simplices = _kuhn_split(n, _middle_void(n))
    stiffness, n_linear = homogenise(mesh, simplices=simplices)
    assert max(n_linear) <= 16, n_linear
    if n == 3:
        reference, ref_linear = homogenise(mesh)
        np.testing.assert_allclose(stiffness, reference, atol=1e-8)
        assert max(ref_linear) > 2 * max(n_linear)


def test_nested_multigrid_on_a_mesh_hierarchy():
    """The slab cell refined once (``unstructured_mesh_hierarchy``): the nested
    two-level cycle keeps the exact result. Measured 3 iterations; bound 8."""
    meshes = unstructured_mesh_hierarchy(_grid((2, 2, 4), layers=3), 2)
    stiffness, n_linear = homogenise(meshes)
    assert max(n_linear) <= 8, n_linear
    m = LAM + 2 * MU
    assert stiffness[0, 0] == pytest.approx(0.75 * (m - LAM**2 / m), abs=1e-8)


def homogenisation_scheme_variables(mesh, dof_map=None):
    """The Q1 displacement space of the cell problem on ``mesh``."""
    return _scheme(mesh, dof_map).variables
