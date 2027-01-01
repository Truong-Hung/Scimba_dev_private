"""Gmsh quadrilateral and hexahedral meshes: reading, groups, geometry, solves.

The parser tests run on tiny committed ``.msh`` files (``gmsh_fixtures/``, an
O-grid disk in formats 4.1 and 2.2 and an O-grid ball); the rest generates
small meshes with the optional ``gmsh`` package and is skipped without it.
Sizes are the smallest that still fail when the property is broken.
"""

import math
from pathlib import Path

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.gmsh_io import (
    _TENSOR,
    read_gmsh,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
    _reference_lagrange,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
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
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

FIXTURES = Path(__file__).parent / "gmsh_fixtures"
xp = scimba.xp

try:
    import gmsh  # noqa: F401

    from scimba_jax.linear_approximation.meshes import gmsh_shapes

    HAVE_GMSH = True
except ImportError:  # pragma: no cover - optional extra
    HAVE_GMSH = False
needs_gmsh = pytest.mark.skipif(not HAVE_GMSH, reason="needs the optional gmsh")


def _quad(dim, order):
    return UnitSquareTensorized(dim=dim, order=order)


def _measure(mesh):
    return float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())


@scimba.jit
def _centre_dets(mesh):
    def one(cell):
        forward = mesh._cell_forward(cell)
        return xp.linalg.det(scimba.jacfwd(forward)(xp.full((mesh.dim,), 0.5)))

    return scimba.vmap(one)(xp.arange(mesh.n_cells_total))


# ── the parser, on committed files ───────────────────────────────────────────


def test_both_formats_read_alike():
    """MSH 4.1 and 2.2 of one mesh: same nodes, cells and groups, bit for bit."""
    new = read_gmsh(FIXTURES / "ogrid_disk_q2.msh")
    old = read_gmsh(FIXTURES / "ogrid_disk_q2_v22.msh")
    assert (new.dim, new.order, new.n_cells) == (2, 2, 5)
    np.testing.assert_array_equal(new.nodes, old.nodes)
    np.testing.assert_array_equal(new.cells, old.cells)
    assert new.nodes.shape == (25, 2)  # z dropped
    assert sorted(new.face_groups) == sorted(old.face_groups) == ["outer"]
    np.testing.assert_array_equal(new.face_groups["outer"], old.face_groups["outer"])
    np.testing.assert_array_equal(new.cell_groups["domain"], np.arange(5))


def test_the_disk_file_is_a_valid_mesh():
    """Petals reflected to positive Jacobians, faces glued, side named, area.

    Gmsh emits the four transfinite petals clockwise: they are mirrored
    (``n_reflected = 4``); without ``orient`` the cells stay reflected and the
    mesh still integrates right (weights use ``|det J|``).
    """
    gmsh_mesh = read_gmsh(FIXTURES / "ogrid_disk_q2.msh")
    assert gmsh_mesh.n_reflected == 4
    mesh = gmsh_mesh.unstructured_mesh(_quad(2, 4))
    assert bool(np.all(np.asarray(_centre_dets(mesh)) > 0))
    assert len(mesh.internal_faces_idx) == 8 and len(mesh.external_faces_idx) == 4
    np.testing.assert_array_equal(
        np.sort(mesh.boundary_groups["outer"]), np.sort(mesh.external_faces_idx)
    )
    # One Q2 cell per block: area 3.10 (measured error 3.7e-2).
    assert abs(_measure(mesh) - math.pi) < 0.05
    unoriented = read_gmsh(FIXTURES / "ogrid_disk_q2.msh", orient=False)
    raw = unoriented.unstructured_mesh(_quad(2, 4))
    assert int((np.asarray(_centre_dets(raw)) < 0).sum()) == 4
    assert abs(_measure(raw) - _measure(mesh)) < 1e-13
    assert UnstructuredMesh.from_gmsh(FIXTURES / "ogrid_disk_q2.msh", _quad(2, 4))


def test_the_ball_file_is_a_valid_hexahedral_mesh():
    """Seven trilinear blocks: 18 shared faces, 6 on the sphere, cube volume."""
    mesh = UnstructuredMesh.from_gmsh(FIXTURES / "ogrid_ball_q1.msh", _quad(3, 2))
    assert mesh.n_cells_total == 7
    assert len(mesh.internal_faces_idx) == 18
    assert len(mesh.boundary_groups["sphere"]) == 6
    # Corners on the unit sphere: the inscribed cube, side 2 / sqrt(3).
    assert abs(_measure(mesh) - (2.0 / math.sqrt(3.0)) ** 3) < 1e-12
    assert bool(np.all(np.asarray(_centre_dets(mesh)) > 0))


def test_errors_are_explicit(tmp_path):
    binary = tmp_path / "binary.msh"
    binary.write_text("$MeshFormat\n4.1 1 8\n$EndMeshFormat\n")
    with pytest.raises(ValueError, match="binary"):
        read_gmsh(binary)


# ── element tables and generators (gmsh) ─────────────────────────────────────


@needs_gmsh
def test_node_orders_match_gmsh():
    """Every tabulated permutation against Gmsh's own reference coordinates."""
    gmsh.initialize()
    try:
        for etype, (dim, order, tensor) in _TENSOR.items():
            *_, n_nodes, local, _ = gmsh.model.mesh.getElementProperties(etype)
            lattice = np.rint((np.reshape(local, (n_nodes, dim)) + 1) / 2 * order)
            expected = lattice.astype(int) @ (order + 1) ** np.arange(dim - 1, -1, -1)
            assert tuple(expected) == tensor, etype
    finally:
        gmsh.finalize()


@needs_gmsh
def test_sides_and_regions_are_named_from_physical_groups(tmp_path):
    """Square with a hole: five sides; a fragmented square: two regions.

    The interface between the two regions is a physical curve but not a
    boundary: it is skipped with a warning. The names survive the refinement
    (``unstructured_mesh_hierarchy``): twice the faces, four times the cells.
    """
    mesh = gmsh_shapes.gmsh_quad_square_with_hole(mesh_size=0.5).unstructured_mesh(
        _quad(2, 3)
    )
    groups = mesh.boundary_groups
    assert sorted(groups) == ["east", "hole", "north", "south", "west"]
    assert sum(len(f) for f in groups.values()) == len(mesh.external_faces_idx)

    @scimba.jit
    def midpoints(mesh, faces):
        def one(face):
            weights, points = mesh._local_weights_points_interface(face)
            return weights @ points / xp.sum(weights)

        return scimba.vmap(one)(faces)

    def check(mesh):
        mid = {k: np.asarray(midpoints(mesh, xp.asarray(f))) for k, f in groups.items()}
        np.testing.assert_allclose(mid["west"][:, 0], -1.0, atol=1e-12)
        np.testing.assert_allclose(mid["north"][:, 1], 1.0, atol=1e-12)
        assert np.all(np.linalg.norm(mid["hole"], axis=1) < 0.41)

    check(mesh)
    fine = unstructured_mesh_hierarchy(mesh, 2).finest
    for name, faces in mesh.boundary_groups.items():
        assert len(fine.boundary_groups[name]) == 2 * len(faces)
    groups = fine.boundary_groups
    check(fine)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        square = occ.addRectangle(-1, -1, 0, 2, 2)
        disk = occ.addDisk(0, 0, 0, 0.5, 0.5)
        _, pieces = occ.fragment([(2, square)], [(2, disk)])
        occ.synchronize()
        core = pieces[1][0][1]
        shell = [t for _, t in pieces[0] if t != core][0]
        gmsh.model.addPhysicalGroup(2, [core], name="core")
        gmsh.model.addPhysicalGroup(2, [shell], name="shell")
        circle = [abs(t) for _, t in gmsh.model.getBoundary([(2, core)])]
        gmsh.model.addPhysicalGroup(1, circle, name="interface")
        outer = [
            abs(t)
            for _, t in gmsh.model.getBoundary([(2, shell)], oriented=False)
            if abs(t) not in circle
        ]
        gmsh.model.addPhysicalGroup(1, outer, name="wall")
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.5)
        gmsh.model.mesh.generate(2)
        path = tmp_path / "regions.msh"
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    gmsh_mesh = read_gmsh(path)
    with pytest.warns(UserWarning, match="interface"):
        mesh = gmsh_mesh.unstructured_mesh(_quad(2, 3))
    assert "interface" not in mesh.boundary_groups
    names, label = mesh.cell_regions()
    assert names == ("core", "shell") and int((label == 0).sum()) == 0
    weights = np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum(1)
    # Straight (Q1) edges inscribed in the circle: area just under pi / 4.
    assert 0.7 < weights[mesh.cell_groups["core"]].sum() < math.pi / 4
    fine = unstructured_mesh_hierarchy(mesh, 2).finest
    assert len(fine.cell_groups["core"]) == 4 * len(mesh.cell_groups["core"])


@needs_gmsh
def test_unrecombined_triangles_are_refused(tmp_path):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addDisk(0, 0, 0, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)
        path = tmp_path / "triangles.msh"
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    with pytest.raises(ValueError, match="Recombine"):
        read_gmsh(path)


@needs_gmsh
@pytest.mark.parametrize(
    "shape, order, bound", [("disk", 1, 0.44), ("disk", 2, 3.4e-3), ("ball", 2, 1.2e-2)]
)
def test_area_and_volume_error_is_small(shape, order, bound):
    """Transfinite O-grids at ``n = 1, 2, 4`` cells per block edge.

    Measured errors: disk Q1 1.1, 3.1e-1, 8.0e-2 (rates 1.9, 2.0); disk Q2
    3.7e-2, 2.4e-3, 1.5e-4 (3.9, 4.0); ball Q2 1.1e-1, 8.8e-3, 6.0e-4 (3.7,
    3.9). Isoparametric Q2 converges at ``2 p``, faster than the ``p + 1``
    of the boundary distance below.
    """
    build = (
        gmsh_shapes.gmsh_ogrid_disk if shape == "disk" else gmsh_shapes.gmsh_ogrid_ball
    )
    exact = math.pi if shape == "disk" else 4.0 * math.pi / 3.0
    dim = 2 if shape == "disk" else 3
    error = abs(
        _measure(build(n=2, order=order).unstructured_mesh(_quad(dim, order + 2)))
        - exact
    )
    # one level (n = 2), bound = 1.4 x the measured error of the docstring
    assert error < bound, error


@needs_gmsh
@pytest.mark.parametrize("order", [2, 3])
def test_curved_nodes_lie_on_the_circle(order):
    """Gmsh puts every node of a curved boundary on the CAD circle.

    Nodes on the circle to round-off; between them the degree-``p`` edge
    leaves it by ``O(h^(p+1))``. Measured max distance at the face quadrature
    points, ``n = 2, 4``: Q2 5.6e-4, 3.5e-5 (rate 3.97: the even degree gains
    one on a uniformly split arc); Q3 1.2e-4, 7.8e-6 (3.98).
    """
    distances = []
    for n in (2, 4):
        gmsh_mesh = gmsh_shapes.gmsh_ogrid_disk(n=n, order=order)
        corners = gmsh_mesh.nodes[np.unique(gmsh_mesh.face_groups["outer"])]
        mesh = gmsh_mesh.unstructured_mesh(_quad(2, order + 2))
        faces = mesh.boundary_groups["outer"]
        nodes = gmsh_mesh.nodes[np.unique(mesh.cells[mesh.faces_left[faces]])]
        on_circle = np.abs(np.linalg.norm(nodes, axis=1) - 1.0) < 1e-12
        assert on_circle.sum() == len(faces) * order  # p nodes per boundary edge
        assert np.abs(np.linalg.norm(corners, axis=1) - 1.0).max() < 1e-12
        points = scimba.jit(
            lambda m, f: scimba.vmap(lambda i: m._local_weights_points_interface(i)[1])(
                f
            )
        )(mesh, xp.asarray(faces))
        distances.append(float(np.abs(np.linalg.norm(points, axis=-1) - 1.0).max()))
    assert math.log2(distances[0] / distances[1]) > order + 0.5, distances


# ── the Laplacian on a gmsh disk and a gmsh cylinder ─────────────────────────

_H = 1.0


def _u2(x):
    return xp.sin(1.3 * x[..., 0]) * xp.exp(0.7 * x[..., 1])


def _u3(x):
    return xp.sin(x[..., 0]) * xp.exp(0.5 * x[..., 1]) * xp.cos(xp.pi * x[..., 2] / _H)


_PROBLEMS = {
    # -Lap u = f, Dirichlet on the named side, natural on the other ones
    # (du/dz = 0 on the cylinder's top and bottom).
    2: (_u2, lambda x: ((1.69 - 0.49) * _u2(x)).reshape(1), ["outer"]),
    3: (_u3, lambda x: ((0.75 + (xp.pi / _H) ** 2) * _u3(x)).reshape(1), ["side"]),
}


def _scheme(kind, mesh, order):
    exact, source, sides = _PROBLEMS[mesh.dim]
    model = AbstractPhysicalWeakModel(dim=mesh.dim)
    model.add_weak_form("main", LaplacianWeakForm(dim=mesh.dim, f=source))
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(lambda x: exact(x).reshape(1)))
    if kind == "fe":
        variables = lagrange_space(mesh, order, dof_map=UnstructuredLagrangeDofMap)
        return EllipticFEscheme(model, variables)
    # 1.5 p (p + 1) is not coercive on Gmsh's recombined quads (distorted,
    # det J ratio 0.31 in a cell): measured, the DG Q1 disk error grew from
    # 2.6e-2 to 4.0e-2 under refinement; 10 p (p + 1) gives clean rates.
    flux = SIPGFlux(sigma=10.0 * order * (order + 1), h=None)
    return EllipticDGscheme(
        model, VariablesDG(basis=lagrange_basis(mesh, order), nb_variables=1), flux
    )


def _l2_error(kind, mesh, order):
    scheme = _scheme(kind, mesh, order)
    scheme = type(scheme).solve(scheme, max_iter=1, matrix_free=False)
    dofs = np.asarray(scheme.variables.dofsl)
    values = (
        dofs[:, 0][np.asarray(scheme.variables.connectivity)]
        if kind == "fe"
        else dofs[..., 0]
    )
    reference = xp.asarray(mesh.ref_quad.volumic_points)
    phi = scimba.vmap(lambda y: _reference_lagrange(y, order, mesh.dim))(reference)
    weights, points = mesh.evaluate_mesh_weights_points()
    u_h = xp.einsum("qi,ci->cq", phi, xp.asarray(values))
    exact = _PROBLEMS[mesh.dim][0]
    return float(xp.sqrt(xp.sum(weights * (u_h - exact(points)) ** 2)))


def _mg_iterations(n_levels):
    """MG-preconditioned and plain CG iterations to 1e-8, FE Q1, Gmsh disk."""
    coarse = gmsh_shapes.gmsh_quad_disk(mesh_size=0.5, order=1).unstructured_mesh(
        _quad(2, 3)
    )
    hierarchy = build_hierarchy_nested(
        lambda mesh: _scheme("fe", mesh, 1),
        unstructured_mesh_hierarchy(coarse, n_levels),
    )
    precond = MG(
        hierarchy, DampedJacobiSmoother(omega=0.6), nu_pre=2, nu_post=2
    ).build()
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(0).normal(size=fine.n_dofs))
    matvec = scimba.jit(fine.matvec)
    _, with_mg, _ = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8, precond=precond))(
        b
    )
    _, plain, _ = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8))(b)
    return int(with_mg), int(plain)


@needs_gmsh
def test_multigrid_on_a_gmsh_mesh():
    """V(2,2)-preconditioned CG on a recombined Gmsh disk, 2 then 3 levels.

    Measured MG / plain CG iterations at 2, 3, 4 levels: 7 / 24, 8 / 49,
    9 / 107 (the extruded cylinder: 8 / 29, 9 / 57). The plain count doubles
    per level, the MG one grows by one.
    """
    two, _ = _mg_iterations(2)
    three, plain = _mg_iterations(3)
    assert three <= two + 2, f"MG iterations {two} -> {three}"
    assert three <= 11
    assert three < plain / 2, f"MG {three}, plain CG {plain}"


# ── blocks: one element per transfinite block ────────────────────────────────


@needs_gmsh
def test_transfinite_blocks_become_a_block_structured_mesh(tmp_path):
    """O-grid disk and ball at one element per block, then refined per patch.

    The block mesh covers the same domain as the macro cells (the boundary
    stays the macro one, refinement never re-queries the CAD), and every
    physical side is a ``(patch, side)`` list. A ``.geo`` file of two blocks
    goes the same way through ``mesh_geo_file``.
    """
    gmsh_mesh = gmsh_shapes.gmsh_ogrid_disk(n=1, order=2)
    macro, sides = gmsh_mesh.macro_mesh()
    assert macro.n_cells == 5
    assert sorted(p for p, _ in sides["outer"]) == [1, 2, 3, 4]
    block = BlockStructuredMesh(macro, 2, _quad(2, 4))
    single = gmsh_mesh.unstructured_mesh(_quad(2, 4))
    assert (
        abs(float(np.asarray(block.cell_measures()).sum()) - _measure(single)) < 1e-12
    )
    for patch, side in sides["outer"]:
        assert side in physical_boundary_sides(macro, patch)

    ball, ball_sides = gmsh_shapes.gmsh_ogrid_ball(n=1, order=1).macro_mesh()
    assert ball.n_cells == 7 and len(ball_sides["sphere"]) == 6
    volume = BlockStructuredMesh(ball, 2, _quad(3, 2)).cell_measures()
    assert abs(float(np.asarray(volume).sum()) - (2 / math.sqrt(3)) ** 3) < 1e-12
    # Curved blocks: Q2 hexahedral patches (3D LagrangeQuadMapping), the same
    # Q2 geometry as the unstructured mesh of the same model (measured 1.8e-15).
    curved_mesh = gmsh_shapes.gmsh_ogrid_ball(n=1, order=2)
    curved, curved_sides = curved_mesh.macro_mesh()
    assert curved.cell_types == ["trilinear"] + ["q2"] * 6
    assert len(curved_sides["sphere"]) == 6
    volume = BlockStructuredMesh(curved, 2, _quad(3, 4)).cell_measures()
    single = curved_mesh.unstructured_mesh(_quad(3, 4))
    assert abs(float(np.asarray(volume).sum()) - _measure(single)) < 1e-12

    geo = tmp_path / "two_blocks.geo"
    geo.write_text(
        "Point(1) = {0, 0, 0}; Point(2) = {1, 0, 0}; Point(3) = {2, 0, 0};\n"
        "Point(4) = {0, 1, 0}; Point(5) = {1, 1, 0}; Point(6) = {2, 1, 0};\n"
        "Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {4, 5}; Line(4) = {5, 6};\n"
        "Line(5) = {1, 4}; Line(6) = {2, 5}; Line(7) = {3, 6};\n"
        "Curve Loop(1) = {1, 6, -3, -5}; Plane Surface(1) = {1};\n"
        "Curve Loop(2) = {2, 7, -4, -6}; Plane Surface(2) = {2};\n"
        "Transfinite Curve{:} = 4; Transfinite Surface{:}; Recombine Surface{:};\n"
        'Physical Curve("inlet") = {5}; Physical Surface("domain") = {1, 2};\n'
    )
    fine = gmsh_shapes.mesh_geo_file(geo, order=1)
    assert fine.n_cells == 18 and len(fine.face_groups["inlet"]) == 3
    blocks = gmsh_shapes.mesh_geo_file(geo, order=1, one_element_per_block=True)
    macro, sides = blocks.macro_mesh()
    assert macro.n_cells == 2 and len(sides["inlet"]) == 1
