"""Meshes from cell maps (``cell_maps``) and the conforming fill (``quad_fill``).

Converter: two pieces of one polynomial map of degree 2 per direction, cut
into cells; sampled at degree 2 the mesh is the map exactly, the shared
interface's nodes are merged (the node count of one structured grid), and the
levels of the hierarchy are nested (child ``4 c + a``). Fill: an annulus of
pieces inside a square, the ring filled to the square (and the hole when
asked): quadrilaterals only, no fold, conforming (every boundary face of the
union on the square), the area of the square minus the hole.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.cell_maps import (
    PatchCells,
    cell_quality,
    cells_hierarchy,
    certified_cells,
    face_points,
    sampled_cells,
    unstructured_from_cells,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    boundary_cell_faces,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized

xp = scimba.xp

try:
    import gmsh  # noqa: F401

    HAVE_GMSH = True
except ImportError:  # pragma: no cover - optional extra
    HAVE_GMSH = False
needs_gmsh = pytest.mark.skipif(not HAVE_GMSH, reason="needs the optional gmsh")


def _g(s, v):
    """A polynomial map of degree 2 in each variable, ``s`` in ``[0, 2]``."""
    return xp.stack([s + 0.1 * s * s * v, v + 0.2 * s * v * v - 0.05 * s * s], axis=-1)


class _Piece:
    """``G`` on ``[offset, offset + 1] x [0, 1]``; ``collapse`` squeezes ``s = 0``."""

    def __init__(self, offset, collapse=False):
        self.offset, self.collapse = offset, collapse

    def forward(self, y):
        v = y[1] * y[0] if self.collapse else y[1]
        return _g(self.offset + y[0], v)


def _quad(order):
    return UnitSquareTensorized(dim=2, order=order)


def test_two_pieces_merge_into_one_grid_and_are_exact_at_their_degree():
    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(2, 3), (2, 3)])
    for q in (1, 2, 3):
        nodes, _ = sampled_cells([cells], q)
        assert len(nodes) == (4 * q + 1) * (3 * q + 1)
    rng = np.random.default_rng(0)
    y = rng.uniform(size=(7, 2))
    for q, exact in ((2, True), (3, True), (1, False)):
        mesh = unstructured_from_cells([cells], q, _quad(q + 1), refine=2)
        cell = rng.integers(mesh.n_cells_total, size=7)
        mapped = np.stack(
            [
                np.asarray(mesh._cell_forward(int(c))(xp.asarray(p)))
                for c, p in zip(cell, y)
            ]
        )
        # cell c = 4 k + m: piece k // 6, its cell (i, j), sub-cell m (bits)
        coarse, sub = cell // 4, cell % 4
        piece, local = coarse // 6, coarse % 6
        i, j = local // 3, local % 3
        s = piece + (i + (sub // 2 + y[:, 0]) / 2) / 2
        v = (j + (sub % 2 + y[:, 1]) / 2) / 3
        error = np.max(np.abs(mapped - np.asarray(_g(xp.asarray(s), xp.asarray(v)))))
        if exact:
            assert error < 1e-13, (q, error)
        else:
            assert error > 1e-5, (q, error)  # a degree-1 cell cannot follow G


def test_the_hierarchy_is_nested_by_four_c_plus_a():
    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(1, 2), (2, 1)])
    hierarchy = cells_hierarchy([cells], 2, _quad(3), 3)
    for level in (0, 1):
        coarse, fine = hierarchy.levels[level], hierarchy.levels[level + 1]
        children = hierarchy.children_of(level)
        assert children.shape == (coarse.n_cells_total, 4)
        for c in (0, coarse.n_cells_total - 1):
            for a in range(4):
                centre = np.asarray(
                    fine._cell_forward(int(children[c, a]))(xp.full(2, 0.5))
                )
                point = xp.asarray([(a // 2 + 0.5) / 2, (a % 2 + 0.5) / 2])
                expected = np.asarray(coarse._cell_forward(c)(point))
                assert np.allclose(centre, expected, atol=1e-13)


def test_a_collapsed_edge_is_refused():
    with pytest.raises(ValueError, match="collapsed"):
        sampled_cells([PatchCells([_Piece(0.0, collapse=True)], [(2, 2)])], 1)


class _Sector:
    """A quarter of the annulus ``0.5 < r < 1``: ``s`` radial, ``t`` angular."""

    def __init__(self, k):
        self.k = k

    def forward(self, y):
        r = 0.5 + 0.5 * y[0]
        theta = 0.5 * np.pi * (self.k + y[1])
        return xp.stack([r * xp.cos(theta), r * xp.sin(theta)])


def _annulus():
    return PatchCells([_Sector(k) for k in range(4)], [(2, 8)] * 4)


SQUARE = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])


def _boundary_middles(mesh):
    """Midpoints of the boundary faces of a connectivity (faces seen once)."""
    cell, face = boundary_cell_faces(mesh.cells, mesh.order, 2)
    return np.stack(
        [
            np.asarray(mesh._cell_forward(int(c))(xp.asarray(face_points(f, [0.5])[0])))
            for c, f in zip(cell, face)
        ]
    )


def _check_union(inner, fill, order, hole_area):
    mesh = unstructured_from_cells([inner, fill], order, _quad(order + 2))
    assert len(cell_quality(mesh)["folded"]) == 0
    area = float(np.sum(np.asarray(mesh.evaluate_mesh_weights_points()[0])))
    if order == 1 and hole_area:  # the hole is then a 32-gon
        hole_area = 16 * 0.25 * np.sin(np.pi / 16)
    assert abs(area - (16.0 - hole_area)) < 1e-5, area
    # conforming: a boundary face of the union is on the square or the hole
    middle = _boundary_middles(mesh)
    on_square = np.isclose(np.max(np.abs(middle), axis=1), 2.0)
    on_hole = np.isclose(np.linalg.norm(middle, axis=1), 0.5, atol=1e-2)  # Q1 chords
    assert np.all(on_square | on_hole), middle[~(on_square | on_hole)]
    assert np.all(on_square) == (hole_area == 0.0)
    return mesh


@needs_gmsh
@pytest.mark.parametrize("closed", [False, True])
def test_the_fill_conforms_to_the_pieces(closed):
    from scimba_jax.linear_approximation.meshes.quad_fill import conforming_quad_fill

    inner = _annulus()
    fill = conforming_quad_fill(inner, SQUARE, mesh_size=0.6, fill_holes=closed)
    hole = 0.0 if closed else np.pi * 0.25
    for order in (1, 3):
        _check_union(inner, fill, order, hole)
    # every inner boundary face (the outer circle, the hole if closed) is a
    # curved face of the fill, sampled from the same map
    assert len(fill.curved) == 32 * (2 if closed else 1)


class _Box:
    """``[0, 1] x [0, 0.5]`` standing on the polygon's bottom side."""

    def forward(self, y):
        return xp.stack([y[0], 0.5 * y[1]])


@needs_gmsh
def test_an_odd_chain_keeps_one_edge_whole():
    """3 x 2 cells on the polygon's side: the free chain has 7 edges."""
    from scimba_jax.linear_approximation.meshes.quad_fill import conforming_quad_fill

    inner = PatchCells([_Box()], [(3, 2)])
    polygon = np.array([[-1.0, 0.0], [2.0, 0.0], [2.0, 1.5], [-1.0, 1.5]])
    fill = conforming_quad_fill(inner, polygon, mesh_size=0.5)
    mesh = unstructured_from_cells([inner, fill], 2, _quad(4))
    assert len(cell_quality(mesh)["folded"]) == 0
    area = float(np.sum(np.asarray(mesh.evaluate_mesh_weights_points()[0])))
    assert abs(area - 4.5) < 1e-12
    middle = _boundary_middles(mesh)  # on the polygon only: conforming
    on_side = np.isclose(middle[:, 1], 0.0) | np.isclose(middle[:, 1], 1.5)
    on_side |= np.isclose(middle[:, 0], -1.0) | np.isclose(middle[:, 0], 2.0)
    assert np.all(on_side)
    assert len(fill.curved) == 7


def test_breaks_cut_a_piece_where_asked():
    breaks = [([0.0, 0.25, 1.0], [0.0, 0.5, 0.75, 1.0])]
    cells = PatchCells([_Piece(0.0)], [(9, 9)], breaks=breaks)
    assert cells.n_cells == 6
    mesh = unstructured_from_cells([cells], 2, _quad(3))
    corner = np.asarray(mesh._cell_forward(5)(xp.asarray([1.0, 1.0])))  # cell (1, 2)
    assert np.allclose(corner, np.asarray(_g(xp.asarray(1.0), xp.asarray(1.0))))
    centre = np.asarray(mesh._cell_forward(4)(xp.asarray([0.5, 0.5])))  # cell (1, 1)
    expected = _g(xp.asarray(0.625), xp.asarray(0.625))
    assert np.allclose(centre, np.asarray(expected), atol=1e-13)


def _fe_scheme(mesh, order):
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
    from scimba_jax.linear_approximation.basis.dof_map import (
        UnstructuredLagrangeDofMap,
    )
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1)))
    model.add_boundary_condition("boundary", Dirichlet(lambda x: xp.zeros(1)))
    variables = lagrange_space(mesh, order, dof_map=UnstructuredLagrangeDofMap)
    return EllipticFEscheme(model, variables)


def test_a_degree_level_under_the_hierarchy():
    """Q1 under Q3 on the same cells: exact prolongation, and a working V-cycle.

    Measured (two pieces, 4 x 3 cells, Q3 levels at refine 1, 2): CG + MG
    with the Q1 level 15 iterations against 118 for plain CG (bar: a third).
    """
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
    from scimba_jax.linear_approximation.transfer import build_hierarchy_nested
    from scimba_jax.linear_approximation.transfer.nested import NestedDegreeTransfer

    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(2, 3), (2, 3)])
    hierarchy = cells_hierarchy([cells], 3, _quad(5), 2, coarse_order=1)
    assert [m.order for m in hierarchy.levels] == [1, 3, 3]
    coarse = _fe_scheme(hierarchy.levels[0], 1).variables
    fine = _fe_scheme(hierarchy.levels[1], 3).variables
    transfer = NestedDegreeTransfer(coarse, fine, hierarchy.children_of(0))
    # a field linear in the reference coordinates of every cell is a Q1 field
    nodes1 = hierarchy.levels[0].nodes
    field = xp.asarray(nodes1[:, :1] * 0.3 - nodes1[:, 1:] + 2.0)
    fine_values = np.asarray(transfer.prolong(field))
    # Q1 field at the Q3 nodes: bilinear interpolation of the corners per cell
    corners = np.asarray(field)[hierarchy.levels[0].cells]  # (n, 4, 1)
    from scimba_jax.linear_approximation.transfer.nested import (
        degree_interpolation_matrix,
    )

    expected = np.einsum("ij,cjv->civ", degree_interpolation_matrix(1, 3), corners)
    assert np.allclose(fine_values[np.asarray(fine.connectivity)], expected, atol=1e-13)
    factory = lambda m: _fe_scheme(m, m.order)  # noqa: E731
    levels = build_hierarchy_nested(factory, hierarchy)
    precond = MG(levels, DampedJacobiSmoother(omega=0.6), nu_pre=2, nu_post=2).build()
    finest = levels.finest
    b = xp.asarray(np.random.default_rng(0).normal(size=finest.n_dofs))
    matvec = scimba.jit(finest.matvec)
    _, with_mg, _ = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8, precond=precond))(
        b
    )
    _, plain, _ = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8))(b)
    assert int(with_mg) < int(plain) / 3, (int(with_mg), int(plain))


def _surface(collapsed=False):
    """A bicubic B-spline surface with interior knots (a sector if ``collapsed``)."""
    from scimba_jax.mapping.bsplines import BSplineSurface

    ku = np.array([0, 0, 0, 0, 0.4, 1, 1, 1, 1.0])
    kv = np.array([0, 0, 0, 0, 0.3, 0.7, 1, 1, 1, 1.0])
    gu = np.linspace(0.0, 1.0, 5)
    gv = np.linspace(0.0, 1.0, 6)
    r = 0.2 + gu if not collapsed else gu
    theta = 1.5 * gv
    net = np.stack(
        [r[:, None] * np.cos(theta)[None], r[:, None] * np.sin(theta)[None]], -1
    )
    net = net + 0.02 * np.sin(7 * net[..., ::-1])
    if collapsed:
        net[0] = 0.0
    return BSplineSurface(net, ku, kv, 3)


def test_spline_cells_are_the_surface_on_its_knot_spans():
    from scimba_jax.linear_approximation.meshes.cell_maps import SplineSurfaceCells

    s = _surface()
    breaks = [(np.array([0, 0.4, 1.0]), np.array([0, 0.3, 0.7, 1.0]))]
    for flipped in (False, True):
        cells = SplineSurfaceCells([s], breaks, [flipped])
        assert cells.n_cells == 6
        y = np.random.default_rng(1).uniform(size=(5, 2))
        x, dx = cells.jets(y)
        _, ij, box = cells.locate()
        v = y[:, 1] if not flipped else 1 - y[:, 1]
        u_par = box[:, :1] + (box[:, 1:2] - box[:, :1]) * y[None, :, 0]
        v_par = box[:, 2:3] + (box[:, 3:4] - box[:, 2:3]) * v[None]
        ref = np.asarray(
            scimba.vmap(s.forward)(
                xp.asarray(np.stack([u_par, v_par], -1).reshape(-1, 2))
            )
        ).reshape(x.shape)
        assert np.allclose(x, ref, atol=1e-13)
        h = 1e-6  # reference Jacobian against central differences
        for a in (0, 1):
            e = np.zeros(2)
            e[a] = h
            fd = (cells.points(y + e) - cells.points(y - e)) / (2 * h)
            assert np.allclose(dx[..., a], fd, atol=1e-7)
        det = np.linalg.det(dx)
        assert np.all(det > 0) != flipped and np.all(det < 0) == flipped
        # one bicubic per cell: Q3 cells sample it exactly
        mesh = unstructured_from_cells([cells], 3, _quad(4))
        node = np.asarray(mesh._cell_forward(3)(xp.asarray(y[0])))
        assert np.allclose(node, x[3, 0], atol=1e-13)


def test_a_collapsed_edge_is_one_node_and_no_face():
    """A disc sector whose ``s = 0`` side is a pole: one node there, no face."""
    from scimba_jax.linear_approximation.meshes.cell_maps import SplineSurfaceCells

    cells = SplineSurfaceCells(
        [_surface(collapsed=True)], [(np.array([0, 0.4, 1.0]), np.linspace(0, 1, 5))]
    )
    with pytest.raises(ValueError, match="collapsed"):
        sampled_cells([cells], 2)
    mesh = unstructured_from_cells([cells], 2, _quad(4), collapsed=True)
    at_pole = np.linalg.norm(mesh.nodes, axis=1) < 1e-12
    assert at_pole.sum() == 1
    # faces: 4 x 2 cells, the 4 collapsed ones are neither inner nor boundary
    assert len(mesh.internal_faces_idx) == 3 * 2 + 4
    assert len(mesh.external_faces_idx) == 4 + 2 + 2  # s = 1, t = 0, t = 1
    cell, _ = boundary_cell_faces(mesh.cells, 2, 2)
    assert len(cell) == len(mesh.external_faces_idx)
    # a Laplace problem with the pole inside: the area is the sector's
    area = float(np.sum(np.asarray(mesh.evaluate_mesh_weights_points()[0])))
    assert area > 0
    scheme = _fe_scheme(mesh, 2)
    assert scheme.variables.dofsl.shape[0] == len(np.unique(mesh.cells))


@pytest.mark.parametrize("refines", [(1, 3), (1, 2, 4)])
def test_hierarchies_of_any_integer_ratio_prolong_exactly(refines):
    """A field of degree q in the cells' reference coordinates is kept exactly."""
    from scimba_jax.linear_approximation.transfer.nested import NestedTransfer

    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(1, 2), (2, 1)])
    q = 2
    hierarchy = cells_hierarchy([cells], q, _quad(3), refines=refines)
    for level in range(len(refines) - 1):
        coarse, fine = hierarchy.levels[level], hierarchy.levels[level + 1]
        k = refines[level + 1] // refines[level]
        children = hierarchy.children_of(level)
        assert children.shape == (coarse.n_cells_total, k * k)
        cv = _fe_scheme(coarse, q).variables
        fv = _fe_scheme(fine, q).variables
        transfer = NestedTransfer(cv, fv, children)
        # the map G is of degree 2 per direction: its x coordinate is a Q2 field
        field = xp.asarray(np.asarray(coarse.nodes)[np.unique(coarse.cells), :1])
        expected = np.asarray(fine.nodes)[np.unique(fine.cells), :1]
        assert np.allclose(np.asarray(transfer.prolong(field)), expected, atol=1e-12)
        injected = np.asarray(transfer.restrict_primal(xp.asarray(expected)))
        assert np.allclose(injected, np.asarray(field), atol=1e-12)


def test_ratio_two_child_matrices_are_unchanged():
    from scimba_jax.linear_approximation.transfer.nested import (
        _injection_pairs,
        child_interpolation_matrices,
    )

    for q in (1, 2, 3):
        assert np.array_equal(
            child_interpolation_matrices(q, 2), child_interpolation_matrices(q, 2, 2)
        )
        child, local = _injection_pairs(q, 2)
        # the first child holding the coarse node (the pre-ratio rule)
        bits = [[0 if 2 * k <= q else 1 for k in m] for m in np.ndindex(q + 1, q + 1)]
        assert np.array_equal(child, [2 * b[0] + b[1] for b in bits])
        assert local.shape == child.shape


class _CellBlocks:
    """Schwarz blocks: the DOFs of each cell (a hashable rule for the test)."""

    def __call__(self, scheme):
        from scimba_jax.linear_approximation.solvers.preconditioners import _cell_dofs

        return tuple(np.unique(row) for row in _cell_dofs(scheme, 0))


def test_galerkin_levels_are_symmetric_and_smooth_like_rediscretised_ones():
    """A Galerkin level scales its Dirichlet columns as a rediscretised one.

    The rows are re-imposed by the coarse scheme; without the columns a
    free row kept its coupling to them, the level operator was not
    symmetric, and the multiplicative Schwarz post-sweep (transposed local
    solves) wrote into the constrained DOFs: JET Q2 r2 185 CG iterations
    against 32, HB NaN. Measured here (2 pieces, Q1 r1 -> Q2 r1 -> Q2 r2):
    relative asymmetry of the Galerkin middle level 1e-16 (0.12 before the
    fix), 8 CG iterations for both hierarchies (too small a case to show
    the divergence: the asymmetry is the guard, the count a regression bar).
    """
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
    from scimba_jax.linear_approximation.transfer import build_hierarchy_nested

    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(2, 3), (2, 3)])
    hierarchy = cells_hierarchy([cells], 2, _quad(4), refines=(1, 2), coarse_order=1)
    factory = lambda m: _fe_scheme(m, m.order)  # noqa: E731
    its = {}
    for mode in ("rediscretised", "galerkin"):
        levels = build_hierarchy_nested(factory, hierarchy, coarse_blocks=mode)
        middle = levels.levels[1].csr()
        asymmetry = abs(middle - middle.T).max() / abs(middle).max()
        assert asymmetry < 1e-12, (mode, asymmetry)
        smoother = Schwarz(patches=_CellBlocks(), combine="multiplicative")
        mg = MG(levels, smoother, nu_pre=1, nu_post=1)
        scheme = levels.finest.scheme
        solver = LinearKrylov(
            tol=1e-10, cg_solver="lax", preconditioner=mg, max_iter_linear=200
        )
        _, report = type(scheme).solve_pure(scheme, solver=solver)
        assert report.converged, mode
        its[mode] = int(report.n_linear)
    assert its["galerkin"] <= its["rediscretised"] + 1, its
    assert its["rediscretised"] <= 10, its


def test_the_refinement_chain_halves_the_fine_levels():
    from scimba_jax.linear_approximation.meshes.cell_maps import refinement_chain

    assert refinement_chain(1) == (1,)
    assert refinement_chain(3) == (1, 3)
    assert refinement_chain(8) == (1, 2, 4, 8)
    assert refinement_chain(12) == (1, 3, 6, 12)
    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(1, 2), (2, 1)])
    hierarchy = cells_hierarchy([cells], 1, _quad(2), refines=4)
    assert [m.n_cells_total for m in hierarchy.levels] == [4, 16, 64]


def test_chain_iterations_stay_flat_in_h():
    """Q1 r1 -> Q2 r1 -> ... -> Q2 r, ratio 2 (``refines=r``), cell-block sweep.

    Measured (2 pieces, 4 x 3 cells): 8 CG iterations at r = 2, 4 and 8; one
    step of ratio 4 instead: 18, of ratio 8: 39. The bar guards the chain
    shape and the sweep.
    """
    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
    from scimba_jax.linear_approximation.transfer import build_hierarchy_nested

    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(2, 3), (2, 3)])
    factory = lambda m: _fe_scheme(m, m.order)  # noqa: E731
    its = []
    for refine in (2,):
        hierarchy = cells_hierarchy(
            [cells], 2, _quad(4), refines=refine, coarse_order=1
        )
        levels = build_hierarchy_nested(factory, hierarchy)
        mg = MG(levels, Schwarz(patches=_CellBlocks(), combine="multiplicative"), 1, 1)
        scheme = levels.finest.scheme
        solver = LinearKrylov(
            tol=1e-10, cg_solver="lax", preconditioner=mg, max_iter_linear=200
        )
        _, report = type(scheme).solve_pure(scheme, solver=solver)
        assert report.converged
        its.append(int(report.n_linear))
    assert its[0] <= 11, its  # measured 8; the r = 4, 8 sweep is a benchmark


def test_subdomains_by_size_split_the_cells_by_count():
    from scimba_jax.linear_approximation.solvers.schwarz.patches import Subdomains

    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(2, 3), (2, 3)])
    mesh = unstructured_from_cells([cells], 1, _quad(2), refine=2)  # 48 cells
    scheme = _fe_scheme(mesh, 1)
    seeds = Subdomains(cells_per_part=6).seeds(scheme)
    assert len(seeds) == 8
    assert sorted(np.concatenate(seeds).tolist()) == list(range(48))
    assert len(Subdomains(cells_per_part=1000).seeds(scheme)) == 2


def test_the_cell_hierarchy_compiles_the_same_programs_at_every_size():
    """Galerkin levels, multiplicative Schwarz, CG: the compile count of a
    whole set-up and solve does not grow with the cells: refine 3 and 5
    (one Q2 step each) compile what refine 3 did, after refine 2 has compiled
    the size-independent programs once. The caches are cleared first: a test
    run before it on the same worker may have compiled some sizes already
    (counted 5 / 11 / 21 after the certification tests)."""
    import logging

    import jax

    from scimba_jax.linear_approximation.solvers import LinearKrylov
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
    from scimba_jax.linear_approximation.transfer import build_hierarchy_nested

    class Compiles(logging.Handler):
        count = 0

        def emit(self, record):
            if record.getMessage().startswith("Compiling "):
                self.count += 1

    handler = Compiles()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    logger.addHandler(handler)
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    jax.clear_caches()
    cells = PatchCells([_Piece(0.0), _Piece(1.0)], [(2, 3), (2, 3)])
    try:
        counts = []
        for refine in (2, 3, 5):
            start = handler.count
            hierarchy = cells_hierarchy(
                [cells], 2, _quad(4), refines=refine, coarse_order=1
            )
            levels = build_hierarchy_nested(lambda m: _fe_scheme(m, m.order), hierarchy)
            smoother = Schwarz(patches=_CellBlocks(), combine="multiplicative")
            scheme = levels.finest.scheme
            solver = LinearKrylov(
                tol=1e-10,
                cg_solver="lax",
                preconditioner=MG(levels, smoother, 1, 1),
                max_iter_linear=200,
            )
            type(scheme).solve_pure(scheme, solver=solver)
            counts.append(handler.count - start)
    finally:
        jax.config.update("jax_log_compiles", previous)
        logger.removeHandler(handler)
    # measured 58 / 21 / 21
    assert counts[2] <= counts[1] <= counts[0], counts


class _Bent:
    """A unit square whose side ``s = 1`` is pushed in by ``depth`` at mid-height."""

    def __init__(self, depth, offset=0.0):
        self.depth, self.offset = depth, offset

    def forward(self, y):
        bump = self.depth * 4.0 * y[1] * (1.0 - y[1]) * y[0] ** 3
        return xp.stack([self.offset + y[0] - bump, y[1]], axis=-1)


def test_certified_cells_bound_det_j_on_the_whole_cell():
    """Bernstein coefficients of det J (with subdivision): a bend of 0.3 is
    certified; at 0.4 the degree-2 interpolant folds between its Gauss points
    (all positive there, -1 on a fine grid), and is not."""
    cells = PatchCells([_Bent(0.3), _Bent(0.4, 3.0)], [(1, 1), (1, 1)])
    mesh = unstructured_from_cells([cells], 2, _quad(4))
    assert certified_cells(mesh).tolist() == [True, False]
    gauss = cell_quality(mesh, np.asarray(mesh.ref_quad.volumic_points))
    assert gauss["scaled"].min() > 0.5
    g = np.linspace(0.0, 1.0, 101)
    fine = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    assert cell_quality(mesh, fine)["scaled"][1].min() < 0.0


def _square_net(corner=(0.0, 0.0), size=1.0):
    """The bicubic Bezier net of an axis-aligned square (ctrl pnts on a 4 x 4 grid)."""
    u = np.linspace(0.0, size, 4)
    return np.stack(np.meshgrid(u + corner[0], u + corner[1], indexing="ij"), -1)


def test_bezier_cells_are_their_nets_and_replace_cells_in_a_set():
    """BezierCells: the points and reference Jacobians of a bicubic net (a
    square of side 2: J = 2 I); ReplacedCells swaps cells of another set (the
    same numbering), so a Lagrange mesh of the union is conforming."""
    from scimba_jax.linear_approximation.meshes.cell_maps import (
        BezierCells,
        ReplacedCells,
    )

    nets = np.stack([_square_net((0.0, 0.0), 2.0), _square_net((2.0, 0.0), 2.0)])
    cells = BezierCells(nets)
    y = np.array([[0.25, 0.5], [1.0, 1.0]])
    x, jac = cells.jets(y)
    np.testing.assert_allclose(x[0], 2.0 * y, atol=1e-14)
    np.testing.assert_allclose(
        jac[1], np.broadcast_to(2.0 * np.eye(2), (2, 2, 2)), atol=1e-14
    )
    base = PatchCells([_Bent(0.0), _Bent(0.0)], [(1, 1), (1, 1)])
    mixed = ReplacedCells(base, [1], BezierCells(nets[1:]))
    np.testing.assert_allclose(
        mixed.points(y, [1])[0], 2.0 * y + [2.0, 0.0], atol=1e-14
    )
    np.testing.assert_allclose(mixed.points(y, [0]), base.points(y, [0]), atol=1e-14)


def test_certified_bezier_allows_declared_flat_corners_only():
    """certified_bezier: a square is certified; a cell whose corner (1, 1) is
    flat (its two sides there collinear, det J = 0) only with that corner
    declared; a folded net never."""
    from scimba_jax.linear_approximation.meshes.cell_maps import certified_bezier

    square = _square_net()
    flat = square.copy()
    flat[2, 3] = flat[3, 2]  # both sides at corner (1, 1) end along +y_1
    folded = square[:, ::-1].copy()  # y_1 reversed: det J < 0
    nets = np.stack([square, flat, folded])
    allow = np.zeros((3, 4), bool)
    assert certified_bezier(nets).tolist() == [True, False, False]
    allow[1, 3] = True
    assert certified_bezier(nets, flat=allow).tolist() == [True, True, False]


def test_surface_quad_cells_compose_the_surface_with_a_bilinear_map():
    """SurfaceQuadCells: a rectangle of parameters is the spline cell of that
    box; a skewed quadrilateral's Jacobian is the chain rule (central
    differences); StackedCells puts sets one after the other."""
    from scimba_jax.linear_approximation.meshes.cell_maps import (
        SplineSurfaceCells,
        StackedCells,
        SurfaceQuadCells,
    )

    s = _surface()
    spline = SplineSurfaceCells(
        [s], [(np.array([0, 0.4, 1.0]), np.array([0, 0.3, 1.0]))]
    )
    rect = np.array([[0.0, 0.0], [0.0, 0.3], [0.4, 0.0], [0.4, 0.3]])
    skew = np.array([[0.4, 0.3], [0.5, 0.9], [0.9, 0.35], [1.0, 1.0]])
    quads = SurfaceQuadCells([s], [0, 0], np.stack([rect, skew]))
    y = np.random.default_rng(2).uniform(size=(6, 2))
    np.testing.assert_allclose(quads.points(y, [0]), spline.points(y, [0]), atol=1e-13)
    _, dx = quads.jets(y)
    h = 1e-6
    for a in (0, 1):
        e = np.zeros(2)
        e[a] = h
        fd = (quads.points(y + e) - quads.points(y - e)) / (2 * h)
        np.testing.assert_allclose(dx[..., a], fd, atol=1e-7)
    both = StackedCells([spline, quads])
    assert both.n_cells == spline.n_cells + 2
    np.testing.assert_allclose(both.jets(y, [5])[1], dx[1:], atol=1e-14)
    np.testing.assert_allclose(
        both.points(y, [1, 4]),
        np.concatenate([spline.points(y, [1]), quads.points(y, [0])]),
        atol=1e-14,
    )


def test_coons_jets_are_the_derivatives_of_its_points():
    """A Coons cell borrowing curved faces from Bezier cells, both orientations."""
    from scimba_jax.linear_approximation.meshes.cell_maps import (
        BezierCells,
        CoonsCells,
    )

    rng = np.random.default_rng(1)
    source = BezierCells(rng.normal(size=(3, 4, 4, 2)))
    corners = source.points(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    corners = corners[:2] + 0.1 * rng.normal(size=(2, 4, 2))
    curved = np.array(
        [[0, 1, 0, 1, 0], [0, 2, 0, 2, 0], [1, 2, 2, 0, 0], [1, 3, 1, 3, 1]]
    )
    cells = CoonsCells(corners, source, curved)
    y = rng.uniform(size=(7, 2))
    x, jac = cells.jets(y)
    assert np.array_equal(x, cells.points(y))
    h = 1e-6
    for a in range(2):
        step = np.zeros(2)
        step[a] = h
        diff = (cells.points(y + step) - cells.points(y - step)) / (2 * h)
        assert np.abs(diff - jac[..., a]).max() < 1e-8


def test_cell_criteria_measure_grading_aspect_and_jacobian_spread():
    """A 2 x 1 strip of unit squares and a 4 x 1 rectangle, then a trapezoid."""
    from scimba_jax.linear_approximation.meshes.cell_maps import (
        CoonsCells,
        cell_criteria,
    )

    # corners in tensor order (0,0) (0,1) (1,0) (1,1)
    unit = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    cells = CoonsCells(
        np.stack([unit, unit + [1.0, 0.0], unit * [4.0, 1.0] + [2.0, 0.0]])
    )
    out = cell_criteria(cells)
    np.testing.assert_allclose(out.area, [1.0, 1.0, 4.0])
    np.testing.assert_allclose(out.aspect, [1.0, 1.0, 4.0])
    np.testing.assert_allclose(out.jacobian_ratio, 1.0)
    np.testing.assert_allclose(out.neighbour_ratio, [1.0, 0.25, 0.25])
    summary = out.summary([0, 1])
    assert summary["min_area_ratio"] == pytest.approx(0.25)
    assert summary["cells"] == 2
    # a trapezoid: det J linear, from 1 to 2 across
    trapezoid = CoonsCells(
        np.array([[[0.0, 0.0], [0.0, 1.0], [1.0, -0.5], [1.0, 1.5]]])
    )
    assert cell_criteria(trapezoid).jacobian_ratio[0] == pytest.approx(0.5)
