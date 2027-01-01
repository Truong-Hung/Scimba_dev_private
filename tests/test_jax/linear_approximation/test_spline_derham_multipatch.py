"""The spline de Rham sequence on multipatch domains (plan phase P3).

Layouts of the plan (section 4a), each with uniform and graded knots:

* L1 ``tjunction``: the unit square in 3 patches, the east side of A split
  between B and C (segments), B turned a quarter, a smooth warp;
* L2 ``ogrid``: the O-grid disk with exact circle arcs (valence-3 vertices);
* L3 ``annulus``: four exact polar sectors closing a ring (Betti 1);
* L4 ``star5``: a pentagon cut around one interior valence-5 vertex;
* L5 ``curved``: one curved patch (the reparametrisation alone).

Checked: the segment macro-mesh (vertices, partial sides, refusals), the C^0
caps of a T-junction, the Euler characteristic and Betti numbers of the
discrete complex, ``d d = 0`` exactly, the combinatorial ``E_k`` against the
``continuity_extraction`` oracle, the trace jumps at interface points, the
commuting diagram, the conforming projection (and where it does not commute),
the rates of the projections and of the three Hodge-Laplacian problems, the
multigrid counts with the spline AFW stars, the compile count across
refinements.
"""

import logging

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    VectorVariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.spline_multipatch import (
    SplineDeRham,
    extraction_matrix,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schwarz.patches import (
    SplineSupportStars,
)
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    ChebyshevSmoother,
    cell_closure_patches,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.mapping.macro_mesh import (
    MacroMesh,
    Segment,
    macro_mesh_annulus_sectors,
    macro_mesh_star_polygon,
)
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.mapping.reparametrised import graded_breaks
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm

xp = scimba.xp
GRADING = 8.0
LAYOUTS = ("tjunction", "ogrid", "annulus", "star5", "curved")
_MASS = MassWeakForm(dim=2)


# -- the layouts ------------------------------------------------------------------


def _warped_affine(p, params):
    """An affine patch of the unit square, then a warp fixing the square's sides."""
    x = params[0:2] + p[0] * params[2:4] + p[1] * params[4:6]
    bump = xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1])
    return xp.stack([x[0] + 0.08 * bump, x[1] + 0.06 * bump])


def _affine(p, params):
    return params[0:2] + p[0] * params[2:4] + p[1] * params[4:6]


def _transition(p, params):
    """O-grid transition patch: square side (t = 0) to circle arc (t = 1)."""
    angle = params[0] + p[0] * (params[1] - params[0])
    square = params[2:4] + p[0] * (params[4:6] - params[2:4])
    arc = xp.stack([xp.cos(angle), xp.sin(angle)])
    return (1.0 - p[1]) * square + p[1] * arc


def _curved(p, params):
    return xp.stack(
        [p[0] + 0.2 * p[1] * p[1] + 0.3 * p[0] * p[1], p[1] + 0.1 * xp.sin(3 * p[0])]
    )


def _t_junction():
    """A = [0, 1/2] x [0, 1]; B = [1/2, 1] x [0, 1/2] turned; C = [1/2, 1]^2 / 2."""
    a = FunctionQuadMapping(_warped_affine, np.r_[0, 0, 0.5, 0, 0, 1])
    # B: u runs up along x = 1, v runs west: its north side is the line x = 1/2
    b = FunctionQuadMapping(_warped_affine, np.r_[1.0, 0.0, 0, 0.5, -0.5, 0])
    c = FunctionQuadMapping(_warped_affine, np.r_[0.5, 0.5, 0.5, 0, 0, 0.5])
    segments = [
        Segment(0, 1, (0, 1), 1, 2, (0, 1), False),
        Segment(0, 1, (1, 2), 2, 3, (0, 1), False),
        Segment(1, 1, (0, 1), 2, 0, (0, 1), True),
    ]
    unit = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    macro_breaks = [(np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0])), unit, unit]
    return MacroMesh.from_segments([a, b, c], segments, macro_breaks)


def _ogrid(half=0.45):
    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    angles = np.pi * np.array([-0.75, -0.25, 0.25, 0.75, 1.25])
    maps = [FunctionQuadMapping(_affine, np.r_[-half, -half, 2 * half, 0, 0, 2 * half])]
    for k in range(4):
        maps.append(
            FunctionQuadMapping(
                _transition,
                np.r_[angles[k], angles[k + 1], corners[k], corners[(k + 1) % 4]],
            )
        )
    # the centre's north and west sides run against the transitions' south ones
    segments = [Segment(0, k, (0, 1), 1 + k, 0, (0, 1), k >= 2) for k in range(4)]
    segments += [
        Segment(1 + k, 1, (0, 1), 1 + (k + 1) % 4, 3, (0, 1)) for k in range(4)
    ]
    return MacroMesh.from_segments(maps, segments)


def _symmetric_breaks(n, grading):
    """Breaks graded towards both ends (ratio ``grading``), nested in ``n``."""
    if grading == 1.0:
        return np.linspace(0.0, 1.0, n + 1)
    half = 0.5 * graded_breaks(n // 2, grading)
    return np.r_[half, 1.0 - half[::-1][1:]]


_MACROS: dict = {}


def _macro(name):
    if name not in _MACROS:
        _MACROS[name] = {
            "tjunction": _t_junction,
            "ogrid": _ogrid,
            "annulus": lambda: macro_mesh_annulus_sectors(0.5, 1.0).as_segments(),
            "star5": lambda: macro_mesh_star_polygon(5).as_segments(),
            "curved": lambda: MacroMesh.from_segments(
                [FunctionQuadMapping(_curved, np.zeros(1))], []
            ),
        }[name]()
    return _MACROS[name]


def _layout(name, n, grading, quad_order=7):
    macro = _macro(name)
    g = _symmetric_breaks(n, grading)
    if name == "tjunction":  # A's v axis is B's axis then C's
        breaks = [(g, np.r_[0.5 * g, 0.5 + 0.5 * g[1:]]), (g, g), (g, g)]
    else:
        breaks = [(g, g)] * macro.n_cells
    return BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=quad_order), breaks=breaks
    )


# -- the segment macro-mesh -------------------------------------------------------


def test_the_segment_macro_mesh_finds_its_vertices_and_partial_sides():
    macro = _macro("tjunction")
    # 8 vertices: the square's 4 corners, the T point (1/2, 1/2), the ends of
    # the line x = 1/2 and the east end of the line y = 1/2
    assert macro.n_nodes == 8 and macro.has_partial_segments
    # the T point, warped to (0.58, 0.56), is the corner shared by B and C
    t_point = np.flatnonzero(np.all(np.isclose(macro.nodes, [0.58, 0.56]), axis=1))
    assert t_point.size == 1
    shared = [p for p in range(3) if t_point[0] in macro.cells[p]]
    assert shared == [1, 2]
    # A's east side has no single neighbour: the whole-edge readers refuse
    with pytest.raises(NotImplementedError, match="segment"):
        block_interfaces(_layout("tjunction", 2, 1.0))
    assert physical_boundary_sides(macro, 0) == ["south", "north", "west"]
    # a whole-edge mesh keeps the corner-node fields of the old constructor
    old = macro_mesh_star_polygon(5)
    new = old.as_segments()
    assert not new.has_partial_segments
    assert len(new.interface_faces) == len(old.interface_faces) == 5
    assert np.array_equal(
        np.sort(new.neighbor_patch, 1), np.sort(old.neighbor_patch, 1)
    )


def test_segment_ends_that_do_not_meet_are_refused():
    macro = _macro("tjunction")
    bad = [Segment(0, 1, (0, 1), 2, 3, (0, 1), False)]  # A's lower half on C
    with pytest.raises(ValueError, match="apart"):
        MacroMesh.from_segments(macro.mappings, bad, macro.macro_breaks)


def test_non_matching_knots_on_a_segment_are_refused():
    macro = _macro("tjunction")
    g = np.linspace(0, 1, 3)
    graded = graded_breaks(2, 4.0)
    with pytest.raises(ValueError, match="matching knots"):
        BlockStructuredMesh(
            macro,
            None,
            UnitSquareTensorized(dim=2, order=4),
            breaks=[(g, np.r_[0.5 * g, 0.5 + 0.5 * g[1:]]), (graded, g), (g, g)],
        )


def _nested_t(fine_patch):
    """The T-junction with one patch refined twice along its segment sides."""
    g2, g4, g8 = (np.linspace(0, 1, n + 1) for n in (2, 4, 8))
    breaks = {
        None: [(g2, g4), (g2, g2), (g2, g2)],
        1: [(g2, g4), (g4, g4), (g2, g2)],
        0: [(g2, g8), (g2, g2), (g2, g2)],
    }[fine_patch]
    return BlockStructuredMesh(
        _macro("tjunction"), None, UnitSquareTensorized(dim=2, order=4), breaks=breaks
    )


@pytest.mark.parametrize("fine_patch", [1, 0])
def test_nested_breaks_on_a_segment_pair_each_fine_face_with_its_coarse_cell(
    fine_patch,
):
    """Plan S1 (notes/spline_segments_nested_c1_plan.md): one side of a segment
    refined twice. The segment keeps both cell lists; every fine face is paired
    with the coarse cell holding it (non-conforming interface rows), the C^0
    line at the T-point stays on A, nothing else is capped."""
    equal, nested = _nested_t(None), _nested_t(fine_patch)
    pairs = np.asarray(nested.interface_pairs)
    n_equal = np.asarray(equal.interface_pairs).shape[0]
    assert pairs.shape[0] > n_equal
    localised = pairs[pairs[:, 3] == -1]
    assert localised.shape[0] > 0 and np.all(localised[:, 5] >= 0)
    for faces_a, faces_b in nested.segment_faces:
        coarse, fine = sorted((len(faces_a), len(faces_b)))
        assert fine in (coarse, 2 * coarse)
    caps_a = nested.caps[0][1]
    assert caps_a is not None and np.count_nonzero(caps_a == 0) == 1
    assert nested.caps[1] == (None, None) and nested.caps[2] == (None, None)


@pytest.mark.parametrize("fine_patch", [1, 0])
def test_a_nested_segment_keeps_the_complex_exact(fine_patch):
    """Plan S2: the fine trace is the coarse one with its knots inserted
    (weighted rows of E, the coarse side master). d d = 0 exactly, Betti
    (1, 0, 0) for both middle spaces, p = 2, 3. The commuting diagram is
    NOT exact on a nested segment (measured 2.2e-3 at p = 2, 3.5e-4 at p = 3:
    the patchwise projection of the fine side is not the inserted coarse
    one); open decision, notes/spline_segments_nested_c1_plan.md."""
    block = _nested_t(fine_patch)
    for p in (2, 3):
        seq = SplineDeRham(block, p)
        assert seq.euler_characteristic() == 1
        assert seq.betti_numbers("hcurl") == (1, 0, 0)
        assert seq.betti_numbers("hdiv") == (1, 0, 0)
        for first in ("hcurl", "hdiv"):
            d0 = seq.derivative[("h1", first)]
            assert abs(seq.derivative[(first, "l2")] @ d0).max() == 0
        assert seq.extraction["h1"].rows is not None  # weighted rows present
        eye = np.eye(seq.n_global("h1"))
        for left in (seq.R["h1"], seq.R_avg["h1"]):  # both left inverses of E
            assert np.abs((left @ seq.E["h1"]).toarray() - eye).max() < 1e-14


def test_the_conforming_projection_on_a_nested_segment_keeps_the_rates():
    """Plan S2, decision (a) (approximate commutation accepted, 2026-11-19):
    on a nested T-junction the conforming projection ``E R_avg`` changes a
    smooth field's broken projection near the segment only, and that change
    decays faster than the projection error itself: measured in the broken
    L2 mass, p = 2, rates 3.66/3.68 (H1, projection order 3), 2.54/2.52
    (H(curl), order 2), 2.71/2.57 (H(div), order 2) over n = 2, 4, 8; p = 3,
    3.72/4.46, 3.34/3.50, 3.13/3.53 (orders 4, 3, 3). Checked here on H(curl),
    p = 2, n = 2, 4 (the cheapest)."""
    import scipy.sparse as sp

    from scimba_jax.linear_approximation.solvers.spline_hodge import spline_mass

    def gap(n):
        g = np.linspace(0, 1, n + 1)
        g2 = np.linspace(0, 1, 2 * n + 1)
        block = BlockStructuredMesh(
            _macro("tjunction"),
            None,
            UnitSquareTensorized(dim=2, order=6),
            breaks=[(g, g2), (g2, g2), (g, g)],
        )
        seq = SplineDeRham(block, 2, n_gauss=12)
        b = seq.broken_projection("hcurl", _one_form)
        d = seq.E["hcurl"] @ (seq.R_avg["hcurl"] @ b) - b
        mass = spline_mass(seq, "hcurl", broken=True)
        n_dofs = int(mass.n_dofs)
        blocks = type(mass).element_matrices(mass, xp.zeros(n_dofs))
        v, r, c = type(mass).coo_from_blocks(mass, blocks)
        m = sp.csr_matrix(
            (np.asarray(v), (np.asarray(r), np.asarray(c))), shape=(n_dofs, n_dofs)
        )
        return float(np.sqrt(d @ (m @ d)))

    coarse, fine = gap(2), gap(4)
    # measured 1.23e-3 -> 2.11e-4, rate 2.54 (the projection is order 2)
    assert np.log2(coarse / fine) > 2.2, (coarse, fine)


def test_breaks_that_are_not_nested_on_a_segment_are_refused():
    """3 cells against 2 along a segment: neither side's breaks contain the
    other's."""
    g2, g3, g4 = (np.linspace(0, 1, n + 1) for n in (2, 3, 4))
    with pytest.raises(ValueError, match="nested breaks are required"):
        BlockStructuredMesh(
            _macro("tjunction"),
            None,
            UnitSquareTensorized(dim=2, order=4),
            breaks=[(g2, g4), (g3, g2), (g2, g2)],
        )


def test_the_t_point_is_a_c0_line_of_the_split_patch_only():
    block = _layout("tjunction", 4, GRADING)
    # A (patch 0) has a C^0 line at v = 1/2 (its interior break 3 of 7); B and
    # C have none, and the caps did not travel (no break of B or C is matched
    # to v = 1/2 of A inside a segment)
    caps_a = block.caps[0]
    assert caps_a[0] is None and np.flatnonzero(caps_a[1] == 0).tolist() == [3]
    assert block.caps[1] == (None, None) and block.caps[2] == (None, None)
    # every interface face pairs a face of each side, 4 per segment
    assert block.interface_pairs.shape == (12, 6)


# -- the complex ----------------------------------------------------------------

_BETTI = {"tjunction": 1, "ogrid": 1, "annulus": 0, "star5": 1, "curved": 1}


@pytest.mark.parametrize("grading", [GRADING])
@pytest.mark.parametrize("name", LAYOUTS)
def test_euler_characteristic_betti_numbers_and_d_d_zero(name, grading):
    """chi = 1 (disk-like) or 0 (annulus); b = (1, 0, 0) or (1, 1, 0); d d = 0."""
    block = _layout(name, 2, grading)
    for p in (2, 3):
        seq = SplineDeRham(block, p)
        chi = _BETTI[name]
        assert seq.euler_characteristic() == chi
        b1 = 1 - chi
        assert seq.betti_numbers("hcurl") == (1, b1, 0)
        assert seq.betti_numbers("hdiv") == (1, b1, 0)
        for first, second in (("hcurl", "l2"), ("hdiv", "l2")):
            d0 = seq.derivative[("h1", first)]
            assert abs(seq.derivative[(first, second)] @ d0).max() == 0


def test_with_essential_conditions_the_relative_complex_has_the_right_ranks():
    """Dirichlet on the boundary: rank D_1 = dim V2 - 1 (disk, H(div) normal)."""
    seq = SplineDeRham(_layout("star5", 2, GRADING), 2)
    keep = {
        k: np.setdiff1d(np.arange(seq.n_global(k)), seq.boundary_dofs(k))
        for k in ("h1", "hdiv")
    }
    div = seq.derivative[("hdiv", "l2")][:, keep["hdiv"]].toarray()
    assert np.linalg.matrix_rank(div) == seq.n_global("l2") - 1
    grad = seq.derivative[("h1", "hdiv")][np.ix_(keep["hdiv"], keep["h1"])].toarray()
    assert np.linalg.matrix_rank(grad) == len(keep["h1"])  # no constant survives


def _canonical(extraction):
    """``E`` as a set of signed classes of local DOFs (numbering-free)."""
    matrix = extraction_matrix(extraction).tocsc()
    out = set()
    for g in range(matrix.shape[1]):
        rows = matrix.indices[matrix.indptr[g] : matrix.indptr[g + 1]]
        values = matrix.data[matrix.indptr[g] : matrix.indptr[g + 1]]
        order = np.argsort(rows)
        rows, values = rows[order], values[order]
        signs = np.round(values * np.sign(values[0])).astype(int)
        out.add(tuple(zip(rows.tolist(), signs.tolist())))
    return out


@pytest.mark.parametrize("name", ["ogrid", "annulus", "star5"])
def test_the_combinatorial_extraction_is_the_oracle(name):
    """The signed permutation from the segments equals the sampled constraints.

    ``continuity_extraction`` (jets of order 0, normal or tangential traces)
    gives the same classes and signs, up to the global numbering; measured
    residuals 1e-11 (O-grid, curved arcs matched by Newton) and below.
    """
    seq = SplineDeRham(_layout(name, 4, GRADING), 3)
    for kind, trace in (("h1", "jets"), ("hcurl", "tangential"), ("hdiv", "normal")):
        spaces = seq.spaces(kind)
        patches = (
            [VariablesPatchSpace(v, degree=3) for v in spaces]
            if kind == "h1"
            else [VectorVariablesPatchSpace(v) for v in spaces]
        )
        oracle, report = continuity_extraction(
            patches, block_interfaces(seq.block_mesh, 0, trace)
        )
        assert report.residual < 1e-10
        assert oracle.n_global == seq.n_global(kind)
        assert _canonical(oracle) == _canonical(seq.extraction[kind]), kind


def _field_values(variables, dofs, cells, x_hat):
    mesh = variables.mesh

    def one(cell, y):
        x = mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(cell, y[None]))[0]
        return type(variables).local_expansion_pure(variables, dofs, cell, x, y)

    return np.asarray(scimba.vmap(one)(xp.asarray(cells), xp.asarray(x_hat)))


# -- projections -----------------------------------------------------------------


def _phi(x):
    return np.sin(2 * x[:, 0] + 0.3) * np.cos(1.5 * x[:, 1]) + x[:, 0] * x[:, 1]


def _grad(x):
    return np.stack(
        [
            2 * np.cos(2 * x[:, 0] + 0.3) * np.cos(1.5 * x[:, 1]) + x[:, 1],
            -1.5 * np.sin(2 * x[:, 0] + 0.3) * np.sin(1.5 * x[:, 1]) + x[:, 0],
        ],
        -1,
    )


def _rot(x):
    g = _grad(x)
    return np.stack([g[:, 1], -g[:, 0]], -1)


def _one_form(x):
    return np.stack([np.cos(x[:, 1]) * x[:, 0] ** 2, np.sin(x[:, 0] + x[:, 1])], -1)


def _curl(x):
    return np.cos(x[:, 0] + x[:, 1]) + np.sin(x[:, 1]) * x[:, 0] ** 2


def _flux(x):
    return np.stack([np.sin(x[:, 0]) * x[:, 1], np.cos(x[:, 1]) * x[:, 0]], -1)


def _div(x):
    return np.cos(x[:, 0]) * x[:, 1] - np.sin(x[:, 1]) * x[:, 0]


@pytest.mark.parametrize("name", LAYOUTS)
def test_the_projections_commute_with_d(name):
    """``D_k Pi_k f = Pi_{k+1} d f``, p = 2, 3, graded knots (p = 5, which
    needs no other code path, is benchmark material:
    benchmarks/benchmarks_jax/spline_derham_preconditioners).

    With 12 Gauss points per piece the data integrals are exact to round-off:
    measured 2e-14 at most, 1.6e-12 on the O-grid (its arcs, mapped from both
    sides, agree to 1e-13). With the default ``p + 2`` points the gap is the
    quadrature error of the data (1e-9 at p = 2, grading 8).
    """
    block = _layout(name, 4, GRADING)
    for p in (2, 3):
        seq = SplineDeRham(block, p, n_gauss=12)
        d, pi = seq.derivative, seq.projection
        gaps = [
            d[("h1", "hcurl")] @ pi("h1", _phi) - pi("hcurl", _grad),
            d[("h1", "hdiv")] @ pi("h1", _phi) - pi("hdiv", _rot),
            d[("hcurl", "l2")] @ pi("hcurl", _one_form) - pi("l2", _curl),
            d[("hdiv", "l2")] @ pi("hdiv", _flux) - pi("l2", _div),
        ]
        assert max(np.abs(g).max() for g in gaps) < 1e-11, (p, gaps)


def test_the_conforming_projection_and_where_it_does_not_commute():
    """``P`` is idempotent and the identity on conforming fields; ``D^pw P`` is the
    CONGA derivative (conforming, ``(D^pw P)(D^pw P) = 0``); ``P D^pw != D^pw P``
    on a broken field at the valence-5 vertex (measured gap 1.8)."""
    seq = SplineDeRham(_layout("star5", 2, 1.0), 2)
    p0, p1 = seq.conforming_projection("h1"), seq.conforming_projection("hcurl")
    d0 = seq.patch_derivative[("h1", "hcurl")]
    d1 = seq.patch_derivative[("hcurl", "l2")]
    assert abs(p0 @ p0 - p0).max() < 1e-15
    g = np.random.default_rng(1).normal(size=seq.n_global("h1"))
    conforming = seq.E["h1"] @ g
    assert np.abs(p0 @ conforming - conforming).max() < 1e-14
    broken = np.random.default_rng(2).normal(size=seq.E["h1"].shape[0])
    conga = d0 @ (p0 @ broken)
    assert np.abs(p1 @ conga - conga).max() < 1e-14
    assert np.abs(d1 @ (p1 @ conga)).max() < 1e-14
    assert np.abs(p1 @ (d0 @ broken) - conga).max() > 0.1
    # a smooth field's broken projection is conforming already (P removes nothing)
    b = seq.broken_projection("hdiv", _flux)
    assert np.abs(seq.conforming_projection("hdiv") @ b - b).max() < 1e-13


def _l2_form(kind):
    zero = (lambda x: xp.zeros(1)) if kind == "h1" else (lambda x: xp.zeros(2))
    return (
        LaplacianWeakForm(dim=2, f=zero)
        if kind == "h1"
        else HdivWeakForm(dim=2, f=zero)
        if kind == "hdiv"
        else HcurlWeakForm(dim=2, f=zero)
    )


def _scalar_exact(x, mu=None):
    return (xp.sin(2 * x[0] + 0.3) * xp.cos(1.5 * x[1]))[None]


def _flux_exact(x, mu=None):
    return xp.stack([xp.sin(x[0]) * x[1], xp.cos(x[1]) * x[0]])


# -- the Hodge-Laplacians ------------------------------------------------------------


def _weight(name):
    def w(x):
        r2 = x[0] ** 2 + x[1] ** 2
        if name == "tjunction":
            return x[0] * (1 - x[0]) * x[1] * (1 - x[1])
        if name == "ogrid":
            return 1.0 - r2
        return (r2 - 0.25) * (1.0 - r2)  # annulus

    return w


def _problem(name, kind):
    w = _weight(name)

    def u_s(x):
        return w(x) * xp.cos(x[0] - 0.5 * x[1])

    def u_v(x):
        return w(x) * xp.stack([1.0 + x[1], xp.cos(x[0])])

    if kind == "h1":

        def f(x):
            return -xp.trace(scimba.jacfwd(scimba.grad(u_s))(x))[None]

        return LaplacianWeakForm(dim=2, f=f), lambda x, mu=None: u_s(x)[None]

    def div_u(x):
        return xp.trace(scimba.jacfwd(u_v)(x))

    def curl_u(x):
        j = scimba.jacfwd(u_v)(x)
        return j[1, 0] - j[0, 1]

    if kind == "hdiv":

        def f(x):
            return u_v(x) - scimba.grad(div_u)(x)

        return HdivWeakForm(dim=2, f=f), lambda x, mu=None: u_v(x)

    def f(x):
        g = scimba.grad(curl_u)(x)
        return u_v(x) + xp.stack([g[1], -g[0]])

    return HcurlWeakForm(dim=2, f=f), lambda x, mu=None: u_v(x)


# -- multigrid -------------------------------------------------------------------


def _mg_iterations(name, kind, p, levels, n_coarse=4, grading=GRADING):
    forms = {
        "h1": LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1)),
        "hcurl": HcurlWeakForm(dim=2, f=lambda x: xp.ones(2)),
        "hdiv": HdivWeakForm(dim=2, f=lambda x: xp.ones(2)),
    }
    if kind == "h1":
        smoother = ChebyshevSmoother(
            lower_fraction=None,
            inner=Schwarz(
                patches=cell_closure_patches,
                combine="additive",
                local_solver="inverse",
                scaling="multiplicity",
            ),
        )
    else:
        smoother = Schwarz(
            patches=SplineSupportStars(),
            combine="multiplicative",
            local_solver="auto",
            sweep_colours="coupling",
        )
    n_fine = n_coarse * 2 ** (levels - 1)
    hierarchy = build_hierarchy_structured(
        lambda n: SplineDeRham(_layout(name, int(n[0]), grading), p).container(
            kind, forms[kind]
        ),
        (n_fine, n_fine),
        levels,
    )
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    b = xp.asarray(np.random.default_rng(8).normal(size=hierarchy.finest.n_dofs))
    _, n_iter, _ = cg_lax(hierarchy.finest.matvec, b, tol=1e-8, precond=mg.build())
    return int(n_iter)


#: PCG iterations to 1e-8, one V(2, 2) cycle, coarsest 4 x 4 cells per patch,
#: graded 8, 2 and 3 levels (schwarz NOTES, "Spline AFW stars"): H1 Chebyshev
#: over cell closures; H(curl) / H(div) multiplicative spline stars (AFW).
#: Measured (2 / 3 levels; the tests run 2 levels): curved hcurl p = 2 6 / 8,
#: curved hdiv p = 3 11 / 13, T-junction h1 p = 2 8 / 10, hdiv p = 2 12 / 16.
#: Bounds = measured + ~25 to 35 %.
_MG_BOUNDS = {
    ("curved", "hcurl", 2): 11,
    ("curved", "hdiv", 3): 18,
    ("tjunction", "h1", 2): 13,
    ("tjunction", "hdiv", 2): 20,
}


# The curved hdiv and T-junction hdiv cases are in the benchmark.
@pytest.mark.parametrize(
    "name,kind,p", [("curved", "hcurl", 2), ("tjunction", "h1", 2)]
)
def test_multigrid_counts(name, kind, p):
    # 2 levels (the 3-level counts and growth are benchmark material)
    count = _mg_iterations(name, kind, p, 2)
    assert count <= _MG_BOUNDS[(name, kind, p)], count


# -- multigrid by break removal ------------------------------------------------------


def _irregular_breaks(n, seed=3):
    """Breaks of no rule (cells of 0.5 to 1.5 times the mean): no
    ``build_hierarchy_structured`` level reproduces them."""
    steps = np.random.default_rng(seed).uniform(0.5, 1.5, n)
    return np.r_[0.0, np.cumsum(steps)[:-1] / steps.sum(), 1.0]


def _irregular_layout(name, n):
    g = _irregular_breaks(n)
    return BlockStructuredMesh(
        _macro(name),
        None,
        UnitSquareTensorized(dim=2, order=4),
        breaks=[(g, g)] * _macro(name).n_cells,
    )


def _evaluate(container, flat, points):
    container.store(flat)
    return np.asarray(container.variables.evaluate(points))


@pytest.mark.parametrize("kind", ["h1", "hdiv"])
def test_break_removal_gives_nested_levels_and_an_exact_prolongation(kind):
    """``SplineDeRham.coarsened`` removes every other break inside each macro
    piece (the T-point of the T-junction stays a break): the segments still
    match, and knot insertion prolongs a coarse field exactly (measured
    4e-16). A piece of an odd number of cells is refused."""
    form = _l2_form(kind)
    fine = SplineDeRham(_layout("tjunction", 8, GRADING, quad_order=4), 2)
    coarse = fine.coarsened()
    assert [len(b) - 1 for b in coarse.block_mesh.breaks[0]] == [4, 8]
    hierarchy = fine.hierarchy(kind, form, 2)
    transfer = hierarchy.transfers[0]
    c, f = hierarchy.levels[0].scheme, hierarchy.levels[1].scheme
    coefficients = np.random.default_rng(1).normal(size=c.n_dofs)
    prolonged = transfer.prolong(
        xp.asarray(coefficients).reshape(c._initial_dofs().shape)
    )
    points = xp.asarray(np.random.default_rng(2).uniform(0.05, 0.95, (30, 2)))
    a = _evaluate(c, xp.asarray(coefficients), points)
    b = _evaluate(f, xp.reshape(prolonged, (-1,)), points)
    assert np.abs(a - b).max() < 1e-13 * np.abs(a).max()
    with pytest.raises(ValueError, match="odd number of cells"):
        SplineDeRham(_irregular_layout("annulus", 3), 2).coarsened()


def _removal_iterations(seq, levels):
    form = LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1))
    smoother = ChebyshevSmoother(
        lower_fraction=None,
        inner=Schwarz(
            patches=cell_closure_patches,
            combine="additive",
            local_solver="inverse",
            scaling="multiplicity",
        ),
    )
    hierarchy = seq.hierarchy("h1", form, levels)
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    b = np.random.default_rng(8).normal(size=hierarchy.finest.n_dofs)
    tol = 1e-8 * np.linalg.norm(b)
    _, n_iter, _ = cg_lax(hierarchy.finest.matvec, xp.asarray(b), tol, mg.build())
    return int(n_iter)


def _removal_counts(sizes):
    return {
        name: [_removal_iterations(SplineDeRham(layout(n), 2), levels)
               for n, levels in sizes]
        for name, layout in (
            ("annulus", lambda n: _irregular_layout("annulus", n)),
            ("tjunction", lambda n: _layout("tjunction", n, GRADING, quad_order=4)),
        )
    }  # fmt: skip


def test_multigrid_by_break_removal_converges_at_8_cells():
    """Rule 9: H1 PCG, V(2, 2), Chebyshev over cell closures, coarsest 4
    cells per patch, at 8 cells per patch (2 levels). Measured on the annulus
    4 and on the graded T-junction (ratio 8) 7; the bound 11 leaves a margin
    of 4. The flatness 8 -> 16 cells is the benchmark."""
    counts = _removal_counts(((8, 2),))
    for name, (coarse,) in counts.items():
        assert coarse <= 11, counts


def _nested_layout(n):
    """B finer than A and C along its two segments: ``[(g_n, g_2n), (g_2n, g_2n),
    (g_n, g_n)]`` (plan S3)."""
    g, g2 = np.linspace(0, 1, n + 1), np.linspace(0, 1, 2 * n + 1)
    return BlockStructuredMesh(
        _macro("tjunction"),
        None,
        UnitSquareTensorized(dim=2, order=4),
        breaks=[(g, g2), (g2, g2), (g, g)],
    )


def test_break_removal_keeps_a_nested_segment_nested():
    """Plan S3: both sides of a nested segment are halved, the coarse level is
    the nested layout of half the cells (twice: n = 16 -> 8 -> 4, every level
    nested). H1 PCG by break removal, V(2, 2): 4 / 4 / 4 at n = 8 / 16 / 32
    (2 / 3 / 4 levels), as the matching mesh (p = 3: 6 / 7 / 7 against
    5 / 6 / 7). A fine side whose kept breaks drop one the coarse side keeps
    is refused."""
    seq = SplineDeRham(_nested_layout(16), 2)
    levels = [seq.coarsened()]
    levels.append(levels[0].coarsened())
    for level, n in zip(levels, (8, 4)):
        expected = _nested_layout(n).breaks
        got = level.block_mesh.breaks
        assert all(
            np.array_equal(a, b)
            for pa, pb in zip(got, expected)
            for a, b in zip(pa, pb)
        )
        assert level.extraction["hcurl"].rows is not None  # still nested
    counts = [_removal_iterations(SplineDeRham(_nested_layout(n), 2), k)
              for n, k in ((8, 2), (16, 3))]  # fmt: skip
    assert max(counts) <= 5, counts
    # the coarse side's break 1/2 (rank 2 of 4) is rank 5 of B's 8 cells
    g4 = np.linspace(0, 1, 5)
    fine = np.array([0, 0.1, 0.25, 0.3, 0.4, 0.5, 0.75, 0.9, 1.0])
    odd = BlockStructuredMesh(
        _macro("tjunction"),
        None,
        UnitSquareTensorized(dim=2, order=4),
        breaks=[(g4, np.r_[0.5 * g4, 0.5 + 0.5 * g4[1:]]), (fine, g4), (g4, g4)],
    )
    with pytest.raises(ValueError, match="keep a nested segment nested"):
        SplineDeRham(odd, 2).coarsened()


# -- compile counts --------------------------------------------------------------


def test_the_compile_count_of_a_solve_does_not_grow_with_the_cells():
    """A finer level of the same layout compiles the same programs again (new
    shapes), never more; the same level built twice compiles nothing."""
    seen = []

    class _Count(logging.Handler):
        def emit(self, record):
            if "Compiling" in record.getMessage():
                seen.append(1)

    handler = _Count()
    logger = logging.getLogger("jax")
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(handler)
    form = HcurlWeakForm(dim=2, f=lambda x: xp.stack([xp.sin(x[0]), x[1]]))
    counts = []
    try:
        for n in (2, 4, 4):
            seen.clear()
            container = SplineDeRham(_layout("annulus", n, GRADING), 2).container(
                "hcurl", form
            )
            container.solve_linear(tol=1e-10)
            counts.append(len(seen))
    finally:
        logger.removeHandler(handler)
        jax.config.update("jax_log_compiles", previous)
    assert counts[1] <= counts[0] and counts[2] == 0, counts


# -- the cell family (P3 item 6): unit tests ------------------------------------


def test_the_cell_family_functions_equal_the_patch_basis():
    """``BSplineDerhamCells`` (host rows, unit-cell density, Piola by the unit
    Jacobian of ``cell_points``) against the patch basis (traced Cox-de Boor on
    the break leaves, Piola by the map): every cell of the graded, capped patch
    A of the T-junction, p = 2. Measured 6e-16."""
    from scimba_jax.linear_approximation.meshes.cell_family import (
        cell_basis,
        cell_points,
    )

    seq = SplineDeRham(_layout("tjunction", 2, GRADING), 2)
    y = np.array([[0.3, 0.7]])
    for kind in ("h1", "hcurl", "hdiv", "l2"):
        space = seq.spaces(kind)[0]
        mesh = space.mesh
        local = space.trial_basis.local_basis_by_logical
        key = local.cell_family_key(mesh)
        params = xp.asarray(local.cell_parameters(mesh))
        jac = xp.asarray(cell_points([space], y)[1][:, 0])
        cells = xp.arange(params.shape[0])
        point = xp.asarray(y[0])
        ref = scimba.jit(scimba.vmap(lambda c, _m=mesh, _l=local: _l(point, c, _m)))(
            cells
        )
        fam = scimba.jit(
            scimba.vmap(lambda bp, jq, _k=key: cell_basis(_k, bp, point, jq))
        )(params, jac)
        ref, fam = np.asarray(ref), np.asarray(fam)
        assert np.abs(ref - fam).max() <= 1e-13 * np.abs(ref).max(), kind


#: The per-patch set-up kernels: before the breaks became leaves each patch of
#: distinct breaks compiled its own copy of each (about 5 programs per patch).
_SETUP_KERNELS = (
    "_mapped_points",
    "_volume_geometry_batched",
    "_stored_volume_weights_and_centroids",
    "_space_tables",
    "_family_tables",
    "_jets",
)


def _compiled_names(build):
    """Names of the programs compiled while ``build()`` runs."""
    seen = []

    class _Count(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if "Compiling" in message:
                seen.append(message.split()[1])

    handler = _Count()
    logger = logging.getLogger("jax")
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    logger.addHandler(handler)
    try:
        build()
    finally:
        logger.removeHandler(handler)
        jax.config.update("jax_log_compiles", previous)
    return [n for n in seen if any(k in n for k in _SETUP_KERNELS)]


def _annulus_with(gradings, n=2):
    """The annulus, each sector with its own angular grading (the radial breaks
    must match around the ring)."""
    g = np.linspace(0.0, 1.0, n + 1)
    return BlockStructuredMesh(
        _macro("annulus"),
        None,
        UnitSquareTensorized(dim=2, order=4),
        breaks=[(g, graded_breaks(n, a)) for a in gradings],
    )


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def test_patches_of_distinct_breaks_share_their_setup_programs():
    """The breaks are leaves: once the four equal sectors are assembled, four
    sectors of four different breaks (and then four others) compile no set-up
    kernel. Before, each patch of distinct breaks compiled about 5."""

    def build(gradings):
        return _compiled_names(
            lambda: SplineDeRham(_annulus_with(gradings), 2).container("hcurl", _MASS)
        )

    build((8.0, 8.0, 8.0, 8.0))
    assert build((2.0, 3.0, 5.0, 8.0)) == []
    assert build((1.5, 2.5, 4.0, 6.0)) == []


# -- the container under the time loop and under vmap -----------------------------


def _two_boxes(n=3, p=2):
    """``[0, 1/2] x [0, 1]`` and ``[1/2, 1] x [0, 1]``: affine, so polynomials
    of degree ``p`` are in the glued H1 space."""
    a = FunctionQuadMapping(_affine, np.r_[0.0, 0.0, 0.5, 0.0, 0.0, 1.0])
    b = FunctionQuadMapping(_affine, np.r_[0.5, 0.0, 0.5, 0.0, 0.0, 1.0])
    macro = MacroMesh.from_segments([a, b], [Segment(0, 1, (0, 1), 1, 3, (0, 1))])
    g = np.linspace(0.0, 1.0, n + 1)
    mesh = BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=p + 2), breaks=[(g, g)] * 2
    )
    return SplineDeRham(mesh, p)


def _u_heat(t):
    return lambda x: xp.reshape(
        x[..., 0] ** 2 + 0.5 * x[..., 1] + t * (x[0] + x[1]), (1,)
    )


def _f_heat(x):
    return xp.reshape(x[0] + x[1] - 2.0, ())


def test_heat_on_a_two_patch_spline_container_is_exact():
    """``TimeDiscreteFEschemeContainer`` on the glued H1 splines: the solution
    is quadratic in space and linear in time, implicit Euler is exact
    (measured 2e-15). The stage template is prepared under constant folding,
    where the sum-factorisation probe draws its random perturbation inside a
    jit: that draw used to leave the trace (``scimba.random``)."""
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEschemeContainer,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

    form = LaplacianWeakForm(dim=2, f=_f_heat)
    container = _two_boxes().container("h1", form)
    scheme = TimeDiscreteFEschemeContainer(
        form, container, build_implicit_euler_tableau(), 0.05, dirichlet_factory=_u_heat
    )
    nt = 3
    dofs, _ = scheme.solve(scheme.initialize(_u_heat(0.0)), 0.0, nt, no_tqdm=True)
    points = np.random.default_rng(0).uniform(0.02, 0.98, (20, 2))
    stage = scheme.variables.container
    stage.store(dofs)
    values = np.asarray(stage.variables.evaluate(xp.asarray(points))).reshape(-1)
    exact = np.asarray(scimba.vmap(_u_heat(nt * 0.05))(xp.asarray(points))).reshape(-1)
    assert np.abs(values - exact).max() < 1e-10


class _KappaLaplacian(LaplacianWeakForm):
    """``kappa grad u . grad v = v``, one ``kappa`` per batch member."""

    def __init__(self, kappa):
        super().__init__(dim=2)
        self.kappa = kappa

    def bilinear_form(self, u, v):
        return self.kappa * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v


_BOXES = None


def _kappa_container(_shared, kappa):
    return _BOXES.container("h1", _KappaLaplacian(kappa))


def test_vmap_of_a_spline_container_over_a_coefficient_equals_the_loop():
    """``solve_pure_batch`` builds the container inside the trace: its plans
    are prepared on a concrete stand-in, the copy reads the traced model.
    Equal to the loop (measured 3e-15) and no compilation for new values."""
    if scimba.get_backend() != "jax":
        pytest.skip("compilations are counted on JAX")
    from test_jax.linear_approximation.test_per_solve_preconditioners import (
        _compilations,
    )

    global _BOXES
    _BOXES = _two_boxes()
    cls = type(_kappa_container(None, xp.asarray(1.0)))

    @scimba.jit
    def batch(kappas):
        return cls.solve_pure_batch(_kappa_container, None, kappas, tol=1e-12)

    kappas = xp.asarray([0.5, 1.0, 4.0])
    dofs, _ = batch(kappas)
    for b, kappa in enumerate(np.asarray(kappas)):
        one, _ = cls.solve_pure(_kappa_container(None, xp.asarray(kappa)), tol=1e-12)
        np.testing.assert_allclose(
            np.asarray(dofs[b]).ravel(), np.asarray(one).ravel(), atol=1e-12
        )
    # the solution scales as 1 / kappa
    np.testing.assert_allclose(
        np.asarray(dofs[0]), 8.0 * np.asarray(dofs[2]), atol=1e-12
    )
    _, count = _compilations(lambda: batch(xp.asarray([2.0, 3.0, 5.0])))
    assert count == 0, f"{count} compilations for new coefficient values"


# -- C^1 across the segments (plan S4) ---------------------------------------------


def _box(nx, ny):
    """The warped unit square in ``nx x ny`` patches of one orientation: the
    interfaces are curved, the gluing data trivial (one smooth map cut)."""
    maps = [
        FunctionQuadMapping(_warped_affine, np.r_[i / nx, j / ny, 1 / nx, 0, 0, 1 / ny])
        for j in range(ny)
        for i in range(nx)
    ]
    segments = [
        Segment(j * nx + i, 1, (0, 1), j * nx + i + 1, 3, (0, 1))
        for j in range(ny)
        for i in range(nx - 1)
    ]
    segments += [
        Segment(j * nx + i, 2, (0, 1), (j + 1) * nx + i, 0, (0, 1))
        for j in range(ny - 1)
        for i in range(nx)
    ]
    return MacroMesh.from_segments(maps, segments)


def _boxes(name, n, p=3, quad_order=None):
    g, g2 = np.linspace(0, 1, n + 1), np.linspace(0, 1, 2 * n + 1)
    macro, breaks = {
        "two_equal": (_box(2, 1), [(g, g)] * 2),
        "two_nested": (_box(2, 1), [(g, g), (g, g2)]),
        "four_equal": (_box(2, 2), [(g, g)] * 4),
        "four_nested": (_box(2, 2), [(g, g)] * 2 + [(g2, g2)] * 2),
    }[name]
    return BlockStructuredMesh(
        macro,
        None,
        UnitSquareTensorized(dim=2, order=quad_order or p + 2),
        breaks=breaks,
        inverse_expansion_order=2,
    )


def _c1_jumps(block_mesh, p, extraction):
    from scimba_jax.linear_approximation.basis.continuity import (
        interface_jumps,
        segment_interfaces,
    )
    from scimba_jax.linear_approximation.basis.spline_multipatch import (
        spline_patch_spaces,
    )

    spaces = spline_patch_spaces(block_mesh, p, p - 1)
    flat = extraction_matrix(extraction) @ np.random.default_rng(1).normal(
        size=extraction.n_global
    )
    local = np.split(flat, np.cumsum([s.n_dofs for s in spaces])[:-1])
    return interface_jumps(spaces, segment_interfaces(block_mesh, 1), local)


@pytest.mark.parametrize("p", [2, 3])
def test_c1_across_segments_has_the_count_and_a_continuous_gradient(p):
    """Plan S4: ``E_c1 = E_c0 N`` on equal and nested segments of a curved
    trivially glued box. Dimension: two patches, ``n_a + n_b - 2 dim S_f``
    (the fine trace space, no locking); four patches of equal breaks, the
    tensor C^1 count ``(2n + 2p - 2)^2``. Gradient jump at random points
    of every segment, measured 1e-16 to 1.3e-14 (graded nested annulus
    3e-15, its a posteriori residual 1e-12)."""
    seq_a = SplineDeRham(_boxes("two_equal", 4, p), p)
    seq_b = SplineDeRham(_boxes("two_nested", 4, p), p)
    for seq, n_fine in ((seq_a, 4), (seq_b, 8)):
        n_local = seq.E["h1"].shape[0]
        assert seq.c1_extraction().n_global == n_local - 2 * (n_fine + p)
        assert seq.c1_report.c1_segments == [0]
    seq_c = SplineDeRham(_boxes("four_equal", 4, p), p)
    assert seq_c.c1_extraction().n_global == (8 + 2 * p - 2) ** 2
    seq_d = SplineDeRham(_boxes("four_nested", 4, p), p)
    g4, g8 = _symmetric_breaks(4, GRADING), _symmetric_breaks(8, GRADING)
    annulus = BlockStructuredMesh(
        _macro("annulus"),
        None,
        UnitSquareTensorized(dim=2, order=4),
        breaks=[(g4, g4), (g8, g8)] * 2,
    )
    seq_e = SplineDeRham(annulus, p)
    for seq in (seq_a, seq_b, seq_c, seq_d, seq_e):
        jumps = _c1_jumps(seq.block_mesh, p, seq.c1_extraction())
        assert jumps.max() < 1e-12, jumps
        assert seq.c1_report.residual < 1e-10


def _kinked(p, params):
    """Side x = 1/2 of ``_box(2, 1)``'s east patch, its normal scaling
    varying along the side: G^1 but not trivially glued."""
    x = xp.stack([0.5 + 0.5 * p[0] * (1 + params[0] * p[1]), p[1]])
    bump = xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1])
    return xp.stack([x[0] + 0.08 * bump, x[1] + 0.06 * bump])


def test_c1_across_segments_refuses_or_stays_c0_outside_the_main_path():
    """A T-junction is refused (partial segments, the cap line inside A); a
    non-trivial gluing is refused (it would lock, plan 2.5); every segment of
    the O-grid touches a valence-3 vertex and stays C^0."""
    from scimba_jax.linear_approximation.basis.spline_multipatch import (
        spline_c1_extraction,
    )

    with pytest.raises(NotImplementedError, match="T-junction"):
        spline_c1_extraction(_layout("tjunction", 2, 1.0, 4), 3)
    maps = [
        FunctionQuadMapping(_warped_affine, np.r_[0, 0, 0.5, 0, 0, 1]),
        FunctionQuadMapping(_kinked, np.r_[0.3]),
    ]
    kink = MacroMesh.from_segments(maps, [Segment(0, 1, (0, 1), 1, 3, (0, 1))])
    g = np.linspace(0, 1, 5)
    block = BlockStructuredMesh(
        kink, None, UnitSquareTensorized(dim=2, order=4), breaks=[(g, g)] * 2
    )
    with pytest.raises(ValueError, match="without locking"):
        spline_c1_extraction(block, 3)
    seq = SplineDeRham(_layout("ogrid", 2, 1.0, 4), 3)
    assert seq.c1_report.c1_segments == []
    assert seq.c1_extraction().n_global == seq.n_global("h1")


def _sine(x, mu=None):
    return (xp.sin(np.pi * x[..., 0]) * xp.sin(np.pi * x[..., 1]))[..., None]


class _Biharmonic(AbstractWeakForm):
    """``Delta u Delta v = f v``, ``u = Delta u = 0`` on the box: H^2."""

    def __init__(self):
        super().__init__(dim=2)
        self.f = lambda x: 4 * np.pi**4 * _sine(x)

    def bilinear_form(self, u, v):
        return u.laplacian("x") * v.laplacian("x")

    def linear_form(self, v):
        return self.get_fields()["f"] * v


def _c1_nested_counts(sizes):
    counts = []
    for n, levels in sizes:
        seq = SplineDeRham(_boxes("four_nested", n, quad_order=3), 2)
        form = LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1))
        hierarchy = seq.hierarchy("h1", form, levels, continuity=1)
        if n == 8:
            transfer = hierarchy.transfers[0]
            c, f = hierarchy.levels[0].scheme, hierarchy.levels[1].scheme
            coefficients = np.random.default_rng(1).normal(size=c.n_dofs)
            prolonged = transfer.prolong(
                xp.asarray(coefficients).reshape(c._initial_dofs().shape)
            )
            points = xp.asarray(np.random.default_rng(2).uniform(0.05, 0.95, (30, 2)))
            a = _evaluate(c, xp.asarray(coefficients), points)
            b = _evaluate(f, xp.reshape(prolonged, (-1,)), points)
            assert np.abs(a - b).max() < 1e-13 * np.abs(a).max()
        smoother = ChebyshevSmoother(
            lower_fraction=None,
            inner=Schwarz(
                patches=cell_closure_patches,
                combine="additive",
                local_solver="inverse",
                scaling="multiplicity",
            ),
        )
        mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
        b = np.random.default_rng(8).normal(size=hierarchy.finest.n_dofs)
        tol = 1e-8 * np.linalg.norm(b)
        _, n_iter, _ = cg_lax(hierarchy.finest.matvec, xp.asarray(b), tol, mg.build())
        counts.append(int(n_iter))
    return counts


def test_c1_multigrid_by_break_removal_on_nested_segments_at_8_cells():
    """H1 PCG by break removal, V(2, 2), Chebyshev over cell closures,
    homogeneous Dirichlet, four patches with nested segments, C^1, p = 2,
    n = 8 (2 levels): measured 4 iterations (bound 5); the level glued C^1 by
    its own ``N``, the prolongation exact (measured 5e-16). The flatness to
    n = 16 is the benchmark."""
    (count,) = _c1_nested_counts(((8, 2),))
    assert count <= 5, count
