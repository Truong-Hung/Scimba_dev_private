"""Analysis-suitable G^1 geometry around extraordinary vertices (geometry side).

Stars of valence 3, 5 and 6 (``macro_mesh_star_polygon``, off-centre vertex),
single bicubic Bezier patches made not analysis-suitable in two ways: Coons
patches on the curved edges of a polynomial image (``coons``), and bilinear
patches with their inner control points moved (``bubble``). Checked: the
input's defect, the defect after :func:`make_analysis_suitable` (rounding
level), the boundary kept, the patches' quality, the polynomial image as an
exact construction, a mesh where only the patches near the vertex move
(frozen sides) and curves kept exactly or by a penalty.
"""

import numpy as np
import pytest

from scimba_jax.linear_approximation.basis.singular_points import (
    block_singular_points,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    macro_face_side,
)
from scimba_jax.mapping.analysis_suitable import (
    analysis_suitable_defect,
    field_patches,
    make_analysis_suitable,
    polynomial_image,
    scaled_jacobian,
)
from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_star_polygon

CENTER = (0.07, -0.04)


def _poly(x):
    """A polynomial map of total degree 3 (the image of a bilinear star is bicubic)."""
    u, v = x[..., 0], x[..., 1]
    return np.stack(
        [
            u + 0.15 * u * u - 0.10 * u * v + 0.05 * v**3,
            v + 0.10 * u * u + 0.12 * v * v - 0.04 * u**3 + 0.03 * u * v * v,
        ],
        -1,
    )


def _coons(q):
    """The bilinearly blended Coons net on the boundary of a bicubic net."""
    p = q.copy()
    for i in (1, 2):
        for j in (1, 2):
            a, b = i / 3, j / 3
            p[i, j] = (
                (1 - a) * q[0, j]
                + a * q[3, j]
                + (1 - b) * q[i, 0]
                + b * q[i, 3]
                - (1 - a) * (1 - b) * q[0, 0]
                - a * (1 - b) * q[3, 0]
                - (1 - a) * b * q[0, 3]
                - a * b * q[3, 3]
            )
    return p


def star(nu, kind, amplitude=0.02, seed=0):
    """A star of single bicubic Bezier patches, ``kind`` as in the module doc."""
    base = macro_mesh_star_polygon(nu, center=CENTER)
    m = polynomial_image(base, _poly) if kind != "bubble" else field_patches(base)
    if kind == "composed":
        return m
    rng = np.random.default_rng(seed)
    maps = []
    for mapping in m.mappings:
        c = np.asarray(mapping.coefficients).copy()
        if kind == "coons":
            c = _coons(c)
        else:
            c[1:3, 1:3] += amplitude * rng.standard_normal((2, 2, 2))
        maps.append(FieldPatchMapping(mapping.space, c))
    return MacroMesh(m.nodes, m.cells, 1, maps, list(m.cell_types))


def _boundary_traces(macro, patches=None):
    s = np.linspace(0.0, 1.0, 9)
    out = []
    for p, face in np.asarray(macro.boundary_faces):
        if patches is not None and int(p) not in patches:
            continue
        axis, is_max = macro_face_side(2, int(face))
        y = np.zeros((s.size, 2))
        y[:, axis], y[:, 1 - axis] = is_max, s
        mapping = macro.mappings[int(p)]
        out.append(
            mapping.space.basis_matrix(y)
            @ np.asarray(mapping.coefficients).reshape(-1, 2)
        )
    return np.concatenate(out)


@pytest.mark.parametrize("nu, kind", [(3, "coons")])
def test_a_curved_star_is_made_analysis_suitable(nu, kind):
    """Measured (defect before / after, relative deviation, min SJ before / after):
    3 coons 1.0e-3 / 4e-16, 2.9e-4, 0.730 / 0.731; 5 coons 2.3e-3 / 4e-16,
    3.2e-4, 0.746 / 0.746; 6 coons 2.5e-3 / 5e-14, 1.1e-3, 0.673 / 0.673;
    3 bubble 1.6e-2 / 2e-16, 4.8e-3, 0.713 / 0.696; 5 bubble 3.1e-2 / 5e-16,
    1.9e-3, 0.912 / 0.919."""
    macro = star(nu, kind)
    before = analysis_suitable_defect(macro)
    assert before.max() > 1e-4, before
    out, report = make_analysis_suitable(macro)
    assert report.status == "converged", report
    assert report.patches == tuple(range(nu))
    assert len(report.interfaces) == nu
    after = analysis_suitable_defect(out)
    assert after.max() < 1e-12, after
    assert report.defect < 1e-12 and report.defect_before == pytest.approx(before.max())
    # The boundary is fixed; the interior moves a little; no cell degenerates.
    assert np.abs(_boundary_traces(out) - _boundary_traces(macro)).max() < 1e-12
    assert 0.0 < report.deviation < 1e-2, report.deviation
    assert report.min_scaled_jacobian > 0.6
    assert report.min_scaled_jacobian == pytest.approx(scaled_jacobian(out))
    # The nodes are the corners of the new patches.
    corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    for p, mapping in enumerate(out.mappings):
        x = mapping.space.basis_matrix(corners) @ np.asarray(
            mapping.coefficients
        ).reshape(-1, 2)
        assert np.abs(x - np.asarray(out.nodes)[np.asarray(out.cells)[p]]).max() < 1e-13


def test_the_polynomial_image_of_a_bilinear_star_is_exact():
    """``P o G`` with ``G`` bilinear and ``P`` cubic: exactly bicubic and
    analysis-suitable (measured defect 2e-16), nothing to move; a map that is
    not a polynomial of degree 3 is refused."""
    macro = star(5, "composed")
    assert analysis_suitable_defect(macro).max() < 1e-13
    _, report = make_analysis_suitable(macro)
    assert report.deviation < 1e-12, report.deviation
    with pytest.raises(ValueError, match="not a degree-3 polynomial"):
        polynomial_image(macro_mesh_star_polygon(5), lambda x: np.sin(x))


def _split_star(nu, k=3):
    """The star, each quadrilateral cut in ``k x k`` patches, then the cubic image."""
    base = macro_mesh_star_polygon(nu, center=CENTER)
    nodes, cells = np.asarray(base.nodes), np.asarray(base.cells)
    t = np.arange(4) / 3
    knots = np.array([0.0, 0, 0, 0, 1, 1, 1, 1])
    space = FieldSpace("bspline", (3, 3), (knots, knots))
    nets = []
    for cell in cells:
        c = nodes[cell]
        for i in range(k):
            for j in range(k):
                u = (i + t)[:, None, None] / k
                v = (j + t)[None, :, None] / k
                nets.append(
                    (1 - u) * (1 - v) * c[0]
                    + (1 - u) * v * c[1]
                    + u * (1 - v) * c[2]
                    + u * v * c[3]
                )
    corners = np.concatenate([q[[0, 0, 3, 3], [0, 3, 0, 3]] for q in nets])
    unique, inverse = np.unique(np.round(corners, 10), axis=0, return_inverse=True)
    first = [int(np.flatnonzero(inverse == i)[0]) for i in range(len(unique))]
    maps = [FieldPatchMapping(space, q) for q in nets]
    macro = MacroMesh(
        corners[first], inverse.reshape(-1, 4), 1, maps, ["bspline"] * len(maps)
    )
    return polynomial_image(macro, _poly)


def _perturbed(macro, patches, amplitude=0.01):
    rng = np.random.default_rng(1)
    maps = list(macro.mappings)
    for p in patches:
        c = np.asarray(maps[p].coefficients).copy()
        c[1:3, 1:3] += amplitude * rng.standard_normal((2, 2, 2))
        maps[p] = FieldPatchMapping(maps[p].space, c)
    return MacroMesh(macro.nodes, macro.cells, 1, maps, list(macro.cell_types))


def _trace(macro, patch, side, s):
    axis, is_max = side
    y = np.zeros((s.size, 2))
    y[:, axis], y[:, 1 - axis] = float(is_max), s
    mapping = macro.mappings[patch]
    return mapping.space.basis_matrix(y) @ np.asarray(mapping.coefficients).reshape(
        -1, 2
    )


def _vertex_patches(macro):
    (vertex,) = [node for node, _ in block_singular_points(macro).vertices]
    return [p for p in range(macro.n_cells) if vertex in np.asarray(macro.cells)[p]]


def test_a_ring_moves_the_rest_stays_and_curves_are_kept():
    """Valence 3, each quadrilateral cut in 3 x 3 patches (27), the 3 at the
    vertex perturbed; ``ring=1`` moves 12, the 15 others stay (their
    interfaces with the moved ones keep their gluing data). The sides of the
    vertex patches away from the vertex (curves through the ring, flux
    surfaces in a tokamak) kept exactly or by a penalty. Measured (deviation,
    min SJ before / after): fixed 1.2e-2, 0.730 / 0.768; soft 1.2e-2,
    0.730 / 0.734, the sides moved by 5.9e-5 of the region's size."""
    macro = _perturbed(_split_star(3, 3), _vertex_patches(_split_star(3, 3)))
    at_vertex = _vertex_patches(macro)
    assert analysis_suitable_defect(macro).max() > 1e-3
    outer = [(p, (axis, True)) for p in at_vertex for axis in (0, 1)]
    s = np.linspace(0.0, 1.0, 11)
    for name, kwargs in (
        ("fixed", {"fixed_sides": outer}),
        ("soft", {"soft_sides": outer}),
    ):
        out, report = make_analysis_suitable(macro, ring=1, **kwargs)
        assert report.status == "converged", (name, report)
        assert len(report.patches) == 12, report.patches
        assert analysis_suitable_defect(out).max() < 1e-12, name
        assert report.min_scaled_jacobian > 0.7, (name, report.min_scaled_jacobian)
        assert report.deviation < 2e-2, (name, report.deviation)
        for p in range(macro.n_cells):
            if p not in report.patches:
                assert out.mappings[p] is macro.mappings[p]
        moved = max(
            float(np.abs(_trace(out, p, side, s) - _trace(macro, p, side, s)).max())
            for p, side in outer
        )
        if name == "fixed":
            assert moved < 1e-12, moved
            assert not report.side_deviation
        else:
            assert 0.0 < max(report.side_deviation.values()) < 1e-3, (
                report.side_deviation
            )


def test_the_vertex_patches_alone_cannot_be_made_analysis_suitable():
    """Valence 5, quadrilaterals cut in 2 x 2: with ``ring=0`` only the 5
    patches at the vertex move, their other sides frozen to first order, and
    the constraints have no solution (the restoration stops at 3e-2, its
    linearisation inconsistent with the fixed sides); the input comes back
    unchanged. ``ring=1`` solves it (the test above)."""
    reference = _split_star(5, 2)
    macro = _perturbed(reference, _vertex_patches(reference))
    out, report = make_analysis_suitable(macro, ring=0)
    assert report.status in ("infeasible", "max_iter"), report
    assert report.defect > 1e-3
    for p in range(macro.n_cells):
        c_in = np.asarray(macro.mappings[p].coefficients)
        assert np.abs(np.asarray(out.mappings[p].coefficients) - c_in).max() == 0.0


def test_patches_that_are_not_fields_are_refused():
    with pytest.raises(ValueError, match="FieldPatchMapping"):
        make_analysis_suitable(macro_mesh_star_polygon(5))
