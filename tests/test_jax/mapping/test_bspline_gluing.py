"""G^1 gluing of B-spline patches (``mapping.bspline_gluing``)."""

import numpy as np
import pytest

from scimba_jax.mapping.bspline_gluing import (
    clamped_surface,
    conform,
    edge_interface,
    glue_g1,
    interface_defects,
    matched_columns,
    refine_corners,
    split_junctions,
    split_surface,
)
from scimba_jax.mapping.bsplines import BSplineSurface, open_knots, periodic_knots


def _grid_surface(x0, x1, y0, y1, n_u, n_v, bump=0.0, seed=0):
    """A cubic patch over a box, its interior control points perturbed."""
    knots_u, knots_v = open_knots(n_u, 3), open_knots(n_v, 3)
    gu = np.linspace(x0, x1, n_u + 3)
    gv = np.linspace(y0, y1, n_v + 3)
    points = np.stack(np.meshgrid(gu, gv, indexing="ij"), -1)
    rng = np.random.default_rng(seed)
    points[1:-1, 1:-1] += bump * rng.uniform(-1, 1, points[1:-1, 1:-1].shape)
    return BSplineSurface(points, knots_u, knots_v, 3)


def _evaluate(surface, uv):
    return np.asarray(surface(np.asarray(uv)))


@pytest.fixture
def uv():
    return np.random.default_rng(1).uniform(size=(200, 2))


def _kinked(surface, edge, seed):
    """The control points next to ``edge`` moved: no longer ``G^1`` there."""
    points = np.array(surface.control_points)
    rng = np.random.default_rng(seed)
    index = {
        "u0": (1, slice(1, -1)),
        "u1": (-2, slice(1, -1)),
        "v0": (slice(1, -1), 1),
        "v1": (slice(1, -1), -2),
    }[edge]
    points[index] += 0.05 * rng.uniform(-1, 1, points[index].shape)
    return BSplineSurface(points, surface.knots_u, surface.knots_v, 3)


def test_t_junction_is_cut():
    # the lower-left patch's top edge is the left half of the upper's bottom
    big = _grid_surface(0.0, 2.0, -1.0, 1.0, 4, 4, bump=0.05)
    lower, upper = split_surface(big, 1, 0.5)
    lower, _ = split_surface(lower, 0, 0.5)
    lower = _kinked(lower, "v1", 3)
    upper = _kinked(upper, "v0", 4)
    surfaces = {"lower": lower, "upper": upper}
    spec = [("lower", "v1", "upper", "v0", False)]
    surfaces, interfaces = split_junctions(surfaces, spec)
    assert set(surfaces) == {"lower", "upper", "upper_tail"}
    assert all(f.range_a == (0.0, 1.0) for f in interfaces)
    surfaces = conform(surfaces, interfaces)
    glued, _ = glue_g1(surfaces, interfaces)
    for f in interfaces:
        defect = interface_defects(glued, f)
        assert defect.gap.max() < 1e-12
        assert defect.angle.max() < 1e-4


def test_split_and_refine_are_exact(uv):
    surface = _grid_surface(0.0, 1.0, 0.0, 1.0, 3, 3, bump=0.1)
    below, above = split_surface(surface, 1, 0.4)
    inside = uv[:, 1] < 0.4
    np.testing.assert_allclose(
        _evaluate(below, uv[inside] / [1.0, 0.4]),
        _evaluate(surface, uv[inside]),
        atol=1e-12,
    )
    corner = np.asarray(surface.control_points)[0, 0]
    refined = refine_corners({"p": surface}, corner, levels=3)["p"]
    assert len(np.unique(np.asarray(refined.knots_u))) == 4 + 3
    np.testing.assert_allclose(
        _evaluate(refined, uv), _evaluate(surface, uv), atol=1e-12
    )


def test_periodic_direction_becomes_a_slit(uv):
    n_v = 8
    angle = np.arange(n_v) / n_v * 2 * np.pi
    radius = np.linspace(1.0, 2.0, 4)
    points = radius[:, None, None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    ring = BSplineSurface(
        points,
        open_knots(1, 3),
        periodic_knots(np.linspace(0, 1, n_v + 1), 3),
        3,
        periodic=(False, True),
    )
    open_ring = clamped_surface(ring)
    np.testing.assert_allclose(
        _evaluate(open_ring, uv), _evaluate(ring, uv), atol=1e-12
    )
    slit = edge_interface({"ring": open_ring}, "ring", "v0", "ring", "v1")
    surfaces = conform({"ring": open_ring}, [slit])
    # already smooth across its seam: gluing changes nothing
    glued, _ = glue_g1(surfaces, [slit])
    assert interface_defects(glued, slit).angle.max() < 1e-4
    np.testing.assert_allclose(
        _evaluate(glued["ring"], uv), _evaluate(ring, uv), atol=1e-12
    )


def test_decoupled_corner_keeps_the_loss_in_its_span(uv):
    """Decoupled corner, two pairs left by count: G^1 past the corner span."""
    big = _grid_surface(0.0, 2.0, 0.0, 1.0, 4, 4, bump=0.05)
    left, right = split_surface(big, 0, 0.5)
    left, right = _kinked(left, "u1", 5), _kinked(right, "u0", 6)
    corner = np.asarray(left.control_points)[-1, 0]  # (u, v) = (1, 0) of left
    surfaces = refine_corners({"left": left, "right": right}, corner, 0, decouple=True)
    # exact, and the knot ending the corner's span now double (in v: 0.25)
    np.testing.assert_allclose(
        _evaluate(surfaces["left"], uv), _evaluate(left, uv), atol=1e-12
    )
    assert np.sum(np.isclose(np.asarray(surfaces["left"].knots_v), 0.25)) == 2
    spec = [("left", "u1", "right", "u0", False)]
    surfaces, interfaces = split_junctions(surfaces, spec)
    surfaces = conform(surfaces, interfaces)
    glued, moved = glue_g1(surfaces, interfaces, [corner], 0.0, singular_pairs=2)
    defect = interface_defects(glued, interfaces[0], n=801)
    y = defect.points[:, 1]
    y_end = float(_evaluate(glued["left"], [[1.0, 0.25]])[0, 1])  # the span's end
    assert defect.angle[y > y_end + 1e-9].max() < 1e-4  # G^1 past the corner's span
    assert defect.angle[y < y_end].max() > 0.1  # left as it was in it
    assert moved[0] == len(matched_columns(surfaces, interfaces[0])) - 2


def test_chained_interfaces_take_one_ratio():
    """Two interfaces of one line through a regular vertex: one ratio, ``chained``."""
    big = _grid_surface(0.0, 2.0, 0.0, 2.0, 4, 4, bump=0.08, seed=3)
    low, high = split_surface(big, 1, 0.5)
    p00, p10 = split_surface(low, 0, 0.5)
    p01, p11 = split_surface(high, 0, 0.5)
    tiles = {
        "p00": _kinked(p00, "u1", 7),
        "p10": _kinked(p10, "u0", 8),
        "p01": _kinked(p01, "u1", 9),
        "p11": _kinked(p11, "u0", 10),
    }
    spec = [
        ("p00", "u1", "p10", "u0", False),  # the line x = 1, below the vertex
        ("p00", "v1", "p01", "v0", False),
        ("p10", "v1", "p11", "v0", False),
        ("p01", "u1", "p11", "u0", False),  # the same line, above it
    ]
    surfaces, interfaces = split_junctions(tiles, spec)
    surfaces = conform(surfaces, interfaces)

    def ratios(glued, f):
        pairs = matched_columns(glued, f)
        pa = np.asarray(glued[f.a].control_points)[-2:, pairs[:, 0]]
        pb = np.asarray(glued[f.b].control_points)[:2, pairs[:, 1]]
        return np.linalg.norm(pb[1] - pb[0], axis=-1) / np.linalg.norm(
            pa[1] - pa[0], axis=-1
        )

    for chained in (False, True):
        glued, _ = glue_g1(surfaces, interfaces, chained=chained)
        below, above = ratios(glued, interfaces[0]), ratios(glued, interfaces[3])
        spread = np.ptp(np.concatenate([below, above]))
        angle = interface_defects(glued, interfaces[3]).angle.max()
        if chained:
            assert spread < 1e-12 and angle < 1e-4
        else:
            # its own ratio: the pair at the vertex (placed by the first) kinks
            assert spread > 1e-2 and angle > 0.5
