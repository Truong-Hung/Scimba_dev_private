"""Tests of the Fuse-PINN nodal overlap windows (arXiv:2611.18409, A.3.2)."""

import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.nodal_overlap_windows import (  # noqa: E501
    OverlapParams,
    barycentric_coordinates,
    flat_step,
    make_unit_square_overlap_windows,
    overlap_corner_weights,
)


def test_flat_step_saturates_exactly():
    d = scimba.xp.array([-0.5, 0.3, 0.35, 0.5, 0.65, 0.7, 1.5])
    t = flat_step(d, scimba.xp.asarray(0.5), scimba.xp.asarray(0.2))
    values = np.array(t)
    assert values[0] == 0.0 and values[1] == 0.0
    assert values[-2] == 1.0 and values[-1] == 1.0
    assert values[3] == pytest.approx(0.5, abs=1e-12)
    assert all(np.diff(values) >= 0.0)


def test_barycentric_coordinates_inside_and_orientation_free():
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    point = np.array([0.2, 0.3])
    bary = np.array(
        barycentric_coordinates(scimba.xp.asarray(point), scimba.xp.asarray(corners))
    )
    assert scimba.xp.allclose(
        scimba.xp.asarray(bary @ corners), scimba.xp.asarray(point), atol=1e-14
    )
    assert bary.min() > 0.0
    np.testing.assert_allclose(bary.sum(), 1.0, rtol=1e-14)
    bary_cw = np.array(
        barycentric_coordinates(
            scimba.xp.asarray(point), scimba.xp.asarray(corners[[2, 1, 0]])
        )
    )
    np.testing.assert_allclose(bary[[2, 1, 0]], bary_cw, atol=1e-14)


@pytest.mark.parametrize(
    "corners",
    [
        np.array([[0.1, 0.05], [0.9, 0.1], [0.2, 0.8]]),  # counter-clockwise
        np.array([[0.2, 0.8], [0.9, 0.1], [0.1, 0.05]]),  # same, clockwise
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),  # right triangle
    ],
)
def test_overlap_weights_partition_of_unity_on_arbitrary_triangle(corners):
    corners = scimba.xp.asarray(corners)
    for point in [
        scimba.xp.asarray([0.4, 0.3]),
        scimba.xp.asarray(corners.mean(axis=0)),
        scimba.xp.asarray(0.5 * (corners[0] + corners[2])),
    ]:
        w = overlap_corner_weights(point, corners)
        assert float(w.min()) >= 0.0
        assert float(w.sum()) == pytest.approx(1.0, abs=1e-12)


def test_weight_is_one_at_its_node():
    corners = scimba.xp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    for k in range(3):
        w = overlap_corner_weights(corners[k], corners)
        assert float(w[k]) == pytest.approx(1.0, abs=1e-12)
        others = [w[(k + 1) % 3], w[(k + 2) % 3]]
        assert all(float(o) == 0.0 for o in others)


def test_shared_edge_weights_agree_from_both_sides():
    hx = 0.25
    v00, v10, v01, v11 = [
        scimba.xp.asarray(p) for p in [(0, 0), (hx, 0), (0, hx), (hx, hx)]
    ]
    b00, b01, b11 = [scimba.xp.asarray(p) for p in [(hx, 0), (hx, hx), (2 * hx, hx)]]
    c00, c10, c11 = [scimba.xp.asarray(p) for p in [(0, hx), (hx, hx), (hx, 2 * hx)]]
    lower = scimba.xp.stack([v00, v10, v11])
    upper = scimba.xp.stack([v00, v01, v11])
    neighbour_upper = scimba.xp.stack([b00, b01, b11])
    neighbour_above = scimba.xp.stack([c00, c10, c11])

    for a in [0.05, 0.125, 0.2]:
        p = scimba.xp.asarray([a, a])
        w_lo = overlap_corner_weights(p, lower)
        w_up = overlap_corner_weights(p, upper)
        np.testing.assert_allclose(
            np.array(w_lo)[[0, 2]], np.array(w_up)[[0, 2]], atol=1e-12
        )
        assert float(w_lo[1]) == 0.0 and float(w_up[1]) == 0.0

        p = scimba.xp.asarray([hx, a])
        w_left = overlap_corner_weights(p, lower)
        w_right = overlap_corner_weights(p, neighbour_upper)
        np.testing.assert_allclose(
            np.array(w_left)[[1, 2]], np.array(w_right)[[0, 1]], atol=1e-12
        )

        p = scimba.xp.asarray([a, hx])
        w_below = overlap_corner_weights(p, upper)
        w_above = overlap_corner_weights(p, neighbour_above)
        np.testing.assert_allclose(
            np.array(w_below)[[1, 2]], np.array(w_above)[[0, 1]], atol=1e-12
        )


def test_window_blend_is_smooth_across_an_interior_edge():
    windows, _ = make_unit_square_overlap_windows()
    edge_x = 0.25
    node_v10 = 1 * (4 + 1) + 0

    def w_node(x, y):
        return float(windows.each(scimba.xp.asarray([x, y]))[node_v10])

    for y in [0.12, 0.125]:
        w_edge = w_node(edge_x, y)
        for eps in [1e-3, 1e-4]:
            w_left = w_node(edge_x - eps, y)
            w_right = w_node(edge_x + eps, y)
            # Value: quadratic in eps; one-sided slopes: O(eps) apart.
            assert abs(w_left - w_edge) < 1e2 * eps**2
            assert abs(w_right - w_edge) < 1e2 * eps**2
            slope_left = (w_edge - w_left) / eps
            slope_right = (w_right - w_edge) / eps
            assert abs(slope_left - slope_right) < 2e2 * eps


def test_unit_square_windows_partition_of_unity():
    windows, n_nodes = make_unit_square_overlap_windows(n_cells=(3, 3))
    assert n_nodes == 16
    key = scimba.random.key(0)
    points = scimba.random.uniform(key, (64, 2))
    for p in points:
        each = windows.each(p)
        assert len(each) == n_nodes
        assert float(sum(each)) == pytest.approx(1.0, abs=1e-12)
        # At most the 3 corners of the containing triangle are nonzero.
        nonzero = [j for j, w in enumerate(each) if float(w) > 0.0]
        assert 1 <= len(nonzero) <= 3


def test_window_nearest_node_property():
    windows, _ = make_unit_square_overlap_windows(n_cells=(4, 4))
    for vertex, eps in [
        (scimba.xp.asarray([0.5, 0.25]), 0.01),
        (scimba.xp.asarray([0.25, 0.75]), 0.005),
    ]:
        w = windows.each(vertex)
        center = int(scimba.xp.argmax(scimba.xp.asarray(w)))
        assert float(w[center]) == pytest.approx(1.0, abs=1e-12)
        w_near = windows.each(vertex + eps)
        assert float(w_near[center]) > 0.5


def test_params_are_forwarded():
    windows, _ = make_unit_square_overlap_windows(
        n_cells=(2, 2), params=OverlapParams(lam=0.4)
    )
    p = scimba.xp.asarray([0.3, 0.05])
    assert float(sum(windows.each(p))) == pytest.approx(1.0, abs=1e-12)
