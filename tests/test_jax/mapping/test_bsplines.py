"""Tests of scimba_jax.mapping.bsplines and bspline_fitting."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

import scimba
from scimba_jax.mapping.bspline_fitting import (
    DirectionConstraint,
    JoinConstraint,
    PointConstraint,
    angle_parametrize,
    fit_curve,
    fit_surface,
    fit_surface_on_grid,
    interpolate_curve,
    loft_surface,
    parametrize,
)
from scimba_jax.mapping.bsplines import (
    BSplineCurve,
    BSplineSurface,
    basis_matrix,
    greville,
    insert_knot,
    join_curves,
    open_knots,
    periodic_knots,
    reverse_curve,
    split_curve,
)

T = np.linspace(0.0, 1.0, 97)


def _random_curve(knots, degree, dim=2, seed=0):
    n = len(knots) - degree - 1
    return np.random.default_rng(seed).normal(size=(n, dim))


def test_open_curve_matches_scipy(degree=2, regularity=0):
    knots = open_knots([0.0, 0.1, 0.35, 0.5, 0.9, 1.0], degree, regularity)
    points = _random_curve(knots, degree)
    reference = BSpline(knots, points, degree)
    ders = np.asarray(BSplineCurve(points, knots, degree).derivatives(T, degree + 1))
    for k in range(degree + 1):
        # nu=k evaluates directly; .derivative(k) refuses repeated knots
        expected = reference(T, nu=k)
        scale = 1.0 + np.abs(expected).max()
        np.testing.assert_allclose(ders[k], expected, atol=1e-11 * scale)
    np.testing.assert_allclose(ders[degree + 1], 0.0)


def test_knot_insertion_keeps_the_curve():
    knots = open_knots([0.0, 0.3, 0.6, 1.0], 3)
    points = _random_curve(knots, 3)
    before = BSpline(knots, points, 3)(T)
    new_knots, new_points = insert_knot(knots, points, 3, 0.3, 2)
    assert len(new_knots) == len(knots) + 2
    np.testing.assert_allclose(BSpline(new_knots, new_points, 3)(T), before, atol=1e-13)
    new_knots, new_points = insert_knot(new_knots, new_points, 3, 0.77)
    np.testing.assert_allclose(BSpline(new_knots, new_points, 3)(T), before, atol=1e-13)
    with pytest.raises(ValueError, match="exceed"):
        insert_knot(knots, points, 3, 0.3, 3)


def test_wrong_number_of_knots():
    with pytest.raises(ValueError, match="expected"):
        BSplineCurve(np.zeros((4, 2)), open_knots(3, 3), 3)


def test_curve_under_jit_and_grad():
    knots = open_knots(4, 3)
    points = scimba.xp.asarray(_random_curve(knots, 3))

    @scimba.jit
    def length2(control):
        ders = BSplineCurve(control, knots, 3).derivatives(scimba.xp.asarray(T), 1)
        return scimba.xp.sum(ders[1] ** 2)

    grad = scimba.grad(length2)(points)
    eps = 1e-6
    bumped = scimba.at(points)[2, 0].add(eps)
    fd = (length2(bumped) - length2(scimba.at(points)[2, 0].add(-eps))) / (2 * eps)
    np.testing.assert_allclose(float(grad[2, 0]), float(fd), rtol=1e-6)


def test_surface_matches_tensor_product_and_jacobian():
    ku = open_knots([0.0, 0.4, 1.0], 3)
    kv = periodic_knots(5, 3)
    rng = np.random.default_rng(3)
    points = rng.normal(size=(len(ku) - 4, 5, 2))
    surface = BSplineSurface(points, ku, kv, 3, periodic=(False, True))
    uv = rng.uniform(size=(30, 2))
    nu = basis_matrix(ku, 3, uv[:, 0])[0]
    nv = basis_matrix(kv, 3, uv[:, 1], periodic=True)[0]
    expected = np.einsum("mi,mj,ijd->md", nu, nv, points)
    np.testing.assert_allclose(surface(uv), expected, atol=1e-13)
    jac = np.asarray(surface.jacobian(scimba.xp.asarray(uv)))
    auto = np.stack([np.asarray(scimba.jacfwd(surface.forward)(x)) for x in uv])
    np.testing.assert_allclose(jac, auto, atol=1e-12)
    # periodic in v
    shifted = uv + np.array([0.0, 1.0])
    np.testing.assert_allclose(surface(shifted), surface(uv), atol=1e-13)


def test_fit_reproduces_a_spline_of_the_space():
    knots = open_knots([0.0, 0.25, 0.6, 1.0], 3)
    truth = BSplineCurve(_random_curve(knots, 3, seed=4), knots, 3)
    t = np.linspace(0.0, 1.0, 40)
    fit = fit_curve(truth(t), t, knots, 3)
    np.testing.assert_allclose(fit.control_points, truth.control_points, atol=1e-11)
    exact = interpolate_curve(truth(greville(knots, 3)), greville(knots, 3), knots, 3)
    np.testing.assert_allclose(exact.control_points, truth.control_points, atol=1e-11)


def test_periodic_fit_of_an_ellipse():
    theta = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    points = np.stack([2.0 + 0.5 * np.cos(theta), 0.8 * np.sin(theta)], -1)
    t = angle_parametrize(points, [2.0, 0.0])
    polar = np.unwrap(np.arctan2(points[:, 1], points[:, 0] - 2.0)) / (2.0 * np.pi)
    np.testing.assert_allclose(t, polar, atol=1e-12)
    # cubic: the error divides by ~16 when the cells halve (measured 18.5, 20)
    errors = []
    for n in (12, 24, 48):
        curve = fit_curve(points, t, periodic_knots(n, 3), 3, periodic=True)
        errors.append(np.abs(curve(t) - points).max())
    assert errors[0] / errors[1] > 10.0 and errors[1] / errors[2] > 10.0
    assert errors[2] < 5e-5


def test_constraints_and_fairing():
    rng = np.random.default_rng(5)
    t = np.sort(np.concatenate([[0.0, 1.0], rng.uniform(size=58)]))
    truth = np.stack([t, np.sin(3.0 * t)], -1)
    noisy = truth + 0.02 * rng.normal(size=(60, 2))
    knots = open_knots(15, 3)
    tangent = np.array([1.0, 3.0])
    curve = fit_curve(
        noisy,
        t,
        knots,
        3,
        constraints=[
            PointConstraint(0.0, [0.0, 0.0]),
            PointConstraint(0.0, tangent, order=1),
            PointConstraint(1.0, [1.0, np.sin(3.0)]),
        ],
    )
    ders = np.asarray(curve.derivatives(np.array([0.0, 1.0]), 1))
    np.testing.assert_allclose(ders[0, 0], [0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(ders[1, 0], tangent, atol=1e-10)
    np.testing.assert_allclose(ders[0, 1], [1.0, np.sin(3.0)], atol=1e-10)

    def bending(c):
        second = np.asarray(c.derivatives(scimba.xp.asarray(T), 2))[2]
        return np.mean(np.sum(second**2, axis=1))

    # measured: bending 1137 -> 137, distance to the truth 0.0294 -> 0.0270
    raw = fit_curve(noisy, t, knots, 3)
    smooth = fit_curve(noisy, t, knots, 3, fairing=0.1)
    assert bending(smooth) < 0.2 * bending(raw)
    assert np.abs(smooth(t) - truth).max() < np.abs(raw(t) - truth).max()


def test_parametrize_kinds():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(parametrize(square, "chordal"), [0, 1 / 3, 2 / 3, 1])
    closed = parametrize(square, "uniform", closed=True)
    np.testing.assert_allclose(closed, [0, 0.25, 0.5, 0.75])
    with pytest.raises(ValueError, match="coincide"):
        parametrize(np.zeros((3, 2)))


def test_surface_fit_with_a_hole_in_the_data():
    """Data inside an ellipse only, as a flux known inside a wall."""

    def field(x, y):
        return (x - 2.0) ** 2 + 0.6 * y**2 - 0.1 * x * y**2 + 0.3 * np.sin(2.0 * y)

    box = np.array([[1.0, -1.5], [3.0, 1.5]])
    axes = [np.linspace(box[0, k], box[1, k], n) for k, n in ((0, 101), (1, 151))]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    inside = ((grid[:, 0] - 2.0) / 0.9) ** 2 + (grid[:, 1] / 1.4) ** 2 < 1.0
    uv = (grid - box[0]) / (box[1] - box[0])
    knots_u, knots_v = open_knots(40, 3), open_knots(60, 3)
    data = field(*grid[inside].T)
    surface = fit_surface(
        uv[inside], data, knots_u, knots_v, fairing=1e-6, lengths=box[1] - box[0]
    )
    values = np.asarray(surface(uv))[:, 0]
    # measured 1.7e-6 inside; the fill outside stays of the field's size
    assert np.abs(values[inside] - data).max() < 1e-5
    assert np.abs(values[~inside]).max() < 3.0
    with pytest.raises(ValueError, match="fairing"):
        fit_surface(uv[inside], data, knots_u, knots_v)


def test_grid_fit_matches_the_scattered_fit():
    def field(x, y):
        return (x - 2.0) ** 2 + 0.6 * y**2 + 0.3 * np.sin(2.0 * y)

    u, v = np.linspace(0.0, 1.0, 41), np.linspace(0.0, 1.0, 61)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    data = field(1.0 + 2.0 * uu, -1.5 + 3.0 * vv)
    knots_u, knots_v = open_knots(20, 3), open_knots(30, 3)
    grid = fit_surface_on_grid(u, v, data, knots_u, knots_v)
    scattered = fit_surface(
        np.stack([uu.ravel(), vv.ravel()], -1), data.ravel(), knots_u, knots_v
    )
    probe = np.random.default_rng(6).uniform(size=(200, 2))
    np.testing.assert_allclose(grid(probe), scattered(probe), atol=1e-7)
    exact = field(1.0 + 2.0 * probe[:, 0], -1.5 + 3.0 * probe[:, 1])
    assert np.abs(np.asarray(grid(probe))[:, 0] - exact).max() < 1e-5


def test_loft_through_curves_with_end_derivatives(n_elements=2):
    """Ellipses r(s) = 1 + s: the loft holds the family exactly."""
    knots_t = periodic_knots(16, 3)
    t = np.linspace(0.0, 1.0, 200, endpoint=False)

    def ellipse(r):
        angle = 2.0 * np.pi * t
        points = np.stack([r * np.cos(angle), 0.7 * r * np.sin(angle)], -1)
        return fit_curve(points, t, knots_t, 3, periodic=True)

    s = np.linspace(0.0, 1.0, n_elements + 1)
    curves = [ellipse(1.0 + sk) for sk in s]
    surface = loft_surface(
        curves, s, open_knots(n_elements, 3), 3, ellipse(1.0), ellipse(1.0)
    )
    for sk, curve in zip(s, curves):
        at = np.stack([np.full_like(t, sk), t], -1)
        np.testing.assert_allclose(surface(at), curve(t), atol=1e-12)
    at = np.stack([np.full_like(t, 0.37), t], -1)
    np.testing.assert_allclose(surface(at), ellipse(1.37)(t), atol=1e-12)
    ders = np.asarray(surface.derivatives(np.stack([np.zeros_like(t), t], -1), 1))
    np.testing.assert_allclose(ders[1, 0], ellipse(1.0)(t), atol=1e-12)
    with pytest.raises(ValueError, match="conditions"):
        loft_surface(curves, s, open_knots(n_elements, 3), 3, ellipse(1.0))


def test_join_and_reverse_curves():
    rng = np.random.default_rng(7)
    a = BSplineCurve(rng.normal(size=(6, 2)), open_knots(3, 3), 3)
    tail = rng.normal(size=(4, 2))
    start = np.asarray(a.control_points)[-1:]
    b = BSplineCurve(np.concatenate([start, tail]), open_knots(2, 3), 3)
    joined = join_curves([a, b], [0.0, 0.4, 1.0])
    t1, t2 = np.linspace(0.0, 0.4, 30), np.linspace(0.4, 1.0, 30)
    np.testing.assert_allclose(joined(t1), a(t1 / 0.4), atol=1e-13)
    np.testing.assert_allclose(joined(t2), b((t2 - 0.4) / 0.6), atol=1e-13)
    # the joint is C^0: left and right derivatives are the pieces' own
    left = basis_matrix(joined.knots, 3, [0.4], 1, left=True)[1][0]
    right = basis_matrix(joined.knots, 3, [0.4], 1)[1][0]
    points = np.asarray(joined.control_points)
    end_a = a.derivatives(np.array([1.0]), 1)[1, 0] / 0.4
    start_b = b.derivatives(np.array([0.0]), 1)[1, 0] / 0.6
    np.testing.assert_allclose(left @ points, end_a)
    np.testing.assert_allclose(right @ points, start_b)
    stray = BSplineCurve(rng.normal(size=(5, 2)), open_knots(2, 3), 3)
    with pytest.raises(ValueError, match="meet"):
        join_curves([a, stray], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(reverse_curve(joined)(T), joined(1.0 - T), atol=1e-13)
    loop = BSplineCurve(rng.normal(size=(7, 2)), periodic_knots(7, 3), 3, True)
    t = T[:-1]
    expected = loop((1.0 - t) % 1.0)
    np.testing.assert_allclose(reverse_curve(loop)(t), expected, atol=1e-13)


def test_join_constraint_in_a_space_with_a_corner(ratio=1.0):
    knots = join_curves(
        [BSplineCurve(np.zeros((5, 2)), open_knots(2, 3), 3)] * 2, [0.0, 0.3, 1.0]
    ).knots
    t = np.linspace(0.0, 1.0, 200)
    points = np.stack([np.cos(3.0 * t), np.sin(2.0 * t)], -1)
    curve = fit_curve(points, t, knots, 3, constraints=[JoinConstraint(0.3, 1, ratio)])
    control = np.asarray(curve.control_points)
    left = basis_matrix(knots, 3, [0.3], 1, left=True)[1][0] @ control
    right = basis_matrix(knots, 3, [0.3], 1)[1][0] @ control
    np.testing.assert_allclose(right, ratio * left, atol=1e-10)


def test_split_curve_is_exact(u=0.25):
    knots = open_knots([0.0, 0.1, 0.25, 0.6, 1.0], 3)  # 0.25 is already a knot
    curve = BSplineCurve(_random_curve(knots, 3, seed=8), knots, 3)
    left, right = split_curve(curve, u)
    np.testing.assert_allclose(left(T), curve(u * T), atol=1e-13)
    np.testing.assert_allclose(right(T), curve(u + (1.0 - u) * T), atol=1e-13)
    with pytest.raises(ValueError, match="inside"):
        split_curve(curve, 1.0)


def test_direction_constraint_leaves_the_speed_free():
    t = np.linspace(0.0, 1.0, 120)
    points = np.stack([t, np.sin(2.0 * t)], -1)
    direction = np.array([1.0, 1.0]) / np.sqrt(2.0)
    normal = np.array([-direction[1], direction[0]])
    curve = fit_curve(
        points,
        t,
        open_knots(8, 3),
        3,
        constraints=[
            PointConstraint(0.0, points[0]),
            DirectionConstraint(0.0, normal),
        ],
    )
    tangent = np.asarray(curve.derivatives(np.array([0.0]), 1))[1, 0]
    assert abs(np.dot(tangent, normal)) < 1e-10 * np.linalg.norm(tangent)
    assert np.dot(tangent, direction) > 0.0
    np.testing.assert_allclose(curve(np.array([0.0]))[0], points[0], atol=1e-12)
