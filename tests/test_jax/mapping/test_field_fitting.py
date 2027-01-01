"""Geometry fitting in a field space, ``fit_field`` (S2).

The note's curve cases (Guillard and Nkonga, HB elements): an HB curve of
cubic (n = 1) or quintic (n = 2) degree on 3, 4 and 6 elements fitted to

    X1(z) = (z (-2 z^2 + 5), z^2 (5 z^2 + z - 4)),
    X2(z) = (cos(0.95 pi z + pi / 2), 2 sin(0.95 pi z + pi / 2)),   z in [-1, 1],

each vertex carrying a point and frame vectors scaled per element by the
factors beta (``vertex_frame_extraction``). Case 1: the frame directions are
given (the target's unit derivatives), points and betas fitted (linear).
Case 2: directions fitted too (unit vectors, nonlinear). Then the generic
checks: a field of the space is recovered, a B-spline fit is ``fit_curve``,
a fit through a C^1 extraction over two patches keeps the interface C^1.
"""

import numpy as np

from scimba_jax.linear_approximation.basis.continuity import (
    FieldPatchSpace,
    InterfaceSpec,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.vertex_extraction import (
    vertex_frame_extraction,
)
from scimba_jax.mapping.field_fitting import fit_field
from scimba_jax.mapping.field_mapping import FieldSpace

# ── The note's curves and their z-derivatives ──────────────────────────────


def _x1(z, k=0):
    """``X1`` and its derivatives in ``z`` (polynomial, exact)."""
    a = np.polynomial.polynomial
    cx = np.array([0.0, 5.0, 0.0, -2.0])  # z (-2 z^2 + 5)
    cy = np.array([0.0, 0.0, -4.0, 1.0, 5.0])  # z^2 (5 z^2 + z - 4)
    return np.stack(
        [a.polyval(z, a.polyder(cx, k)), a.polyval(z, a.polyder(cy, k))], -1
    )


def _x2(z, k=0):
    """``X2`` and its derivatives in ``z``."""
    w, phase = 0.95 * np.pi, 0.5 * np.pi
    t = w * z + phase
    c = [np.cos, lambda u: -np.sin(u), lambda u: -np.cos(u), np.sin][k % 4]
    s = [np.sin, np.cos, lambda u: -np.sin(u), lambda u: -np.cos(u)][k % 4]
    return np.stack([w**k * c(t), 2.0 * w**k * s(t)], -1)


_CURVES = {"X1": _x1, "X2": _x2}


def _hb_curve_fit(curve, order, n_el, case, n_data=40):
    """Fit the HB chain to ``curve``; return the fit and its error measures."""
    frame = vertex_frame_extraction(n_el, order)
    cell = FieldSpace("hermite_bezier", (order,), [np.array([0.0, 1.0])])
    s = np.linspace(0.0, 1.0, n_data + 1)
    z_of = [(-1.0 + 2.0 * (e + s) / n_el) for e in range(n_el)]
    targets = [curve(z) for z in z_of]
    per_vertex = order + 1
    n_vertices = n_el + 1
    z_v = -1.0 + 2.0 * np.arange(n_vertices) / n_el
    frames = [
        v * per_vertex + r for v in range(n_vertices) for r in range(1, per_vertex)
    ]
    if case == 1:
        directions = np.concatenate(
            [
                curve(z_v[v : v + 1], r) / np.linalg.norm(curve(z_v[v : v + 1], r))
                for v in range(n_vertices)
                for r in range(1, per_vertex)
            ]
        )
        result = fit_field(
            [cell] * n_el,
            [s[:, None]] * n_el,
            targets,
            frame.extraction,
            fixed=(frames, directions),
            fit_entries=frame.entries,
        )
    else:
        result = fit_field(
            [cell] * n_el,
            [s[:, None]] * n_el,
            targets,
            frame.extraction,
            fit_entries=frame.entries,
            unit=frames,
        )
    # Geometric error: distance from fitted points to the target curve (the
    # nearest of 4001 samples, then Newton on |X(z) - x|^2).
    fine = np.linspace(0.0, 1.0, 101)
    dense = np.linspace(-1.0, 1.0, 4001)
    reference = curve(dense)
    worst = 0.0
    for e in range(n_el):
        points = cell.basis_matrix(fine[:, None]) @ result.coefficients[e]
        d2 = ((points[:, None, :] - reference[None, :, :]) ** 2).sum(-1)
        z = dense[np.argmin(d2, axis=1)]
        for _ in range(8):
            gap, d1, d2z = curve(z) - points, curve(z, 1), curve(z, 2)
            z = z - (gap * d1).sum(-1) / ((d1 * d1).sum(-1) + (gap * d2z).sum(-1))
        worst = max(worst, float(np.linalg.norm(curve(z) - points, axis=1).max()))
    return result, worst


def test_the_curve_cases_converge(curve="X2", order=1):
    """Both cases on 3 / 4 / 6 elements.

    Measured (rms of the parametric misfit, case 1 / case 2), see the mapping
    NOTES for the full table with the max and geometric errors:
    X1 cubic 1.3e-2 5.1e-3 1.0e-3 / 1.2e-2 4.6e-3 9.6e-4; X1 quintic exact
    (X1 is a quartic) in both cases; X2 cubic 1.0e-2 4.3e-3 9.7e-4 /
    7.6e-3 3.3e-3 8.0e-4; X2 quintic 1.9e-4 2.9e-5 2.1e-6 / 1.0e-4 2.2e-5
    1.7e-6. Rates from 4 to 6 elements: 4.0 (cubic), 6.5 (quintic).
    """
    rms, geometric = {}, {}
    for case in (1, 2):
        for n_el in (3, 4, 6):
            result, distance = _hb_curve_fit(_CURVES[curve], order, n_el, case)
            rms[case, n_el], geometric[case, n_el] = result.rms_residual, distance
    for n in (3, 4, 6):
        # Case 2 has more freedom (the directions): never worse in the mean.
        assert rms[2, n] <= rms[1, n] * (1.0 + 1e-6) + 1e-14
        # The fitted curve stays within its parametric misfit of the target.
        assert geometric[1, n] <= 1.5 * max(rms[1, n] * 4.0, 1e-12)
    if curve == "X1" and order == 2:
        assert max(rms.values()) < 1e-12
        return
    for case in (1, 2):
        errors = [rms[case, n] for n in (3, 4, 6)]
        assert errors[0] > errors[1] > errors[2], (case, errors)
        rate = np.log(errors[1] / errors[2]) / np.log(1.5)
        assert rate > (3.5 if order == 1 else 5.5), (case, errors, rate)


def test_a_field_of_the_space_is_recovered():
    """A target in the space (a random bi-cubic B-spline field) comes back to 1e-13."""
    space = FieldSpace.uniform("bspline", (3, 3), (3, 2))
    rng = np.random.default_rng(0)
    coefficients = rng.standard_normal((space.n_coefficients, 2))
    y = rng.random((300, 2))
    target = space.basis_matrix(y) @ coefficients
    result = fit_field(space, y, target)
    assert np.abs(result.coefficients[0] - coefficients).max() < 1e-12
    assert result.max_residual < 1e-13


def test_a_fit_through_a_c1_extraction_keeps_the_interface_c1():
    """Two bicubic HB patches side by side, glued C^1 by the builder, then fitted."""
    space = FieldSpace.uniform("hermite_bezier", (1, 1), (2, 2))

    def left(y):
        return y * np.array([0.5, 1.0])

    def right(y):
        return np.array([0.5, 0.0]) + y * np.array([0.5, 1.0])

    import scimba

    xp = scimba.xp
    patches = [
        FieldPatchSpace(space, lambda y: y * xp.asarray([0.5, 1.0])),
        FieldPatchSpace(
            space, lambda y: xp.asarray([0.5, 0.0]) + y * xp.asarray([0.5, 1.0])
        ),
    ]
    spec = InterfaceSpec(0, (0, True), 1, (0, False), order=1)
    extraction, report = continuity_extraction(patches, [spec])
    rng = np.random.default_rng(1)
    y = [rng.random((200, 2)), rng.random((200, 2))]

    def target(x):
        return np.stack(
            [np.sin(2.0 * x[:, 0]) + x[:, 1], np.exp(x[:, 0] * x[:, 1])], -1
        )

    result = fit_field(
        [space, space], y, [target(left(y[0])), target(right(y[1]))], extraction
    )
    s = np.linspace(0.0, 1.0, 11)
    edge_l = np.stack([np.ones_like(s), s], -1)
    edge_r = np.stack([np.zeros_like(s), s], -1)
    worst = 0.0
    for alpha, scale in (((0, 0), 1.0), ((1, 0), 2.0), ((0, 1), 1.0)):
        # Physical derivative: d/dx = 2 d/dy_0 on both halves (width 1/2).
        a = space.basis_matrix(edge_l, alpha) @ result.coefficients[0] * scale
        b = space.basis_matrix(edge_r, alpha) @ result.coefficients[1] * scale
        worst = max(worst, float(np.abs(a - b).max()))
    assert worst < 1e-12
