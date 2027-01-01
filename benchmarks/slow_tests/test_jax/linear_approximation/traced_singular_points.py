"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_traced_continuity import (
    _compilations,
    _gradient_jumps,
)
from test_jax.linear_approximation.test_traced_singular_points import (
    ANGLES,
    ANGLES_A,
    CASES,
    CENTER,
    MOVE,
    _at,
    _build,
    _disk_maps,
    _functional,
    _pole_spread,
    _star_maps,
    disk_problem,
    jax_only,
    xp,
)

from scimba_jax.linear_approximation.basis.continuity import continuity_extraction
from scimba_jax.linear_approximation.basis.traced_continuity import (
    assert_valid,
    traced_continuity_extraction,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_polar_disk, macro_mesh_star_polygon


@jax_only
def bench_the_derivative_matches_finite_differences(disk_problem):
    """Derivative of the disk solve against finite differences.

    ``dJ/dt``, ``t`` the blend towards two other disks (cut angles moved),
    ``J = |g|^2 / 2`` of the solve, implicit differentiation, against
    central differences of step 1e-5 (measured gap below 1e-8).
    """
    import jax

    t0 = xp.asarray([0.15, -0.1])
    grad = np.asarray(jax.jit(jax.grad(lambda t: _functional(disk_problem, t)))(t0))
    value = jax.jit(lambda t: _functional(disk_problem, t))
    step = 1e-5
    fd = []
    for i in range(2):
        e = np.zeros(2)
        e[i] = step
        fd.append(
            (float(value(t0 + xp.asarray(e))) - float(value(t0 - xp.asarray(e))))
            / (2 * step)
        )
    fd = np.asarray(fd)
    gap = np.abs(grad - fd).max() / np.abs(fd).max()
    assert np.all(np.abs(fd) > 1e-6), fd
    assert gap < 1e-6, (grad, fd, gap)


@jax_only
def bench_two_geometries_batch_like_the_loop(disk_problem):
    import jax

    batched = jax.jit(jax.vmap(lambda t: _functional(disk_problem, t)))
    ts = xp.asarray([[0.0, 0.0], [0.15, -0.1]])
    out = np.asarray(batched(ts))
    single = jax.jit(lambda t: _functional(disk_problem, t))
    loop = np.asarray([float(single(t)) for t in ts])
    np.testing.assert_allclose(out, loop, rtol=1e-11)
    assert abs(out[0] - out[1]) > 1e-4 * abs(out[0])
    _, count = _compilations(
        lambda: batched(xp.asarray([[0.1, 0.1], [-0.1, 0.2]])).block_until_ready()
    )
    assert count == 0, count


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(map(str, c)))
def bench_the_traced_e_is_the_builders_at_the_reference_and_after_a_move(case):
    """Measured gaps to the numpy builder 4e-16 to 2e-12 (the star's C^1
    weights reach 10, a few roundings of the dense vertex cluster) at the
    reference and after the move, the moved E differing by 0.3 to 2.2;
    gradient jumps 1e-15 to 1e-13 across the C^1 interfaces; spread of the
    gradient on the circle r = 1e-4 around a C^1 pole 4e-3 (linear in r)."""
    geometry, size, mode = case
    if geometry == "star":
        modes = {"vertex": mode}
        macro = macro_mesh_star_polygon(size, center=CENTER)
        moved = macro_mesh_star_polygon(size, center=CENTER + MOVE)
        n = 1
    else:
        modes = {"pole": mode}
        macro = macro_mesh_polar_disk(1.0, angles=ANGLES)
        moved = macro_mesh_polar_disk(1.0, angles=ANGLES_A)
        n = size
    _, _, patches, interfaces, points = _build(macro, n, **modes)
    assert points or geometry == "star"  # a pole always brings its rows
    traced, _ = traced_continuity_extraction(patches, interfaces, points=points)
    reference, _ = continuity_extraction(patches, interfaces, points=points)
    scale = abs(reference.matrix()).max()
    assert abs(traced.extraction.matrix() - reference.matrix()).max() < 1e-11 * scale
    _, _, patches_m, interfaces_m, points_m = _build(moved, n, **modes)
    rebuilt, _ = continuity_extraction(patches_m, interfaces_m, points=points_m)
    assert np.array_equal(rebuilt.masters.array, reference.masters.array)
    if geometry == "star":
        new = _star_maps(macro, xp.asarray(CENTER + MOVE))
    else:
        new = _disk_maps(macro, xp.asarray(ANGLES_A))
        assert (
            max(
                np.abs(np.asarray(a.coefficients) - b.coefficients).max()
                for a, b in zip(new, moved.mappings)
            )
            < 1e-14
        )
    e1, guard = traced(_at(traced, macro, new))
    assert_valid(guard)
    assert abs(e1.matrix() - rebuilt.matrix()).max() < 1e-11 * scale
    if mode == "c1":
        assert abs(rebuilt.matrix() - reference.matrix()).max() > 1e-2  # E moved
        c1 = [spec for spec in interfaces_m if spec.order == 1]
        jump = _gradient_jumps(patches_m, c1, e1)
        assert jump < 1e-11, jump
    if geometry == "disk" and mode == "c1":
        # measured 0.15 and 0.015 (C^0 at the pole: O(1) whatever r)
        spread = [_pole_spread(patches_m, e1, r) for r in (1e-3, 1e-4)]
        assert spread[1] < 0.2 * spread[0] and spread[1] < 0.05, spread
