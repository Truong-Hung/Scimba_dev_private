"""Slow runs moved from tests/test_jax/linear_approximation/test_point_location.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_point_location import (
    _disk,
    _points_with_known_cells,
    _swirl_block_and_points,
)

import scimba
from scimba_jax.linear_approximation.meshes.point_location import CellLocator


def bench_vmap_gives_what_the_single_calls_give():
    """Not free: a batch runs every point for the worst one's iteration count.

    The ``while_loop`` stops when ALL points are placed, so a batched call is
    not a loop over single calls, and the two agreeing is what says the masking
    is right rather than merely that the search works.

    ⚠ The reference here is intentionally a Python loop of single-point,
    eager ``locate_one`` calls -- that IS the oracle, not an "eager JAX
    arithmetic" bug to batch away (batching it would just recompute the
    thing being checked against). What is in scope is how many points pay
    that per-call dispatch cost: ``cells=1`` (5 points) already gives the
    same {0, 1}-step spread as ``cells=2`` (20 points) -- checked directly
    against ``CellLocator``'s own step count -- so it exercises the same
    masking (some points stop early, others keep going) for a fraction of
    the dispatches.
    """
    mesh = _disk(cells=1)
    points, _, _ = _points_with_known_cells(mesh, per_cell=1)
    batched = np.asarray(mesh.locate(points)[0])

    locator = CellLocator(mesh, strategy="greedy")
    singly = np.array(
        [int(locator.locate_one(scimba.xp.asarray(p))[0]) for p in np.asarray(points)]
    )
    assert np.array_equal(batched, singly)


def bench_a_section_times_one_long_angle_cell_is_located():
    """A curved section times one periodic angle cell (a Fourier factor).

    The background grid follows the cells across each axis: with the
    isotropic count, a third of the buckets went to the angle (one cell
    across) and walks started too far, ``ok=False`` with an extrapolated
    preimage (this test failed before the change).
    """
    from scimba_jax.linear_approximation.basis.fourier_basis import (
        periodic_angle_mesh,
    )
    from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh

    product = tensor_mesh(_disk(cells=12), periodic_angle_mesh(5))
    points, truth, _ = _points_with_known_cells(product, per_cell=1)
    cells, _, ok = product.locate(points)
    assert bool(scimba.xp.all(ok))
    assert np.array_equal(np.asarray(cells), truth)


def bench_curved_patches_whose_polytopes_overlap_get_the_right_patch():
    """Spiral-sided patches: the corner polytope of one covers its neighbours.

    ⚠ Ranking by one polytope per patch put 100 of these 240 points (every
    patch, whatever the shift) in the wrong patch, and the round trip then
    rejected them: "outside". The answer is the patch whose map brings the
    point back, among those ranked by their nearest sub-block.
    """
    block, points, want = _swirl_block_and_points()

    patches, cells, x_hat, ok = block.locate(scimba.xp.asarray(points))

    assert bool(scimba.xp.all(ok))
    assert np.array_equal(np.asarray(patches), want)
    one = [block.locator().locate_one(scimba.xp.asarray(p)) for p in points[::17]]
    assert [int(o[0]) for o in one] == list(want[::17])
    assert all(bool(o[3]) for o in one)


def bench_the_repair_pass_catches_a_curved_shared_face():
    """⚠ The failure that made the repair necessary, kept as a test.

    Near a face shared by two CURVED cells the corner polygon is ambiguous: a
    point belonging to a cell that bulges lies OUTSIDE its own polygon and
    inside its neighbour's. Measured on a graded degree-3 mesh of an irregular
    wall, one point in 1449 -- the true cell scored 8e-08 while the chosen
    neighbour scored exactly 0, so the search stopped where its criterion told
    it to and the criterion was wrong.
    The exact map then rejects the answer, and the neighbours are tried.

    Reproduced here on a high-order disk, where curvature is strongest: what is
    asserted is not that no cell is ever misranked, but that no misranking
    survives.
    """
    mesh = _disk(cells=2, order=3)
    points, truth, _ = _points_with_known_cells(mesh, per_cell=6, seed=3)
    cells, _, ok = mesh.locate(points)

    assert bool(scimba.xp.all(ok))
    assert np.array_equal(np.asarray(cells), truth)
