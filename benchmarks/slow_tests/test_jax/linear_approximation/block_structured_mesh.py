"""Slow runs moved from tests/test_jax/linear_approximation/test_block_structured_mesh.py (end-to-end versions of unit tests); run by hand, not by pytest."""

import numpy as np
import pytest
import scimba
import scimba_jax.linear_approximation.meshes.block_structured_mesh as block_mesh
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk  # noqa: E402

from test_jax.linear_approximation.test_block_structured_mesh import (BlockStructuredMesh, UnitSquareTensorized, macro_mesh_ogrid_disk, np, scimba)  # noqa: F401



def bench_locating_from_the_seeds_finds_what_the_full_location_finds():
    """Points moved a little from located seeds: ``locate_from`` (their seed's
    patch and logical point, a few Newton steps) gives the patches, cells,
    unit points and flags of the full ``locate``, the points that crossed
    into another patch included (re-located from scratch, in rounds)."""
    block = BlockStructuredMesh(
        macro_mesh_ogrid_disk(radius=1.0, inner=0.3, n=1, order=6),
        8,
        UnitSquareTensorized(dim=2, order=3),
    )
    _, seeds = block.evaluate_mesh_weights_points()
    seeds = scimba.xp.reshape(seeds, (-1, 2))
    locator = block.locator()
    p0, c0, x0, _ = locator.locate(seeds)
    starts = locator.logical_points(p0, c0, x0)
    rng = np.random.default_rng(4)
    moved = seeds + scimba.xp.asarray(0.02 * rng.standard_normal(seeds.shape))
    moved = moved * scimba.xp.minimum(
        1.0, 0.999 / scimba.xp.linalg.norm(moved, axis=1, keepdims=True)
    )
    full = locator.locate(moved)
    crossed = np.asarray(full[0]) != np.asarray(p0)
    assert crossed.any()  # the fallback is exercised
    n = int(moved.shape[0])
    # the default sizes; one point a round (many rounds); a second size; all
    for spill in (None, 1, (1, n), n):
        started = locator.locate_from(moved, p0, starts, spill=spill)
        for a, b in zip(started[:2] + started[3:], full[:2] + full[3:]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_allclose(
            np.asarray(started[2]), np.asarray(full[2]), rtol=0, atol=1e-11
        )
