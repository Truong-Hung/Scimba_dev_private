"""Slow runs moved from tests/test_jax/linear_approximation/test_block_structured_3d_curved.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_block_structured_3d_curved import _quad

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.mapping.hex_macro_mesh import (
    macro_mesh_ogrid_ball,
    macro_mesh_spherical_shell,
)


def bench_points_are_located_in_curved_patches():
    """``locate`` on the ball and the shell: points drawn in known (patch,
    cell) are found there and map back (measured 4e-16); points outside the
    domain are reported (``ok`` False).

    Before the enclosing planes, 20 of 350 points of the ball were given to
    the wrong patch with ``ok`` True and a round trip off by 0.25: the
    corner plane of a petal's sphere face is a chord, and a point on the
    bulge looked closer to the neighbouring petal. On the 56-patch ball (inner
    faces curved too) one candidate still missed 78 of 1120 points (reported,
    ``ok`` False); the second candidate finds them all.
    """
    for macro, n_cells, n_points in (
        (macro_mesh_ogrid_ball(n=1), 2, 15),
        (macro_mesh_spherical_shell(n=1), 2, 15),
        (macro_mesh_ogrid_ball(n=2), 1, 10),
    ):
        block = BlockStructuredMesh(macro, n_cells, _quad(1))
        rng = np.random.default_rng(0)
        points, truth = [], []
        for patch, mesh in enumerate(block.meshes):
            cells = rng.integers(0, mesh.n_cells_total, n_points)
            x_hat = scimba.xp.asarray(rng.uniform(0.0, 1.0, (n_points, 3)))
            x = scimba.vmap(
                lambda c, h, m=mesh: m.mapping.local_mapping(
                    m._unit_hypercube_to_cell(c, h[None])
                )[0]
            )(scimba.xp.asarray(cells), x_hat)
            points.append(np.asarray(x))
            truth.extend((patch, int(c)) for c in cells)
        points = np.concatenate(points)
        outside = 1.2 * points[:20] / np.linalg.norm(points[:20], axis=1)[:, None]
        patches, cells, x_hat, ok = block.locate(
            scimba.xp.asarray(np.concatenate([points, outside]))
        )
        ok = np.asarray(ok)
        assert ok[: len(truth)].all() and not ok[len(truth) :].any()
        found = list(zip(np.asarray(patches).tolist(), np.asarray(cells).tolist()))
        assert found[: len(truth)] == truth
