"""Slow runs moved from tests/test_jax/neural_operator/layers/test_padded_graphs.py (each over 10 s cold); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.neural_operator.layers.test_padded_graphs import (
    KEY,
    PENTAGON,
    RADIUS,
    SQUARE,
    _features,
    _hierarchy,
)

import scimba
from scimba_jax.neural_operator.layers.graph_based import GraphUNet


@pytest.mark.parametrize(
    "mode, pool, unpool", [("gno", "ball", "ball"), ("gnn", "measure", "copy")]
)
def bench_a_vmap_over_hierarchies_is_the_unet_on_each(mode, pool, unpool):
    exact = [_hierarchy(SQUARE), _hierarchy(PENTAGON)]
    capacities = []
    for k in range(3):
        levels = [h.levels[k] for h in exact]
        capacities.append(
            {
                "nodes": max(g.n_nodes for g in levels) + 1,
                "edges": max(g.n_edges for g in levels) + 2,
                "balls": {
                    r: max(int(g.ball(r)[0].shape[0]) for g in levels) + 2
                    for r in levels[0].ball_radii
                },
            }
        )
    cross = {
        r: max(int(h.cross_ball(t, r)[0].shape[0]) for h in exact for t in (0, 1)) + 2
        for r in (RADIUS, 2 * RADIUS)
    }
    padded = [_hierarchy(p, capacities, cross) for p in (SQUARE, PENTAGON)]
    unet = GraphUNet(
        2, 2, 1, 8, 3, mode, RADIUS, 2.0, 1, "kernel", "gin", pool, unpool, key=KEY
    )
    n_cap = capacities[-1]["nodes"]
    pairs = [_features(h.finest.n_nodes, n_cap, s) for s, h in enumerate(exact)]
    stacked = scimba.tree_util.tree_map(lambda *x: scimba.xp.stack(x), *padded)
    batched = scimba.jit(scimba.vmap(lambda f, h: unet(f, h)))(
        scimba.xp.stack([filled for _, filled in pairs]), stacked
    )
    for k, (h, (real, _)) in enumerate(zip(exact, pairs, strict=True)):
        np.testing.assert_allclose(
            batched[k, : h.finest.n_nodes], unet(real, h), atol=1e-10
        )
