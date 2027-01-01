"""Pooling, unpooling and the two assembled graph networks, on a nested hierarchy.

What has to hold, on the smallest nested hierarchy that exercises everything
(a unit square, four levels, 1 / 4 / 16 / 64 cells):

* the parameter-free poolings must match the hierarchy's own transfers, and
  the learned unpooling read at the children must be its ``at`` read there;
* every mode x message x update combination of ``GraphNetwork`` must run,
  jit, and answer on a level it was not built on -- the weights-only
  contract;
* ``GraphUNet`` must run and jit in both modes with their pooling kinds,
  refuse a pooling of the other mode, and be differentiable in its
  parameters through the whole hierarchy;
* ``GraphOperator`` must expose the ``(u, mu)`` call the projector needs.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_rectilinear
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.neural_operator.data_for_no.hierarchic_mesh_data import (
    HierarchicMeshData,
)
from scimba_jax.neural_operator.layers.graph_based import (
    BY_BALL,
    GraphNetwork,
    GraphOperator,
    GraphPooling,
    GraphUNet,
    GraphUnpooling,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)

RADIUS = 0.35
KEY = scimba.random.key(0)


@pytest.fixture(scope="module")
def hierarchy():
    """Four nested levels of the unit square, the balls a U-Net of that depth reads.

    Returns:
        The hierarchy.
    """
    macro = macro_mesh_rectilinear(np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]]))
    return HierarchicMeshData.from_mesh_hierarchy(
        mesh_hierarchy(macro, n_levels=4),
        UnitSquareTensorized(dim=2, order=2),
        ball_radii=(RADIUS, 2 * RADIUS, 4 * RADIUS, 8 * RADIUS),
        cross_radii=(RADIUS, 2 * RADIUS, 4 * RADIUS),
    )


def _features(level, width=2, seed=1):
    return scimba.random.normal(scimba.random.key(seed), (level.n_nodes, width))


def test_parameter_free_poolings_match_the_hierarchy_transfers(hierarchy):
    f = _features(hierarchy.finest)
    np.testing.assert_allclose(
        GraphPooling(2, "mean", 2)(f, hierarchy),
        hierarchy.restrict_mean(2, f),
        atol=1e-6,
    )
    # Uniform cells: the measure-weighted average IS the mean.
    np.testing.assert_allclose(
        GraphPooling(2, "measure", 2)(f, hierarchy),
        hierarchy.restrict_mean(2, f),
        atol=1e-5,
    )
    coarse = _features(hierarchy.levels[2])
    np.testing.assert_allclose(
        GraphUnpooling(2, "copy", 2)(coarse, hierarchy), hierarchy.prolong(2, coarse)
    )


def test_learned_pooling_changes_width_and_learned_unpooling_reads_anywhere(
    hierarchy,
):
    f = _features(hierarchy.finest)
    pooled = GraphPooling(2, "learned", 2, 5, key=KEY)(f, hierarchy)
    assert pooled.shape == (hierarchy.levels[2].n_nodes, 5)

    unpool = GraphUnpooling(2, "learned", 2, 3, key=KEY)
    coarse = _features(hierarchy.levels[2])
    on_children = unpool(coarse, hierarchy)
    assert on_children.shape == (hierarchy.finest.n_nodes, 3)
    # On a nested uniform grid the nearest coarse centre IS the parent, so the
    # free read at the children reproduces the unpooling exactly.
    np.testing.assert_allclose(
        unpool.at(hierarchy.finest.point_cloud, coarse, hierarchy),
        on_children,
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="learned"):
        GraphUnpooling(2, "copy", 2).at(hierarchy.finest.point_cloud, coarse, hierarchy)


@pytest.mark.parametrize(
    "mode, message_kind, update_kind",
    # every mode, message and update kind at least once (not the product)
    [
        ("gnn", "kernel", "activation"),
        ("gno", "monet", "gru"),
        ("gnn", "mp", "sage"),
        ("gno", "sage", "gin"),
        ("gnn", "kernel", "mlp"),
    ],
)
def test_graph_network_runs_jits_and_answers_on_another_level(
    hierarchy, mode, message_kind, update_kind
):
    fine = hierarchy.finest
    f = _features(fine)
    network = GraphNetwork(
        2, 2, 1, 8, 2, mode, RADIUS, message_kind, update_kind, key=KEY
    )
    out = network(f, fine)
    assert out.shape == (fine.n_nodes, 1)
    np.testing.assert_allclose(
        scimba.jit(lambda n, x, g: n(x, g))(network, f, fine), out, atol=1e-5
    )
    coarser = hierarchy.levels[2]
    assert network(_features(coarser), coarser).shape == (coarser.n_nodes, 1)
    operator = GraphOperator(network, fine)
    np.testing.assert_allclose(operator(f), out, atol=1e-6)


@pytest.mark.parametrize(
    "pool, unpool",
    [
        ("mean", "copy"),
        ("measure", "learned"),
        ("learned", "learned"),
        ("ball", "ball"),
        ("ball_learned", "ball_learned"),
        ("mean", "ball"),  # refused: mixed pooling
    ],
)
def test_graph_unet_runs_jits_and_is_differentiable(hierarchy, pool, unpool):
    fine = hierarchy.finest
    f = _features(fine)
    if (pool in BY_BALL) != (unpool in BY_BALL):
        with pytest.raises(ValueError, match="pools by"):
            GraphUNet(2, 2, 1, 8, 4, "gno", RADIUS, pool=pool, unpool=unpool, key=KEY)
        return
    mode = "gno" if pool in BY_BALL else "gnn"
    unet = GraphUNet(
        2, 2, 1, 8, 4, mode, RADIUS, 2.0, 1, "kernel", "gin", pool, unpool, key=KEY
    )
    np.testing.assert_allclose(unet.radii, (8 * RADIUS, 4 * RADIUS, 2 * RADIUS, RADIUS))
    out = unet(f, hierarchy)
    assert out.shape == (fine.n_nodes, 1)
    np.testing.assert_allclose(
        scimba.jit(lambda n, x, h: n(x, h))(unet, f, hierarchy), out, atol=1e-5
    )
    active, frozen = auto_partition(unet)
    # Jitted: the eager forward above already checks the eager path, and an
    # eager gradient compiled every operation on its own.
    grad = scimba.jit(_squared_output_gradient)(active, frozen, f, hierarchy)
    assert all(
        bool(scimba.xp.all(scimba.xp.isfinite(g)))
        for g in scimba.tree_util.tree_leaves(grad)
    )
    assert any(
        bool(scimba.xp.any(g != 0.0)) for g in scimba.tree_util.tree_leaves(grad)
    )


def _squared_output_gradient(active, frozen, f, hierarchy):
    return scimba.grad(
        lambda a: scimba.xp.sum(auto_combine(a, frozen)(f, hierarchy) ** 2)
    )(active)


def test_graph_unet_refuses_a_hierarchy_of_another_depth(hierarchy):
    unet = GraphUNet(2, 2, 1, 4, 2, "gno", RADIUS, key=KEY)
    with pytest.raises(ValueError, match="levels"):
        unet(_features(hierarchy.finest), hierarchy)
    shallow = HierarchicMeshData(
        hierarchy.levels[2:], hierarchy.parents[2:], cross_radii=(RADIUS,)
    )
    assert unet(_features(hierarchy.finest), shallow).shape == (
        hierarchy.finest.n_nodes,
        1,
    )
