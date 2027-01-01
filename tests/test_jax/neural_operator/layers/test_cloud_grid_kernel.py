"""The GNO transfer between a point cloud and a regular grid.

What has to hold:

* the truncated sum must BE the truncated sum -- checked against an explicit
  "every grid node against every cloud point" reference, which is the only way
  to know that the fixed-size stencil did not quietly drop a neighbour;
* the two cases (cloud stored, cloud given) must agree exactly on the same
  cloud, since one is meant as a cheap stand-in for the other;
* a batch of DIFFERENT clouds must give DIFFERENT answers under ``vmap``. ⚠ A
  batch that merely runs proves nothing: if every member read the same
  geometry the shapes would still be right.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData
from scimba_jax.neural_operator.layers.pointcloud_based.cloud_grid_kernel_layer import (
    TO_CLOUD,
    TO_GRID,
    CloudGridKernelLayer,
    VaryingCloudGridKernelLayer,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)

SIDE, N_CLOUD, RADIUS = 12, 40, 0.18


@pytest.fixture
def grid():
    """A 12x12 grid on the unit square.

    Returns:
        The grid data.
    """
    return GridData(2, HypercubeND([(0.0, 1.0)] * 2, is_main_domain=True), (SIDE, SIDE))


def cloud(seed=0, n_points=N_CLOUD):
    """A random cloud in the unit square.

    Args:
        seed: the PRNG seed,
        n_points: how many points.

    Returns:
        The point cloud data.
    """
    points = scimba.random.uniform(scimba.random.key(seed), (n_points, 2))
    return PointCloudData.from_points(points, [0.3])


def reference_to_grid(layer, points, weights, features):
    """The definition, written without any stencil: every node, every point.

    ``v(x_j) = sum_{p : |x_j - y_p| <= r} K(x_j - y_p) f_p mu_p``, evaluated
    with the layer's OWN kernel network so that only the aggregation is under
    test.

    Args:
        layer: the kernel layer,
        points: the cloud, ``(n, dim)``,
        weights: the quadrature weights, ``(n,)``,
        features: the field on the cloud, ``(n, in_channels)``.

    Returns:
        ``(side, side, out_channels)``.
    """
    nodes = layer.grid_data.grid.reshape(-1, 2)
    delta = nodes[:, None, :] - points[None, :, :]
    kernel = scimba.vmap(layer.kernel_net)(delta.reshape(-1, 2))
    kernel = kernel.reshape(
        nodes.shape[0], points.shape[0], layer.out_channels, layer.in_channels
    )
    inside = scimba.xp.sum(delta * delta, axis=-1) <= layer.radius**2
    contribution = scimba.xp.einsum("jpoi,pi->jpo", kernel, features)
    contribution = contribution * (inside * weights)[..., None]
    return scimba.xp.sum(contribution, axis=1).reshape(SIDE, SIDE, layer.out_channels)


def test_the_stencil_reproduces_the_ball(grid):
    """⚠ The test the fixed-size stencil exists to survive.

    A ball is a variable number of neighbours; the layer replaces it by a fixed
    box and masks. If the box were one cell too small the answer would still
    have the right shape, still look smooth, and be missing the outermost ring
    of every neighbourhood.
    """
    data = cloud()
    layer = CloudGridKernelLayer(
        data, grid, RADIUS, 3, 2, TO_GRID, key=scimba.random.key(1)
    )
    features = scimba.random.normal(scimba.random.key(2), (N_CLOUD, 3))

    expected = reference_to_grid(
        layer, data.cloud_point, data.integration_weights, features
    )
    assert scimba.xp.allclose(layer(features), expected, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("radius", [0.05, 0.1, 0.18, 0.33])
def test_the_stencil_reproduces_the_ball_at_several_radii(grid, radius):
    """The half-width rule must hold at every ratio ``r / dx``, not one.

    ⚠ ``ceil(r / dx)`` is enough only because the cloud point sits within half a
    cell of its home node; the ratios here straddle the integers where that
    argument is tightest.
    """
    data = cloud()
    layer = CloudGridKernelLayer(
        data, grid, radius, 1, 1, TO_GRID, key=scimba.random.key(3)
    )
    features = scimba.xp.ones((N_CLOUD, 1))
    expected = reference_to_grid(
        layer, data.cloud_point, data.integration_weights, features
    )
    assert scimba.xp.allclose(layer(features), expected, rtol=1e-9, atol=1e-11)


def test_a_query_point_outside_every_ball_gets_exactly_zero(grid):
    """The truncation is real: no neighbour, no contribution -- not a small one."""
    data = PointCloudData.from_points(scimba.xp.array([[0.5, 0.5]]), [0.3])
    layer = VaryingCloudGridKernelLayer(
        grid, 0.1, 4, 2, TO_CLOUD, key=scimba.random.key(4)
    )
    values = scimba.random.normal(scimba.random.key(5), (SIDE, SIDE, 4))

    near = layer(values, data)
    far = layer(
        values, PointCloudData.from_points(scimba.xp.array([[0.5, 0.5]]), [0.3])
    )
    assert float(scimba.xp.abs(near).max()) > 0.0
    assert scimba.xp.allclose(near, far)

    # A query point pushed outside the grid entirely sees nothing at all.
    outside = scimba.xp.array([[5.0, 5.0]])
    assert float(scimba.xp.abs(layer(values, outside)).max()) == 0.0


def test_the_two_cases_agree_on_the_same_cloud(grid):
    """Stored cloud and given cloud are the same maths, so the same numbers."""
    data = cloud()
    features = scimba.random.normal(scimba.random.key(6), (N_CLOUD, 2))
    key = scimba.random.key(7)

    stored = CloudGridKernelLayer(data, grid, RADIUS, 2, 3, TO_GRID, key=key)
    given = VaryingCloudGridKernelLayer(grid, RADIUS, 2, 3, TO_GRID, key=key)
    assert scimba.xp.allclose(stored(features), given(features, data), atol=1e-12)


def test_a_whole_point_cloud_stacks_when_the_caps_are_declared(grid):
    """⚠ Pinned because it used to be FALSE, and the fix is what made it true.

    A cloud's neighbour table once had a length equal to its edge count, which
    depends on the geometry -- measured, 500 edges for one 50-point cloud and
    468 for the next -- so two clouds could not be stacked and, stored in a
    layer, each got its own executable. Padded to a declared ``max_neighbors``
    they stack; left to size themselves they still do not, which is the
    behaviour to keep visible rather than to paper over.
    """
    del grid
    points = [
        scimba.random.uniform(scimba.random.key(s), (n, 2))
        for s, n in ((0, 30), (1, 50))
    ]
    free = [PointCloudData.from_points(p, [0.3]) for p in points]
    with pytest.raises(Exception):
        scimba.tree_util.tree_map(lambda *leaves: scimba.xp.stack(leaves), *free)

    capped = [
        PointCloudData.from_points(p, [0.3], max_neighbors=24, capacity=64)
        for p in points
    ]
    stacked = scimba.tree_util.tree_map(
        lambda *leaves: scimba.xp.stack(leaves), *capped
    )
    assert stacked.neighbors.shape == (2, 64, 24)
    assert stacked.cloud_point.shape == (2, 64, 2)


def test_different_clouds_give_different_answers_under_vmap(grid):
    """⚠ The degenerate-batch test.

    Under ``vmap`` a geometry that never reaches the computation is invisible:
    shapes stay right, training runs, and every member of the batch quietly
    reads the first one.
    """
    clouds = [cloud(seed) for seed in (0, 1, 2)]
    points = scimba.xp.stack([one.cloud_point for one in clouds])
    weights = scimba.xp.stack([one.integration_weights for one in clouds])
    features = scimba.random.normal(scimba.random.key(8), (3, N_CLOUD, 1))
    layer = VaryingCloudGridKernelLayer(
        grid, RADIUS, 1, 2, TO_GRID, key=scimba.random.key(9)
    )

    batched = scimba.jit(scimba.vmap(layer))(features, points, weights)
    assert batched.shape == (3, SIDE, SIDE, 2)
    assert float(scimba.xp.std(batched, axis=0).max()) > 1e-6, "the geometry is ignored"
    for index, one in enumerate(clouds):
        assert scimba.xp.allclose(
            batched[index], layer(features[index], one), atol=1e-10
        )


def test_the_geometry_only_encoder_needs_no_features(grid):
    """The paper's ``v_0(x) = sum_i kappa(x, y_i) mu(y_i)``: the input IS the shape."""
    layer = CloudGridKernelLayer(
        cloud(), grid, RADIUS, 0, 5, TO_GRID, key=scimba.random.key(10)
    )
    assert layer().shape == (SIDE, SIDE, 5)
    with pytest.raises(ValueError, match="must not be given"):
        layer(scimba.xp.ones((N_CLOUD, 1)))


def test_nothing_geometric_is_trainable(grid):
    """⚠ Acceptance criterion: the active count is the kernel's, exactly.

    The stored cloud, its stencil and the grid are all ``scimba.xp`` leaves that the
    optimiser must never see. Counting them would not merely waste memory -- a
    frozen array among the parameters is an exact kernel direction.
    """
    layer = CloudGridKernelLayer(
        cloud(), grid, RADIUS, 2, 2, TO_GRID, key=scimba.random.key(11)
    )
    active, _ = auto_partition(layer)
    assert scimba.xp.size(scimba.ravel(active)[0]) == layer.kernel_net.ndof()


def test_the_gradient_reaches_the_kernel_through_a_given_cloud(grid):
    """Training the expensive case must actually train something.

    Differentiated the way the optimiser does it -- through the trainable half
    of :func:`~....numerical_solvers.partition_parameters.auto_partition` -- so
    the test fails if the split ever stops handing the kernel over.
    """
    data = cloud()
    layer = VaryingCloudGridKernelLayer(
        grid, RADIUS, 1, 1, TO_CLOUD, key=scimba.random.key(12)
    )
    values = scimba.random.normal(scimba.random.key(13), (SIDE, SIDE, 1))
    active, frozen = auto_partition(layer)

    def loss(part):
        return scimba.xp.sum(auto_combine(part, frozen)(values, data) ** 2)

    flat, _ = scimba.ravel(scimba.grad(loss)(active))
    assert float(scimba.xp.abs(flat).max()) > 0.0


def reference_to_cloud(layer, points, values):
    """The decoder's definition, written without any stencil.

    ``u(y_p) = sum_{j : |x_j - y_p| <= r} K(x_j - y_p) v_j vol``, with the
    layer's OWN kernel so that only the aggregation is under test.

    Args:
        layer: the kernel layer,
        points: the query cloud, ``(n, dim)``,
        values: the field on the grid, ``(side, side, in_channels)``.

    Returns:
        ``(n, out_channels)``.
    """
    nodes = layer.grid_data.grid.reshape(-1, 2)
    delta = nodes[None, :, :] - points[:, None, :]
    kernel = scimba.vmap(layer.kernel_net)(delta.reshape(-1, 2))
    kernel = kernel.reshape(
        points.shape[0], nodes.shape[0], layer.out_channels, layer.in_channels
    )
    inside = scimba.xp.sum(delta * delta, axis=-1) <= layer.radius**2
    flat = values.reshape(nodes.shape[0], layer.in_channels)
    contribution = scimba.xp.einsum("pjoi,ji->pjo", kernel, flat)
    volume = scimba.xp.prod(layer.grid_data.grid_size)
    return scimba.xp.sum(contribution * inside[..., None], axis=1) * volume


def test_the_stencil_reproduces_the_ball_the_other_way(grid):
    """⚠ The decoder needed its own reference, not only the encoder.

    Grid to cloud is a gather where the other direction is a scatter, so it can
    be wrong on its own -- an index transposed here would not show up in any
    encoder test.
    """
    data = cloud()
    layer = CloudGridKernelLayer(
        data, grid, RADIUS, 3, 2, TO_CLOUD, key=scimba.random.key(20)
    )
    values = scimba.random.normal(scimba.random.key(21), (SIDE, SIDE, 3))
    assert scimba.xp.allclose(
        layer(values),
        reference_to_cloud(layer, data.cloud_point, values),
        rtol=1e-9,
        atol=1e-11,
    )


def test_the_two_directions_are_adjoint(grid):
    """⚠ The property that ties the encoder and the decoder together.

    With one shared kernel, ``<to_grid(f), v>`` on the grid must equal
    ``<f, to_cloud(v)>`` on the cloud -- each inner product taken with that
    support's own quadrature weights. It holds exactly, and it fails the moment
    a quadrature weight is dropped or an index is transposed in either
    direction, which no single-direction test can see.
    """
    data = cloud()
    key = scimba.random.key(22)
    encoder = CloudGridKernelLayer(data, grid, RADIUS, 1, 1, TO_GRID, key=key)
    decoder = CloudGridKernelLayer(data, grid, RADIUS, 1, 1, TO_CLOUD, key=key)

    f = scimba.random.normal(scimba.random.key(23), (N_CLOUD, 1))
    v = scimba.random.normal(scimba.random.key(24), (SIDE, SIDE, 1))

    volume = scimba.xp.prod(grid.grid_size)
    on_grid = scimba.xp.sum(encoder(f) * v) * volume
    on_cloud = scimba.xp.sum(decoder(v)[:, 0] * f[:, 0] * data.integration_weights)
    assert scimba.xp.allclose(on_grid, on_cloud, rtol=1e-9, atol=1e-12)
