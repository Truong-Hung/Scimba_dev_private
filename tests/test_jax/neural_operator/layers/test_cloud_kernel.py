"""The GNO transfer of a point cloud with itself, over radius neighbourhoods.

What has to hold:

* the padded neighbour table must compute the SAME sum as an explicit
  "every point against every point, keep those within r" reference -- the only
  way to know the ``-1`` slots were masked and nothing was dropped;
* clouds of DIFFERENT SIZES must batch, which is what the point capacity exists
  for, and a padded point must contribute nothing anywhere;
* the two cases must agree, and no geometry may be trainable.
"""

import pytest

import scimba
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData
from scimba_jax.neural_operator.layers.pointcloud_based.cloud_kernel_layer import (
    CloudKernelLayer,
    VaryingCloudKernelLayer,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)

RADIUS = 0.3


def cloud(seed=0, n_points=30, **kwargs):
    """A random cloud in the unit square.

    Args:
        seed: the PRNG seed,
        n_points: how many real points,
        **kwargs: passed to ``from_points`` (``capacity``, ``max_neighbors``).

    Returns:
        The point cloud data.
    """
    points = scimba.random.uniform(scimba.random.key(seed), (n_points, 2))
    return PointCloudData.from_points(points, [RADIUS], **kwargs)


def reference(layer, data, features):
    """The definition, written without any neighbour table.

    ``g_i = sum_{j != i, |x_i - x_j| <= r} K(x_i - x_j) f_j mu_j``, using the
    layer's OWN kernel so that only the neighbourhood handling is under test.

    Args:
        layer: the kernel layer,
        data: the point cloud,
        features: the field on it.

    Returns:
        ``(n_points, out_channels)``.
    """
    points = data.cloud_point
    n_points = points.shape[0]
    delta = points[:, None, :] - points[None, :, :]
    kernel = scimba.vmap(layer.kernel_net)(delta.reshape(-1, 2))
    kernel = kernel.reshape(n_points, n_points, layer.out_channels, layer.in_channels)

    near = scimba.xp.sum(delta * delta, axis=-1) <= RADIUS**2
    near = near & ~scimba.xp.eye(n_points, dtype=bool)
    contribution = scimba.xp.einsum("ijoc,jc->ijo", kernel, features)
    scale = near * data.integration_weights[None, :]
    return scimba.xp.sum(contribution * scale[..., None], axis=1)


def test_the_padded_table_computes_the_true_neighbourhood_sum():
    """⚠ The test the padding exists to survive.

    A ``-1`` slot masked wrongly, or a row read past its real length, gives an
    answer of the right shape with extra or missing neighbours in it.
    """
    data = cloud()
    layer = CloudKernelLayer(data, 3, 2, key=scimba.random.key(1))
    features = scimba.random.normal(scimba.random.key(2), (data.cloud_size, 3))
    assert scimba.xp.allclose(
        layer(features), reference(layer, data, features), rtol=1e-9, atol=1e-11
    )


def test_a_smaller_radius_reads_the_same_table():
    """Several radii from one build -- what the multi-radius table is for."""
    data = PointCloudData.from_points(
        scimba.random.uniform(scimba.random.key(3), (30, 2)), [0.15, RADIUS]
    )
    features = scimba.random.normal(scimba.random.key(4), (data.cloud_size, 1))
    wide = CloudKernelLayer(data, 1, 1, key=scimba.random.key(5))
    narrow = CloudKernelLayer(data, 1, 1, key=scimba.random.key(5), radius=0.15)
    assert float(scimba.xp.abs(wide(features) - narrow(features)).max()) > 1e-6

    # ... and asking beyond what was recorded is refused, not silently truncated.
    with pytest.raises(ValueError, match="exceeds the cloud's largest radius"):
        CloudKernelLayer(data, 1, 1, key=scimba.random.key(5), radius=0.9)


def test_clouds_of_different_sizes_batch():
    """⚠ The capability the point capacity exists for.

    Two geometries with 40 and 55 points, one traced program. Without the
    capacity their ``cloud_point`` arrays have different shapes and the stack
    fails.
    """
    shared = dict(max_neighbors=24, capacity=64)
    small, large = cloud(0, 40, **shared), cloud(1, 55, **shared)
    batch = scimba.tree_util.tree_map(lambda *lb: scimba.xp.stack(lb), small, large)
    layer = VaryingCloudKernelLayer(2, 3, 2, key=scimba.random.key(6))
    features = scimba.random.normal(scimba.random.key(7), (2, 64, 2))

    batched = scimba.jit(scimba.vmap(layer))(features, batch)
    assert batched.shape == (2, 64, 3)
    assert float(scimba.xp.std(batched, axis=0).max()) > 1e-6, "the geometry is ignored"
    for index, one in enumerate((small, large)):
        assert scimba.xp.allclose(
            batched[index], layer(features[index], one), atol=1e-10
        )


def test_a_padded_point_contributes_nothing_and_receives_nothing():
    """⚠ The padding must be invisible, not merely small.

    It is made invisible by an integration weight of zero and by being excluded
    from the neighbour search -- two mechanisms, both checked here, because
    either one alone would leave a hole.
    """
    padded = cloud(0, 40, max_neighbors=24, capacity=64)
    tight = cloud(0, 40)
    assert float(scimba.xp.abs(padded.integration_weights[40:]).max()) == 0.0
    assert bool((padded.neighbors[40:] < 0).all()), "a padded point has neighbours"
    assert bool((padded.neighbors < 40).all()), "a padded point IS a neighbour"

    layer = VaryingCloudKernelLayer(1, 1, 2, key=scimba.random.key(8))
    on_padded = layer(scimba.xp.ones((64, 1)), padded)
    on_tight = layer(scimba.xp.ones((40, 1)), tight)
    assert float(scimba.xp.abs(on_padded[40:]).max()) == 0.0
    assert scimba.xp.allclose(on_padded[:40], on_tight, atol=1e-12)


def test_the_two_cases_agree():
    """Stored cloud and given cloud are the same maths."""
    data = cloud()
    features = scimba.random.normal(scimba.random.key(9), (data.cloud_size, 2))
    key = scimba.random.key(10)
    stored = CloudKernelLayer(data, 2, 2, key=key)
    given = VaryingCloudKernelLayer(2, 2, 2, key=key)
    assert scimba.xp.allclose(stored(features), given(features, data), atol=1e-12)


def test_the_block_form_adds_the_pointwise_term():
    """``sigma(W v + C(v))``: the paper's block, off by default."""
    data = cloud()
    features = scimba.random.normal(scimba.random.key(11), (data.cloud_size, 2))
    plain = CloudKernelLayer(data, 2, 2, key=scimba.random.key(12))
    block = CloudKernelLayer(
        data, 2, 2, key=scimba.random.key(12), pointwise=True, block_activation="gelu"
    )
    assert block.ndof() > plain.ndof()
    assert float(scimba.xp.abs(block(features) - plain(features)).max()) > 1e-6


def test_nothing_geometric_is_trainable():
    """⚠ Acceptance criterion: the active count is the networks', exactly."""
    layer = CloudKernelLayer(cloud(), 2, 2, key=scimba.random.key(13), pointwise=True)
    active, frozen = auto_partition(layer)
    assert scimba.xp.size(scimba.ravel(active)[0]) == layer.ndof()

    features = scimba.xp.ones((layer.cloud_point.shape[0], 2))

    def loss(part):
        return scimba.xp.sum(auto_combine(part, frozen)(features) ** 2)

    assert float(scimba.xp.abs(scimba.ravel(scimba.grad(loss)(active))[0]).max()) > 0.0
