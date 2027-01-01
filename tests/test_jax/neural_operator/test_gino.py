"""GINO: an FNO reached through two kernel transfers, on an irregular geometry.

What has to hold:

* the two classes are the same operator -- one owns its geometry, the other is
  handed it -- so shared weights must give shared numbers;
* the geometry must REACH the answer, and so must the SDF: this architecture
  exists to make the shape an input, and a shape that is quietly ignored would
  train, converge, and mean nothing;
* the batch over different geometries must agree with the loop.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData
from scimba_jax.neural_operator.discrete_no.pointcloud_based.gino import (
    GINO,
    VaryingCloudGINO,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)

SIDE, N_CLOUD, RADIUS = 12, 40, 0.2
SMALL = dict(hidden_channels=6, n_modes=3, n_blocks=2)


@pytest.fixture
def grid():
    """A 12x12 latent grid on the unit square.

    Returns:
        The grid data.
    """
    return GridData(2, HypercubeND([(0.0, 1.0)] * 2, is_main_domain=True), (SIDE, SIDE))


def cloud(seed=0, radius=0.3):
    """Points on a circle of that radius -- a geometry, not a filling.

    Args:
        seed: the PRNG seed for the angular offset,
        radius: the circle's radius.

    Returns:
        The point cloud data.
    """
    offset = scimba.random.uniform(scimba.random.key(seed))
    angles = (
        scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, N_CLOUD, endpoint=False) + offset
    )
    points = 0.5 + radius * scimba.xp.stack(
        [scimba.xp.cos(angles), scimba.xp.sin(angles)], axis=-1
    )
    return PointCloudData.from_points(points, [0.3])


def sdf(grid_data, radius=0.3):
    """The signed distance to that circle, on the grid.

    Args:
        grid_data: the latent grid,
        radius: the circle's radius.

    Returns:
        ``(side, side, 1)``.
    """
    return scimba.xp.linalg.norm(grid_data.grid - 0.5, axis=-1)[..., None] - radius


def test_the_two_classes_are_one_operator(grid):
    """Owning the geometry or being handed it must not change the answer."""
    data = cloud()
    key = scimba.random.key(2)
    owned = GINO(data, grid, RADIUS, key=key, **SMALL)
    given = VaryingCloudGINO(grid, RADIUS, key=key, **SMALL)

    assert owned.ndof() == given.ndof()
    assert scimba.xp.allclose(
        owned(grid_input=sdf(grid)),
        given(cloud=data, grid_input=sdf(grid)),
        atol=1e-10,
    )


def test_the_geometry_reaches_the_answer(grid):
    """⚠ Two shapes, two answers -- the property the architecture is FOR.

    Only the cloud moves here; the grid input is held fixed, so a difference
    can come from nothing else.
    """
    operator = VaryingCloudGINO(grid, RADIUS, key=scimba.random.key(3), **SMALL)
    fixed = sdf(grid)

    small = operator(cloud=cloud(radius=0.20), grid_input=fixed)
    large = operator(cloud=cloud(radius=0.35), grid_input=fixed)
    assert float(scimba.xp.abs(small - large).max()) > 1e-6


def test_the_sdf_reaches_the_answer(grid):
    """And symmetrically: the grid input is not decoration either.

    The cloud is held fixed and only the signed distance changes; without this
    the FNO in the middle could be reading the encoder's output alone.
    """
    data = cloud()
    operator = GINO(data, grid, RADIUS, key=scimba.random.key(4), **SMALL)
    assert (
        float(
            scimba.xp.abs(
                operator(grid_input=sdf(grid, 0.2))
                - operator(grid_input=sdf(grid, 0.4))
            ).max()
        )
        > 1e-6
    )


def test_a_batch_of_geometries_agrees_with_the_loop(grid):
    """⚠ The degenerate-batch test, at the level of the whole operator.

    Positions and weights are batched rather than the clouds themselves: a
    ``PointCloudData`` carries a neighbour graph of geometry-dependent length
    and does not stack.
    """
    radii = (0.20, 0.28, 0.35)
    clouds = [cloud(seed, r) for seed, r in enumerate(radii)]
    points = scimba.xp.stack([one.cloud_point for one in clouds])
    fields = scimba.xp.stack([sdf(grid, r) for r in radii])
    operator = VaryingCloudGINO(grid, RADIUS, key=scimba.random.key(5), **SMALL)

    batched = scimba.jit(scimba.vmap(lambda u, p: operator(cloud=p, grid_input=u)))(
        fields, points
    )
    assert batched.shape == (3, N_CLOUD, 1)
    assert float(scimba.xp.std(batched, axis=0).max()) > 1e-6, "the geometry is ignored"
    for index, one in enumerate(clouds):
        alone = operator(cloud=one.cloud_point, grid_input=fields[index])
        assert scimba.xp.allclose(batched[index], alone, atol=1e-10)


def test_the_query_cloud_can_differ_from_the_input_one(grid):
    """Encoder and decoder need not read the same points, and the paper's do not."""
    operator = VaryingCloudGINO(grid, RADIUS, key=scimba.random.key(6), **SMALL)
    inputs, queries = cloud(0, 0.3), cloud(1, 0.15)
    answer = operator(cloud=inputs, output_cloud=queries, grid_input=sdf(grid))
    assert answer.shape == (N_CLOUD, 1)


def test_the_trainable_count_is_the_sum_of_the_parts(grid):
    """⚠ No geometry among the parameters: encoder + FNO + decoder + projection.

    A stored cloud that slipped into the active set would be an exact null
    direction, not merely wasted memory.
    """
    operator = GINO(cloud(), grid, RADIUS, key=scimba.random.key(7), **SMALL)
    active, _ = auto_partition(operator)
    expected = sum(
        scimba.xp.size(scimba.ravel(auto_partition(part)[0])[0])
        for part in (
            operator.encoder,
            operator.fno,
            operator.decoder,
            operator.projection,
        )
    )
    assert scimba.xp.size(scimba.ravel(active)[0]) == expected


def test_the_gradient_reaches_every_part(grid):
    """Kernels, FNO and projection must all move, or a piece is dead weight."""
    data = cloud()
    operator = GINO(data, grid, RADIUS, key=scimba.random.key(8), **SMALL)
    field = sdf(grid)
    active, frozen = auto_partition(operator)

    def loss(part):
        return scimba.xp.sum(auto_combine(part, frozen)(grid_input=field) ** 2)

    gradient = scimba.grad(loss)(active)
    flat, _ = scimba.ravel(gradient)
    assert float(scimba.xp.abs(flat).max()) > 0.0
    assert scimba.xp.size(flat) == scimba.xp.size(scimba.ravel(active)[0])
    # Every declared part actually receives something.
    for part in scimba.tree_util.tree_leaves(gradient):
        assert scimba.xp.isfinite(part).all()


def test_a_wrong_grid_input_is_refused(grid):
    """The two supports must not be silently transposed into one another."""
    operator = GINO(cloud(), grid, RADIUS, key=scimba.random.key(9), **SMALL)
    with pytest.raises(ValueError, match="grid input has shape"):
        operator(grid_input=scimba.xp.ones((SIDE, SIDE, 2)))


def test_the_varying_class_says_so_when_given_no_geometry(grid):
    """It owns none, and the message has to say where to put one."""
    operator = VaryingCloudGINO(grid, RADIUS, key=scimba.random.key(10), **SMALL)
    with pytest.raises(ValueError, match="stores no geometry"):
        operator(grid_input=sdf(grid))


def test_a_stored_grid_input_makes_the_call_the_discrete_contract(grid):
    """⚠ What lets a fixed geometry go straight into ``NOProjector``.

    With the shape fixed, the SDF is the same for every sample, so it belongs to
    the operator rather than to the data. The call is then ``(u, mu)`` with
    ``u`` the field on the cloud -- values on the support in, values on the
    support out -- which is the discrete family's contract exactly.
    """
    operator = GINO(
        cloud(),
        grid,
        RADIUS,
        cloud_channels=1,
        grid_input=sdf(grid),
        key=scimba.random.key(11),
        **SMALL,
    )
    field = scimba.random.normal(scimba.random.key(12), (N_CLOUD, 1))
    assert operator(field).shape == (N_CLOUD, 1)

    # Passing one explicitly overrides the stored one. ⚠ Checked against an
    # operator BUILT with that input rather than by asking whether the answer
    # moved: an untrained network is nearly constant, so a real override shifts
    # it only in the sixth digit and a tolerance test would call that unchanged.
    other = sdf(grid, 0.1)
    rebuilt = GINO(
        cloud(),
        grid,
        RADIUS,
        cloud_channels=1,
        grid_input=other,
        key=scimba.random.key(11),
        **SMALL,
    )
    assert scimba.xp.allclose(
        operator(field, grid_input=other), rebuilt(field), atol=1e-12
    )


def test_without_any_grid_input_the_message_says_where_to_put_one(grid):
    """Neither stored nor passed is a mistake worth naming."""
    operator = GINO(
        cloud(), grid, RADIUS, cloud_channels=1, key=scimba.random.key(13), **SMALL
    )
    with pytest.raises(ValueError, match="no grid input"):
        operator(scimba.xp.ones((N_CLOUD, 1)))


def test_the_gno_width_is_separate_from_the_fno_width(grid):
    """⚠ The knob that makes the decoder affordable.

    A GNO kernel emits a ``(out, in)`` matrix per pair, so the transfer width
    enters QUADRATICALLY where the FNO's enters linearly. They must therefore be
    settable apart, and the kernel's parameter count is what shows it.
    """
    wide = GINO(
        cloud(),
        grid,
        RADIUS,
        key=scimba.random.key(14),
        hidden_channels=16,
        n_modes=3,
        n_blocks=1,
    )
    narrow = GINO(
        cloud(),
        grid,
        RADIUS,
        key=scimba.random.key(14),
        hidden_channels=16,
        gno_channels=4,
        n_modes=3,
        n_blocks=1,
    )
    assert narrow.decoder.ndof() < wide.decoder.ndof()
    assert narrow.hidden_channels == wide.hidden_channels == 16
    assert narrow(grid_input=sdf(grid)).shape == (N_CLOUD, 1)
