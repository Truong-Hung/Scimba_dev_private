import pytest

import scimba
import scimba_jax
from scimba_jax.domains.sdf import (
    ArcCircle2DSignedDistance,
    BoxNDSignedDistance,
    CircleNDSignedDistance,
    DiskNDSignedDistance,
    PolygonalApproxSignedDistance,
    SignedDistance,
)


@pytest.fixture(autouse=True)
def restore_default_dtype():
    """Undo the process-wide precision change ``set_default_dtype`` makes.

    ``scimba_jax.set_default_dtype`` flips ``jax_enable_x64`` for the whole
    process. Without this teardown the setting leaks into every later test of
    the same xdist worker, which then silently runs in a precision its own
    parametrization never asked for: the arrays of ``test_disk_nd_sdf[float64-3]``
    came out ``float32``, and *which* test failed changed from run to run with
    pytest's distribution of tests across workers.
    """
    previous = scimba_jax.SCIMBA_JAX_DEFAULT_DTYPE
    yield
    scimba_jax.set_default_dtype(previous)


def boundary_tol(dtype):
    """Tolerance for sdf values evaluated exactly on the boundary.

    There the sdf is zero, so what is measured is the rounding of
    ``|x - c| - R``, whose magnitude scales with the type's epsilon and with
    the size of the coordinates (~5 in these tests). That is ~1e-7 in float32
    and ~1e-16 in float64, so the fixed ``1e-10`` this file used could only
    ever hold in float64 -- and did so by the sign of the rounding alone.
    """
    return 100.0 * float(scimba.xp.finfo(dtype).eps)


def test_PolygonalApproxSignedDistance(dtype=scimba.xp.float32):
    scimba_jax.set_default_dtype(dtype)

    points3D = [
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0],
        [0.0, -1.0, 1.0],
    ]
    with pytest.raises(NotImplementedError):
        sdf = PolygonalApproxSignedDistance(dim=3, points=points3D, threshold=0.01)

    points = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
    ]  # Un carré centré à l'origine
    sdf = PolygonalApproxSignedDistance(dim=2, points=points, threshold=0.01)

    assert sdf.dim == 2
    assert sdf.threshold == 0.01
    assert sdf.points.shape == (4, 2)
    assert scimba.xp.allclose(sdf.points, scimba.xp.array(points, dtype=dtype))

    x_inside = scimba.xp.array(
        [[0.1, 0.1], [-0.1, -0.1]], dtype=dtype
    )  # Points proches de l'origine (intérieur)
    x_outside = scimba.xp.array(
        [[1.5, 0], [0, -1.5]], dtype=dtype
    )  # Points à l'extérieur

    sdf_inside = sdf.sdf(x_inside)
    sdf_outside = sdf.sdf(x_outside)

    assert (sdf_inside < 0).all()  # Distances négatives à l'intérieur
    assert (sdf_outside > 0).all()  # Distances positives à l'extérieur

    assert sdf.evaluate_pointwise(x_inside[0]) < 0
    assert sdf.evaluate_pointwise(x_outside[0]) > 0

    target_shape = (x_inside.shape[0], 1, x_inside.shape[1])
    assert (sdf.evaluate_jacobian(x_inside)).shape == target_shape
    assert (sdf.evaluate_jacobian_pointwise(x_inside[0])).shape == (
        1,
        x_inside.shape[1],
    )

    # with pytest.raises(ValueError):
    #     sdf.evaluate_det_jacobian(x_inside)
    #     sdf.evaluate_det_jacobian_pointwise(x_inside[0])


class Segment1DSDF(SignedDistance):
    def __init__(self, bounds):
        super(Segment1DSDF, self).__init__(dim=1, threshold=0.0)
        self.mid_pt = (bounds[0] + bounds[1]) / 2
        self.half_len = (bounds[1] - bounds[0]) / 2

    def _sdf_pointwise(self, x):
        return scimba.xp.abs(x - self.mid_pt) - self.half_len

    # det_jac = sdf.evaluate_det_jacobian(points_inside)
    # assert (jac.squeeze() == det_jac).all()


def check_sdf(
    sdf, points_inside, points_outside, points_boundary, normal_boundary, tol=None
):
    # The tolerance must follow the precision actually in use: see boundary_tol.
    if tol is None:
        tol = boundary_tol(points_inside.dtype)
    f_inside = sdf(points_inside)
    f_outside = sdf(points_outside)
    f_boundary = sdf(points_boundary)
    assert f_inside.shape == (points_inside.shape[0], 1)
    assert f_outside.shape == (points_outside.shape[0], 1)
    assert f_boundary.shape == (points_boundary.shape[0], 1)

    assert scimba.xp.all(f_inside < tol)
    assert scimba.xp.all(f_outside > tol)
    assert scimba.xp.all(scimba.xp.abs(f_boundary) < tol)

    df_inside = sdf.evaluate_jacobian(points_inside)
    df_boundary = sdf.evaluate_jacobian(points_boundary)
    assert df_inside.shape == (points_inside.shape[0], 1, points_inside.shape[1])
    assert df_boundary.shape == (points_boundary.shape[0], 1, points_boundary.shape[1])

    # print(df_boundary)
    test_der_bound = scimba.xp.einsum("bij,bj->b", df_boundary, normal_boundary)
    assert scimba.xp.allclose(test_der_bound, 1.0)


def test_box_nd_sdf_error():
    dim = 2
    bounds = [(0.0, 1.0, 2.0)] * dim
    with pytest.raises(ValueError):
        BoxNDSignedDistance(scimba.xp.array(bounds))

    bounds = [[(0.0, 1.0)]] * dim
    with pytest.raises(ValueError):
        BoxNDSignedDistance(scimba.xp.array(bounds))


def test_disk_nd_sdf_error():
    center = scimba.xp.array([(0.0, 1.0, 2.0)])
    with pytest.raises(ValueError):
        DiskNDSignedDistance(center, 0.5)


def test_circle_nd_sdf_error():
    center = scimba.xp.array([(0.0, 1.0, 2.0)])
    with pytest.raises(ValueError):
        CircleNDSignedDistance(center, 0.5)


@pytest.mark.parametrize("dim, dtype", [(3, scimba.xp.float64), (2, scimba.xp.float32)])
def test_circle_nd_sdf(dim, dtype):
    # ⚠ `dtype` was a DEAD parameter: nothing in the body read it, so
    # `[float32-2]` and `[float64-2]` ran exactly the same computation. It is
    # now carried by the draws and by the centre.
    center = scimba.xp.ones((dim,), dtype=dtype)
    radius = 0.5

    sdf = CircleNDSignedDistance(center, radius)

    N_COLLOC = 10
    key = scimba.random.key(0)
    keyx, keyr, keys = scimba.random.split(key, 3)
    x = scimba.random.uniform(
        keyx, shape=(N_COLLOC, dim), minval=0.5, maxval=1.5, dtype=dtype
    )
    # ⚠ `r` (< 1) is what makes the INSIDE points inside, and it had been left
    # commented out: `points_inside` was `center + points * radius`, so exactly
    # ON the circle, where the sdf is zero. The assertion `f_inside < 1e-10` then
    # held only by the sign of the rounding. In float32 the sdf of a boundary
    # point is ±1e-7 -- the type's epsilon, not an error -- and on GPU the
    # rounding falls on the positive side: four failures (dim 2 and 3, both
    # dtypes) for a test that no longer measured anything. With `r` the points
    # are squarely inside (f <= -0.005) and the assertion is again a test of the
    # sdf's sign, insensitive to dtype and backend.
    r = scimba.random.uniform(
        keyr, shape=(N_COLLOC, 1), minval=0.0, maxval=0.99, dtype=dtype
    )
    s = scimba.random.uniform(
        keys, shape=(N_COLLOC, 1), minval=1.01, maxval=2.0, dtype=dtype
    )

    points = x / scimba.xp.linalg.norm(x, axis=-1)[:, None]
    points_inside = center + points * r * radius
    points_outside = center + points * s * radius
    points_boundary = scimba.xp.zeros((0, dim), dtype=dtype)
    normal_boundary = scimba.xp.zeros((0, dim), dtype=dtype)

    assert points_inside.shape == (N_COLLOC, dim)
    assert points_outside.shape == (N_COLLOC, dim)
    assert points_boundary.shape == (0, dim)

    check_sdf(sdf, points_inside, points_outside, points_boundary, normal_boundary)


def test_arc_circle_2d_sdf_vanishes_on_arc_any_radius(radius=2.0):
    """The arc sdf vanishes on the arc for any radius.

    Regression: the circle function was written ``R^2 - |x-c|^2 / (2R)``
    instead of ``(R^2 - |x-c|^2) / (2R)``, which only vanishes on the arc for
    ``R = 1/2`` (the radius of the test above); for ``R = 2`` it gave 5.31.
    """
    dtype = scimba.xp.float64
    scimba_jax.set_default_dtype(dtype)
    center = scimba.xp.array((3.0, 2.0), dtype=dtype)
    angles = (0.0, scimba.xp.pi / 3.0)
    sdf = ArcCircle2DSignedDistance(center, radius, angles)
    t = scimba.xp.linspace(0.05, scimba.xp.pi / 3.0 - 0.05, 7, dtype=dtype)[:, None]
    on_arc = center + radius * scimba.xp.concatenate(
        [scimba.xp.cos(t), scimba.xp.sin(t)], axis=-1
    )
    assert scimba.xp.max(scimba.xp.abs(sdf.sdf(on_arc))) < 1e-10
    off_arc = center + 1.1 * radius * scimba.xp.concatenate(
        [scimba.xp.cos(t), scimba.xp.sin(t)], axis=-1
    )
    assert scimba.xp.min(sdf.sdf(off_arc)) > 1e-3
