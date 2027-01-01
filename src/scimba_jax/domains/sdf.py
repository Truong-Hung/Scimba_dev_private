"""Defines the signed distance function."""

from abc import abstractmethod

import scimba
import scimba_jax
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class SignedDistance(DomainMapping):
    """Describe the signed Distance function, based on [Sukumar2022]_.

    Approximative or exact Signed distance function. See [Sukumar2022]_.
    A Signed Distance Function (SDF) f for a set S must satisfy:
        * f(x) = 0 on the boundary of S
        * f(x) > 0 (resp. < 0) outside (resp. inside) S
        * the derivative with respect to the outward normal of S on the boundary
            of S is +1 (f increases outwards)
        * higher order derivatives with respect to outward normal of S on the boundary
            of S vanish

    Args:
        dim: dimension of the domain
        threshold: margin ``tau >= 0`` of the interior test: a point is inside
            when ``signedDistance(x) < -tau`` (``VolumetricDomain.is_inside``).

    .. [Sukumar2022] N. Sukumar, Ankit Srivastava.
        Exact imposition of boundary conditions with distance functions in
        physics-informed deep neural networks.
        Computer Methods in Applied Mechanics and Engineering,
        Volume 389, 2022, 114333.
    """

    def __init__(self, dim: int, threshold: float = 0.0):
        # super(SignedDistance, self).__init__()
        super(SignedDistance, self).__init__(
            dim, 1, self._sdf_pointwise, None, None, None
        )
        self.dim = dim
        self.threshold = threshold
        self.sdf = self.evaluate
        self.sdf_pointwise = self.evaluate_pointwise

    @abstractmethod
    def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The sdf at a point."""


class PolygonalApproxSignedDistance(SignedDistance):
    """Approx. SDF for 2D Polygon as described in [Sukumar2022]_ eq. (13) .

    Args:
        dim: dimension of the domain
        points: coordinates of the vertices of the polygon
        threshold: margin ``tau >= 0`` of the interior test: a point is inside
            when ``signedDistance(x) < -tau`` (``VolumetricDomain.is_inside``).

    .. [Sukumar2022] N. Sukumar, Ankit Srivastava.
        Exact imposition of boundary conditions with distance functions in
        physics-informed deep neural networks.
        Computer Methods in Applied Mechanics and Engineering,
        Volume 389, 2022, 114333.

    Raises:
        NotImplementedError: the dim is not 2.
    """

    def __init__(
        self,
        dim: int,
        points: list[tuple[float, float]] | NDARRAY_TYPE,
        threshold: float = 0.01,
    ):
        if dim != 2:
            raise NotImplementedError("Only 2D is implemented")

        super().__init__(dim, threshold)
        self.points = (
            points
            if isinstance(points, NDARRAY_TYPE)
            else scimba.xp.array(points, dtype=scimba_jax.get_default_dtype())
        )
        self.rolled = scimba.xp.roll(self.points, -1, 0)

    def _vectorial_product(self, x: NDARRAY_TYPE, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return x[:, 0] * y[:, 1] - y[:, 0] * x[:, 1]

    def _dot_product(self, x: NDARRAY_TYPE, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return x[:, 0] * y[:, 0] + y[:, 1] * x[:, 1]

    def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Returns the approximated signed distance for a polygonal."""
        ri = self.points - x
        rj = self.rolled - x
        di = scimba.xp.linalg.norm(ri, axis=-1)
        dj = scimba.xp.linalg.norm(rj, axis=-1)
        res = (
            (1.0 / di + 1.0 / dj)
            * self._vectorial_product(ri, rj)
            / (self._dot_product(ri, rj) + di * dj)
        )
        return (-self.dim / res.sum(axis=0))[None]


class Segment2DSignedDistance(SignedDistance):
    """Approx. SDF for 2D Segment as described in [Sukumar2022]_ eq. (5) .

    Args:
        pt1: one extremity of the segment.
        pt2: the other extremity of the segment.

    .. [Sukumar2022] N. Sukumar, Ankit Srivastava.
        Exact imposition of boundary conditions with distance functions in
        physics-informed deep neural networks.
        Computer Methods in Applied Mechanics and Engineering,
        Volume 389, 2022, 114333.
    """

    def __init__(self, pt1: NDARRAY_TYPE, pt2: NDARRAY_TYPE):
        super().__init__(2, threshold=0.0)
        self.pt1 = pt1
        self.midpoint = (pt1 + pt2) / 2
        self.pt1_to_pt2 = pt2 - pt1
        self.length = scimba.xp.linalg.vector_norm(self.pt1_to_pt2)

    def _func_f(self, x):
        x = x - self.pt1
        return (x[0] * self.pt1_to_pt2[1] - x[1] * self.pt1_to_pt2[0]) / self.length

    def _func_t(self, x):
        return (
            self.length / 4
            - scimba.xp.sum((x - self.midpoint) ** 2, axis=-1) / self.length
        )

    def _sdf_pointwise(self, x):
        f = self._func_f(x)
        t = self._func_t(x)
        phi_var = scimba.xp.sqrt(f**4 + t**2)
        return scimba.xp.sqrt(f**2 + (phi_var - t) ** 2 / 4)[None]


class Circle2DSignedDistance(SignedDistance):
    """Approx. SDF for 2D Circles as described in [Sukumar2022]_ eq. (7) .

    Args:
        center: the center.
        radius: the radius.

    .. [Sukumar2022] N. Sukumar, Ankit Srivastava.
        Exact imposition of boundary conditions with distance functions in
        physics-informed deep neural networks.
        Computer Methods in Applied Mechanics and Engineering,
        Volume 389, 2022, 114333.
    """

    def __init__(self, center: NDARRAY_TYPE, radius: float):
        super().__init__(2, threshold=0.0)
        self.center = center
        self.radius = radius

    def _sdf_pointwise(self, x):
        return (
            (scimba.xp.sum((x - self.center) ** 2, axis=-1) - self.radius**2)
            / (2 * self.radius)
        )[None]


class ArcCircle2DSignedDistance(SignedDistance):
    """Approx. SDF for 2D arc circles.

    Args:
        center: the center.
        radius: the radius.
        angles: the angles of the arc.
    """

    def __init__(
        self, center: NDARRAY_TYPE, radius: float, angles: tuple[float, float]
    ):
        super().__init__(2, threshold=0.0)
        self.center = center
        self.radius = radius
        self.angles = angles

        self.pt1 = self.center + self.radius * scimba.xp.array(
            [
                scimba.xp.cos(self.angles[0]),
                scimba.xp.sin(self.angles[0]),
            ]
        )

        pt2 = self.center + self.radius * scimba.xp.array(
            [
                scimba.xp.cos(self.angles[1]),
                scimba.xp.sin(self.angles[1]),
            ]
        )

        self.pt1_to_pt2 = pt2 - self.pt1
        self.L = scimba.xp.linalg.vector_norm(self.pt1_to_pt2)

    def _func_f(self, x):
        return (self.radius**2 - scimba.xp.sum((x - self.center) ** 2, axis=-1)) / (
            2 * self.radius
        )

    def _func_t(self, x):
        x = x - self.pt1
        return (x[0] * self.pt1_to_pt2[1] - x[1] * self.pt1_to_pt2[0]) / self.L

    def _sdf_pointwise(self, x):
        f = self._func_f(x)
        t = self._func_t(x)
        phi_var = scimba.xp.sqrt(f**4 + t**2)
        return scimba.xp.sqrt(f**2 + (phi_var - t) ** 2 / 4)[None]


class Square2DSignedDistance(SignedDistance):
    """Approx. SDF for 2D Boxes.

    Args:
        bounds: the bounds of the box.
    """

    def __init__(self, bounds: NDARRAY_TYPE):
        super().__init__(2, threshold=0.0)
        self.bounds = scimba.xp.array(bounds)
        self.mid_pt = scimba.xp.mean(self.bounds, axis=1)
        self.half_len = (self.bounds[:, 1] - self.bounds[:, 0]) / 2

    def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        x = x - self.mid_pt
        dist_dir = scimba.xp.abs(x) - self.half_len
        return (
            scimba.xp.linalg.norm(scimba.xp.clip(dist_dir, min=0), axis=-1)
            + scimba.xp.minimum(scimba.xp.max(dist_dir, axis=-1), 0.0)
        )[None]


class BoxNDSignedDistance(SignedDistance):
    """Approx. SDF for ND Boxes.

    Args:
        bounds: the bounds of the box.

    Raises:
        ValueError: bounds has incorrect shape.
    """

    def __init__(self, bounds: NDARRAY_TYPE):
        if not ((bounds.ndim == 2) and (bounds.shape[1] == 2)):
            raise ValueError("first argument must be a scimba.xp array of shape (d, 2)")
        dim = bounds.shape[0]
        super().__init__(dim, threshold=0)
        self.mid_pt = scimba.xp.mean(bounds, axis=1)
        self.half_len = (bounds[:, 1] - bounds[:, 0]) / 2

    def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        x = x - self.mid_pt
        dist_dir = scimba.xp.abs(x) - self.half_len
        return (
            scimba.xp.linalg.norm(scimba.xp.clip(dist_dir, min=0), axis=-1)
            + scimba.xp.minimum(scimba.xp.max(dist_dir, axis=-1), 0.0)
        )[None]


class Disk2DSignedDistance(SignedDistance):
    """Approx. SDF for 2D Disks.

    Args:
        center: the center.
        radius: the radius.
    """

    def __init__(self, center: NDARRAY_TYPE, radius: float):
        super().__init__(2, threshold=0.0)
        self.center = center
        self.radius = radius

    def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return (scimba.xp.linalg.norm(x - self.center, axis=0) - self.radius)[None]


class DiskNDSignedDistance(SignedDistance):
    """Approx. SDF for ND Disks.

    Args:
        center: the center, shape (d,).
        radius: the radius.

    Raises:
        ValueError: when center is not of shape (d,)
    """

    def __init__(self, center: NDARRAY_TYPE, radius: float):
        if not (center.ndim == 1):
            raise ValueError("first argument must be a scimba.xp array of shape (d,)")
        dim = center.shape[0]
        super().__init__(dim, threshold=0.0)
        self.center = center
        self.radius = radius

    def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return (scimba.xp.linalg.norm(x - self.center, axis=0) - self.radius)[None]


class CircleNDSignedDistance(SignedDistance):
    """Approx. SDF for 2D Circles as described in [Sukumar2022]_ eq. (7) .

    Args:
        center: the center.
        radius: the radius.

    Raises:
        ValueError: when center is not of shape (d,)

    .. [Sukumar2022] N. Sukumar, Ankit Srivastava.
        Exact imposition of boundary conditions with distance functions in
        physics-informed deep neural networks.
        Computer Methods in Applied Mechanics and Engineering,
        Volume 389, 2022, 114333.
    """

    def __init__(self, center: NDARRAY_TYPE, radius: float):
        if not (center.ndim == 1):
            raise ValueError("first argument must be a scimba.xp array of shape (d,)")
        dim = center.shape[0]
        super().__init__(dim, threshold=0.0)
        self.center = center
        self.radius = radius

    def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return (
            (scimba.xp.sum((x - self.center) ** 2, axis=-1) - self.radius**2)
            / (2 * self.radius)
        )[None]
