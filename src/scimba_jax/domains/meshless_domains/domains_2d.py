"""2D ScimBa domains."""

from typing import Sequence

import scimba
import scimba_jax
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.base import (
    DEFAULT_LABEL_STR_SURFACIC,
    DEFAULT_LABEL_STR_VOLUMETRIC,
    SurfacicDomain,
    VolumetricDomain,
)
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.sdf import (
    ArcCircle2DSignedDistance,
    Circle2DSignedDistance,
    Disk2DSignedDistance,
    PolygonalApproxSignedDistance,
    Segment2DSignedDistance,
    SignedDistance,
    Square2DSignedDistance,
)


################## Basic Surfacic domains in 2D ##################
class Segment2D(SurfacicDomain):
    """A 2D line segment domain.

    Args:
        pt1: First endpoint of the segment as a 2D array or sequence.
        pt2: Second endpoint of the segment as a 2D array or sequence.
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_SURFACIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If pt1 or pt2 do not have shape (2,).
    """

    def __init__(
        self,
        pt1: scimba.xp.ndarray | Sequence[float],
        pt2: scimba.xp.ndarray | Sequence[float],
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        # Copies, also of arrays: rows of one array are views of one tensor on
        # torch, which its loop operators refuse to capture together.
        if not isinstance(pt1, scimba.xp.ndarray):
            pt1 = scimba.xp.array(pt1, dtype=scimba_jax.get_default_dtype())
        else:
            pt1 = scimba.xp.array(pt1)
        if not isinstance(pt2, scimba.xp.ndarray):
            pt2 = scimba.xp.array(pt2, dtype=scimba_jax.get_default_dtype())
        else:
            pt2 = scimba.xp.array(pt2)

        if not (pt1.shape == (2,) and pt2.shape == (2,)):
            raise ValueError("pt1 and pt2 must be tensors of shape (2,)")

        super(Segment2D, self).__init__(
            domain_type="Segment2D",
            parametric_domain=Segment1D(low_high=(0.0, 1.0)),
            surface=DomainMapping.segment(pt1, pt2),
            label_str=label_str,
            label_idx=label_idx,
        )
        self.pt1 = pt1
        self.pt2 = pt2

    def get_sdf(self) -> SignedDistance:
        """Return the signed distance function for the segment.

        Returns:
            Segment2DSignedDistance instance for this segment.
        """
        return Segment2DSignedDistance(self.pt1, self.pt2)


class Circle2D(SurfacicDomain):
    """A 2D circle domain.

    Args:
        center: Center of the circle as a 2D array or sequence.
        radius: Radius of the circle.
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_SURFACIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If center does not have shape (2,).
    """

    def __init__(
        self,
        center: scimba.xp.ndarray | Sequence[float],
        radius: float,
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        if not isinstance(center, scimba.xp.ndarray):
            center = scimba.xp.array(center, dtype=scimba_jax.get_default_dtype())
        if not center.shape == (2,):
            raise ValueError("center must be a tensor of shape (2,)")

        super(Circle2D, self).__init__(
            domain_type="Circle2D",
            parametric_domain=Segment1D(low_high=(0.0, 2 * scimba.xp.pi)),
            surface=DomainMapping.circle(center, radius),
            label_str=label_str,
            label_idx=label_idx,
        )
        self.center = center
        self.radius = radius

    def get_sdf(self) -> SignedDistance:
        """Return the signed distance function for the circle.

        Returns:
            Circle2DSignedDistance instance for this circle.
        """
        return Circle2DSignedDistance(self.center, self.radius)


class ArcCircle2D(SurfacicDomain):
    """A 2D circular arc domain.

    Args:
        center: Center of the circle as a 2D array or sequence.
        radius: Radius of the circle.
        angles: Tuple of (start_angle, end_angle) for the arc.
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_SURFACIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If center does not have shape (2,).
    """

    def __init__(
        self,
        center: scimba.xp.ndarray | Sequence[float],
        radius: float,
        angles: tuple[float, float],
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        if not isinstance(center, scimba.xp.ndarray):
            center = scimba.xp.array(center, dtype=scimba_jax.get_default_dtype())
        if not center.shape == (2,):
            raise ValueError("center must be a tensor of shape (2,)")

        super(ArcCircle2D, self).__init__(
            domain_type="ArcCircle2D",
            parametric_domain=Segment1D(low_high=angles),
            surface=DomainMapping.circle(center, radius),
            label_str=label_str,
            label_idx=label_idx,
        )
        self.center = center
        self.radius = radius
        self.angles = angles

    def get_sdf(self) -> SignedDistance:
        """Return the signed distance function for the arc.

        Returns:
            ArcCircle2DSignedDistance instance for this arc.
        """
        return ArcCircle2DSignedDistance(self.center, self.radius, self.angles)


################## Basic Volumetric domains in 2D ##################
class Square2D(VolumetricDomain):
    """A 2D square/rectangular domain.

    Args:
        bounds: List of (min, max) pairs for each dimension or array of shape (2, 2).
        is_main_domain: Whether this is the main domain (default: False).
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_VOLUMETRIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If bounds do not have shape (2, 2).
    """

    def __init__(
        self,
        bounds: list[tuple[float, float]] | scimba.xp.ndarray,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        t_bounds = (
            bounds
            if isinstance(bounds, scimba.xp.ndarray)
            else scimba.xp.array(bounds, dtype=scimba_jax.get_default_dtype())
        )
        if not (t_bounds.shape == (2, 2)):
            raise ValueError("bounds must be a tensor of shape (2, 2)")

        super(Square2D, self).__init__(
            domain_type="Square2D",
            dim=2,
            sdf=Square2DSignedDistance(t_bounds),
            bounds=t_bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Return the list of boundary elements.

        Returns:
            List of four Segment2D instances representing the edges
            (south, east, north, west) of the square.
        """
        vertices = scimba.xp.array(
            [
                [self.bounds[0, 0], self.bounds[1, 0]],
                [self.bounds[0, 1], self.bounds[1, 0]],
                [self.bounds[0, 1], self.bounds[1, 1]],
                [self.bounds[0, 0], self.bounds[1, 1]],
            ],
            dtype=scimba_jax.get_default_dtype(),
        )
        label_bc = "bc"
        if not self.is_main_domain:
            label_bc += " " + self.get_label()
        res: list[SurfacicDomain] = [
            Segment2D(vertices[0], vertices[1], label_str=label_bc + " south"),
            Segment2D(vertices[1], vertices[2], label_str=label_bc + " east"),
            Segment2D(vertices[2], vertices[3], label_str=label_bc + " north"),
            Segment2D(vertices[3], vertices[0], label_str=label_bc + " west"),
        ]
        if self.is_mapped:
            for r in res:
                r._set_mapping(self.mapping)
        return res


class Polygon2D(VolumetricDomain):
    """A 2D polygonal domain.

    Args:
        vertices: List of vertices as (x, y) tuples or array of shape (n, 2) with n>=3.
        treshold: Tolerance for polygonal approximation (default: 0.01).
        is_main_domain: Whether this is the main domain (default: False).
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_VOLUMETRIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If vertices do not have shape (n, 2) with n>=3.
    """

    def __init__(
        self,
        vertices: list[tuple[float, float]] | scimba.xp.ndarray,
        treshold: float = 0.01,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        if not isinstance(vertices, scimba.xp.ndarray):
            tensor_vertices = scimba.xp.array(
                vertices, dtype=scimba_jax.get_default_dtype()
            )
        else:
            tensor_vertices = vertices

        if not (
            (tensor_vertices.ndim == 2)
            and (tensor_vertices.shape[0] >= 3)
            and (tensor_vertices.shape[1] == 2)
        ):
            raise ValueError(
                "first argument must be a list of at least 3 bidimensional points "
                + "(shape (n, 2) with n>=3 )"
            )

        minx = scimba.xp.min(tensor_vertices[:, 0]).item()
        miny = scimba.xp.min(tensor_vertices[:, 1]).item()
        maxx = scimba.xp.max(tensor_vertices[:, 0]).item()
        maxy = scimba.xp.max(tensor_vertices[:, 1]).item()

        super(Polygon2D, self).__init__(
            domain_type="Polygon2D",
            dim=2,
            sdf=PolygonalApproxSignedDistance(2, vertices, threshold=treshold),
            bounds=[(minx, maxx), (miny, maxy)],
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )
        self.vertices = tensor_vertices

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Return the list of boundary elements.

        Returns:
            List of Segment2D instances representing the edges of the polygon.
        """
        label_bc = "bc"
        if not self.is_main_domain:
            label_bc += " " + self.get_label()
        res: list[SurfacicDomain] = []
        for v1, v2 in zip(
            self.vertices, scimba.xp.roll(self.vertices, shift=-1, axis=0)
        ):
            res.append(
                Segment2D(v1, v2, label_str=label_bc + " edge", label_idx=len(res) + 1)
            )

        if self.is_mapped:
            for r in res:
                r._set_mapping(self.mapping)

        return res


class Disk2D(VolumetricDomain):
    """A 2D disk domain.

    Args:
        center: Center of the disk as a 2D array or sequence.
        radius: Radius of the disk.
        is_main_domain: Whether this is the main domain (default: False).
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_VOLUMETRIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If center does not have shape (2,).
    """

    def __init__(
        self,
        center: scimba.xp.ndarray | Sequence[float],
        radius: float,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        if not isinstance(center, scimba.xp.ndarray):
            center = scimba.xp.array(center, dtype=scimba_jax.get_default_dtype())
        if not (center.shape == (2,)):
            raise ValueError("center must be a tensor of shape (2,)")

        super(Disk2D, self).__init__(
            domain_type="Disk2D",
            dim=2,
            sdf=Disk2DSignedDistance(center, radius),
            bounds=[
                (center[0].item() - radius, center[0].item() + radius),
                (center[1].item() - radius, center[1].item() + radius),
            ],
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )
        self.center = center
        self.radius = radius

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Return the list of boundary elements.

        Returns:
            List containing one Circle2D instance representing the boundary
            of the disk.
        """
        label_bc = "bc"
        if not self.is_main_domain:
            label_bc += " " + self.get_label()
        res = Circle2D(self.center, self.radius, label_str=label_bc + " circle")
        if self.is_mapped:
            res._set_mapping(self.mapping)
        return [res]
