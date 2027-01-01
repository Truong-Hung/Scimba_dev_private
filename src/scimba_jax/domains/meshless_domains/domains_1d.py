"""1D ScimBa domains."""

from __future__ import annotations

import scimba
import scimba_jax
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.base import (
    DEFAULT_LABEL_STR_SURFACIC,
    DEFAULT_LABEL_STR_VOLUMETRIC,
    SurfacicDomain,
    VolumetricDomain,
)
from scimba_jax.domains.sdf import SignedDistance

NDARRAY_TYPE = scimba.xp.ndarray


class Segment1D(VolumetricDomain):
    """A 1D segment domain.

    Args:
        low_high: Tuple of (low, high) bounds for the segment.
        is_main_domain: Whether this is the main domain (default: False).
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_VOLUMETRIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If bounds do not have shape (1, 2).
    """

    def __init__(
        self,
        low_high: tuple[float, float],
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        bounds = (
            low_high
            if isinstance(low_high, NDARRAY_TYPE)
            else scimba.xp.array([low_high], dtype=scimba_jax.get_default_dtype())
        )
        if not (bounds.shape == (1, 2)):
            raise ValueError("bounds must be a tensor of shape (1, 2)")

        class SegmentSDF(SignedDistance):
            def __init__(self, bounds):
                super(SegmentSDF, self).__init__(dim=1, threshold=0.0)
                self.mid_pt = (bounds[0] + bounds[1]) / 2
                self.half_len = (bounds[1] - bounds[0]) / 2

            def _sdf_pointwise(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
                return scimba.xp.abs(x - self.mid_pt) - self.half_len

        super(Segment1D, self).__init__(
            domain_type="Segment1D",
            dim=1,
            sdf=SegmentSDF(bounds[0]),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Return the list of boundary elements.

        Returns:
            List of boundary domains (Point1D instances) for the segment.

        Note:
            Needs concrete ``bounds``: call it once outside any trace
            (``_get_all_bc_domains`` caches the result).
        """
        label_bc = "bc"
        if not self.is_main_domain:
            label_bc += " " + self.get_label()
        res: list[SurfacicDomain] = [
            Point1D(self.bounds[0, 0].item(), True, label_str=label_bc + " left"),
            Point1D(self.bounds[0, 1].item(), False, label_str=label_bc + " right"),
        ]
        if self.is_mapped:
            for r in res:
                r._set_mapping(self.mapping)
        return res


class Point1D(SurfacicDomain):
    """A 1D point domain representing a boundary point.

    Args:
        value: The coordinate value of the point.
        low_value: If True, the point is at the lower end;
            if False, at the higher end.
        tol: Tolerance for point definition (default: 1e-6).
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_SURFACIC).
        label_idx: The label index for the domain (default: 0).
    """

    def __init__(
        self,
        value: float,
        low_value: bool,
        tol: float = 1e-6,
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        if low_value:
            surface = DomainMapping.minus_identity(1)
            parametric_domain = Segment1D((-value - tol, -value + tol))
        else:
            surface = DomainMapping.identity(1)
            parametric_domain = Segment1D((value - tol, value + tol))

        self.tol = tol
        surface.from_dim = 0
        parametric_domain.dim = 0

        super(Point1D, self).__init__(
            "Point1D",
            parametric_domain=parametric_domain,
            surface=surface,
            label_str=label_str,
            label_idx=label_idx,
        )


if __name__ == "__main__":  # pragma: no cover
    domain = Segment1D(low_high=(1.0, 2.0), is_main_domain=False)
    res1 = domain.is_inside(scimba.xp.array(1.5))
    res2 = domain.is_outside(scimba.xp.array(1.5))
    assert res1[0]
    assert not res2[0]
