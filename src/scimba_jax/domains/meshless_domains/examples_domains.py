"""Example 2D domains defined by level-sets, centred at the origin unless noted.

Flower, heart, squircle, rosette, Batman, star, annulus, ellipse and fish.
"""

from __future__ import annotations

import math
from typing import Callable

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
from scimba_jax.domains.meshless_domains.domains_2d import Circle2D
from scimba_jax.domains.sdf import SignedDistance

_TWO_PI = 2.0 * math.pi

# ── Generic helpers ────────────────────────────────────────────────────────────


class LevelSet2DSignedDistance(SignedDistance):
    """Approximate SDF for a 2-D domain defined by a level-set phi(x) < 0.

    ``phi`` is used as-is (not necessarily a true signed distance, but
    sufficient for interior sampling and boundary detection).

    Args:
        phi: pointwise scalar callable ``phi(x) -> scalar`` on arrays
            where x has shape ``(2,)``.
    """

    def __init__(self, phi: Callable[[scimba.xp.ndarray], scimba.xp.ndarray]):
        super().__init__(dim=2)
        self._phi = phi

    def _sdf_pointwise(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.asarray(self._phi(x)).reshape(1)


class PolarCurve2D(SurfacicDomain):
    """Boundary in polar coordinates: r = r_func(θ),  θ ∈ [0, 2π].

    Args:
        r_func: callable ``theta -> r`` on arrays (shape-preserving).
        center: 2-D centre of the polar frame.
        label_str: boundary label.
    """

    def __init__(
        self,
        r_func: Callable[[scimba.xp.ndarray], scimba.xp.ndarray],
        center: scimba.xp.ndarray | list[float] | None = None,
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        if center is None:
            c = scimba.xp.zeros(2, dtype=scimba_jax.get_default_dtype())
        else:
            c = scimba.xp.asarray(center, dtype=scimba_jax.get_default_dtype())

        def _map(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
            r = r_func(theta)
            return c + scimba.xp.concatenate(
                [r * scimba.xp.cos(theta), r * scimba.xp.sin(theta)], axis=-1
            )

        super().__init__(
            domain_type="PolarCurve2D",
            parametric_domain=Segment1D(low_high=(0.0, _TWO_PI)),
            surface=DomainMapping(1, 2, _map),
            label_str=label_str,
            label_idx=label_idx,
        )


# ── Level-set domains ──────────────────────────────────────────────────────────


class Flower2D(VolumetricDomain):
    """Domain bounded by the polar curve r = R + a·cos(n·θ).

    Args:
        R: mean radius.
        a: modulation amplitude (requires |a| < R for a star-shaped domain).
        n: number of petals.
        center: ``[x0, y0]`` centre (default: origin).
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        R: float = 1.0,  # noqa N803
        a: float = 0.3,
        n: int = 5,
        center: list[float] | None = None,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
        self._R, self._a, self._n = R, a, n
        self._cx, self._cy = cx, cy
        radius = R + abs(a)

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            r = scimba.xp.sqrt((x[0] - cx) ** 2 + (x[1] - cy) ** 2)
            theta = scimba.xp.arctan2(x[1] - cy, x[0] - cx)
            return r - (R + a * scimba.xp.cos(n * theta))

        bounds = scimba.xp.array(
            [[cx - radius, cx + radius], [cy - radius, cy + radius]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Flower2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Polar boundary r = R + a·cos(n·θ)."""
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        R, a, n = self._R, self._a, self._n
        c = scimba.xp.array([self._cx, self._cy], dtype=scimba_jax.get_default_dtype())

        def r_func(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return scimba.xp.full_like(theta, R) + a * scimba.xp.cos(n * theta)

        return [PolarCurve2D(r_func, center=c, label_str=label_bc)]


class Heart2D(VolumetricDomain):
    """Heart-shaped domain defined by  x² + (y − |x|^p)² < 1.

    The boundary ``x² + (y − |x|^p)² = 1`` admits the **exact** parametrisation
    ``t ↦ R·(sin t,  |sin t|^p + cos t)``, since ``sin²t + (cos t)² = 1``.

    The singularity at x = 0 decreases as p increases:

    * ``p = 0.5``: cusp (vertical tangent, sharp).
    * ``p = 1``: corner (continuous tangent, default, less singular).
    * ``p = 2``: fully smooth, no singularity.

    Args:
        R: scale factor (default 1).
        p: exponent controlling smoothness (default 1).
    """

    def __init__(
        self,
        R: float = 1.0,  # noqa N803
        p: float = 1.0,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        self._R = R
        self._p = p

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            xn, yn = x[0] / R, x[1] / R
            return xn**2 + (yn - scimba.xp.abs(xn) ** p) ** 2 - 1.0

        # y_min = -R  (bottom of heart at t=π)
        # y_max = R·√2 ≈ 1.41·R  (top bumps at t=π/4, worst case for p=1)
        import math as _math

        _ymax = R * (_math.sqrt(2) ** max(p, 1.0) + 1.0) * 1.05  # margin
        bounds = scimba.xp.array(
            [[-R * 1.05, R * 1.05], [-R * 1.05, _ymax]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Heart2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Exact boundary: t ↦ R·(−sin t,  |sin t|^p + cos t).

        Counter-clockwise (from the top towards −x), so that the normal of
        ``compute_normals`` points out of the heart.
        """
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        R, p = self._R, self._p

        def _map(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
            x = -R * scimba.xp.sin(theta)
            y = R * (scimba.xp.abs(scimba.xp.sin(theta)) ** p + scimba.xp.cos(theta))
            return scimba.xp.concatenate([x, y], axis=-1)

        class _HeartBoundary(SurfacicDomain):
            def __init__(self, lbl: str):
                super().__init__(
                    domain_type="HeartBoundary2D",
                    parametric_domain=Segment1D(low_high=(0.0, _TWO_PI)),
                    surface=DomainMapping(1, 2, _map),
                    label_str=lbl,
                )

        return [_HeartBoundary(label_bc)]


class Squircle2D(VolumetricDomain):
    """Squircle: |x/a|^p + |y/b|^p < 1.

    p=2 → ellipse, p→∞ → rectangle.

    Args:
        a: half-width.
        b: half-height.
        p: exponent (default 4 gives a visually rounded square).
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        a: float = 1.0,
        b: float = 1.0,
        p: float = 4.0,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        self._a, self._b, self._p = a, b, p

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return scimba.xp.abs(x[0] / a) ** p + scimba.xp.abs(x[1] / b) ** p - 1.0

        bounds = scimba.xp.array(
            [[-a, a], [-b, b]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Squircle2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Boundary: x=a·sign(cos t)|cos t|^(2/p), y=b·sign(sin t)|sin t|^(2/p)."""
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        a, b, p = self._a, self._b, self._p
        exp = 2.0 / p

        def _map(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
            c, s = scimba.xp.cos(theta), scimba.xp.sin(theta)
            x = scimba.xp.sign(c) * scimba.xp.abs(c) ** exp * a
            y = scimba.xp.sign(s) * scimba.xp.abs(s) ** exp * b
            return scimba.xp.concatenate([x, y], axis=-1)

        class _SquircleBoundary(SurfacicDomain):
            def __init__(self, lbl: str):
                super().__init__(
                    domain_type="SquircleBoundary2D",
                    parametric_domain=Segment1D(low_high=(0.0, _TWO_PI)),
                    surface=DomainMapping(1, 2, _map),
                    label_str=lbl,
                )

        return [_SquircleBoundary(label_bc)]


class Ellipse2D(VolumetricDomain):
    """Ellipse (a stretched, off-centre circle):  ((x-x0)/a)² + ((y-y0)/b)² < 1.

    Unlike :class:`Squircle2D` (which is fixed at the origin), this domain
    accepts an arbitrary ``center``, which is convenient to place it as a
    hole inside another domain (see e.g. :class:`Fish2D`).

    Args:
        a: semi-axis along x.
        b: semi-axis along y.
        center: ``[x0, y0]`` centre (default: origin).
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        a: float = 1.0,
        b: float = 0.5,
        center: list[float] | None = None,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
        self._a, self._b = a, b
        self._cx, self._cy = cx, cy

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return ((x[0] - cx) / a) ** 2 + ((x[1] - cy) / b) ** 2 - 1.0

        bounds = scimba.xp.array(
            [[cx - a, cx + a], [cy - b, cy + b]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Ellipse2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Elliptical boundary r(θ) = 1 / √(cos²θ/a² + sin²θ/b²)."""
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        a, b = self._a, self._b
        c = scimba.xp.array([self._cx, self._cy], dtype=scimba_jax.get_default_dtype())

        def r_func(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return 1.0 / scimba.xp.sqrt(
                (scimba.xp.cos(theta) / a) ** 2 + (scimba.xp.sin(theta) / b) ** 2
            )

        return [PolarCurve2D(r_func, center=c, label_str=label_bc)]


class Rosette2D(VolumetricDomain):
    r"""Domain bounded by a rose-like polar curve.

    Two formulas are available via the ``smooth`` flag:

    * ``smooth=False`` (default): ``r = R·|cos(n·θ)|``; n even gives n petals,
      n odd 2n separate petals, with corners at the zeros of cos.
    * ``smooth=True``: ``r = R·cos²(n·θ)``, a single region with 2n bumps and
      a :math:`C^\\infty` boundary.

    Args:
        R: maximum radius.
        n: rose-curve integer parameter.
        smooth: if ``True`` use ``cos²`` formula, else ``|cos|`` (default False).
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        R: float = 1.0,  # noqa N803
        n: int = 3,
        smooth: bool = False,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        self._R, self._n, self._smooth = R, n, smooth

        if smooth:

            def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
                r = scimba.xp.sqrt(x[0] ** 2 + x[1] ** 2)
                theta = scimba.xp.arctan2(x[1], x[0])
                return r - R * scimba.xp.cos(n * theta) ** 2
        else:

            def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
                r = scimba.xp.sqrt(x[0] ** 2 + x[1] ** 2)
                theta = scimba.xp.arctan2(x[1], x[0])
                return r - R * scimba.xp.abs(scimba.xp.cos(n * theta))

        bounds = scimba.xp.array(
            [[-R, R], [-R, R]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Rosette2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Polar boundary r = R·cos²(n·θ) or R·|cos(n·θ)| depending on smooth."""
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        R, n, smooth = self._R, self._n, self._smooth

        if smooth:

            def r_func(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
                return R * scimba.xp.cos(n * theta) ** 2
        else:

            def r_func(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
                return R * scimba.xp.abs(scimba.xp.cos(n * theta))

        return [PolarCurve2D(r_func, label_str=label_bc)]


class Star2D(VolumetricDomain):
    """Domain bounded by r = R + a·cos²(n·θ)  (pointed star with n tips).

    Args:
        R: inner radius (valley between tips).
        a: tip amplitude.
        n: number of tips.
        center: ``[x0, y0]`` centre (default: origin).
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        R: float = 1.0,  # noqa N803
        a: float = 0.5,
        n: int = 5,
        center: list[float] | None = None,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
        self._R, self._a, self._n = R, a, n
        self._cx, self._cy = cx, cy
        radius = R + abs(a)

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            r = scimba.xp.sqrt((x[0] - cx) ** 2 + (x[1] - cy) ** 2)
            theta = scimba.xp.arctan2(x[1] - cy, x[0] - cx)
            return r - (R + a * scimba.xp.cos(n * theta) ** 2)

        bounds = scimba.xp.array(
            [[cx - radius, cx + radius], [cy - radius, cy + radius]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Star2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Polar boundary r = R + a·cos²(n·θ)."""
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        R, a, n = self._R, self._a, self._n
        c = scimba.xp.array([self._cx, self._cy], dtype=scimba_jax.get_default_dtype())

        def r_func(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return scimba.xp.full_like(theta, R) + a * scimba.xp.cos(n * theta) ** 2

        return [PolarCurve2D(r_func, center=c, label_str=label_bc)]


class Annulus2D(VolumetricDomain):
    """Annular domain:  r_inner < ‖x − center‖ < r_outer.

    Args:
        r_inner: inner radius.
        r_outer: outer radius.
        center: ``[x0, y0]`` centre (default: origin).
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        r_inner: float = 0.5,
        r_outer: float = 1.0,
        center: list[float] | None = None,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
        self._r_inner, self._r_outer = r_inner, r_outer
        self._center = scimba.xp.array([cx, cy], dtype=scimba_jax.get_default_dtype())
        r_mid = 0.5 * (r_inner + r_outer)
        half = 0.5 * (r_outer - r_inner)

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            r = scimba.xp.sqrt((x[0] - cx) ** 2 + (x[1] - cy) ** 2)
            return (r - r_mid) ** 2 - half**2

        bounds = scimba.xp.array(
            [[cx - r_outer, cx + r_outer], [cy - r_outer, cy + r_outer]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Annulus2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Inner and outer circle boundaries.

        The inner circle is reversed: its normal points towards the centre,
        out of the annulus, as on every boundary.
        """
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        return [
            Circle2D(
                self._center, self._r_inner, label_str=label_bc + " inner"
            ).reversed(),
            Circle2D(self._center, self._r_outer, label_str=label_bc + " outer"),
        ]


# ── Batman ─────────────────────────────────────────────────────────────────────


def _batman_upper(x: scimba.xp.ndarray, ear_scale: float = 1.0) -> scimba.xp.ndarray:
    """Piecewise upper boundary of the Batman logo."""
    xa = scimba.xp.abs(x)
    t0, t1, t2 = 0.5 * ear_scale, 0.75 * ear_scale, 1.0 * ear_scale
    # ear peak y: keep the same height (3.0) regardless of ear_scale
    # slope up from flat head (y=2.25) to peak at t1: slope = (3-2.25)/(t1-t0)
    slope_up = 0.75 / (t1 - t0)
    # slope down from peak at t1 to wing at t2: slope = (3-wing(t2))/(t2-t1)
    # use same linear approximation as original: 9 - 8x (rescaled)
    # original: y = 9 - 8*xa at [0.75, 1.0] → slope = -8, intercept = 9
    # rescaled: y = peak - (peak - wing_val) / (t2-t1) * (xa - t1)
    wing_at_t2 = 3.0 * scimba.xp.sqrt(scimba.xp.maximum(0.0, 1.0 - (t2 / 7.0) ** 2))
    slope_down = (3.0 - wing_at_t2) / (t2 - t1)
    return scimba.xp.select(
        [xa < t0, (xa >= t0) & (xa < t1), (xa >= t1) & (xa < t2)],
        [
            scimba.xp.full_like(xa, 2.25),
            2.25 + slope_up * (xa - t0),
            3.0 - slope_down * (xa - t1),
        ],
        default=3.0 * scimba.xp.sqrt(scimba.xp.maximum(0.0, 1.0 - (xa / 7.0) ** 2)),
    )


def _batman_lower(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Piecewise lower boundary of the Batman logo (JAX-compatible, pointwise)."""
    xa = scimba.xp.abs(x)
    outer = -3.0 * scimba.xp.sqrt(scimba.xp.maximum(0.0, 1.0 - (xa / 7.0) ** 2))
    inner = (
        xa / 2.0
        - 0.09137 * xa**2
        - 3.0
        + scimba.xp.sqrt(
            scimba.xp.maximum(0.0, 1.0 - (scimba.xp.abs(xa - 2.0) - 1.0) ** 2)
        )
    )
    return scimba.xp.where(xa >= 4.0, outer, inner)


_BATMAN_SCALE = 7.0  # demi-largeur originale du logo (normalisation interne)


class Batman2D(VolumetricDomain):
    """Batman-logo domain, normalised to x ∈ [−1, 1] × y ∈ [−0.5, ~0.47].

    Coordinates are stored in normalised form (÷7 of the original 14-unit logo).
    Level-set: ``F(x, y) = max(y − upper(x),  lower(x) − y) ≤ 0``.

    Args:
        ear_scale: width multiplier for the ears (default 2.0 → 4× more interior
            area in the ear region, better for PINN sampling). Use 1.0 for the
            original Batman proportions.
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        ear_scale: float = 1.0,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        self._ear_scale = ear_scale

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            xs = x[0] * _BATMAN_SCALE
            ys = x[1] * _BATMAN_SCALE
            return (
                scimba.xp.maximum(
                    ys - _batman_upper(xs, ear_scale), _batman_lower(xs) - ys
                )
                / _BATMAN_SCALE
            )

        # original upper peak = 3.0 (ears), lower min ≈ -3.0 → add 10% margin
        bounds = scimba.xp.array(
            [
                [-7.2 / _BATMAN_SCALE, 7.2 / _BATMAN_SCALE],
                [-3.5 / _BATMAN_SCALE, 3.3 / _BATMAN_SCALE],
            ],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Batman2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Upper and lower boundary curves of the Batman logo (normalised).

        The upper boundary is split into 4 sub-segments to allocate sampling
        proportionally to the important regions (ears, head) rather than the
        low wings that would dominate a single uniform parametrisation.

        Segments (in original ±7 scale):
          wings  : |x| ∈ [1, 7]   → 6 units each side (2 segments)
          ears   : |x| ∈ [0.5, 1] → 0.5 units each side (2 segments)
          head   : |x| ∈ [0, 0.5] → 0.5 units (1 segment, centre)
        """
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        S = _BATMAN_SCALE

        # ── upper boundary: 5 sub-segments with equal t weight ────────────────
        # breakpoints adapt to ear_scale so the ear sub-segments stay correct.
        t0 = 0.5 * self._ear_scale  # inner ear boundary
        t1 = 1.0 * self._ear_scale  # outer ear boundary
        upper_segs = [
            (-7.0, -t1),  # left wing
            (-t1, -t0),  # left ear
            (-t0, t0),  # head (flat)
            (t0, t1),  # right ear
            (t1, 7.0),  # right wing
        ]

        # Counter-clockwise, so that the normals point out of the logo: the
        # lower curve runs towards +x, the upper pieces towards -x.
        def _lower_map(t: scimba.xp.ndarray) -> scimba.xp.ndarray:
            x_orig = -7.0 + 14.0 * t
            y_orig = _batman_lower(x_orig)
            return scimba.xp.concatenate([x_orig / S, y_orig / S], axis=-1)

        class _BatmanCurve(SurfacicDomain):
            def __init__(self, map_fn: Callable, lbl: str):
                super().__init__(
                    domain_type="BatmanCurve2D",
                    parametric_domain=Segment1D(low_high=(0.0, 1.0)),
                    surface=DomainMapping(1, 2, map_fn),
                    label_str=lbl,
                )

        es = self._ear_scale
        bcs = []
        for i, (xa, xb) in enumerate(upper_segs):

            def _make_upper(xa=xa, xb=xb, es=es):
                def _map(t: scimba.xp.ndarray) -> scimba.xp.ndarray:
                    x_orig = xb + (xa - xb) * t
                    y_orig = _batman_upper(x_orig, es)
                    return scimba.xp.concatenate([x_orig / S, y_orig / S], axis=-1)

                return _map

            bcs.append(_BatmanCurve(_make_upper(), label_bc + f" upper {i}"))

        bcs.append(_BatmanCurve(_lower_map, label_bc + " lower"))

        return bcs


# ── Fish ───────────────────────────────────────────────────────────────────────


def _bump_ellipse(
    x: scimba.xp.ndarray, c: float, w: float, h: float
) -> scimba.xp.ndarray:
    """Half-ellipse bump of half-width w and height h, centred at x = c.

    Zero outside ``|x - c| < w`` with a zero (not NaN) derivative there: the
    square root is only evaluated where its argument is positive, since the
    boundary normals differentiate this function.
    """
    s = 1.0 - ((x - c) / w) ** 2
    inside = s > 0.0
    return scimba.xp.where(
        inside, h * scimba.xp.sqrt(scimba.xp.where(inside, s, 1.0)), 0.0
    )


def _bump_tent(x: scimba.xp.ndarray, c: float, w: float, h: float) -> scimba.xp.ndarray:
    """Triangular (tent) bump of half-width w and height h, centred at x = c."""
    return h * scimba.xp.clip(1.0 - scimba.xp.abs(x - c) / w, 0.0, None)


class Fish2D(VolumetricDomain):
    r"""Fish-shaped domain: body, dorsal fin, tail fin and pelvic fin.

    Level-set :math:`\max(y - \text{upper}(x), \text{lower}(x) - y)`; upper is
    body + tail + dorsal, lower is minus body + tail + pelvic (nose towards +x).

    Args:
        body: ``(center, half_length, half_height)`` of the body ellipse.
        tail: ``(center, half_length, half_height)`` of the tail fin lobe.
        dorsal: ``(center, half_length, half_height)`` of the dorsal fin.
        pelvic: ``(center, half_length, half_height)`` of the pelvic fin.
        center: ``[x0, y0]`` centre of the fish (default: origin).
        is_main_domain: whether this is the main simulation domain.
    """

    def __init__(
        self,
        body: tuple[float, float, float] = (-0.05, 0.8, 0.22),
        tail: tuple[float, float, float] = (-0.8, 0.15, 0.15),
        dorsal: tuple[float, float, float] = (0.02, 0.30, 0.15),
        pelvic: tuple[float, float, float] = (0.15, 0.19, 0.08),
        center: list[float] | None = None,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
        self._body, self._tail, self._dorsal, self._pelvic = body, tail, dorsal, pelvic
        self._cx, self._cy = cx, cy

        def upper(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return (
                _bump_ellipse(x, *body) + _bump_tent(x, *tail) + _bump_tent(x, *dorsal)
            )

        def lower(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return -(
                _bump_ellipse(x, *body) + _bump_tent(x, *tail) + _bump_tent(x, *pelvic)
            )

        def phi(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
            xl = x[0] - cx
            return scimba.xp.maximum(x[1] - cy - upper(xl), lower(xl) - (x[1] - cy))

        # safe (non-tight) bounding box: sum of half-lengths / half-heights
        x_lo = min(body[0] - body[1], tail[0] - tail[1])
        x_hi = body[0] + body[1]
        y_hi = body[2] + tail[2] + dorsal[2]
        y_lo = -(body[2] + tail[2] + pelvic[2])
        bounds = scimba.xp.array(
            [[cx + x_lo, cx + x_hi], [cy + y_lo, cy + y_hi]],
            dtype=scimba_jax.get_default_dtype(),
        )
        super().__init__(
            domain_type="Fish2D",
            dim=2,
            sdf=LevelSet2DSignedDistance(phi),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Upper and lower boundary curves (see class docstring)."""
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        body, tail, dorsal, pelvic = self._body, self._tail, self._dorsal, self._pelvic
        cx, cy = self._cx, self._cy
        x_lo = min(body[0] - body[1], tail[0] - tail[1])
        x_hi = body[0] + body[1]

        # Counter-clockwise (outward normals): the upper graph runs towards -x.
        def _upper_map(t: scimba.xp.ndarray) -> scimba.xp.ndarray:
            x = x_hi + (x_lo - x_hi) * t
            y = _bump_ellipse(x, *body) + _bump_tent(x, *tail) + _bump_tent(x, *dorsal)
            return scimba.xp.concatenate([cx + x, cy + y], axis=-1)

        def _lower_map(t: scimba.xp.ndarray) -> scimba.xp.ndarray:
            x = x_lo + (x_hi - x_lo) * t
            y = -(
                _bump_ellipse(x, *body) + _bump_tent(x, *tail) + _bump_tent(x, *pelvic)
            )
            return scimba.xp.concatenate([cx + x, cy + y], axis=-1)

        class _FishCurve(SurfacicDomain):
            def __init__(self, map_fn: Callable, lbl: str):
                super().__init__(
                    domain_type="FishCurve2D",
                    parametric_domain=Segment1D(low_high=(0.0, 1.0)),
                    surface=DomainMapping(1, 2, map_fn),
                    label_str=lbl,
                )

        return [
            _FishCurve(_upper_map, label_bc + " upper"),
            _FishCurve(_lower_map, label_bc + " lower"),
        ]
