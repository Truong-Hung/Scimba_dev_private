r"""3D tubes of variable radius along ``z``, and the fusiform aneurysm.

:class:`VariableRadiusTube3D` is the domain
``{(x, y, z): |(x, y) - c(z)| < R(z), 0 < z < L}`` with three labelled
boundary pieces, ``"bc wall"``, ``"bc inlet"`` (``z = 0``) and ``"bc outlet"``
(``z = L``). It is sampled by rejection in its bounding box (uniform in
volume); its signed distance is first order on the wall (see the class).

:class:`FusiformAneurysm3D` is the tube of radius

.. math::

    R(z) = r_0 \left(1 + \beta \exp\left(-\left(\frac{z - z_c}{\lambda w}
    \right)^2\right)\right),

``lambda`` the stretch of the bulge along ``z`` (1 for the reference
geometry). Its ``radius`` and ``center`` are plain functions of ``z`` that
accept numpy and JAX arrays, so the meshless domain and the FEM macro-mesh
(:func:`scimba_jax.mapping.hex_macro_mesh.macro_mesh_ogrid_tube`) are built
from the same geometry.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
import scimba_jax
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.meshless_domains.base import (
    DEFAULT_LABEL_STR_VOLUMETRIC,
    SurfacicDomain,
    VolumetricDomain,
)
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D, Square2D
from scimba_jax.domains.sdf import SignedDistance

#: The boundary groups of a tube, one per piece, for ``set_boundaries_dict``.
TUBE_BOUNDARIES = {"wall": ["wall"], "inlet": ["inlet"], "outlet": ["outlet"]}

_TWO_PI = 2.0 * np.pi
_N_BOUNDS = 2001  # z samples of the bounding box


def _array_module(z: Any) -> Any:
    """Numpy for numpy input (host set-up), ``scimba.xp`` otherwise."""
    return np if isinstance(z, (np.ndarray, float, int)) else scimba.xp


class TubeSignedDistance(SignedDistance):
    """Signed distance of a tube of radius ``R(z)``, first order on the wall.

    ``max((rho - R(z)) / sqrt(1 + R'(z)^2), -z, z - L)`` with
    ``rho = |(x, y) - c(z)|``: exact on the inlet and outlet planes and on a
    straight wall, first order in the distance on a curved wall (the wall
    term is the distance to the tangent cone). Its sign is exact everywhere,
    which is what the sampler and ``is_inside`` read.

    Args:
        length: Tube length ``L``.
        radius: ``z -> R(z)``, pointwise.
        center: ``z -> c(z)`` of shape ``(2,)``, pointwise; ``None`` for 0.
    """

    def __init__(
        self,
        length: float,
        radius: Callable,
        center: Callable | None = None,
    ):
        super().__init__(dim=3)
        self.length = float(length)
        self.radius = radius
        self.center = center

    def _sdf_pointwise(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        z = x[2]
        offset = x[:2] if self.center is None else x[:2] - self.center(z)
        rho = scimba.xp.sqrt(scimba.xp.sum(offset * offset))
        slope = scimba.grad(self.radius)(z)
        wall = (rho - self.radius(z)) / scimba.xp.sqrt(1.0 + slope * slope)
        ends = scimba.xp.maximum(-z, z - self.length)
        return scimba.xp.maximum(wall, ends).reshape(1)


class VariableRadiusTube3D(VolumetricDomain):
    """Tube along ``z`` of radius ``R(z)`` around the centre line ``c(z)``.

    Boundary pieces (outward normals): ``"bc wall"``, parametrised by
    ``(theta, z)`` in ``[0, 2 pi] x [0, L]``; ``"bc inlet"``, the disk
    ``z = 0``; ``"bc outlet"``, the disk ``z = L``. A boundary is sampled
    uniformly in its parameters: uniform on the inlet and outlet disks, with
    density ``1 / (R sqrt(1 + R'^2))`` per unit wall area on the wall (fewer
    points per area where the tube bulges). The interior is sampled uniformly
    in volume (rejection in the bounding box). Separate groups for boundary
    residuals: ``set_boundaries_dict(TUBE_BOUNDARIES)``.

    Args:
        length: Tube length ``L``.
        radius: ``z -> R(z) > 0``; must accept numpy arrays (bounds) and JAX
            scalars (signed distance, boundary maps).
        center: ``z -> (..., 2)`` centre of the section, same conventions;
            ``None`` for the ``z`` axis.
        is_main_domain: Whether this is the main domain.
        label_str: The label of the domain.
        label_idx: The label index of the domain.
    """

    def __init__(
        self,
        length: float,
        radius: Callable,
        center: Callable | None = None,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        self.length = float(length)
        self._radius, self._center = radius, center
        z = np.linspace(0.0, self.length, _N_BOUNDS)
        r = np.asarray(radius(z), dtype=float)
        c = np.zeros((z.size, 2)) if center is None else np.asarray(center(z))
        margin = 0.01 * float(r.max())
        bounds = [
            (float((c[:, 0] - r).min()) - margin, float((c[:, 0] + r).max()) + margin),
            (float((c[:, 1] - r).min()) - margin, float((c[:, 1] + r).max()) + margin),
            (0.0, self.length),
        ]
        super().__init__(
            domain_type="VariableRadiusTube3D",
            dim=3,
            sdf=TubeSignedDistance(self.length, radius, center),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def radius(self, z: Any) -> Any:
        """``R(z)``.

        Args:
            z: Heights.

        Returns:
            The radius.
        """
        return self._radius(z)

    def center(self, z: Any) -> Any:
        """``c(z)``, shape ``z.shape + (2,)`` (zeros on the ``z`` axis).

        Args:
            z: Heights.

        Returns:
            The section centre.
        """
        if self._center is None:
            xp = _array_module(z)
            return xp.zeros(xp.shape(z) + (2,))
        return self._center(z)

    def _section_center(self, z: float) -> np.ndarray:
        return np.asarray(self.center(np.array([z])), dtype=float).reshape(2)

    def _end_disk(self, z: float, label: str) -> SurfacicDomain:
        """The section ``z`` as a disk, normal ``+e_z``."""
        centre = self._section_center(z)
        radius = float(np.asarray(self.radius(np.array([z]))).reshape(()))
        dtype = scimba_jax.get_default_dtype()

        def lift(p: scimba.xp.ndarray) -> scimba.xp.ndarray:
            return scimba.xp.concatenate([p, scimba.xp.full((1,), z, dtype=dtype)])

        return SurfacicDomain(
            domain_type="TubeSection3D",
            parametric_domain=Disk2D(centre, radius),
            surface=DomainMapping(2, 3, lift),
            label_str=label,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """The wall, the inlet (``z = 0``) and the outlet (``z = L``).

        Returns:
            The three pieces, with outward normals.
        """
        label_bc = "bc" if self.is_main_domain else "bc " + self.get_label()
        radius, center = self._radius, self._center

        def wall(p: scimba.xp.ndarray) -> scimba.xp.ndarray:
            theta, z = p[0], p[1]
            r = radius(z)
            x = r * scimba.xp.cos(theta)
            y = r * scimba.xp.sin(theta)
            if center is not None:
                c = center(z)
                x, y = x + c[0], y + c[1]
            return scimba.xp.stack([x, y, z])

        # (d/dtheta) x (d/dz) points out of the tube.
        res = [
            SurfacicDomain(
                domain_type="TubeWall3D",
                parametric_domain=Square2D([(0.0, _TWO_PI), (0.0, self.length)]),
                surface=DomainMapping(2, 3, wall),
                label_str=label_bc + " wall",
            ),
            self._end_disk(0.0, label_bc + " inlet").reversed(),
            self._end_disk(self.length, label_bc + " outlet"),
        ]
        if self.is_mapped:
            for piece in res:
                piece._set_mapping(self.mapping)
        return res


class FusiformAneurysm3D(VariableRadiusTube3D):
    r"""Idealised fusiform aneurysm: a straight tube with a Gaussian bulge.

    ``R(z) = r0 (1 + beta g(z))``, ``g(z) = exp(-((z - z_center) /
    (stretch width))^2)``, ``z`` in ``[0, length]``. ``stretch`` (``lambda``)
    widens the bulge along ``z`` only: the tube length, the inlet and outlet
    planes and the inlet radius stay those of the reference geometry
    (``stretch = 1``), so a stretched geometry differs from it by the
    bulge alone (``stretch = 1.1 .. 1.4`` for a 10-40 % longer aneurysm).
    ``offset`` moves the section centre with the bulge, ``c(z) = (offset
    beta r0 g(z), 0)``: 0 is axisymmetric, 1 keeps the wall at ``x = -r0`` on
    the bulge's middle plane (a one-sided bulge).

    Args:
        r0: Radius of the parent vessel.
        length: Tube length.
        beta: Relative height of the bulge (``R_max = r0 (1 + beta)``).
        z_center: Position of the bulge along ``z``.
        width: Width of the bulge (``stretch = 1``).
        stretch: Stretch ``lambda`` of the bulge along ``z``.
        offset: Lateral offset of the bulge, in ``[0, 1]``.
        is_main_domain: Whether this is the main domain.
        label_str: The label of the domain.
        label_idx: The label index of the domain.
    """

    def __init__(
        self,
        r0: float = 1.0,
        length: float = 12.0,
        beta: float = 0.6,
        z_center: float = 5.0,
        width: float = 1.25,
        stretch: float = 1.0,
        offset: float = 0.0,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        self.r0, self.beta = float(r0), float(beta)
        self.z_center, self.width = float(z_center), float(width)
        self.stretch, self.offset = float(stretch), float(offset)
        super().__init__(
            length,
            self.radius,
            self.center if self.offset != 0.0 else None,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def bulge(self, z: Any) -> Any:
        """``g(z)``, the bulge profile in ``[0, 1]``.

        Args:
            z: Heights, numpy or JAX.

        Returns:
            ``g(z)``, same shape and array type.
        """
        s = (z - self.z_center) / (self.stretch * self.width)
        return _array_module(z).exp(-s * s)

    def radius(self, z: Any) -> Any:
        """``R(z)``.

        Args:
            z: Heights, numpy or JAX.

        Returns:
            The radius, same shape and array type.
        """
        return self.r0 * (1.0 + self.beta * self.bulge(z))

    def center(self, z: Any) -> Any:
        """``c(z) = (offset beta r0 g(z), 0)``, shape ``z.shape + (2,)``.

        Args:
            z: Heights, numpy or JAX.

        Returns:
            The section centre.
        """
        xp = _array_module(z)
        shift = self.offset * self.beta * self.r0 * self.bulge(z)
        return xp.stack([shift, xp.zeros_like(shift)], axis=-1)
