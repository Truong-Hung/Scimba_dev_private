"""Base module for meshless domains."""

from __future__ import annotations

import copy
from typing import Any, List

import numpy as np

import scimba
import scimba_jax
from scimba_jax.domains.domain_mapping import DomainMapping
from scimba_jax.domains.sdf import SignedDistance

DEFAULT_LABEL_STR_SURFACIC = "boundary"
DEFAULT_LABEL_STR_VOLUMETRIC = "interior"

NDARRAY_TYPE = scimba.xp.ndarray


def _as_bounds(bounds: list[tuple[float, float]] | NDARRAY_TYPE, dim: int):
    """``bounds`` as a ``(dim, 2)`` array.

    Args:
        bounds: The bounds, as an array or a list of ``(low, high)``.
        dim: The expected dimension.

    Returns:
        The bounds array.

    Raises:
        ValueError: If the shape is not ``(dim, 2)``.
    """
    if not isinstance(bounds, NDARRAY_TYPE):
        bounds = scimba.xp.array(bounds, dtype=scimba_jax.get_default_dtype())
    if not bounds.shape == (dim, 2):
        raise ValueError(
            f"Bounds shape mismatch: got {bounds.shape}, expected {(dim, 2)}"
        )
    return bounds


def _extended(bounds: NDARRAY_TYPE, factor: float) -> np.ndarray:
    """``bounds`` inflated on every side by ``factor / 2`` of the largest width."""
    inflation = (factor / 2.0) * scimba.xp.max(bounds[:, 1] - bounds[:, 0])
    res = scimba.xp.stack((bounds[:, 0] - inflation, bounds[:, 1] + inflation), axis=-1)
    return scimba.device_get(res).copy()


def _to_numpy(predicate, x: np.ndarray) -> np.ndarray:
    """A JAX predicate applied to a numpy array, back in numpy."""
    return scimba.device_get(predicate(scimba.xp.asarray(x))).copy()


class _Labelled:
    """``get_label`` from ``label_str`` and ``label_idx``."""

    label_str: str
    label_idx: int

    def get_label(self) -> str:
        """Get the label of the domain.

        Returns:
            ``label_str``, followed by ``label_idx`` when it is not 0.
        """
        if self.label_idx == 0:
            return self.label_str
        return f"{self.label_str} {self.label_idx}"


##################### Volumetric domain #####################
class VolumetricDomain(_Labelled):
    """A class to represent a volumetric domain.

    Args:
        domain_type: The type of the domain.
        dim: The dimension of the domain.
        sdf: The signed distance function for the domain.
        bounds: The bounds of the domain, ``(dim, 2)``, as a list of tuples or array.
        is_main_domain: Whether this is the main domain (default: False).
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_VOLUMETRIC).
        label_idx: The label index for the domain (default: 0).
    """

    def __init__(
        self,
        domain_type: str,
        dim: int,
        sdf: SignedDistance,
        bounds: list[tuple[float, float]] | NDARRAY_TYPE,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        self.domain_type = domain_type
        self.dim = dim
        self.sdf = sdf

        self.bounds = _as_bounds(bounds, dim)

        # the list of boundary domains specified by the user
        self.list_bc_domains: list[SurfacicDomain] = []

        self.id_mapping = DomainMapping.identity(self.dim)

        # when creating the domain, it's not mapped
        self.is_mapped = False
        self.dim_postmap = self.dim
        self.mapping = self.id_mapping
        self.bounds_postmap = self.bounds

        # managing main domain
        self.is_main_domain = is_main_domain

        if is_main_domain:
            # if the domain is a main domain, we can add subdomains and holes
            self.list_subdomains: list[VolumetricDomain] = []
            self.list_holes: list[VolumetricDomain] = []

        # label:
        self.label_str = label_str
        self.label_idx = label_idx

        # Boundary groups: a boundary is in group `key` iff one string of
        # self.boundaries[key] is a substring of its label ("boundary": all).
        self.boundaries: dict[str, list[str]] = {
            "boundary": [
                "",
            ]
        }

    def get_subdomain_from_label(self, label: str) -> VolumetricDomain:
        """Get a subdomain by its label.

        Args:
            label: The label of the subdomain to retrieve.

        Returns:
            The subdomain with the given label.

        Raises:
            ValueError: If the subdomain is not found.
        """
        if self.get_label() == label:
            return self
        for subdomain in self.list_subdomains:
            if subdomain.get_label() == label:
                return subdomain
        raise ValueError(f"Subdomain {label} not found")

    def set_boundaries_dict(self, boundaries: dict[str, list[str]]):
        """Set the boundaries dictionary.

        Args:
            boundaries: A dictionary mapping group names to lists
                of boundary label substrings.
        """
        self.boundaries = boundaries

    def _holes(self, x: NDARRAY_TYPE) -> list:
        """Each hole with ``x`` in its coordinates (mapped once if needed)."""
        if not self.is_main_domain:
            return []
        mapped = None
        holes = []
        for hole in self.list_holes:
            if self.is_mapped and not hole.is_mapped:
                mapped = self.mapping(x) if mapped is None else mapped
                holes.append((hole, mapped))
            else:
                holes.append((hole, x))
        return holes

    def is_inside(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Check if points are inside the domain.

        Args:
            x: Input array of points to check.

        Returns:
            Boolean array indicating whether each point is inside the domain.
        """
        res = self.sdf(x) < -self.sdf.threshold
        for hole, y in self._holes(x):
            res = res & hole.is_outside(y)
        return res

    def is_outside(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Check if points are outside the domain.

        Args:
            x: Input array of points to check.

        Returns:
            Boolean array indicating whether each point is outside the domain.
        """
        res = self.sdf(x) > 0.0
        for hole, y in self._holes(x):
            res = res | hole.is_inside(y)
        return res

    def is_outside_np(self, x: np.ndarray) -> np.ndarray:
        """Check if points are outside the domain (NumPy version).

        Args:
            x: Input NumPy array of points to check.

        Returns:
            NumPy boolean array indicating whether each point is outside the domain.
        """
        return _to_numpy(self.is_outside, x)

    def is_on_boundary(self, x: NDARRAY_TYPE, tol: float = 1e-4) -> NDARRAY_TYPE:
        """Check if points are on the boundary of the domain.

        Args:
            x: Input array of points to check.
            tol: Tolerance for boundary detection (default: 1e-4).

        Returns:
            Boolean array indicating whether each point is on the boundary.
        """
        res = scimba.xp.abs(self.sdf(x)) < tol
        for hole, y in self._holes(x):
            res = res | hole.is_on_boundary(y, tol)
        return res

    def is_inside_postmap(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Check if points are inside the domain after mapping.

        Args:
            x: Input array of points to check (in post-map coordinates).

        Returns:
            Boolean array indicating whether each point is inside the domain.
        """
        return self.is_inside(self._map_to_pre_map(x))

    def is_inside_postmap_np(self, x: np.ndarray) -> np.ndarray:
        """Check if points are inside the domain after mapping (NumPy version).

        Args:
            x: Input NumPy array of points to check (in post-map coordinates).

        Returns:
            NumPy boolean array indicating whether each point is inside the domain.
        """
        return _to_numpy(self.is_inside_postmap, x)

    def is_outside_postmap(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Check if points are outside the domain after mapping.

        Args:
            x: Input array of points to check (in post-map coordinates).

        Returns:
            Boolean array indicating whether each point is outside the domain.
        """
        return self.is_outside(self._map_to_pre_map(x))

    def is_outside_postmap_np(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Check if points are outside the domain after mapping (NumPy version).

        Args:
            x: Input NumPy array of points to check (in post-map coordinates).

        Returns:
            NumPy boolean array indicating whether each point is outside the domain.
        """
        return _to_numpy(self.is_outside_postmap, x)

    def is_on_boundary_postmap(
        self, x: NDARRAY_TYPE, tol: float = 1e-4
    ) -> NDARRAY_TYPE:
        """Check if points are on the boundary after mapping.

        Args:
            x: Input array of points to check (in post-map coordinates).
            tol: Tolerance for boundary detection (default: 1e-4).

        Returns:
            Boolean array indicating whether each point is on the boundary.
        """
        return self.is_on_boundary(self._map_to_pre_map(x), tol)

    def set_mapping(
        self,
        map: DomainMapping,
        bounds_postmap: NDARRAY_TYPE | list[tuple[float, float]],
        to_holes: bool = True,
    ) -> None:
        """Set a mapping for the domain.

        Args:
            map: The DomainMapping to apply.
            bounds_postmap: The bounds after mapping as array or list of tuples.
            to_holes: Whether to apply the mapping to holes (default: True).

        Raises:
            ValueError: If the domain is not a main domain.
        """
        if not self.is_main_domain:
            raise ValueError("only the main domain can be mapped !")

        self._set_mapping(map, _as_bounds(bounds_postmap, map.to_dim), to_holes)

    def _set_mapping(
        self,
        map: DomainMapping,
        bounds_postmap: NDARRAY_TYPE,
        to_holes: bool = True,
    ) -> None:
        """Set a mapping for the domain (internal method)."""
        self.is_mapped = True
        self.dim_postmap = map.to_dim
        self.mapping = map
        self.bounds_postmap = bounds_postmap

        for bc in self.list_bc_domains:
            bc._set_mapping(map)

        if self.is_main_domain:
            for subdomain in self.list_subdomains:
                subdomain._set_mapping(map, bounds_postmap)
            for hole in self.list_holes:
                if to_holes or hole.is_mapped:
                    hole._set_mapping(map, bounds_postmap)

    def del_mapping(self) -> None:
        """Delete the mapping of the domain and restore identity mapping."""
        self.is_mapped = False
        self.dim_postmap = self.dim
        self.mapping = self.id_mapping
        self.bounds_postmap = self.bounds

        for bc in self.list_bc_domains:
            bc.del_mapping()

        if self.is_main_domain:
            for subdomain in self.list_subdomains:
                subdomain.del_mapping()
            for hole in self.list_holes:
                hole.del_mapping()

    def add_bc_domain(self, bc_domain: SurfacicDomain) -> None:
        """Add a boundary condition domain.

        Args:
            bc_domain: The SurfacicDomain to add as a boundary condition.
        """
        if self.is_mapped:
            bc_domain._set_mapping(self.mapping)

        self.list_bc_domains.append(bc_domain)

    def add_subdomain(self, subdomain: "VolumetricDomain"):
        """Add a subdomain to the main domain.

        Args:
            subdomain: The VolumetricDomain to add as a subdomain.
        """
        assert self.is_main_domain, (
            "trying to add a subdomain to a domain that have been "
            + "constructed with is_main_domain=False"
        )
        assert not subdomain.is_main_domain, (
            "trying to add a subdomain that have been constructed "
            + "with is_main_domain=True"
        )
        assert subdomain.dim == self.dim, (
            f"Dimension mismatch, got {subdomain.dim}, expected {self.dim}"
        )

        if self.is_mapped:
            subdomain._set_mapping(self.mapping, self.bounds_postmap)

        if (
            subdomain.label_str == DEFAULT_LABEL_STR_VOLUMETRIC
            and subdomain.label_idx == 0
        ):
            subdomain.label_idx = len(self.list_subdomains) + 1

        self.list_subdomains.append(subdomain)

    def add_hole(self, hole: VolumetricDomain, copy_mapping: bool = True) -> None:
        """Add a hole to the main domain.

        Args:
            hole: The VolumetricDomain to add as a hole.
            copy_mapping: Whether to copy the current mapping to the hole
                (default: True).

        Raises:
            ValueError: If the domain is not a main domain, if the hole is a main
                domain, or if dimensions do not match.
        """
        if not self.is_main_domain:
            raise ValueError(
                "trying to add a hole to a domain that have been "
                + "constructed with is_main_domain=False"
            )
        if hole.is_main_domain:
            raise ValueError(
                "trying to add a hole that have been constructed with "
                + "is_main_domain=True"
            )
        if not hole.dim == self.dim:
            raise ValueError(f"Dimension mismatch, got {hole.dim}, expected {self.dim}")

        if copy_mapping and self.is_mapped:
            hole._set_mapping(self.mapping, self.bounds_postmap)

        if not hole.dim_postmap == self.dim_postmap:
            raise ValueError(
                f"Postmap dimension mismatch, got {hole.dim_postmap}, "
                + f"expected {self.dim_postmap}"
            )

        self.list_holes.append(hole)

    def full_bc_domain(self) -> List[SurfacicDomain]:
        """Get the full boundary condition domain.

        Returns:
            A list of SurfacicDomain representing the full boundary.

        Raises:
            NotImplementedError: This method is not implemented for VolumetricDomain.
        """
        raise NotImplementedError(
            f"full_bc_domain is not implemented for {self.__class__.__name__}"
        )

    @property
    def has_bc_domain(self) -> bool:
        """Check if the domain has boundary condition domains.

        Returns:
            True if boundary condition domains exist, False otherwise.
        """
        return self.list_bc_domains != []

    def _get_all_bc_domains(self) -> list[SurfacicDomain]:
        """Get all boundary condition domains (internal method)."""
        if not self.has_bc_domain:
            for bc_domain in self.full_bc_domain():
                self.add_bc_domain(bc_domain)
        return self.list_bc_domains

    def get_all_bc_domains(
        self,
    ) -> (
        list[SurfacicDomain]
        | tuple[list[SurfacicDomain], list[SurfacicDomain], list[SurfacicDomain]]
    ):
        """Get all boundary condition domains.

        Returns:
            If main domain: a tuple of (boundaries, holes, subdomains) lists.
            If not main domain: a list of SurfacicDomain boundary conditions.
        """
        res = self._get_all_bc_domains()

        if not self.is_main_domain:
            return res

        res_subdomains: list[SurfacicDomain] = []
        for subdomain in self.list_subdomains:
            res_subdomains += subdomain._get_all_bc_domains()

        # A hole's own pieces have the hole's outward normal; seen from this
        # domain they are reversed, so that every normal points out of it.
        res_holes: list[SurfacicDomain] = []
        for hole in self.list_holes:
            res_holes += [piece.reversed() for piece in hole._get_all_bc_domains()]

        return res, res_holes, res_subdomains

    def get_all_boundaries(self) -> dict[str, dict[str, SurfacicDomain]]:
        """Get all boundaries organized by group.

        Returns:
            A dictionary mapping group names to dictionaries of boundary labels
            to SurfacicDomain objects.
        """
        all_bc_domains = self.get_all_bc_domains()
        if self.is_main_domain:
            assert isinstance(all_bc_domains, tuple)
            boundary_domains: list[SurfacicDomain] = sum(all_bc_domains, [])
        else:
            assert isinstance(all_bc_domains, list)
            boundary_domains = all_bc_domains

        boundaries: dict[str, dict[str, SurfacicDomain]] = {
            group_name: {} for group_name in self.boundaries
        }

        for bc_d in boundary_domains:
            bc_l = bc_d.get_label()
            for group_name in self.boundaries:
                if any(key in bc_l for key in self.boundaries[group_name]):
                    boundaries[group_name][bc_l] = bc_d

        return boundaries

    def _map_to_pre_map(self, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Map from post-map coordinates to pre-map coordinates."""
        if not self.mapping.is_invertible:
            raise ValueError("Mapping is not invertible.")
        return self.mapping.evaluate_inverse(y)

    def get_extended_bounds(self, factor: float = 0.05) -> np.ndarray:
        """Get extended bounds with inflation.

        Args:
            factor: The inflation factor (default: 0.05).

        Returns:
            Extended bounds as a NumPy array.
        """
        return _extended(self.bounds, factor)

    def get_extended_bounds_postmap(self, factor: float = 0.05) -> np.ndarray:
        """Get extended bounds after mapping with inflation.

        Args:
            factor: The inflation factor (default: 0.05).

        Returns:
            Extended bounds after mapping as a NumPy array.
        """
        return _extended(self.bounds_postmap, factor)

    def __repr__(self) -> str:
        """Return a string representation of the domain."""

        def names(items) -> str:
            return "[" + "".join(f'"{name}", ' for name in items) + "]"

        out = f'VolumetricDomain with label "{self.get_label()}"'
        out += f" of type {self.domain_type}"
        if not self.is_main_domain:
            out += " sub-domain"
        else:
            out += " main domain"
            if self.list_subdomains:
                subdomains = [sd.get_label() for sd in self.list_subdomains]
                out += ", \n   - with subdomains: " + names(subdomains)
            if self.list_holes:
                holes = [hole.get_label() for hole in self.list_holes]
                out += ", \n   - with holes: " + names(holes)
        if self.list_bc_domains:
            bnds = self.get_all_boundaries()
            if bnds:
                out += ", \n   - with boundaries: ["
                for group_label, group in bnds.items():
                    out += f'\n      -- "{group_label}": ' + names(group)
                out += "\n     ]"
        return out


##################### Surfacic domain #####################


def compute_normals_from_jac(jac: NDARRAY_TYPE):
    """Compute normals from the Jacobian matrix.

    Uses QR decomposition to find a vector orthogonal to all vectors of the Jacobian.

    Args:
        jac: The Jacobian matrix of shape (..., dim, dim_parametric).

    Returns:
        Normalized normal vectors of shape (..., dim).
    """
    dim = jac.shape[1]
    # QR decomposition to get a vector orthogonal to all vectors of jac
    q, r = scimba.xp.linalg.qr(jac, mode="complete")
    normal = q[..., :, -1]
    # enforce orientation
    full_basis = scimba.xp.concatenate([jac, normal[..., None]], axis=-1)
    det = scimba.xp.linalg.det(full_basis)
    target_sign = (-1) ** (dim - 1)
    return scimba.xp.where(
        (scimba.xp.sign(det) * target_sign)[..., None] < 0, -normal, normal
    )


class SurfacicDomain(_Labelled):
    """A class to represent a surfacic domain.

    Args:
        domain_type: The type of the domain.
        parametric_domain: The parametric domain that parameterizes this surface.
        surface: The DomainMapping from parametric to physical space.
        label_str: The label string for the domain
            (default: DEFAULT_LABEL_STR_SURFACIC).
        label_idx: The label index for the domain (default: 0).

    Raises:
        ValueError: If the parametric domain is a main domain or is mapped, or if
            the surface mapping dimensions are incorrect.
    """

    def __init__(
        self,
        domain_type: str,
        parametric_domain: VolumetricDomain,
        surface: DomainMapping,
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        self.domain_type = domain_type
        self.parametric_domain = parametric_domain
        self.surface = surface

        if self.parametric_domain.is_main_domain:
            raise ValueError("parametric domain can't be a main domain.")
        if self.parametric_domain.is_mapped:
            raise ValueError("parametric domain can't be a mapped domain.")

        self.dim_parametric = parametric_domain.dim
        self.dim = self.dim_parametric + 1

        if not (
            (surface.from_dim == self.dim_parametric) and (surface.to_dim == self.dim)
        ):
            raise ValueError(
                f"Surface mapping dimension mismatch, got {surface.from_dim} -> "
                + f"{surface.to_dim}, expected {self.dim_parametric} -> {self.dim}"
            )

        self.id_mapping = DomainMapping.identity(self.dim)
        # when creating the domain, it's not mapped
        self.is_mapped = False
        self.dim_postmap = self.dim
        self.mapping = self.id_mapping
        self.surface_o_mapping = self.surface

        self.label_str = label_str
        self.label_idx = label_idx
        #: ``+1``, or ``-1`` on a reversed piece (:meth:`reversed`).
        self.normal_sign = 1.0

    def reversed(self) -> "SurfacicDomain":
        """The same piece with the opposite normal.

        Used for a piece that bounds the domain from the other side: a hole
        boundary seen from the main domain, the inner circle of an annulus.

        Returns:
            A shallow copy whose :meth:`compute_normals` is negated.
        """
        piece = copy.copy(self)
        piece.normal_sign = -self.normal_sign
        return piece

    def _set_mapping(self, mapping: DomainMapping) -> None:
        """Set a mapping for the domain (internal method)."""
        self.is_mapped = True
        self.dim_postmap = mapping.to_dim
        self.mapping = mapping
        self.surface_o_mapping = DomainMapping.compose(self.surface, self.mapping)

    def del_mapping(self) -> None:
        """Delete the mapping of the domain and restore identity mapping."""
        self.is_mapped = False
        self.dim_postmap = self.dim
        self.mapping = self.id_mapping
        self.surface_o_mapping = self.surface

    def compute_normals(self, t: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Compute normals at parametric points.

        In 2D the normal is the tangent turned clockwise: a counter-clockwise
        parametrisation gives the outward normal, the library's convention
        for every boundary piece; a :meth:`reversed` piece negates it.

        Args:
            t: Parametric coordinates at which to compute normals.

        Returns:
            Unit normal vectors at the given parametric points.
        """
        jac_t = self.surface_o_mapping.evaluate_jacobian(t)

        if self.dim == 1:
            normal = scimba.xp.sign(jac_t.squeeze(2))
        elif self.dim == 2:
            normal = scimba.xp.concatenate(
                [jac_t[..., 1, :], -jac_t[..., 0, :]], axis=-1
            )
        elif self.dim == 3:
            normal = scimba.xp.cross(jac_t[..., :, 0], jac_t[..., :, 1])
        else:
            normal = compute_normals_from_jac(jac_t)

        normal = normal / scimba.xp.linalg.norm(normal, axis=-1, keepdims=True)
        return normal if self.normal_sign > 0 else -normal

    def is_valid_parametric_point_np(self, x: np.ndarray | Any) -> bool:
        """Check if a point is valid in parametric space (NumPy version).

        Args:
            x: Input point or array to check.

        Returns:
            True if the point is valid (inside the parametric domain), False otherwise.

        Raises:
            ValueError: x has incorrect shape.
        """
        xx = x if isinstance(x, np.ndarray) else np.array(x, dtype=np.float64)
        # A Point1D (0-dimensional parameter) also accepts width-1 points.
        point = self.domain_type == "Point1D"
        widths = {self.dim_parametric} | ({1} if point else set())
        if xx.ndim == 0 and 1 in widths:
            xx = xx[None]
        if xx.ndim == 1 and len(xx) in widths:
            xx = xx[None, :]
        if not (xx.ndim == 2 and xx.shape[1] in widths):
            dim = 1 if point else self.dim_parametric
            raise ValueError("input has incorrect shape: must be (any,%d)" % dim)
        return not np.any(self.parametric_domain.is_outside_np(xx))

    def __repr__(self) -> str:
        """Return a string representation of the domain."""
        return (
            f'SurfacicDomain with label "{self.get_label()}" of type {self.domain_type}'
        )
