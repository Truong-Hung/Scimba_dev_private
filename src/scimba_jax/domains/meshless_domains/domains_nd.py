"""nD ScimBa domains."""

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
from scimba_jax.domains.meshless_domains.domains_1d import Point1D
from scimba_jax.domains.sdf import (
    BoxNDSignedDistance,
    DiskNDSignedDistance,
    SignedDistance,
)

NDARRAY_TYPE = scimba.xp.ndarray

# from scimba_torch.domain.meshless_domain.domain_2d import


class HypersquareND(SurfacicDomain):
    """Hypersquare n-dimensional surfacic domain.

    Args:
        origin: an edge of the square.
        basis: an orthogonal family that spans the square.
        label_str: Label string for the domain.
        label_idx: Label index for the domain.
    """

    def __init__(
        self,
        origin: NDARRAY_TYPE | Sequence[float],
        basis: NDARRAY_TYPE | Sequence[Sequence[float]],
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        if not isinstance(origin, NDARRAY_TYPE):
            origin = scimba.xp.array(origin, dtype=scimba_jax.get_default_dtype())
        if not isinstance(basis, NDARRAY_TYPE):
            basis = scimba.xp.array(basis, dtype=scimba_jax.get_default_dtype())

        dim = origin.shape[0]
        parametric_dim = dim - 1
        parametric_domain = HypercubeND([(0.0, 1.0)] * parametric_dim)
        mapping = DomainMapping.hypersquare(origin, basis)
        super(HypersquareND, self).__init__(
            domain_type=f"Hypersquare_{dim}D",
            parametric_domain=parametric_domain,
            surface=mapping,
            label_str=label_str,
            label_idx=label_idx,
        )
        self.origin = origin
        self.basis = basis

    def get_sdf(self) -> SignedDistance:
        """Returns the SDF of the hypersquare.

        Returns:
            The signed distance function.
        """
        return NotImplemented


class HypercubeND(VolumetricDomain):
    """Hypercube n-dimensional domain.

    Args:
        bounds: A list of tuples representing the bounds of the hypercube in each
            dimension, of shape (n, 2).
        is_main_domain: A flag to indicate if the domain can have subdomains and holes.
        label_str: Label string for the domain.
        label_idx: Label index for the domain.

    Raises:
        ValueError: If bounds is not of shape (n, 2) with n >= 1.
            Or if dim <=0.
    """

    def __init__(
        self,
        bounds: list[tuple[float, float]] | NDARRAY_TYPE,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        t_bounds = (
            bounds
            if isinstance(bounds, NDARRAY_TYPE)
            else scimba.xp.array(bounds, dtype=scimba_jax.get_default_dtype())
        )
        if not ((t_bounds.ndim == 2) and (t_bounds.shape[1] == 2)):
            raise ValueError("bounds must be an array of shape (n, 2)")

        dim = t_bounds.shape[0]

        if dim <= 0:
            raise ValueError("Hypercube domain must have dimension >= 1")

        super().__init__(
            domain_type=f"Hypercube_{dim}D",
            dim=dim,
            sdf=BoxNDSignedDistance(t_bounds),
            bounds=t_bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Return the list of boundary elements.

        Returns:
            the list of boundary elements.

        Note:
            For ``dim <= 1``, needs concrete ``bounds`` (outside any trace).
        """
        label_bc = "bc"
        if not self.is_main_domain:
            label_bc += " " + self.get_label()
        res: list[SurfacicDomain] = []

        if self.dim <= 1:
            res.append(
                Point1D(self.bounds[0, 0].item(), True, label_str=label_bc + " left")
            )
            res.append(
                Point1D(self.bounds[0, 1].item(), False, label_str=label_bc + " right")
            )
        else:
            origin_l = self.bounds[:, 0]
            lengths = scimba.xp.array([bound[1] - bound[0] for bound in self.bounds])
            # print("lengths.shape: ", lengths.shape)
            for d, bound in enumerate(self.bounds):
                tangent_indices = scimba.xp.delete(scimba.xp.arange(self.dim), d)
                standard_basis = (
                    scimba.xp.eye(self.dim)[tangent_indices]
                    * lengths[tangent_indices][:, None]
                )

                sigma_low = -1
                alpha_low = sigma_low * ((-1) ** d)

                basis_low = scimba.at(standard_basis)[0].multiply(alpha_low)
                origin_low = scimba.at(origin_l)[d].set(self.bounds[d, 0])
                if alpha_low < 0:
                    origin_low = scimba.at(origin_low)[tangent_indices[0]].set(
                        self.bounds[tangent_indices[0]][1]
                    )

                res.append(
                    HypersquareND(
                        origin=origin_low,
                        basis=basis_low,
                        label_str=label_bc + " %d-low" % d,
                    )
                )
                # print("origin_low: ", origin_low)
                # print("basis: ", basis_low)

                sigma_up = 1
                alpha_up = sigma_up * ((-1) ** d)

                basis_up = scimba.at(standard_basis)[0].multiply(alpha_up)
                origin_up = scimba.at(origin_l)[d].set(self.bounds[d, 1])
                if alpha_up < 0:
                    origin_up = scimba.at(origin_up)[tangent_indices[0]].set(
                        self.bounds[tangent_indices[0]][1]
                    )

                res.append(
                    HypersquareND(
                        origin=origin_up,
                        basis=basis_up,
                        label_str=label_bc + " %d-up" % d,
                    )
                )
                # print("origin_up: ", origin_up)
                # print("basis_up: ", basis_up)
        if self.is_mapped:
            for r in res:
                r._set_mapping(self.mapping)
        return res

    # def full_bc_domain_2d(self):
    #     """Return the full boundary condition domain for 2D."""
    #     if self.dim == 2:
    #         return
    #     raise NotImplementedError(
    #         "HypercubeND does not have a full boundary condition domain"
    #     )


class SphereND(SurfacicDomain):
    """(n-1)-dimensional sphere embedded in R^n.

    Args:
        center: Center of the sphere, of shape (n,).
        radius: Radius of the sphere.
        label_str: Label string for the domain.
        label_idx: Label index for the domain.
    """

    def __init__(
        self,
        center: Sequence[float] | NDARRAY_TYPE,
        radius: float,
        label_str: str = DEFAULT_LABEL_STR_SURFACIC,
        label_idx: int = 0,
    ):
        if not isinstance(center, NDARRAY_TYPE):
            center = scimba.xp.array(center, dtype=scimba_jax.get_default_dtype())

        dim = center.shape[0]

        parametric_dim = dim - 1
        parametric_domain = HypercubeND(
            [(0.0, scimba.xp.pi)] * (parametric_dim - 1) + [(0.0, 2 * scimba.xp.pi)]
        )
        mapping = DomainMapping.n_sphere(center, radius)
        super(SphereND, self).__init__(
            domain_type=f"{dim - 1}_Sphere",
            parametric_domain=parametric_domain,
            surface=mapping,
            label_str=label_str,
            label_idx=label_idx,
        )
        self.center = center
        self.radius = radius

    def get_sdf(self) -> SignedDistance:
        """Returns the SDF of the n-dimensional sphere.

        Returns:
            The signed distance function.
        """
        return NotImplemented


class BallND(VolumetricDomain):
    """n-dimensional ball domain.

    Args:
        center: Center of the ball, of shape (n,).
        radius: Radius of the ball.
        is_main_domain: A flag to indicate if the domain can have subdomains and holes.
        label_str: Label string for the domain.
        label_idx: Label index for the domain.

    Raises:
        ValueError: If center is not a 1D array.
    """

    def __init__(
        self,
        center: Sequence[float] | NDARRAY_TYPE,
        radius: float,
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        t_center = (
            center
            if isinstance(center, NDARRAY_TYPE)
            else scimba.xp.array(center, dtype=scimba_jax.get_default_dtype())
        )
        if not (t_center.ndim == 1):
            raise ValueError("center must be an array of shape (n,)")

        dim = t_center.shape[0]

        if dim <= 0:
            raise ValueError("BallND domain must have dimension >= 1")

        super().__init__(
            domain_type=f"Ball_{dim}D",
            dim=dim,
            sdf=DiskNDSignedDistance(t_center, radius),
            bounds=scimba.xp.array(
                [
                    (t_center[i].item() - radius, t_center[i].item() + radius)
                    for i in range(dim)
                ],
                dtype=scimba_jax.get_default_dtype(),
            ),
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )
        self.center = t_center
        self.radius = radius

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Return the list of boundary elements.

        Returns:
            the list of boundary elements.
        """
        label_bc = "bc"
        if not self.is_main_domain:
            label_bc += " " + self.get_label()
        res: list[SurfacicDomain] = []
        if self.dim <= 1:
            res.append(
                Point1D(
                    (self.center - self.radius)[0].item(),
                    True,
                    label_str=label_bc + " left",
                )
            )
            res.append(
                Point1D(
                    (self.center + self.radius)[0].item(),
                    False,
                    label_str=label_bc + " right",
                )
            )
        else:
            res.append(
                SphereND(
                    self.center,
                    self.radius,
                    label_str=label_bc + f" {self.dim - 1}_sphere",
                )
            )
        if self.is_mapped:
            for r in res:
                r._set_mapping(self.mapping)
        return res


class CartesianProduct(VolumetricDomain):
    """Cartesian product of multiple volumetric domains.

    The SDF is the max of the individual SDFs (intersection).

    Args:
        domains: List of domains to combine.
        is_main_domain: Whether the domain is the main domain.
        label_str: Label string for the domain.
        label_idx: Label index for the domain.

    Raises:
        ValueError: If no domains are provided or if mappings are not invertible.
    """

    def __init__(
        self,
        domains: list[VolumetricDomain],
        is_main_domain: bool = False,
        label_str: str = DEFAULT_LABEL_STR_VOLUMETRIC,
        label_idx: int = 0,
    ):
        if len(domains) == 0:
            raise ValueError("At least one domain must be provided")
        if any(d.is_mapped and not d.mapping.is_invertible for d in domains):
            raise ValueError("All mappings in CartesianProduct must be invertible")

        dim_cumsum = [0]
        for d in domains:
            dim_cumsum.append(dim_cumsum[-1] + d.dim)
        total_dim = dim_cumsum[-1]

        bounds = scimba.xp.concatenate([d.bounds_postmap for d in domains], axis=0)

        class CartesianProductSDF(SignedDistance):
            def __init__(sdf):  # noqa: N805
                super().__init__(total_dim, threshold=0)

            def _sdf_pointwise(sdf, x: NDARRAY_TYPE) -> NDARRAY_TYPE:  # noqa: N805
                sdf_values = scimba.xp.array(
                    [
                        domains[i].sdf(x[dim_cumsum[i] : dim_cumsum[i + 1]][None])[0, 0]
                        for i in range(len(domains))
                    ]
                )
                return scimba.xp.max(sdf_values)[None]

        super().__init__(
            domain_type="CartesianProduct("
            + ", ".join(d.domain_type for d in domains)
            + ")",
            dim=total_dim,
            sdf=CartesianProductSDF(),
            bounds=bounds,
            is_main_domain=is_main_domain,
            label_str=label_str,
            label_idx=label_idx,
        )
        self.base_domains = domains
        self.dim_cumsum = dim_cumsum

    def is_inside(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Check if points are inside all sub-domains.

        Args:
            x: the points to test

        Returns:
            a tensor of boolean values.
        """
        result = scimba.xp.ones(x.shape[0], dtype=bool)
        for i, domain in enumerate(self.base_domains):
            xi = x[:, self.dim_cumsum[i] : self.dim_cumsum[i + 1]]
            result = result & domain.is_inside(xi)
        return result

    def is_outside(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Check if points are outside at least one sub-domain.

        Args:
            x: the points to test

        Returns:
            a tensor of boolean values.
        """
        result = scimba.xp.zeros(x.shape[0], dtype=bool)
        for i, domain in enumerate(self.base_domains):
            xi = x[:, self.dim_cumsum[i] : self.dim_cumsum[i + 1]]
            result = result | domain.is_outside(xi)
        return result

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Return the list of boundary elements.

        Returns:
            the list of boundary elements.

        Raises:
            NotImplementedError: CartesianProduct does not have a full boundary
                condition domain implemented.
        """
        raise NotImplementedError(
            "CartesianProduct does not have a full boundary condition domain"
        )
