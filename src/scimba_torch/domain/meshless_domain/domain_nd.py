"""nD domains."""

import torch

from scimba_torch.domain.meshless_domain.base import SurfacicDomain, VolumetricDomain
from scimba_torch.domain.meshless_domain.domain_1d import Point1D
from scimba_torch.domain.sdf import SignedDistance
from scimba_torch.utils import Mapping

dtype = torch.get_default_dtype()


class HypersquareND(SurfacicDomain):
    """Hypersquare n-dimensional surfacic domain: a hyperplane patch.

    Args:
        origin: an edge of the patch, shape (dim,).
        basis: an orthogonal family spanning the patch, shape (dim - 1, dim).
    """

    def __init__(
        self,
        origin: torch.Tensor,
        basis: torch.Tensor,
    ):
        self.origin = origin
        self.basis = basis

        dim = origin.shape[0]
        parametric_dim = dim - 1
        parametric_domain = HypercubeND([(0.0, 1.0)] * parametric_dim)
        surface = Mapping.hypersquare(origin, basis)
        super().__init__(
            domain_type=f"Hypersquare_{dim}D",
            parametric_domain=parametric_domain,
            surface=surface,
        )

    def get_sdf(self):
        """Return the SDF of the hypersquare.

        Raises:
            NotImplementedError: A hyperplane patch has no signed distance function.
        """
        raise NotImplementedError("HypersquareND has no signed distance function")


################## Basic Volumetric domains in nD ##################
class HypercubeND(VolumetricDomain):
    """Hypercube n-dimensional domain.

    Args:
        bounds: A list of tuples representing the bounds of the cube in each dimension.
        is_main_domain: A flag to indicate if the domain can have subdomains and holes.
    """

    def __init__(
        self,
        bounds: list[tuple[float, float]] | torch.Tensor,
        is_main_domain: bool = False,
    ):
        t_bounds = (
            bounds
            if isinstance(bounds, torch.Tensor)
            else torch.tensor(bounds, dtype=torch.get_default_dtype())
        )
        assert (t_bounds.dim() == 2) and (t_bounds.shape[1] == 2), (
            "bounds must be a tensor of shape (n, 2)"
        )

        dim = t_bounds.shape[0]

        class HypercubeSDF(SignedDistance):
            def __init__(self, bounds: torch.Tensor):
                super().__init__(dim, threshold=0)
                self.mid_pt = torch.mean(bounds, dim=1)
                self.half_len = (bounds[:, 1] - bounds[:, 0]) / 2

            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                x = x - self.mid_pt
                dist_dir = torch.abs(x) - self.half_len
                return (
                    torch.norm(torch.clamp(dist_dir, min=0), dim=1)
                    + torch.min(dist_dir.max(dim=1).values, torch.tensor(0.0))
                )[:, None]

        super().__init__(
            domain_type=f"Hypercube_{dim}D",
            dim=dim,
            sdf=HypercubeSDF(t_bounds),
            bounds=t_bounds,
            is_main_domain=is_main_domain,
        )

    def full_bc_domain(self) -> list[SurfacicDomain]:
        """Returns the full boundary condition domain for the HypercubeND.

        Returns:
            The 2 * dim boundary facets (a HypersquareND for the low and the
            high side of each axis), or the 2 Point1D endpoints if dim == 1.
        """
        res: list[SurfacicDomain] = []

        if self.dim <= 1:
            res.append(Point1D(float(self.bounds[0, 0]), True))
            res.append(Point1D(float(self.bounds[0, 1]), False))
        else:
            origin_l = self.bounds[:, 0]
            lengths = self.bounds[:, 1] - self.bounds[:, 0]
            for d in range(self.dim):
                tangent_indices = torch.cat(
                    [torch.arange(d), torch.arange(d + 1, self.dim)]
                )
                standard_basis = (
                    torch.eye(self.dim)[tangent_indices]
                    * lengths[tangent_indices][:, None]
                )

                # Sign of the first tangent vector is flipped depending on the
                # axis and the low/high side, so that the outward normal
                # (see base.SurfacicDomain.compute_normals) is consistently
                # oriented away from the hypercube; ported from
                # scimba_jax.domains.meshless_domains.domains_nd.HypercubeND.
                sigma_low = -1
                alpha_low = sigma_low * ((-1) ** d)

                basis_low = standard_basis.clone()
                basis_low[0] = basis_low[0] * alpha_low
                origin_low = origin_l.clone()
                origin_low[d] = self.bounds[d, 0]
                if alpha_low < 0:
                    origin_low[tangent_indices[0]] = self.bounds[tangent_indices[0], 1]

                res.append(HypersquareND(origin=origin_low, basis=basis_low))

                sigma_up = 1
                alpha_up = sigma_up * ((-1) ** d)

                basis_up = standard_basis.clone()
                basis_up[0] = basis_up[0] * alpha_up
                origin_up = origin_l.clone()
                origin_up[d] = self.bounds[d, 1]
                if alpha_up < 0:
                    origin_up[tangent_indices[0]] = self.bounds[tangent_indices[0], 1]

                res.append(HypersquareND(origin=origin_up, basis=basis_up))

        if self.is_mapped:
            for r in res:
                r._set_mapping(self.mapping)
        return res


################## Basic Volumetric domains in nD ##################
class BallND(VolumetricDomain):
    """n-dimensional ball domain.

    Args:
        center: A list of tuples representing the center of the ball in each dimension.
        radius: The radius of the ball.
        is_main_domain: A flag to indicate if the domain can have subdomains and holes.
    """

    def __init__(
        self,
        center: tuple[float] | torch.Tensor,
        radius: float,
        is_main_domain: bool = False,
    ):
        t_center = (
            center
            if isinstance(center, torch.Tensor)
            else torch.tensor(center, dtype=torch.get_default_dtype())
        )
        assert t_center.dim() == 1, "center must be a tensor of shape (n,)"
        dim = t_center.shape[0]

        class SphereSDF(SignedDistance):
            def __init__(self, center: torch.Tensor, radius: float):
                super().__init__(dim, threshold=0)
                self.center = center
                self.radius = radius

            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                return (torch.norm(x - self.center, dim=1) - self.radius)[:, None]

        super().__init__(
            domain_type=f"Ball_{dim}D",
            dim=dim,
            sdf=SphereSDF(t_center, radius),
            bounds=[
                (t_center[i].item() - radius, t_center[i].item() + radius)
                for i in range(dim)
            ],
            is_main_domain=is_main_domain,
        )
        self.center = t_center
        self.radius = radius

    def full_bc_domain(self):
        """Returns the full boundary condition domain for the BallND.

        Raises:
            NotImplementedError: BallND does not have a full boundary condition
                domain implemented.
        """
        raise NotImplementedError(
            "BallND does not have a full boundary condition domain"
        )


class CartesianProduct(VolumetricDomain):
    """Cartesian product of multiple domains.

    Args:
        domains: list of domains to be combined
        is_main_domain: Whether the domain is the main domain or not

    Raises:
        ValueError: If any of the domains have non-invertible mappings
    """

    def __init__(
        self,
        domains: list[VolumetricDomain],
        is_main_domain: bool = False,
    ):
        assert len(domains) > 0, "At least one domain must be provided"
        if any(d.is_mapped and not d.mapping.is_invertible for d in domains):
            msg = "All mappings in CartesianProduct must be invertible"
            raise ValueError(msg)

        bounds = torch.cat([domain.bounds_postmap for domain in domains], dim=0)
        # print(bounds)
        self.base_domains = domains

        self.dim_cumsum = torch.cumsum(
            torch.tensor([0] + [d.dim for d in domains]), dim=0
        )
        dim = self.dim_cumsum[-1]

        class CartesianProductSDF(SignedDistance):
            def __init__(sdf):  # noqa: N805
                super(CartesianProductSDF, sdf).__init__(dim, threshold=0)

            def __call__(sdf, x):  # noqa: N805
                # Compute the SDF for each domain and combine them
                x_pre = self._map_to_pre_map(x)
                sdf_values = torch.cat(
                    [
                        domain.sdf(x_pre[..., i : i + domain.dim])
                        for i, domain in zip(self.dim_cumsum[:-1], self.base_domains)
                    ],
                    dim=-1,
                )
                # res = sdf_values.max(dim=-1, keepdim=True)
                res = torch.max(sdf_values, dim=-1).values[..., None]
                return res

        super(CartesianProduct, self).__init__(
            domain_type="CartesianProduct("
            + ", ".join(d.domain_type for d in domains)
            + ")",
            dim=dim,
            sdf=CartesianProductSDF(),
            bounds=bounds,
            is_main_domain=is_main_domain,
        )

        self.domains = domains

    def _map_to_pre_map_sub(self, x):
        return torch.stack(
            [
                domain._map_to_pre_map(x[..., i : i + domain.dim])
                for i, domain in zip(self.dim_cumsum[:-1], self.base_domains)
            ],
            dim=-1,
        )

    def is_inside(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return torch.stack(
            [
                domain.is_inside_postmap(x[..., i : i + domain.dim])
                for i, domain in zip(self.dim_cumsum[:-1], self.base_domains)
            ],
            dim=-1,
        ).all(dim=-1)

    def is_outside(self, x):  # noqa: D102
        return torch.stack(
            [
                domain.is_outside_postmap(x[..., i : i + domain.dim])
                for i, domain in zip(self.dim_cumsum[:-1], self.base_domains)
            ],
            dim=-1,
        ).any(dim=-1)

    def full_bc_domain(self):
        """Returns the full boundary condition domain for the CartesianProduct.

        Raises:
            NotImplementedError: CartesianProduct does not have a full boundary
                condition domain implemented.
        """
        raise NotImplementedError(
            "CartesianProduct does not have a full boundary condition domain"
        )
