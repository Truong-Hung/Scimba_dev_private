"""Shared helpers of the domains, mapping, physical_models, rom
and dev_guides tests."""

import scimba
import scimba_jax


def sample_cuboid(
    key: scimba.xp.array, n: int, bounds: list[tuple[float, float]]
) -> tuple[scimba.xp.array, scimba.xp.array]:
    dim = len(bounds)
    keys = scimba.random.split(key, dim + 1)
    x = scimba.xp.concatenate(
        [
            scimba.random.uniform(
                keys[i],
                shape=(n, 1),
                minval=bounds[i][0],
                maxval=bounds[i][1],
                dtype=scimba_jax.get_default_dtype(),
            )
            for i in range(dim)
        ],
        axis=-1,
    )
    return keys[-1], x


def sample_cuboid_bc(
    key: scimba.xp.array,
    n: int,
    bounds: list[tuple[float, float]],
    tol: float = 0.0,
    normals: bool = False,
) -> tuple[scimba.xp.array, scimba.xp.array]:
    dim = len(bounds)
    nb_bounds = 2 * dim
    assert (n % nb_bounds) == 0, "n must be a multiple of the number of boundaries"

    def ei(i: int, d: int, left: bool):
        res = [0.0] * d
        res[i] = -1.0 if left else 1.0
        return scimba.xp.array(res)[None, :]

    bc_domains_left = [
        [
            (bounds[j][0] - tol, bounds[j][0] + tol)
            if j == i
            else (bounds[j][0], bounds[j][1])
            for j in range(dim)
        ]
        for i in range(dim)
    ]
    bc_normals_left = [ei(i, dim, True) for i in range(dim)]
    bc_domains_right = [
        [
            (bounds[j][1] - tol, bounds[j][1] + tol)
            if j == i
            else (bounds[j][0], bounds[j][1])
            for j in range(dim)
        ]
        for i in range(dim)
    ]
    bc_normals_right = [ei(i, dim, False) for i in range(dim)]
    bc_domains = bc_domains_left + bc_domains_right
    bc_normals = bc_normals_left + bc_normals_right
    # print(bc_domains)

    bc_samples = []
    bc_normal_ = []
    for bc_domain, bc_normal in zip(bc_domains, bc_normals):
        key, x = sample_cuboid(key, n // nb_bounds, bc_domain)
        bc_samples.append(x)
        bc_normal_.append(scimba.xp.tile(bc_normal, (n // nb_bounds, 1)))

    x = scimba.xp.concatenate(bc_samples, axis=0)
    n = scimba.xp.concatenate(bc_normal_, axis=0)

    if normals:
        return key, x, n

    return key, x


def check_unmapped_surfacic(domain, domain_type: str, dim: int) -> None:
    """Default attributes of a surfacic domain without mapping nor label."""
    from scimba_jax.domains.domain_mapping import DomainMapping
    from scimba_jax.domains.meshless_domains.base import DEFAULT_LABEL_STR_SURFACIC

    assert domain.domain_type == domain_type
    assert isinstance(domain.surface, DomainMapping)
    assert (domain.surface.from_dim, domain.surface.to_dim) == (dim - 1, dim)
    assert domain.parametric_domain.dim == domain.dim_parametric == dim - 1
    assert domain.dim == domain.dim_postmap == dim
    assert isinstance(domain.id_mapping, DomainMapping) and not domain.is_mapped
    assert domain.mapping is domain.id_mapping
    assert domain.surface_o_mapping is domain.surface
    assert (domain.label_str, domain.label_idx) == (DEFAULT_LABEL_STR_SURFACIC, 0)


def check_unmapped_volumetric(domain, domain_type: str, dim: int, main: bool) -> None:
    """Default attributes of a volumetric domain without mapping nor label."""
    from scimba_jax.domains.domain_mapping import DomainMapping
    from scimba_jax.domains.meshless_domains.base import DEFAULT_LABEL_STR_VOLUMETRIC

    assert domain.domain_type == domain_type
    assert domain.dim == domain.dim_postmap == dim
    assert isinstance(domain.sdf, DomainMapping)
    assert isinstance(domain.bounds, scimba.xp.ndarray)
    assert domain.list_bc_domains == []
    assert isinstance(domain.id_mapping, DomainMapping) and not domain.is_mapped
    assert domain.mapping is domain.id_mapping
    assert domain.is_main_domain == main
    assert (domain.label_str, domain.label_idx) == (DEFAULT_LABEL_STR_VOLUMETRIC, 0)


def check_membership(domain, x_in, x_out, x_bc=None, tol=1e-5, postmap=False):
    """``is_inside`` / ``is_outside`` (jax and numpy) on points known inside and
    outside, and ``is_on_boundary`` on points within ``tol`` of the boundary;
    ``postmap``: the ``*_postmap`` variants, on mapped points."""
    import numpy as np

    sfx = "_postmap" if postmap else ""
    inside, outside = (getattr(domain, f"is_{w}{sfx}") for w in ("inside", "outside"))
    inside_np = getattr(domain, f"is_inside{sfx}_np", None)  # no is_inside_np
    outside_np = getattr(domain, f"is_outside{sfx}_np")
    for x, expected in ((x_in, True), (x_out, False)):
        assert bool(scimba.xp.all(inside(x) == expected))
        assert bool(scimba.xp.all(outside(x) != expected))
        x_np = scimba.device_get(x)
        if inside_np is not None:
            assert np.all(inside_np(x_np) == expected)
        assert np.all(outside_np(x_np) != expected)
    if x_bc is not None:
        on_boundary = getattr(domain, f"is_on_boundary{sfx}")
        assert scimba.xp.all(on_boundary(x_bc, 1.5 * tol))
        assert not scimba.xp.all(on_boundary(x_bc, 1.0e-9))
