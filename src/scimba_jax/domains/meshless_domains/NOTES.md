# domains/meshless_domains: design notes

Docstrings say what the code does; this file says why.

## Holes (`base.py`)
- `is_inside` / `is_outside` / `is_on_boundary` go through `_holes`: the
  points are mapped once for all the holes that are not mapped themselves
  (a mapped domain with an unmapped hole). The three copies of the loop it
  replaced each reset their cached mapped points at every hole.

## Boundary domains (`base.py`)
- `_get_all_bc_domains`: the first call for a domain with no user-registered
  boundary (the common case, `add_bc_domain` never called) computes
  `full_bc_domain()` once and registers it with `add_bc_domain`, as if the user
  had; later calls take the `has_bc_domain` branch. Safe because
  `full_bc_domain()` is a pure function of `bounds` / `center` / etc., which
  never change after construction, and it matches what `set_mapping` /
  `del_mapping` assume: both update `list_bc_domains` in place, which only acts
  once boundary domains are cached there.

## Example domains (`examples_domains.py`)
- Catalogue: `Flower2D` (`r = R + a cos(nθ)`), `Heart2D`, `Squircle2D`
  (`|x/a|^p + |y/b|^p < 1`), `Rosette2D` (`r = R |cos(nθ)|`, rose curve),
  `Batman2D` (`F = max(y - upper(x), lower(x) - y)`), `Star2D`
  (`r = R + a cos²(nθ)`, pointed star), `Annulus2D`, `Ellipse2D` (stretched,
  off-centre circle), `Fish2D`.
- `Rosette2D(smooth=True)` uses `cos²`, always >= 0, a single connected region
  whose boundary is smooth everywhere: better for PINN normal sampling than the
  `|cos|` form, whose boundary has corners (non-differentiable normals).
- `Fish2D` is built like `Batman2D`: `upper`/`lower` are sums of 1-D bumps of
  `x` (an ellipse arc for the body, triangular tents for the fins), nose
  towards +x, tail towards -x. Each part is a `(center, half_length,
  half_height)` tuple; the tail bump is shared by `upper` and `lower`
  (symmetric tail fin), the dorsal fin is added to `upper` only and the pelvic
  fin to `lower` only.

## Boundary normals point out of the domain (2026-10-31)
- One convention: `compute_normals` returns the normal out of the domain the
  piece bounds, on every piece. The doc audit found inward normals on
  `Heart2D` (clockwise from the top), `Fish2D` "upper", every `Batman2D`
  piece and the `Annulus2D` inner circle; a Neumann or Robin residual with
  the outward normal had the wrong sign there. Fixed by running the curves
  counter-clockwise (no special-casing of the normal itself).
- A piece that bounds the domain from the other side is `reversed()`: a
  shallow copy with `normal_sign = -1`. The Annulus inner circle, and every
  hole piece returned by `get_all_bc_domains()` (the hole's own pieces keep
  the hole's outward normal, which points into the main domain; seen from
  the main domain they point into the hole). Copies, so the hole itself,
  used alone, keeps its own convention.
- `_bump_ellipse` (Fish body): `sqrt(clip(s, 0))` has a NaN derivative where
  `s <= 0`, so the tail normals were NaN; evaluated with a double `where`.
- Test: `tests/test_jax/domains/test_boundary_normals_outward.py`, every
  domain of the catalogue, `sdf(x + 1e-3 n) > 0` on >= 90 % of the sampled
  points of each piece (corners and cusps have no normal; an inward piece
  fails everywhere).

## Boundary elements need concrete bounds (`full_bc_domain`)
- `Segment1D.full_bc_domain` (and the `dim <= 1` branch of
  `HypercubeND.full_bc_domain`) calls `.item()`, which needs `self.bounds` to
  be concrete, true whenever it runs outside a `jax.jit` / `jax.lax.scan`
  trace. Callers that may invoke it repeatedly from inside such a trace
  (`TimeDiscreteCollocationScheme`, or anything that rebuilds an
  `AbstractPhysicalModel` inside a `jax.lax.scan`) must trigger it once eagerly
  beforehand; `VolumetricDomain._get_all_bc_domains` caches the result so it
  never runs a second time.

## `DomainMapping` (`../domain_mapping.py`, 2026-10-03)
- The batched and pointwise evaluators are computed on call (`vmap`, and
  `jacfwd` when no Jacobian is given) instead of eight private attributes built
  in `__init__`.
- `affine(matrix, shift, inverse)` is the one affine mapping; `rectangle`,
  `hypersquare`, `rot_2d` and `rot_3d` are built on it (rotations inverted by
  the transpose). `identity` and `minus_identity` stay plain functions: as an
  affine map they would add a matrix product, and a dtype promotion, to every
  unmapped domain.
- No `jit` in the class: since the samplers run under `jit`, mappings are
  evaluated inside it; the remaining eager calls (plots, tests) are rare.

## Tubes of variable radius (`domains_3d.py`, 2026-11-29)
- `VariableRadiusTube3D(length, radius, center)` and its aneurysm
  `FusiformAneurysm3D`, the meshless side of the 3D aneurysm (the FEM side is
  `macro_mesh_ogrid_tube`, built from the same `radius` / `center`).
- Chosen over a cube mapped onto the tube (`DomainMapping` + `set_mapping`):
  the sampler draws uniformly in the PRE-map box, so a mapped cube gives a
  density `1 / det J`, non-uniform twice (the square-to-disk map and the
  `R(z)^2` scaling of the section, fewer points in the bulge where the flow
  separates). Rejection in the bounding box is uniform in volume; measured
  share of points in `3 < z < 7` 0.486 against a volume share 0.484 (20 000
  points), acceptance about 0.3.
- Signed distance: `max((rho - R) / sqrt(1 + R'^2), -z, z - L)`. The wall term
  is the distance to the tangent cone, first order on a curved wall; the
  sign is exact, which is all `is_inside` and the sampler read. `R'` by
  `scimba.grad` of the pointwise radius.
- Boundary pieces: the wall parametrised by `(theta, z)` (`(d/dtheta) x
  (d/dz)` is outward), the inlet and outlet disks lifted from `Disk2D` (the
  inlet `reversed()`). Wall points are uniform in `(theta, z)`, hence a
  density `1 / (R sqrt(1 + R'^2))` per unit area; documented, not corrected.
- `radius` / `center` accept numpy (host set-up, the FEM mesh) and JAX
  (traced). The base class keeps the callables private (`_radius`,
  `_center`) and exposes them as methods: a public attribute of the same
  name shadowed the subclass method (`'NoneType' object is not callable`).
- Stretch (`lambda`) acts on the bulge width only: the tube length, the inlet
  and outlet planes and the inlet radius are those of the reference geometry,
  so a transfer between geometries changes the bulge alone (a stretch of the
  whole `z` axis would also move the outlet and change the entry length).
