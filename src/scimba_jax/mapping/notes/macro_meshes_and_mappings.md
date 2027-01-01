# mapping: Mappings, macro-meshes, hierarchies

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Mappings (`mapping.py`)

### `mapped_points`
- For eager callers that want physical positions outside any trace and return
  them as `numpy`: the nodes of a boundary, the positions of a `DofMap`, the
  corners of a locator. Called as is, `local_mapping` evaluates the mapping op
  by op and JAX compiles each op separately.
- Measured on a five-patch FEM container (degree-6 Lagrange mapping) with
  `jax_log_compiles`: 50 compilations of elementary ops (`_lagrange_1d` and
  `forward` of `quad_mappings.py`, a few milliseconds each), 0.46 s, 29 % of
  the whole compilation of the container. Under `jit` it is one compilation.
- `mapping` is an argument, not a capture: a learned mapping carries tracers;
  captured by a closure they would leak out of their trace, passed as an
  argument they go through and the tangent survives. Same rule as
  `_face_geometry_batched` on the mesh side.
- Reserved for eager calls: under a trace `local_mapping` inlines into the
  calling graph and gains nothing from one more `jit` boundary.

## Quad mappings (`quad_mappings.py`)

### Family
- Reference square `[0,1]^2` to physical quad, for block-structured
  macro-cells, ported to JAX from the numpy prototype `aide_mapping.py`:
  `BilinearQuadMapping` (4 straight edges, interior macro-cells),
  `TransfiniteQuadMapping` (3 straight edges and 1 curved, boundary cells).
  A transfinite map curves one edge only; corner cells with 2+ curved edges
  were meant for `ComposedQuadMapping` / `ReferenceTransfiniteQuadMapping`
  (a composition with a reference-square map curving the extra edges). No
  builder, test or example ever constructed them (`Q2QuadMapping` /
  `LagrangeQuadMapping` handle any number of curved edges), and no sibling
  repository uses them: deleted on 2026-10-31.
- `Q2QuadMapping` is the exact geometry of a GMSH 9-node quad. It subsumes the
  bilinear/transfinite/composed family in one symmetric map: every edge is the
  quadratic through its 3 nodes, so any number of curved edges is handled at
  once, with no rotation or case analysis. `LagrangeQuadMapping` generalises it
  to any order (`quad9`/`quad16`/`quad25`, the exact geometry of a GMSH
  order-`p` quad); a higher `p` gives a `p+1` boundary approximation. It is
  also the Q_p hexahedron (see "Curved hexahedra" below).
  `BilinearQuadMapping` stays the cheaper path for straight cells.
- Each forward map is a JAX-differentiable point map `(2,) -> (2,)`, so
  `jax.vmap` / `jax.jacfwd` handle batching and the Jacobian, as the `Mesh`
  machinery expects. Wrap one with `as_invertible_function` or `as_mapping`.
- `LagrangeQuadMapping` uses the tensor node order (row-major `i*(p+1)+j` for
  `(i/p, j/p)`); GMSH's hierarchical order is permuted to it in the mesh
  generators, and the corners are then `[0, p(p+1), p(p+1)+p, p]`.

- `SplinePatchMapping` (2026-10-13): a surface with `forward` (a
  `BSplineSurface`) on a parameter rectangle, so that the patches of a
  `BlockStructuredMesh` carry the exact spline geometry of a flux-aligned
  mesh. The rectangle lets one surface give several patches: a periodic ring
  cannot be one patch (its two `v` edges are the same edge of the same
  macro-cell), it is cut into sectors. Patches cut from one surface meet
  point for point on their common edge (tested to 1e-14).

- `FunctionQuadMapping(function, params)` (2026-10-28): an analytic patch
  map, `forward(p) = function(p, params)`, for geometries no node set
  describes exactly (polar sectors). The function is static (aux_data,
  compared by identity: a module-level function), `params` floats
  (children), so patches of one function share a treedef and one group.
  `macro_mesh_annulus_sectors(r_in, r_out, angles)` builds an annulus (or a
  sector of one, when the angles do not close the turn) cut into exact polar
  sectors; sectors of different widths meet with different angular speeds,
  an affine change of parameter across the interface (the C^1 tests of plan
  S4 use it for weighted extractions). Optional `inverse_function(q, params)`
  (static too): the exact inverse, used by the polar builders (see "Inverse").

### Inverse (plan step T2; restructured 2026-11-02)
- Newton by default in `_QuadMapping`: `inverse(q) = newton(seed(q))`, a
  fixed number `K` of projected Newton steps against the true forward map
  (a few 2x2 solves, ~1e-16, `fori_loop` so the graph does not grow with
  `K`). `seed(q)` is overridable: the default is the analytic bilinear
  inverse through the corners in 2D (`_bilinear_inverse`), the affine map
  through the centre Jacobian in 3D (`_affine_seed`). A child overrides
  `seed` when it has a better start, `inverse` when it has the exact one.
- Who does what:
  - `BilinearQuadMapping.inverse`: exact (the quadratic solve), no Newton.
  - `FunctionQuadMapping.inverse`: exact when `inverse_function(q, params)`
    is given (static like `function`, a module-level function), else the
    default. `_polar_sector_inverse` is the one of `_polar_sector`
    (annulus sectors, polar disk).
  - `FieldPatchMapping.seed`: better of the bilinear seed and the nearest
    image of a grid (see "Inverse of a field mapping").
  - Transfinite, Q2, Lagrange (2D, 3D), Spline, Trilinear: the default seed
    + Newton. Nothing cheaper is exact: the transfinite map has a cubic
    (the elimination of `v` leaves `(q - L(u)) x (Gamma(u) - L(u)) = 0`,
    degree 3), Q2 / Lagrange are polynomial of degree `2p` in `u`, a
    spline has no closed form.
- Measured, Newton steps to reach 1e-12 on random points (2026-11-02), bilinear
  seed vs plain Newton from the centre: transfinite (strong) 4 vs 6, Lagrange
  p=2/p=4 4 vs 5, polar sector 60 degrees 3 vs 5, hexahedron Q2 (affine seed)
  5 vs 6. The seed saves one or two of the eight steps, it does not change the
  fixed-`K` cost model. It also
  FAILS where the patch turns a lot: a polar sector of 300 / 340 degrees leaves
  Newton in the wrong cell for 10 / 183 of 4000 points (the corner
  quadrilateral has nothing to do with the sector), where the centre start
  converges in 8 / 10 steps; a best-of (bilinear, centre) by residual does not
  fix it. Such patches need an `inverse_function` (polar) or a grid seed
  (`FieldPatchMapping`).
- `_bilinear_inverse(corners, q)` (analytic, not clipped): eliminating `v`
  gives `alpha u^2 + beta u + gamma = 0` (2D cross products). Roots from the
  cancellation-free form `t = -(beta + sign(beta) sqrt(disc)) / 2`,
  `u in {t / alpha, gamma / t}`: `gamma / t` stays accurate when `alpha -> 0`,
  so a parallelogram and a near-parallelogram need no linear branch nor
  threshold (the former code switched at `|alpha| <= 1e-12`, absolute).
  `v = (d - u a)_k / w_k` with `w = b + u c`, `k` the larger component of
  `w` (as the former code; a projection `(d - u a) . w / |w|^2` was tried first and
  left 6 points of the bowed JET-like test patch unconverged after 8 Newton steps,
  `test_error_analysis_mapped`: a seed v of 1.0 against 0.57, the two coordinates
  disagree outside the quad). With no real root (`disc <= 0`) both roots are the
  vertex `-beta / (2 alpha)`, as before. Both roots give a `(u, v)`; the one closest to the square is
  kept (the other is the spurious preimage of the quadratic; picks the
  right branch on a clockwise quad too). `disc <= 0` is clamped with a zero
  derivative (safe square root). Degenerate (collapsed) quads: `v = 1/2` where
  `|w|^2` vanishes, non-finite replaced by the centre in `inverse`.
- Accuracy of the exact bilinear inverse (20 000 points, boundary included):
  round-off (`u` error 2e-16 to 1.2e-15) on a generic quad, parallelogram,
  near-parallelograms (`alpha` 1e-8, 1e-13), thin cells (1e-3, 1e-4), a
  wedge, a clockwise quad and a 1e-6-sized quad; 6e-14 on a quad whose corner is
  1e-3 or 1e-6 from collapsing (the map itself is ill-conditioned there, the
  residual is 4e-16), and 1e-13 at an offset of 1e3 (relative). One or two
  Newton steps after it change nothing measurable (they land on the same
  last digits, 3e-16 vs 4e-16), hence `n_newton=0` by default for
  `BilinearQuadMapping`; a polish count stays settable. Cost per batch of
  1e5 points (CPU, jit, 2 threads): 85 ms before (seed + 8 steps), 0.6 ms
  exact (140x); polar sector 100 ms before, 0.6 ms with `inverse_function`.
- Points outside the square. The inverse always returns a point of
  `[0,1]^d` (the contract of the projected Newton). Newton: whatever the
  projected iteration settles on. Exact inverses: the analytic preimage
  clipped to the square (`_project_to_cube`), which is not the same point as
  Newton's when the target is far outside, but identical inside and within
  round-off of the boundary. For a polar sector the angle is measured from
  the middle of the sector, so a point just off either side gets `v`
  just outside `[0,1]` and is clipped to the near end (the cut of `atan2`
  is opposite the sector, never crossed); at the pole `r = 0` the angle is
  undefined, `v = 1/2` and the derivative is zero (finite, not NaN).
- Projection (Newton): the seed is clamped to the reference square and every
  Newton iterate is re-clamped to `[0,1]^d`. A polynomial map like the
  biquadratic quad is a diffeomorphism only on the reference square and has
  spurious preimages outside it: without projection, a mediocre seed can let
  Newton converge to one of those (residual ~0, wrong point). On the square
  the true preimage is unique, so projected Newton locks onto it.
- `_project_to_cube` keeps the derivative near the cube. A plain `clip` has
  derivative zero (or 1/2 at a tie) as soon as the iterate is `1 + 1e-16`:
  measured, the `jacfwd` of the inverse at points ON the boundary of a patch
  (face quadrature points) was not `DF^-1` for Lagrange, Q2, transfinite,
  spline and function patches. Within `1e-9` of the cube the value is the
  clipped one and the derivative that of the unclipped (straight-through);
  farther out it is zero as before.

### The Newton start carries no derivative (2026-11-02)
- `_constant_start` puts a `stop_gradient` on the seed, in `_QuadMapping.inverse`
  (so `FieldPatchMapping` too). The derivative of the inverse is `J^-1`,
  which the Newton steps give whatever the start; the start's own derivative
  adds nothing. It was NaN in reverse mode where the discriminant of the former
  `_bilinear_inverse` was negative: the clamped `sqrt(max(disc, 0))` has an
  infinite slope there, times a zero cotangent from the unselected branch of
  the `where`. A patch that curves away from its corner quadrilateral has such
  points inside it (measured: a 2 x 1 cell wall-fill patch of the JET mesh,
  6 of 32 quadrature points; `jacrev` of `backward` NaN, `jacfwd` finite).
  That is what made `h1_seminorm_error` NaN on the flux-aligned containers
  (see `linear_approximation/NOTES.md`, "Error analysis"). The new
  `_bilinear_inverse` takes the square root of a guarded argument, so its own
  derivative is finite (zero) there; the stop-gradient stays, it is still right
  (the seed is not the inverse).
- An EXACT inverse (Bilinear, `inverse_function`) has no Newton step: its
  derivative is its own, and is `DF^-1` by the implicit function theorem when
  the formula is differentiable. Tested for `jacfwd` and `jacrev` against
  `inv(DF)` on every class (`test_inverse_mappings.py`).
- Forward mode and the values are unchanged.

### Pytree layout: what makes multi-patch batchable
- `ScimbaPytree` puts every array attribute (`coords`, `corners`, `gamma`) in
  the children and leaves only `order` / `n_newton` in the `aux_data`. Two
  patches of the same class and order therefore share a treedef, can be
  stacked, and the assembly is `vmap`-ed over them: one trace for the whole
  group instead of one per patch.
- Wrapping the map in an `InvertibleFunction` destroys that: its `f` / `f_inv`
  are bound methods in the `aux_data`, so two patches differ by the identity
  of two bound methods and no two macro-cells ever group. Hence `as_mapping`
  puts `self` straight into the `Mapping`, which works because a `Mapping`
  only asks its elements for `__call__` and `backward`.
- `BilinearQuadMapping.p0/a/b/c` are properties, not four fields set in the
  constructor: they are pure functions of the corners, and storing them
  multiplied the arrays carried and, above all, the JAX dispatches at
  construction. Measured on the 11 520-cell O-grid disk:
  `MacroMesh.from_lagrange` spent 7.7 s there, one object per macro-cell, each
  paying five tiny conversions where one is enough.
- `_equispaced_nodes` is cached by order: `linspace(0, 1, p+1)` depends only on
  the order and was rebuilt (one JAX dispatch) for each of the 11 253
  macro-cells of a disk.
- `LagrangeQuadMapping._nodes1d` is a pytree child on purpose, although it is a
  function of `order` and could be static. Static lets XLA fold the Lagrange
  denominator, measured not worth it on the real path: about -8 % on the
  assembly trace and about +5 % on the matvec, moving work from compile time to
  run time, the wrong direction now that the Krylov arithmetic dominates at
  size. (An isolated micro-benchmark says -31 %, but it closes over the scheme
  so everything folds; a multi-patch container passes the scheme to `jax.jit`
  as an argument, which cannot fold.) Dynamic also keeps it differentiable, as
  a learned mapping wants.

## Macro-mesh (`macro_mesh.py`)

### Scope
- Turns a GMSH mesh of order-`p` Lagrange quads (each element one macro-cell
  of the block-structured framework) into a `MacroMesh`: node coordinates,
  macro-cell connectivity, one JAX reference-to-physical mapping per macro-cell
  (with its analytic-seed + Newton inverse, T2), and the macro connectivity
  derived from the nodes. It is the geometric foundation of the
  block-structured schemes (macro connectivity of T4, containers of T9).
- Straight cells use the cheap `BilinearQuadMapping`, curved cells the exact
  degree-`p` `LagrangeQuadMapping` (`p=2` quad9, `p=3` quad16, `p=4` quad25):
  a higher `order` gives a higher-order boundary approximation.
- High-level entry points: `macro_mesh_from_points` (closed boundary point
  cloud, optional holes making the domain multiply connected: an annulus, a
  plate with a cutout), `macro_mesh_from_curve` (samples a parametrised curve
  and delegates to `macro_mesh_from_points`), `macro_mesh_from_loops` (loops
  that may be exact circles), `macro_mesh_from_regions`,
  `macro_mesh_rectilinear`, and the O-grid builders.
- `macro_mesh_disk` parametrises the disk boundary directly, so a caller no
  longer writes it by hand (several disk examples under `examples_jax/` did,
  each with its own copy). It is the unstructured counterpart of
  `macro_mesh_ogrid_disk`.

### Pytree layout and value equality
- No marker: the writing places each field. Nodes, connectivity, neighbour
  tables and string lists are built as `numpy` and go to the `aux_data` by
  themselves; `mappings` is a list of `_QuadMapping` with `jnp` leaves, a
  child. It already was one in the mapping itself; `static(None)` used to put
  it back in the `aux_data` one level up, where its `coords` / `corners` became
  compile-time constants and two identical macro-cells no longer shared a
  treedef (so no vmap-able group).
- `_identity`: the macro-mesh lands in the `aux_data` of everything that
  carries it, and JAX compares the `aux_data` to find an executable. Without
  `__eq__`, two macro-meshes built identically differ, so nothing is ever
  reused, neither between two levels of a hierarchy nor between two
  successive builds. `Mesh.tree_flatten` already said so of `ref_quad`
  ("rebuilding an identical mesh keeps the same treedef and JIT caches hit");
  the rule had not been extended beyond the quadrature.
- The key is over the bytes of the nodes and cells, not an approximate
  signature: two geometries differing by one node position trace the same
  graph with other constants, so confusing them would be wrong and silent.
- The key is stored under a `_scimba_` name, which the generic flatten skips:
  as a plain attribute it went into the `aux_data`, and the treedef depended on
  whether the mesh had been compared. Its hash is cached because JAX hashes at
  every dispatch.
- `node_edges` is a property computed on read ("better than storing: store
  nothing"). It is a pure function of `cells`; an order-`p` cell contributes
  `binom((p+1)^2, 2)` pairs (300 at `p = 4`), and the `np.unique` over them
  cost 2.7 s of the 6.2 s the 4-level unstructured-disk hierarchy took to
  build, for a table nothing on the FEM/DG path reads (only the adjacency
  accessors; the graph operators read `cell_edges`). Stored, those bytes sat in the
  `aux_data` JAX hashes at every dispatch, and `_identity` already carries
  `cells`. It is not cached on the instance either (like
  `_mesh_index_arrays`): an attribute set after construction is picked up by
  the generic `tree_flatten`, so the treedef would depend on whether someone
  had read the property.

### Construction cost
- `_build_face_connectivity`: two macro-cells are neighbours across a local
  edge iff they share that edge's two corner nodes (conforming macro-mesh).
  Grouped by sort instead of a `dict` of `frozenset`s keyed per cell and local
  edge: that loop was 4 Python iterations per macro-cell, 137 700 frozensets on
  the 4 levels of the unstructured-disk hierarchy. The sort reproduces it
  exactly, including the emission order (each macro-edge in order of first
  appearance, which the `dict`'s insertion order gave): with a stable sort over
  the flat index `p * 4 + e`, the first of a pair is the cell that met the edge
  first.
- `_build_node_edges`: vectorised and deduplicated on the encoded integer
  `lo * n + hi` (the encoding `_probe_colours` documents: `np.unique` on a 1-D
  array instead of a lexsort on pairs). The previous version looped in Python
  over the cliques: for Q4 cells (25 nodes) `combinations` gives 300 pairs per
  cell, 3.4 million `set` insertions on a disk of 11 253 macro-cells, 3.47 s of
  the 5.58 s of mesh construction.
- `_bilinear_weights` is cached by degree: the same `(p+1)^2 x 4` numbers for
  every cell, rebuilt per cell (a `meshgrid` and a `linspace` per macro-cell).
- `_straight_cells` is batched over cells, term by term in the same order and
  with the same operands as the single-cell test it replaces, so the two agree
  bit for bit: the answer is a `<= tol` comparison, and a reassociated sum
  could flip it on a cell straight to round-off.
- `from_lagrange`: one numpy pass classifies every cell; the Python loop only
  builds the objects, per cell by nature (a mapping is indexed by its cell
  everywhere downstream, `mappings[cell_idx]`).
- `_device_rows`: one `jax.device_put` of the whole stack, unstacked
  afterwards, instead of one conversion per cell. Same values and dtype
  (`device_put` canonicalises as `jnp.asarray`), one dispatch: 0.34 s against
  0.65 s for the 31 365 straight cells of the 4-level unstructured-disk
  hierarchy, transfers waited for. It was what was left of `from_lagrange`
  once the numpy work was batched.

### GMSH
- `_orient_cells_ccw`: GMSH may emit some quads clockwise (e.g. transfinite
  O-grid petals), giving a negative Jacobian; they are reflected across their
  diagonal (`_flip_perm`, swaps corners P1 and P3).
- `_extract_tensor_quads` reads the element's reference node coordinates to
  permute GMSH's hierarchical order into the tensor order, for any order,
  nothing hard-coded.
- `_gmsh_chatter_as_warnings`: `General.Terminal = 0` silences GMSH's log, but
  the 2D mesher writes some diagnostics by a `printf` that bypasses it, and
  they came out in the middle of what the caller was printing. Seen on the
  33 184-cell disk: `WARNING: shrinks.length==shrinks_max=1699`. It is the
  internal cap of the blossom matching (`RecombinationAlgorithm = 3`): the
  recombination stopped before finishing its optimisation. The mesh stays good
  (no triangle, disk area to 8.5e-9), so it is benign, but suppressing it
  would be the silent direction: it is captured and re-emitted by
  `warnings.warn`, attributed, filterable and out of the caller's output.
- File descriptor 1, not `sys.stdout`: `contextlib.redirect_stdout` sees only
  what Python writes, and this message comes from C. Hence also the `flush`
  before the redirection: without it, what Python had buffered goes to the
  temporary file and is lost. The message is joined on one line (a warning,
  not a log).
- `context` identifies the call (the requested size), a precaution against the
  default `warnings` filter, which deduplicates on (message, category, module,
  line): two different meshes giving the same GMSH text would show only one.
  Not observed (on the disk, 1/96 warns while 1/100 and 1/128 are silent), but
  the size in the message makes it impossible and says which mesh warned.
- `_mesh_plane_surface_from_loops`: `build_loops` is the only part that varies
  between builders (how the outer and hole loops are built on the live
  `gmsh.model.occ` kernel: point-cloud spline or segments, exact circle);
  everything after (plane surface, recombination, element order, HighOrder
  optimisation, extraction, wrapping) is shared once.
- `_generate_quads`: curved unstructured meshes can produce a few distorted
  (even tangled) boundary quads; the high-order node placement is optimised to
  keep `det J > 0`.
- `_add_loop` with a list of pieces: each piece gets its own spline and the
  junctions stay sharp corners (an airfoil's trailing edge, a rounded
  rectangle's corners). One tag per distinct point, so the pieces meet exactly
  and the loop closes on the first point; a junction given by both pieces (or
  the closing point given by the last one) is recognised and not duplicated,
  since a repeated point makes OCC refuse the spline.
- `_at_least_two_segments`: without it the full-quad recombination fails
  outright ("1D mesh cannot be divided by 2") as soon as a curve gets a single
  segment. Measured on a 0.2 square at `h = 0.3`, on the 1.2 cm wide MAST-U
  solenoid at 3 cm, and on the 2 mm edges of the MAST-U wall. A region boundary
  has such curves as soon as a coil or a wall is finer than the mesh around it;
  refining the whole neighbourhood down to the smallest edge cost 8x the cells
  on MAST-U. `Mesh.MinimumCurveNodes` does not help: GMSH applies it to curved
  curves only.
- `macro_mesh_from_regions`: where `macro_mesh_from_loops` cuts holes, regions
  stay in the domain (coils, a first wall, material inclusions). The outer
  surface and the regions are fragmented together (`occ.fragment`), so every
  region boundary is a chain of mesh edges and no cell straddles one; each
  cell's region is read from GMSH's bookkeeping, not guessed from coordinates.
  Regions may touch (stacked solenoid modules sharing an edge) but not
  overlap: an overlap becomes its own fragment, owned by the first region that
  lists it.

### Exact circles (`ExactCircle`, `macro_mesh_from_loops`)
- A circular loop given as `ExactCircle` becomes GMSH's native `addCircle`
  rather than a spline fit through samples. A spline through several hundred
  points on a circle already looks exact, but a plane surface bounded by two
  independently fit splines (an annulus's inner and outer loops) can still come
  out measurably distorted once the OCC kernel builds and meshes it, in a way
  neither more samples nor a higher geometric order closes. Removing the fit
  does. Measured on an annulus (inner radius 0.35, outer 1.0) at a fixed ~16
  cells: point-cloud spline (200, or even 800, samples) 4.5 % mesh-vs-domain
  area mismatch; `ExactCircle` for both loops 0.3 %. See
  `examples/examples_jax/fbpinns/gmsh_subdomains_exploration.py`, including a
  coarse `mesh_size` silently meshing straight across a hole (a node landing
  exactly at the domain centre) with the spline fit and not with
  `ExactCircle`.
- `ExactHalfDisk`: the domain of an axisymmetric free-boundary problem in the
  poloidal plane `(r, z)`, the symmetry axis `r = 0` and a far-field arc. Two
  quarter arcs and the axis segment: through its centre a half circle is
  ambiguous, and the point `(r, 0)` settles it.
- `ExactHalfAnnulus`: the poloidal half plane outside a sphere, where an
  exterior axisymmetric problem (a dipole's flux) has a closed form; four
  quarter arcs and two axis segments.

### O-grid builders
- `generate_ogrid_disk_quad`: the canonical block-structured disk, a central
  square and 4 curved petals; `n=1` gives 5 macro-cells (1 straight centre, 4
  curved). Order-`p` geometry gives `p+1` accuracy on the circle.
- `macro_mesh_ogrid_disk(tol=...)`: a cell within `tol` of bilinear gets a
  `BilinearQuadMapping`, cheaper per point but a different pytree from the
  curved cells' Lagrange one. On this disk the centre is straight and the
  petals are not, so the default splits the five cells into two traced
  signatures. A negative `tol` describes every cell with the general mapping
  and gives one (the plan's O3 remedy). It pays only together with a model
  that is the same on every patch (`EllipticDGscheme`'s `boundary_scale`):
  measured on this disk, either alone leaves two groups and is slightly slower;
  both together take the DG residual trace from 7.2 s to 5.0 s.
- `macro_mesh_rectilinear`: every rectilinear simple polygon (L-shape,
  backward-facing step, staircase, cross) induces a grid from the distinct `x`
  and `y` of its corners; the grid cells whose centre is inside are the blocks,
  one straight `BilinearQuadMapping` each (order 1: a rectilinear block has no
  curvature to gain from a higher order), shared nodes giving a conforming mesh
  for free. Not a minimum-rectangle decomposition, but automatic and always
  valid. It is a fact about the rectilinear class, unrelated to NURBS or
  curved geometry; it generalises `example_macro_mesh_lshape.py` /
  `example_macro_mesh_step.py`.

## Hexahedral macro-mesh (`hex_macro_mesh.py`, 2026-10-12)
- The 3D input of the block-structured machinery. A subclass of `MacroMesh`
  rather than a branch inside it: the fields the block mesh reads are the
  same (`dim`, `order`, `cells`, `interface_faces`, `neighbor_patch`,
  `cell_mapping`, value equality on node and cell bytes), and the 2D class,
  its GMSH builders and its CCW orientation stay untouched.
- Cells in tensor order `4 i + 2 j + k` for the reference corner `(i, j, k)`,
  the 2D convention `i (p+1) + j` one dimension up; macro face `f` is
  `(axis, is_max) = (f // 2, f % 2)` (west, east, south, north, bottom,
  top). `neighbor_edge` holds the neighbour's face; `neighbor_reversed` is
  all False, a 3D face having eight orientations that the block mesh reads
  off the shared corners.
- Adjacency: the 2D grouping (`_build_face_connectivity`) with four corners
  per face, keyed on the sorted corners encoded in one int64 (`np.unique` on
  a 1-D array), falling back to `np.unique(axis=0)` when `n_nodes^4` would
  overflow. Same emission order (first appearance).
- `from_hexahedra` mirrors a cell with a negative Jacobian along its first
  axis (the 2D `_orient_cells_ccw`), so every patch has a positive Jacobian.
- `TrilinearHexMapping` subclasses `_QuadMapping` for `as_mapping` and the
  pytree layout (corners in the children: two patches share a treedef and
  group). Inverse: affine seed through the centre Jacobian, then the shared
  projected Newton (`_newton_inverse`, clipped to the unit cube).
- `macro_mesh_box(blocks, rotations=..., warp=...)`: a box cut into
  `blocks` patches; `rotations` gives each patch a rotation of its local
  frame (`CUBE_ROTATIONS`, the 24 proper rotations of the cube, as corner
  permutations), which is how the tests exercise all eight face
  orientations; `warp` moves the macro nodes (non-affine patches).

### Curved hexahedra (2026-10-12)
- No new mapping class: `LagrangeQuadMapping` is the tensor product over the
  length of the reference point, so the same class is the Q_p quadrilateral
  and the Q_p hexahedron (node order first axis slowest, the order of
  `UnstructuredMesh`, `refine_lagrange_cells` and `local_lagrange_basis`). In
  2D the 1-D bases are evaluated first and multiplied as before: the jaxpr of
  `forward` and `inverse` is identical, checked by comparing the printed
  jaxprs against the former code, so 2D results are bit for bit and the
  compiled code is the same (O-grid disk, C0 and DG Q2 at 16 cells per patch:
  residual, solution, forward and inverse images `array_equal`).
- The inverse is `_QuadMapping.inverse` for both dimensions; the seed is the
  only branch on the (static) dimension: analytic bilinear in 2D, affine
  through the centre Jacobian in 3D (`_affine_seed`, what
  `TrilinearHexMapping.inverse` did, which now inherits it). Measured on the
  most curved cells (one macro-cell per block of the ball, the shell, the
  cylinder), points inside and on faces, edges and corners: round trip
  1.6e-15 (Q2), 3.0e-15 (Q3) with the default 8 Newton steps; 4 steps leave
  4e-7 on the Q3 shell, hence no lower default.
- `physical_corners` keeps the 2D counter-clockwise order (what
  `_bilinear_inverse` reads) and gives the tensor order in 3D (what
  `TrilinearHexMapping` gives).
- `HexMacroMesh` takes `order` like `MacroMesh` (same constructor signature)
  and has the same `from_lagrange(points, cells, order, tol)`: a cell within
  `tol` of its trilinear interpolant gets a `TrilinearHexMapping`, the others
  a `LagrangeQuadMapping`; negative `tol` puts every cell on the Lagrange map
  (one traced group, as `macro_mesh_ogrid_disk`). `from_hexahedra` is its
  `order = 1` case. Adjacency and orientation read the 8 corners through
  `_tensor_corner_indices`; the mirror is the reversal of the first lattice
  axis (`_mirror_perm`), the former `[4..7, 0..3]` at `p = 1`.
- `refine_macro_mesh` builds the fine level with `type(mesh).from_lagrange`,
  so `mesh_hierarchy` refines a `HexMacroMesh` into 8 with no other change
  (2D still goes through `refine_lagrange_quads`, unchanged). The nesting
  argument of 2D holds per axis: a fine node is the parent's map at the
  sub-cube point to 2e-16, per parent the 8 children's volumes sum to the
  parent's to 1e-16, seam gap 1e-16 (ball and shell, Q2).

### Curved hexahedral builders (`hex_macro_mesh_from_maps`)
- One analytic map `[0,1]^3 -> R^3` per block, numpy, sampled at the Q_p
  nodes of `n^3` sub-cubes. No GMSH: the 3D O-grid needs transfinite volumes
  that the 2D generator does not have, and the exact maps are a few lines.
- Corners are identified by position (KD-tree pairs within `1e-9` of the
  extent, connected components), every other node by the topology
  (`number_lattice_nodes`, keyed by corner ids), and the copies of a shared
  node are then compared: a mismatch above `1e-9` of the extent raises, so
  two blocks that do not meet node for node cannot be glued silently.
- The O-grid petals blend linearly, along their first reference axis, from a
  face of the central cube to the sphere through the gnomonic projection
  `c / |c|` with `c` on the cube face. Gnomonic and equispaced, not
  equiangular: the petal's inner face is then affine in its reference
  coordinates and meets the trilinear centre node for node (an equiangular
  `tan` parametrisation would put the inner face nodes off the cube's). The
  shell uses the same petals between two spheres, the cylinder the 2D
  petals times `[0, height]`.
- A block whose frame is left-handed (the petals on the negative faces) is
  mirrored on its sampled nodes before numbering (`_negative_hexes`).
- Measured, ball volume error at n = 1, 2, 4, 8 macro-cells per block edge:
  Q1 2.6, 9.8e-1, 3.0e-1, 7.8e-2 (rate -> 1.9); Q2 1.1e-1, 4.6e-2, 2.6e-3,
  1.7e-4 (1.3, 4.1, 4.0); Q3 1.1e-1, 2.3e-3, 4.6e-4, 3.2e-5 (5.6, 2.3, 3.9).
  Same rates on the shell and on the boundary area. Q2 gains one order on the
  volume. n = 1 to 2 is pre-asymptotic: over a whole cube face the sphere is
  symmetric about the face centre, the odd error terms cancel, and the Q2
  radial error is lower at n = 1 (1.5e-2) than at n = 2 (2.1e-2). The
  isolated interpolation error of one petal map is regular (rates 2.0, 3.0,
  2.8, 3.0 for Q2): the mesh adds nothing.
- Construction: 0.3 s for the 448 cells of the ball at n = 4 (cold), 0.01 s
  warm; the one-cell-per-block meshes are instantaneous.

## Mesh hierarchies (`mesh_hierarchy.py`)

### Exact nesting
- Second GMSH entry point next to `macro_mesh.py`: `k` `MacroMesh` levels that
  refine one another by a factor 2, plus the fine-to-coarse cell relation. Only
  the coarsest `mesh_size` is given; level `k` has cells of size
  `mesh_size / 2**k` and `4**k` times as many.
- GMSH is called once, for the coarsest level; every finer level splits each
  quad into 4 in reference space. For an order-`p` Lagrange quad, the
  restriction of the geometry map to a sub-square of `[0,1]^2` is again of
  bidegree `p` (composition with an affine change of variables preserves the
  bidegree), so the degree-`p` child interpolant through the resampled nodes
  is the parent map restricted. Measured on the order-3 O-grid disk and an
  order-3 GMSH disk: child nodes on the parent map to `4e-16`; per parent, the
  4 children's areas sum to the parent's to `1e-15` relative; every fine
  centroid inverts inside its declared parent with residual `<= 6e-16` (unit
  tests). Consequences: the parent-children relation is free and exact
  (`children_of[c] = 4c+0..3`), and a curved boundary stays exactly on the
  coarse-level polynomial boundary.
- That last point is a limitation: refinement never re-queries the CAD, so the
  boundary error is frozen at the coarsest level. On the unit disk at
  `order=3`, `mesh_size=0.7`, the max distance between the discrete boundary
  and the circle is `1.9e-3` at levels 0, 1 and 2, whereas remeshing
  independently at `h/2`, `h/4` gives `7.7e-4` then `4.8e-7`. Nested levels and
  a converging boundary are incompatible. `gmsh.model.mesh.refine()` picks the
  other side: on the same disk its new boundary nodes land on the circle
  (`1e-16`), hence `4.9e-2` away from the coarse edge they subdivide; the
  children stick out of their parent, and the parenthood must be recovered
  afterwards. Multigrid needs the nesting.
- `MacroMesh.from_lagrange` replaces a cell within `tol` of bilinear by a
  `BilinearQuadMapping`, independently on each level, so on a nearly straight
  cell the two levels' maps can disagree by up to `tol` (measured `1e-12` on
  the O-grid centre with the default `tol=1e-10`). `tol=0.0` keeps the exact
  degree-`p` map everywhere, and the mappings then nest to `1e-15`.
- Node ordering inside a cell is the tensor order of `macro_mesh`
  (`i*(p+1)+j` for `(i/p, j/p)`), and the 4 children are emitted in the same
  order.

### Refinement (`refine_lagrange_quads`)
- Each cell's `(p+1)^2` nodes are resampled onto the `(2p+1)^2` grid of its
  reference square through its degree-`p` interpolant; the 4 children are the 4
  overlapping `(p+1)^2` sub-blocks. No geometry is lost; a curved edge stays on
  the same curve. The interpolant reproduces the coarse nodes at the even/even
  positions, which are copied verbatim so reuse is bit-exact.
- Conformity is topological: nodes on a coarse edge are keyed by the edge's
  two corner ids plus their position along it (measured from the smaller
  endpoint, so both sides build the same key), so neighbours get the same node
  index. No coordinate matching, no tolerance.
- (Superseded 2026-10-12: the split is now `refine_lagrange_cells`, below.)
  Numbered in one numpy pass, with the numbering the per-cell loop produced,
  node for node: the flat order `(cell, side, position)` is the order the loop
  walked, so "new node" still means "first occurrence of this key", cells take
  their block of ids in order, and a cell's shared nodes come before its
  interior ones. The loop was 4 sides x p positions of pure Python per
  macro-cell.
- `max_seam_gap`: over all nodes shared by two coarse cells, the largest
  distance between the two cells' evaluations. A pure round-off measure (0 in
  exact arithmetic); above ~1e-12 the coarse mesh was not conforming.
- The hierarchy's host Lagrange rows (formerly `_lagrange_matrix`) and the
  traced 1D functions of `LagrangeQuadMapping` (formerly `_lagrange_1d`) are
  `lagrange.rows` and `lagrange.node_values` (same equispaced nodes); see the
  rationalisation note below.

### Any dimension (`refine_lagrange_cells`, `unstructured_mesh_hierarchy`, 2026-10-12)
- `refine_lagrange_cells(points, cells, order, dim)` splits each cell into
  `2**dim` (quads into 4, hexahedra into 8): resampling on the `(2p+1)^dim`
  lattice (one tensordot per axis), coarse nodes copied verbatim, and shared
  nodes numbered by `number_lattice_nodes` with `k = 2p` (keyed by coarse
  corner ids and multilinear weights, so a face seen through any of its 8
  symmetries gets one set of nodes; see `meshes/NOTES.md`). Child `a` (bits,
  first axis slowest) is fine cell `2**dim * c + a`, the `2a+b` order in 2D.
- `refine_lagrange_quads` now delegates to it: same fine cells, node for node
  in coordinates (checked to 4e-16 at p = 1, 2, 3), same `children_of`, and
  faster: on a 150 x 150 grid, 36 -> 22 ms (p = 1), 91 -> 49 ms (p = 2),
  239 -> 84 ms (p = 3). The global node NUMBERING differs from the per-cell
  loop's (the previous note promised it node for node); no test or caller
  pinned it (mesh hierarchy, nested transfer, multigrid, Maxwell MG, block
  Schur, Navier-Stokes preconditioners and the NO graph tests pass).
- `unstructured_mesh_hierarchy(mesh, n_levels)`: a `MeshHierarchy` whose levels
  are `UnstructuredMesh` (same quadrature, degree, storage), so
  `build_hierarchy_nested` takes it unchanged; it is how 3D hexahedral meshes
  (generic or `tensor_mesh` products) get geometric multigrid. `children_of`
  reads the child count off the table instead of assuming 4.
- Named boundary sides and regions follow the refinement (`_inherit_groups`,
  2026-10-12): a Gmsh mesh's Dirichlet side had to be renamed by a predicate
  on every level, which a side without a simple geometric description (a
  tokamak wall segment) does not have. No geometry is read: a child keeps
  its parent's reference frame, so the children on local face `2 axis + far`
  of a cell are those with bit `axis` equal to `far`, on the same local face,
  and the fine face index is a table lookup on `(cell, local face)`. Checked
  in `test_gmsh_io` (twice the faces in 2D, the side midpoints still on their
  side, four times the region cells).

### `MeshHierarchy`
- Pure geometry with no dynamic leaf, guaranteed by the role axis, not the
  storage: the levels are children (their mappings carry `jnp`; left in the
  `aux_data`, all the levels' geometry would become a compile-time constant one
  level above `MacroMesh`), the parent tables (integer `numpy`) and seam gaps
  (Python floats) go to the `aux_data` by themselves. Only plain lists and
  arrays are stored: the `aux_data` round-trip rebuilds tuples as plain tuples,
  which would strip the `Refinement` named fields.
- `children_of` is inverted from `parents` rather than stored: stable, and
  correct even if the child emission order changes.
- `mesh_hierarchy_ogrid_disk`: a curved-boundary hierarchy whose coarsest level
  is a hand-controlled O-grid instead of an unstructured GMSH mesh.

## `ReparametrisedMapping` (`reparametrised.py`, 2026-11-13, spline de Rham phase P2)

- `F o phi`, `phi` piecewise affine per axis (`phi(k / n) = b_k`), written with `searchsorted` and
  gathers: torch has no `xp.interp`, and the slope in a cell is the autodiff derivative. The breaks
  are host numpy (static), read back by `mesh_breaks(mesh)` to compute the spline rows.
- `reparametrise` returns the mapping unchanged on exactly uniform breaks (bit-identity of the old
  path). It wraps the first element of the `Mapping`, so `F_n o ... o F_1 o phi`.
- A graded hierarchy is nested only if its breaks are `g(k / n)` for one function `g`
  (`graded_breaks`): the breaks of `n` cells are then a subset of those of `2 n`.

## Segment macro-meshes (`MacroMesh.from_segments`, 2026-11-13, spline de Rham P3)
- Adjacency given as `Segment`s (partial sides, T-junctions, self-interfaces); vertices by union-find
  over segment ends, each checked to be one physical point. Whole-edge meshes refill the corner-node
  fields (`as_segments()` turns any corner-node mesh into one); `require_whole_edges` makes the
  one-neighbour readers refuse partial segments. `segments` and `macro_breaks` enter the identity key.
- `ReparametrisedMapping(F, breaks, caps)`: continuity caps per interior break (C^0 lines), kept
  even on uniform breaks (`reparametrise` returns the bare map only without caps).

## Lagrange functions from `scimba_jax/lagrange.py` (2026-11-18, audit batch G)
- `LagrangeQuadMapping` evaluates `lagrange.node_values(t, self._nodes1d)`,
  the masked quotient it wrote itself: same jaxpr, same bits, and `_nodes1d`
  stays a pytree child (reason above). `Q2QuadMapping` uses
  `lagrange.values(t, 2, "axpy")` in its GMSH permutation (1.1e-16 off the
  former hand expansion). `refine_lagrange_cells` reads `lagrange.rows`, the
  former `_lagrange_matrix` formula (bit-identical); `_bilinear_weights` /
  `_trilinear_weights` are Q1 `tensor_rows` at the `lattice`
  (bit-identical: `(t - 1) / (0 - 1)` is `1 - t` exactly); the field
  mappings' Lagrange monomials come from `lagrange.monomial_coefficients`
  instead of `inv(vander)` (exact to 5e-16, the inverse was 1.4e-12 off at
  p = 7).

## O-grid tube of variable radius (`macro_mesh_ogrid_tube`, 2026-11-29)
- For the 3D aneurysm (FEM reference of the PINN steps): the 5 blocks of
  `macro_mesh_ogrid_cylinder` per segment of `[0, L]`, the unit O-grid disk
  point `d` sent to `(c(z) + R(z) d, z)`. Consecutive segments share their
  section, so `hex_macro_mesh_from_maps` finds a conforming mesh with no
  extra code; `radius` and `center` are plain numpy callables (the geometry
  object `FusiformAneurysm3D` gives numpy for numpy input).
- The geometry degree, not the segment count, sets the wall error: refined
  levels split a macro-cell on its own Lagrange map, so the coarsest level's
  interpolant is the wall at every level. Volume error of the aneurysm
  (`R = 1 + 0.6 exp(-((z-4)/1.5)^2)`, `L = 10`): 1.18e-2 at degree 2 for 10
  or 20 segments alike (the quadratic quarter circles of the O-grid), 1.30e-2
  at degree 3, 6.5e-4 at degree 4. The FEM example uses degree 4; Q2/Q1
  spaces on degree-4 cells need nothing special.

## O-grid disk with given rows (`generate_ogrid_disk_rows`, `concentrated_rows`, 2026-11-27)

A radial grading of the O-grid disk for a resonant layer (resistive tearing at `q = 2`, scimba-plasma `linear_mhd`).
- Built without GMSH: GMSH's transfinite curves take a progression or a bump, not given breaks, and its blocks' rows are not
  circles (`(1 - eta) S(xi) + eta A(xi)` between the square's edge and the arc: at the radius of a resonant surface a row
  wanders by the square's size). Here every outer row is the circle of its given radius, the vertices uniform in angle on
  the rays through the square's edge vertices (the square's edges tan-spaced), the first layer joining the square to the
  first circle along the rays. So the first row must lie beyond the square's corners (`> inner sqrt(2)`): a small square.
- Nested as every macro-mesh: the grading is the coarsest level's; each level splits every row in two in the reference
  cell (the fine rows inside a coarse one are the reference midpoints, not new circles). The GMSH path is unchanged
  (`rows=None`).
- `concentrated_rows`: the quantiles of `1 + (ratio - 1) exp(-((r - c) / w)^2)`, so the spacing at `c` is about `ratio`
  times smaller. Measured (test): order 2, `n = 2`, 5 rows: area 3.1391 (the quadratic arcs over 45 degrees).
