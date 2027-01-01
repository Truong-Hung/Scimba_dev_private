# linear_approximation/meshes: Cartesian, rectilinear, product meshes

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Cartesian mesh (`mesh.py`)

### Index tables
- `_mesh_index_arrays` is fully determined by `(dim, n_cells)` and cheap in
  numpy (~ms), so it is recomputed on demand, deliberately not cached per
  mesh signature (megabyte-scale arrays), and kept out of the `aux_data`
  (where it used to sit as giant Python tuples, rebuilt and re-compared at
  every jit boundary). Side names are those of the meshless domains, so a
  boundary condition names its side instead of describing it geometrically.
- Index tables are properties derived from `(dim, n_cells)`, so a pytree
  round trip has nothing to rebuild. The per-dimension fast paths are chosen
  at the call (1D: trivial arithmetic, no `unravel_index`, `fori_loop` or
  Nanson; 2D Cartesian: direct arithmetic, no `fori_loop`, `unravel_index`,
  `ravel_multi_index`; higher-dimensional Cartesian: skip only Nanson). They
  used to be bound on the instance: attributes a round trip had to rebind
  and that the generic flatten would have carried as `aux_data`.
- Topology caches (`_scimba_index_arrays`, `_scimba_storage_neighbours`,
  `_scimba_faces`) are declared in `_scimba_static_caches`: on torch the
  object a flatten rebuilds inside a compiled function receives them (an
  empty cache there meant numpy that torch.compile traces as tensors).
  The volume storage also keeps the physical weights and the centroids
  (`_store_vol_wts`, `_store_centroid`): recomputed at every residual, they
  were most of an eager torch time step.
- `_storage_neighbours` is recomputed from the topology: held in the
  `aux_data` it needed a hashable wrapper and had to be read back as numpy
  by every consumer. NumPy because `preconditioners.py` does
  `np.array(mesh._store_int_nb[0])` at setup to build its colouring
  (`face_neighbors_numpy` guarantees concreteness inside a trace). Gated on
  `stores_faces`, not `storage`: in `"volumes"` mode the flag is truthy with
  no face stored, and neighbour tables made the DG believe face weights were
  stored (`None is not a valid value for jnp.array` at the bottom of the
  flux assembly).
- `face_neighbors_numpy`: the block-Jacobi preconditioner builds face lists
  with `np.where` and a Python loop. The `jnp` version works only outside a
  trace: JAX stages operations, so even with a concrete input the result is
  a tracer inside a `jit` and `np.array()` raises, which forbade jitting a
  whole preconditioned solve. A separate method because making the shared
  one switch on input type broke the assembly (two DG tests, measured).
  Beyond 2D it runs the general path under `ensure_compile_time_eval`.
- `face_logical_points` is NumPy: mesh-building geometry (face pairings,
  interface topology, index tables) is combinatorial, paid once, never
  differentiated. In JAX each tiny op is a trace and a compilation with
  shapes that change with the mesh, so nothing is reused across multigrid
  levels: on the mixed-refinement 5-patch disk, 4 levels, 4.6 s per level,
  14.9 s of a 33.5 s setup, for 0.05 s of arithmetic; worse on GPU. The
  mapping (a user object, maybe a network) stays in JAX, asked once for all
  points. `searchsorted` replaces the masked loop of
  `_face_fidx_to_face_midx_and_face_type` since the strides are sorted.
- `_1d_find_cell_index` used to keep only the first point's index, silently
  evaluating a whole batch in one cell; every batched caller
  (post-processed evaluation, plotting) was wrong or hit a vmap rank error
  (see the CLAUDE.md trap on the 1D/2D fast paths).
- The four LOGICAL 2D fast paths (`_unit_hypercube_to_cell`,
  `_unit_hyperplane_to_face`, `_face_fidx_to_neighbors_fidx`,
  `find_cell_index`, which inverts the mapping itself) are taken for every 2D
  mesh, mapped or not (2026-10-04). They were gated on `is_identity_mapping`,
  so every curved patch went through the nd `fori_loop`/`unravel_index`
  decode: on the 5-patch disk DG residual, jaxpr equations 4 997 -> 4 251
  (stored faces) and 6 192 -> 5 092 (not stored), first call 0.63 -> 0.51 s
  and 0.82 -> 0.58 s, run time unchanged, residual identical to 13 digits.
  Weights and normals keep the identity gate: they do read the mapping.
- `locate` inverts the mapping once and derives the cell from that logical
  point (`_cells_from_logical`). It used to call `find_cell_index`, which
  inverts too: no gain under `jit` (XLA merged the two, 18.9 vs 18.8 ms for
  20 000 points on a curved patch), kept for clarity and eager callers.
- `locate` exists so that callers do not branch: asking
  `hasattr(mesh, "locate")` and falling back is the duck typing the codebase
  was bitten by (`unit_cell_quad_points` read "can expand its inverse" as
  "wants unit points", and 52 tests failed when the two came apart). Same
  interface on every mesh.
- `BlockStructuredMesh.locator()` builds and caches the block locator without
  locating anything (2026-11-01). A block-structured scheme used to build it
  by locating one dummy point eagerly: `vmap(locate_one)` outside `jit`
  compiles every operation of the inverse map, 316 programs and 6 s on the
  80-patch JET flux-aligned mesh, for a result nobody read.
- Commented-out old functions (`_local_weights`, `_batched_full_*`,
  `evaluate_quad_*`) were removed on 2026-10-03.

- `faces_stride_static` (a `scimba.static_value`): the face strides as
  Python ints, for the comparisons and sizes of the face lookups
  (`_2d_face_fidx_to_neighbors_fidx`...). `int(self.faces_stride[1])` is a
  data-dependent integer when torch compiles a DG step (dynamo traces numpy);
  it never showed before because no compiled site read faces (2026-10-26).
  `_face_fidx_to_face_midx_and_face_type` builds its strides and cell counts
  from `faces_stride_static` / `n_cells_static` too (2026-10-27): read from
  the numpy tables under a torch.func transform of a compiled FEM site (the
  flux conditions of a cell assembly), dynamo made a tensor whose guard
  failed on its own frame ("dispatch key set mismatch", FuncTorchGradWrapper).

### Storage modes (`StorageModes`, `normalise_storage`)
- A mixin: `Mesh` and `UnstructuredMesh` are unrelated `ScimbaPytree`s and
  `BlockStructuredMesh` is a plain container, but all must read the same
  mode the same way; written three times, one would forget a mode.
- `False`, never a `"none"` string, means "store nothing": every non-empty
  string is truthy. Truthiness is the wrong question anyway: `storage ==
  "volumes"` is truthy while no face is stored, which is how the flux
  assembly once got a `None` where it expected a table. Ask `stores_faces` /
  `stores_volumes`.
- `None` means not set, distinct from cut: an unset mesh lets schemes
  request what they read; an explicit `False` refuses. Without it,
  `storage=False` meant nothing (the first attached scheme re-lit it), and
  the benchmark could not measure the absence of storage.
- `request_storage` is monotone: a mesh can carry several schemes
  (multi-space), and a scheme withdrawing what it does not read would starve
  its neighbour. The scheme decides because the benefit depends on the
  reader: on the 100 000-DOF benchmark, `all` versus nothing, DG wins (-12 %
  to -9 % total; 69 % of its residual is in the faces) and CG-FEM loses
  (+8 % to +29 %; no interior face flux).
- A learned mapping gets no storage (`_mapping_is_trainable`): stored tables
  would be those of the initial mapping and the gradient would not flow
  through them, wrong with nothing raising. Measured on
  `dgelliptic_mapping_1d.py` (layer at x = 1): with storage training stalled
  at loss 1.42 with cells packed at x = 0.04; without, loss 2.2e-3 and the
  smallest cell at x = 0.996. Storage came with commit 81a33c2c and broke it
  silently for a month. The import is local: the partition lives in the
  nonlinear package, which imports the meshes.
- `_mapping_fingerprint` is a copy of the leaves, deliberately not a hash:
  two mappings hashing alike would silently keep stale geometry. Costs a few
  hundred floats. `None` inside a trace (tracers), where `refresh_storage`
  recomputes. An unknown fingerprint must mean "recompute", never "assume
  unchanged". The fingerprint is a `_scimba_` cache outside the pytree: in
  the `aux_data`, every optimiser step moving the mapping would change the
  treedef. Lost at a round trip on purpose (then `refresh_storage`
  recomputes, since the carried tables may be exactly what is stale).
- `refresh_storage`: move the mapping (r-adaptive step, learned mapping after
  an optimiser step) and every stored weight, point, normal and Jacobian is
  stale with nothing raising. Not needed when the mesh is rebuilt inside the
  differentiated function (how a learned mapping is trained here: the tables
  are part of the same graph); needed whenever a mesh outlives its mapping.
  `force=True` covers a parameter captured in a closure (`lambda x: a * x`):
  measured, such a mapping has zero leaves, two different `a` fingerprint
  identically. JAX bakes that parameter in as a constant too; a mapping
  meant to move should carry its parameters as leaves.
- Pitfall (2026-10-29): a mesh built inside a trace, then an equal mesh built
  eagerly. `jit(vmap(solve_one))(mus)` worked, and `solve_one(mu)` afterwards
  raised `UnexpectedTracerError` in `_volume_geometry_batched` (reached from
  `TimeDiscreteDGscheme._mass_scheme` -> `request_storage`, parametric 1D
  shallow-water benchmark). Nothing in the storage path kept a value: the
  storage helpers are module-level `scimba.jit`s whose trace cache is keyed by
  the mesh treedef, and `ref_quad` sits in that `aux_data`, equal by value on
  `(dim, order, rule)`. Built in the trace, its arrays were tracers (JAX
  0.11: `jnp.asarray(numpy)` inside a trace is one); the first trace of the
  helper captured them, and the eager call on an equal mesh hit that cache
  entry and fed them back. Fixed where the value is made: a value-equal
  object of the `aux_data`, or a memo (`lru_cache`), holds concrete arrays
  only (`quad.abstractquad.constant_table`, `ensure_compile_time_eval` in
  `cartesian_mesh._affine_mapping` and `quad_mappings._equispaced_nodes`,
  which had the same flaw through their memo). The storage itself is
  unchanged (same tables, same speed). Torch passes the same test before and
  after the fix. Test:
  `test_trace_built_constants.py`.

### Stored geometry
- Stored tables are floats, so children (declared `dynamic()` so the arity
  does not depend on whether they are filled). In the `aux_data` they were
  compile-time constants: 31 212 -> 87 180 jaxpr equations and 3.5 -> 8.7 s
  of compile on a 5-patch DG container. What storage buys is the
  saved recomputation.
- Storage covers the faces. The volume quadrature is recomputed at every
  traced call unless `"volumes"` is requested, and that is where the bulk of
  a JVP's per-cell cost sits (measured 123-247 ns/cell).
- `_store_*` are set to `None` before any computation: the pre-computation
  passes `self` to a jitted function, which flattens the mesh and reads the
  declared fields; absent, it raised `AttributeError` mid-constructor.
- `mapping` is `dynamic()`: a mapping without an array (the identity) must
  not move to the `aux_data`, where it would be compared as an object.
- `_volume_geometry_batched` gives `centre = F(x_hat)`, `J = dF/dx_hat` per
  (cell, quadrature point), two consumers for one table: the expansion of
  `F^-1` (affine in `x` with exactly these coefficients, so a basis stays a
  function of the physical point and a weak form differentiates it as
  before; nothing of the basis is stored, so it is independent of the basis
  family: Lagrange, Taylor, splines, networks), and the measure (`centre` is
  `x_phys`, `|det J| = det_J * scale`). Only valid at those points;
  post-processing and plots fall back to `geom=None`. `det(J_stored)`
  already includes the cell scale factor (`J_stored = J_mapping *
  scale^(1/dim) I` by composition), so it is not multiplied by `scale`
  again.
- `_face_expansion_batched` exists because of a measurement: with the volume
  geometry stored, every remaining forward-map evaluation in a DG residual
  came from `local_inverse_expansion` on the flux paths (28 on a 5-patch
  container, against 8 Jacobians left in the volume). Faces are 69 % of a
  DG residual's jaxpr. Simulating a fully read expansion on that container:
  residual 13 244 -> 7 477 equations, JVP 13 585 -> 7 818. Both sides are
  stored: a face point has two unit-cell coordinates, one per neighbour, so
  reusing one side for the other is the mistake this shape prevents. A
  boundary face's interior cell is not always the left neighbour (on a
  "bottom"/"left" boundary the left is the negative sentinel) and its points
  are asked of the `"left"` parametrisation (both conventions of the
  assembly), hence the interior cell given as both neighbours. One call for
  both face sets: two calls were two shapes and two executables of one
  kernel at every level of every hierarchy, for a boundary set a tenth the
  size of the interior one (same for `_face_geometry_split`).
- `_face_geometry_batched` is module-level and jitted, both halves matter.
  `vmap` instead of a Python loop over faces: a loop pays one dispatch per
  face, and on a curved patch each drags the Lagrange mapping and the Newton
  inverse; measured on a 32x32 curved patch, setup went from 71 ms to 524 s
  (a payback of ~8.7 million JVPs). `jit` instead of eager `vmap`: eager
  measured 1 167 ms on the first call and 133 ms on every later one;
  compiled 230 ms once then ~0, and every patch of the same shape in a
  multi-patch container hits the same executable. `mesh` is an argument:
  a learned mapping's tracers captured by closure would leak out of their
  trace.
- `fill_face_expansion` is separate from `_run_storage` and called again by
  whoever sets `wants_unit_cell_points` after construction
  (`BlockStructuredMesh` on every patch): filled during `__init__`, the flag
  was still False and the table came out empty silently (flux paths kept
  re-deriving the expansion). Only for the reader: verified, the only reader
  of `_store_face_exp_*` / `_store_bnd_exp_*` is `EllipticDGscheme`. A
  finite-volume scheme (unknown = cell average) can do nothing with them,
  and filling them cost 1.61 s of compilation out of 4.00 s at the
  construction of a 5-patch VF container (the kernels compiled four times
  each). Hence `wants_face_expansion`, which that scheme lowers; default
  True, so nothing changes for DG.
- `wants_unit_cell_points = False` on `Mesh`: volume assembly evaluates the
  basis at physical points (affine cell map, closed-form inverse under the
  identity). It says nothing about `local_inverse_expansion`, which the
  block-structured interface path needs (an interface sits on the patch
  boundary, where inverting the mapping halves the gradient).

### Inverse map (`local_inverse_expansion`, `solve_small`)
- Not an optimisation, a correctness requirement on a patch boundary.
  `_QuadMapping.inverse` clamps its Newton iterates to `[0,1]^2` (keeping a
  curved cell's spurious preimages away); on the boundary that clamp is
  active and JAX differentiates `min` at a tie by averaging, so the
  derivative is exactly halved while the value is right. Measured: a patch
  basis differentiates to 2.0 at `x = 0.4999999` and 1.0 at `x = 0.5`, its
  own edge; every gradient in an interface flux would be off by two. Here
  `F` is the affine cell map composed with the patch mapping and one solve
  gives exact value and gradient. Structured counterpart of
  `UnstructuredMesh.local_inverse_expansion`.
- With `geom`, the same expression with coefficients read instead of
  re-derived: still affine in `x`, derivative exactly `J^-1`, so the autodiff
  of the weak form sees no difference. That is everything the volume storage
  buys.
- `solve_small` (Cramer for dim 2 and 3) replaces `jnp.linalg.solve`: a
  general LU on a 2x2 at every quadrature point of every basis evaluation
  made a curved patch cost four times the identity square per cell. Measured
  on a 5 184-cell Q2 patch, value and gradient at 36 Gauss points per cell:
  33 ms with `linalg.solve`, 19 ms with the closed form, 6.2 ms with the
  closed form and stored geometry (identity square: 6.0 ms).
- ⚠ A boundary face's interior cell is `side="interior"`, never `"left"`
  (2026-10-04). `"left"` holds on an `UnstructuredMesh` (`_build_faces` makes
  the owner the left cell) but a structured west/south face has `left = -1/-3`:
  the DG boundary terms and `_face_expansion_batched` took their unit-cell
  points in that missing (wrapped) cell. Invisible on affine patches and on
  the O-grid disk (physical sides all east); a curved patch bounded on all
  four sides differed from the same cells as one mesh by 3.8 on a residual of
  44, 2.5e-14 after (`test_a_curved_patch_bounded_on_all_four_sides_is_one_mesh`).
  `UnstructuredMesh.face_unit_cell_points` accepts `"interior"` too, so both
  meshes share the call.
- `face_unit_cell_points` keeps the unstructured name on purpose: the two
  sides of a face are the same physical points with different unit-cell
  coordinates. Closed form here (logical face points from the tensor layout,
  then the affine `_cell_to_unit_hypercube`), no Newton, so a curved patch
  mapping costs nothing extra. `side="interior"` is branch-free for `vmap`
  (where `left < 0` is a tracer); the face type is selected with `take`, as
  in `_2d_cartesian_local_weights_points_interface`.

- Second order (`Mesh.inverse_expansion_order = 2`, 2026-10-28): the
  expansion is affine in `x`, so its second derivative is zero and a form
  reading a Hessian (`u.laplacian("x")`, a biharmonic) on unit-cell points
  (every block patch) missed the map's curvature term
  `-J^-1 D^2 F[J^-1, J^-1]`: on the annulus sectors the biharmonic error
  stalled at 5e-3 (L2) whatever the space. Order 2 adds
  `-1/2 J^-1 D^2 F[dy, dy]` (`dy = J^-1 (x - F(x_hat))`), zero with its first
  derivative at `x = F(x_hat)`: values and gradients are unchanged and the
  Hessian is exact (3e-16 against 0.73 for order 1 on a sector,
  `test_macro_mesh.py`). Opt-in, set by `BlockStructuredMesh(...,
  inverse_expansion_order=2)` on every patch (and in its value key): it
  costs the map's Hessian at every basis evaluation, stored geometry or not,
  which a first-order form does not need. The sum factorisation reads the
  same order (galerkin fem NOTES, "Order 2 on block patches"): the curvature
  term enters its `M` only at order 2, so both paths agree at either order.

### Orientation-reversing mappings (2026-10-31)
- One convention for every mesh class, whatever the sign of `det J`: volume
  weights `|det J| w`; an interior face normal `J^-T e_a` (normalised) goes
  from the left cell to the right one, because it is the gradient of the
  logical coordinate `xi_a`, which increases towards the right cell for
  either orientation; `outward_sign_of_face` then makes a boundary normal
  outward. This is what `UnstructuredMesh` has always done.
- Two places broke it on a structured `Mesh` with a reflecting mapping
  (`G(xi) = (-xi0, xi1)`): `_local_weights_points` without stored volumes
  multiplied by the signed `det J` (-0.125 against +0.125 with
  `storage="all"`), and `_nd_local_unit_normals_interface` multiplied the
  normal by `sign(det J)`, so interior normals ran right to left and
  boundary normals pointed inward. The two errors did not cancel: a Q2
  SIPG solve of a quadratic was 0.12 off on the reflected mesh against
  1.7e-7 on the direct one. The 1D fast path returned `+1` whatever the map;
  it now returns `sign(dx/dxi)` under a non-identity mapping. The
  sum-factorised FEM path (`sum_factorisation._geometry`) also folded the
  signed `det J` into its volume terms (operator off by a factor -1 against
  the general path); it uses `|det J|` now. Consumers (DG fluxes, FV,
  Nitsche, block-structured interfaces via `_left_side_of_face`) all read
  the left-to-right normal and `outward_sign_of_face`, so none needed a
  change. Tests: `test_orientation_reversing_mapping.py`,
  `test_sum_factorisation_mapped.py::test_a_reflected_map_is_the_general_path`.

### Other
- `CellGroups` is a mixin for the same reason as `StorageModes`; a weak form
  finds regions the same way on both mesh kinds
  (`AbstractWeakForm.per_region`). `label_cells` builds a new dict: the
  class default is shared, and a rebuilt mesh may hold the dict of the one
  it came from. The assignment drops the value key
  (`ScimbaPytree.__setattr__`); the regions cache is the class's own,
  outside the pytree (`_scimba_`).
- `cell_measures` aggregates the existing physical quadrature instead of a
  second geometry implementation, so it follows mapped and differentiable
  meshes exactly as assembly does.
- `cell_extent`: a monomial basis in raw physical offsets has its p-th
  function of size `h^p`, hopelessly conditioned on a fine mesh; dividing by
  the extent makes them O(1). Under a mapping the Jacobian at the centre is
  applied so the scaling follows a deformed or learned mapping (row norms:
  how far a unit logical step travels).
- `is_identity_mapping=True` skips the Nanson formula (`det_J = 1`,
  `nanson_norm = 1`, face weights `surf_wts * scale_face`, reference
  normals), removing `linalg.solve`, `linalg.det`, `linalg.norm` from the
  XLA graph for faster compilation. `storage=False` is preferable when
  memory binds (very large classical DG, 3D). The stored face arrays used to
  live in the `aux_data` (compile-time constants); since the storage-axis
  work they are children.

## Product meshes (`tensor_mesh.py`)
- Franck's intent: the physical functions are written in `(t, x)`,
  `(x, omega)`, `(x, v)`, as for a PINN, and underneath one does what one
  likes. Here that is a product: cells `cell_A x cell_B`, quadrature
  `quad_A (x) quad_B`, geometry the two factors' geometries, optionally
  composed with one more map written on the product space.
- No new mesh class. A product of meshes is a mesh of the least structured
  kind of the two:

      structured   x structured                   -> structured
      structured   x block-structured             -> block-structured
      block        x block                        -> block-structured
      unstructured x (structured | block | unstr) -> unstructured

  so faces, fluxes, the fast Cartesian paths and the batching keep working
  with nothing added. A fourth class would have reimplemented all of it.
- The basis stays whatever it was. Franck: the basis may be non-separable and
  so may the equations; the tensorisation is in the mesh and its
  connectivity. Sum-factorisation and fast diagonalisation would need a
  tensorised basis too, a different piece of work.
- `UnitSquareTensorized(dim, order)` has one order, so a product of two
  Gauss rules asks for the larger of the two: correct but wasteful in the
  cheaper direction. When a factor carries another rule (the uniform rule of
  a periodic angle, 2026-10-23) or is already a product, `_product_rule`
  builds a `ProductQuad` instead, which keeps each factor's rule (see
  quad/NOTES.md). Gauss x Gauss keeps the isotropic rule so nothing that
  existed changes.
- `tensor_mesh` records its extra map on the product (`extra_mapping`,
  None without one), a host attribute like the names. `TensorBasis` reads
  it at construction to pull a point back to the factors' coordinates. On
  an unstructured product the map is baked into the nodes, so nothing else
  could recover it; without the pullback the factors were evaluated at the
  mapped point (measured: torus Poisson on a disk shifted to `R0 = 1.5` by
  the extra map, error 0.5 to 0.75 on an amplitude of 0.25, no convergence;
  with it, the same errors as the disk with shifted nodes, rate 4).
- A 1D angle mesh built by hand with `Mesh(mapping=2 pi y)` is left with
  `is_identity_mapping=True`, the `Mesh` default. Its own volume weights are
  right, but in a product the face weights lose the angle's `|J|`: the
  lateral faces of a section x phi cell had area `|F|` instead of
  `2 pi |F|`, and SIPG on the torus did not converge while FEM (no face
  term) did. `periodic_angle_mesh` sets the flag; build the angle with it.
- The extra map is applied after the product map, which is what a curved
  tokamak needs: its toroidal angle couples with `R`, so the geometry is not
  a product of geometries although the mesh is a product of meshes.
  Composition is free: `Mapping` is a chain (members in sequence, inverses in
  reverse).
- The product map is `_ProductMap`, a pytree holding the two factor
  mappings as children (2026-10-04). It was a pair of closures rebuilt per
  call: two identical products had two treedefs (measured: 2 compilations ->
  1), and a trainable factor mapping was baked into the graph as constants.
  It also applied a factor's `local_mapping` to one point's slice, which
  vmapped over the coordinates: any factor whose map is not scalar-friendly
  (plain `cartesian_mesh` bounds) failed to build. Each factor now gets the
  point as a batch of one.
- `is_identity_mapping` is True only when both factors are Cartesian and no
  extra map is given. Left True on a mapped product, the Cartesian fast path
  drops `|J|` from the face weights and returns the logical axes as normals:
  the quadrature points stay right, so the geometry looks healthy while every
  integral is wrong. Measured on the block-structured patches before the flag
  was set there.
- `tensor_node_order`: a naive `outer` pairing node `i` of A with node `j` of
  B enumerates `(i, j)` with `j` fastest, which is right only because A's
  indices already vary slowest among themselves. Getting this wrong yields a
  mesh consistent with itself and wrong against any reference (nodes permuted
  inside correctly shaped cells). Only a comparison against an independently
  built mesh catches it, hence the check of a structured x structured product
  against a plain structured mesh of the same size.
- A structured factor stores neither nodes nor cells (arithmetic on a grid);
  in a product with a factor that does, they are materialised
  (`_structured_nodes_and_cells`).
- Periodic pairing (`_periodic_pairs`) is read off the product's own
  coordinates before any global mapping; sorting on the remaining coordinates
  is exact because both layers carry values copied from the same factor
  array, equal to the bit. `tol` only separates the end layers of a
  `linspace`.
- Periodicity is connectivity (the cells at `phi = 2pi` list the nodes of
  those at `phi = 0`, and `_build_faces` stops calling that face a boundary),
  but a mesh is only allowed it when its geometry agrees. A solid torus may be
  closed: the map sends both ends of the angle to the same points. The same
  product left as a cylinder may not: gluing it makes the last layer of cells
  run backwards; measured, the volume went from 19.72 to 41.69 with no error
  raised. Hence `_wrap_periodic` checks the mapped coordinates: the pairing
  knows which nodes correspond, only the geometry knows whether they
  coincide. A cylinder becomes periodic by being mapped onto a torus.
- A structured product has no node list to glue (its faces come from
  `n_cells`), so periodicity there belongs to `Mesh` itself.
- `_unstructured_product` is index bookkeeping only: `UnstructuredMesh` is
  generic in dimension (`(order+1)^dim` nodes per cell, tensor order), which
  is the shape a product produces (2D unstructured x 1D gives `(p+1)^3`). The
  faces come out of the connectivity in any dimension; nothing has to know
  that the faces of a product are products.
- A product with a surface is a surface: cells have `dim_a + dim_b`
  directions and coordinates `ambient_a + ambient_b` components. The Gram
  determinant carries the area element (`ManifoldMesh`), and on a
  block-diagonal Jacobian it factors into the two, so a product of correct
  factors is correct for free.
- `name_variables` / `by_variables`: a phase-space point is a position and a
  direction, a space-time point is `t` and `x`. The mesh built the
  coordinates by concatenating its factors, so it records the split in the
  PINN grammar (`model_type`, validated by the same checker). The slice
  bounds are baked into the closure as plain integers read on the host;
  nothing reads the mesh inside the trace, so the names need not be in the
  pytree and stay ordinary attributes outside the `aux_data`.

## Cartesian constructor (`cartesian_mesh.py`)
- The two mappings are the patterns every DG/FEM example used to build by
  hand: identity on `[0, 1]^dim`
  (`examples_jax/dg/time_dependent/1d_transport_equation.py`) and an affine
  (scale + shift) map onto `bounds`
  (`examples_jax/dg/enriched_approach/2d_shallow_water.py`).
- The mapping is cached across calls. `InvertibleFunction` stores
  its two callables as `static()` fields (`scimba_jax.mapping.mapping`), so
  they sit in the mesh's `aux_data` and are compared by identity (plain
  functions have no structural `__eq__`). A fresh `lambda` per call would give
  an otherwise identical mesh a new treedef each time and defeat the jit
  cache, as in the CLAUDE.md `_ConstantFactory` trap. The identity map is a
  module-level singleton; the affine map is memoized by `bounds`.
- `is_identity_mapping=None` picks the geometrically correct value: an affine
  map's Jacobian is a nonzero, non-unit constant, so face integrals need the
  full Nanson formula. Pass an explicit value only for a consumer that
  mandates one, e.g. `PeriodicEllipticDGscheme`, which calls for a literal
  identity mapping.
- `storage` defaults to True, like `Mesh`: faces only, and the arrays are
  children (runtime values).

## Rectilinear meshes (`cartesian_mesh.rectilinear_mesh`, 2026-10-26)

- A non-uniform tensor mesh from its node coordinates: uniform logical grid,
  a piecewise-affine mapping per axis written as a sum of clipped ramps (no
  floor, no gather: the same graph under vmap and on torch), node
  coordinates as Python floats, memoized by value (two equal meshes share a
  treedef). The Jacobian at a cell's interior points is that cell's; at a
  vertex `clip` picks one side, which no quadrature point reaches. Used by
  the Hermite-Bezier tests (non-uniform `h`, scaled derivative DOFs).

## Background grid per axis (`background_grid`, 2026-11-12)

The isotropic count (``n_cells ** (1/dim)`` buckets on every axis) fails on a
section times ONE long cell (section x Fourier modes: the angle is one cell
over ``[0, 2 pi]``). On the JET flux-aligned section (3169 cells) it gave
15 x 15 buckets in ``(R, Z)`` and 15 useless ones in ``phi``; the greedy walk
(8 steps) and the two-ring repair did not reach the cell, the point came
back ``ok=False`` with an extrapolated preimage, and ``evaluate`` used it
silently: 1.025 against 1.003 at ``(3.125, 0.277, 0)`` in the 3D JET
example, a whole strip of wrong values. Now the counts follow the cells
across each axis (span / mean cell extent), scaled to the same total, and an
axis one cell across gets one bucket. Surfaces keep the isotropic rule.
Test ``test_a_section_times_one_long_angle_cell_is_located`` (fails before).
Open: ``evaluate`` does not check ``ok``.

## Face index to multi-index: one program per mesh shape (2026-11-17)

`Mesh._face_fidx_to_face_midx_and_face_type` ran a `fori_loop` whose body was
a closure made at each call; called eagerly (DG face loops, phi-FEM, the
block-structured face tables) it compiled the same program at every call,
about 110 duplicates over the test suite. It now calls the module-level
`_face_midx_and_type`, jitted with the mesh's `faces_stride` and `n_cells` as
static tuples: one program per mesh shape and batch, inlined inside a trace.
Cold, -n 3: test_block_structured_mesh 281 -> 228 programs, test_cartesian_mesh
171 -> 152, test_phifem_scheme 132 -> 127.

## Reasons moved from docstrings (2026-11-18)

### mesh.py: `_stored_volume_weights_and_centroids`
- The volume weights and centroids are stored because an eager backend would
  otherwise recompute them at every call of `_local_weights_points`,
  `cell_measures` and `cell_centroid`: JAX hoists them out of a time loop,
  torch's Python loop does not.

### mesh.py: `_host_volume_geometry`
- Why a host path: `_volume_geometry_batched` and
  `_stored_volume_weights_and_centroids` take the mesh as argument, so they
  compile one program per mesh (per patch shape and per multigrid level). A
  patch map with concrete `jets` gives the same values on the host with no
  compilation.

### mesh.py: `StorageModes.request_storage`
- The tables of a concrete mesh are computed through
  `scimba.run_outside_traces`: a scheme first built inside a `jit` stored
  tracers on the shared mesh, which the next solve outside it met (an
  escaped tracer).

### tensor_mesh.py: `_product_rule`
- One rule for every axis at the larger order is the historical choice, kept
  for Gauss x Gauss. A uniform (periodic) rule cannot be tensorised with Gauss
  points, hence `ProductQuad` as soon as a factor is uniform or already a
  product.
