# linear_approximation/meshes: Block-structured meshes and point location

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Block-structured meshes (`block_structured_mesh.py`)
- A `MacroMesh` says how a domain is cut into curved quadrilateral patches
  and which touches which; this module puts a structured `Mesh` in each and
  works out, for every interface, which face of one patch faces which face of
  the other.
- A patch is a `Mesh`: its geometry is entirely carried by its macro-cell
  mapping, already an `InvertibleFunction`
  (`macro.cell_mapping(p).as_mapping()`). A patch costs one `Mesh` object and
  stores no node coordinates, the point of a block-structured description
  against an unstructured one (which would materialise `(n p + 1)^2` nodes
  per patch).
- The one question the coupling asks: every face term (interior DG flux,
  Nitsche interface term) needs the face quadrature points, weights, normal
  and, for each side, the cell and the unit-cell coordinates of those points.
  Inside one mesh the DG assembly already builds that;
  `interface_trace` answers it across patches, the only new thing needed.
- Trap measured: `neighbor_reversed` does not tell when to flip. On the
  5-patch O-grid disk the flag is True on all eight interfaces while the
  geometry needs a flip on exactly two. The flag says whether the two patches
  list the shared edge's corner nodes in the same order, and since
  `_orient_cells_ccw` makes every macro-cell counter-clockwise, a shared edge
  is always traversed in opposite directions: the flag is constant. What
  decides is how each patch's counter-clockwise edge direction relates to its
  increasing-coordinate direction (the order faces come out in): `+u, +v, -u,
  -v` for edges 0..3 (`_EDGE_DIRECTION`, rule in `_faces_are_flipped`).
  Verified against the true correspondence, computed by nearest-midpoint
  matching, on all eight interfaces of the disk. (Since 2026-10-12 the
  direction is read off the shared corner nodes in every dimension and
  `_faces_are_flipped` is gone, see "3D" below; same pairing in 2D.)
- `EDGE_SIDE` comes from `_EDGE_CORNER_SLOTS` `((0,1), (1,2), (2,3), (3,0))`
  on the reference corners `(0,0), (1,0), (1,1), (0,1)`.
- Everything the coupling reads (points, weights, normal) comes from the left
  side, and the right patch is only asked what it calls those points: a
  mismatch is impossible by construction. One function
  (`_left_side_of_face`) serves both `interface_trace` (a mesh) and the
  batched path (a slice of a stacked mesh), so the two cannot drift apart;
  `_expansions` has the same shape for the same reason. The outward sign of
  the normal is fixed there so no caller has to rediscover it. Both sides were
  checked to describe the same physical points to 1e-12 on the disk.
- The three batched kernels are jitted. They run once per block mesh
  (geometry, no DOF), but eager they pay JAX's host tracing for every
  primitive: on the O-grid disk at 4x4 per patch, 32 interface faces,
  4.5 s of `interface_traces`, 2.5 s of it 10 092 calls to `bind` and 35
  batching rules for the `scan` in the mapping's inverse. Compiled: 0.34 s
  once. The cache keys on the stacked mesh's `aux_data` and the batch size,
  so a second block mesh of the same shape pays nothing.
- `_interior_cells` is NumPy: topology read by Python code; jitting it cost a
  compilation per patch and per level, measured 12 x 0.09 s on the 5-patch
  disk at four levels for a few hundred integers. (A face of type `i` sits
  between the cell at its face-grid coordinates and the one behind it along
  axis `i`; on a boundary exactly one exists.)
- `_expansions`: the flux at an interface evaluates its two bases through
  `local_inverse_expansion`, which re-derived `(centre, jac)` at every one of
  them; stored once, it is read.
- `physical_boundary_sides`: left to the default `"boundary"`, every patch
  would impose its Dirichlet datum on its interfaces as well and the patches
  would never talk to each other. Empty for a patch surrounded by others
  (the centre of an O-grid).
- `InterfaceTrace` is a pytree and the field notation carries the split:
  the geometry is `jnp`, so in `children` (an execution value depending on
  each patch's mapping; in `aux_data` it would be a compile-time constant,
  invisible to differentiation through a learned mapping). Topology (patch,
  cell) stays in Python lists, so in `aux_data`: Python code reads it to
  group faces and it must not become a tracer. The same rule as everywhere
  ("integer = topology = `aux_data`; float = geometry = `children`"), applied
  to both containers (Galerkin and finite volumes) without either rewriting
  it. `x_hat_left` and `x_hat_right` are different numbers for the same
  physical location, hence both carried.
- `storage` defaults to True like every other mesh class since 2026-08-21.
- `is_identity_mapping=False` is declared on every patch (not detected; the
  default is wrong here). Left True, a patch takes the Cartesian fast path:
  quadrature points still right (the mapping is applied to them), weights
  without `|J|`, normals the logical axes. Measured on the disk: normals
  inward on a quarter of the interface faces while a point-coincidence check
  passed throughout.
- `wants_unit_cell_points = True` on every patch: every face that matters
  (interface or physical boundary) lies on the reference boundary, exactly
  where `_QuadMapping.inverse`'s clamp is active and halves the gradient (see
  `Mesh.local_inverse_expansion`). The patch takes the unit-cell path for the
  whole assembly: volume terms lose nothing, boundary terms stop going
  through the inverse. Measured before: patch DG and single-mesh DG solved
  two different systems, agreeing on every interior cell and on the
  interface, differing only on cells touching a physical boundary.
  Since 2026-11-02 the inverse (exact bilinear, `_project_to_cube` keeping the
  derivative within round-off of the cube) no longer halves the gradient
  (`test_inverting_the_patch_map_keeps_the_gradient_on_the_boundary`); the
  unit-cell path stays, it is exact and cheaper than the inverse.
  `fill_face_expansion()` must come after the flag: the face-point expansion
  table is filled only for a mesh that takes the logical path.
- Value equality (`_identity`): without it two containers built identically
  had different treedefs (the mesh lives in the scheme's `aux_data`, compared
  by identity). No executable was shared between two levels of a hierarchy
  or two successive constructions: an identical rebuild recompiled
  everything, 1.74 s (CG-FEM) and 3.19 s (DG) per multigrid, counted by the
  benchmark as unexplained "setup". `storage` is part of the key because the
  assembly branches at trace time on `stores_faces`. The whole macro-mesh is
  in it, geometry included: it travels as a compile-time constant, so two
  domains of the same subdivision and different nodes must differ.
- `__hash__` may change over the object's life (`storage` is mutable through
  `request_storage`), intended since the graph changes with it: a cache entry
  set before the mutation becomes unreachable, so JAX recompiles and never
  answers wrong. Hence the re-check of `storage` in `_identity`.
- `locate`: the container had no point location; anyone evaluating the
  solution found the patch by hand, in two different places.
- Non-conforming interfaces (`_non_conforming_rows`): the finer side is the
  left, so every face of the pairing is a whole face of one patch;
  integrating a coarse face would straddle a jump of the fine side's discrete
  function. The coarse cell is localised (`find_cell_index`: block inverse
  then `floor`, no search) for every quadrature point of the fine face, not
  only its midpoint: all landing in one coarse cell is the hypothesis this
  path rests on, and asking checks it. Otherwise a common refinement (a
  mortar) is needed, a different method.
- That pairing is NumPy with only two JAX calls. In JAX it costs a trace and
  a compilation whose shapes change with the mesh, paid once per multigrid
  level: measured on this geometry (5 patches, mixed refinement, 4 levels),
  4.6 s per level, 14.9 s of a 33.5 s setup, for 0.05 s of arithmetic; worse
  on GPU (each op a kernel launch and a host synchronisation). The two
  mappings stay in JAX (user objects, maybe networks), each asked once for
  every point of the interface. `np.asarray` freezes the pairing at the
  mappings' current value, intended: the pairing is combinatorial, and the
  topology of an interface must not drift while a mapping is learned (the
  mesh is not differentiable, its mapping is). The flat index is written out
  (`floor` then row-major offset, `np.ravel_multi_index`, any dimension)
  instead of calling the JAX `find_cell_index`, with the pullback done once; a
  test checks they agree exactly. The "one coarse cell per fine face" check is
  one vectorised comparison, not a `np.unique` per fine face.
- `_localise_unit_cell_points`: two steps. The patch mapping's `inverse`
  clamps to `[0,1]^2`, and an interface lies on that clamp, where JAX
  differentiates `min` at a tie by averaging: value right, derivative exactly
  halved. The clamped inverse is a `stop_gradient` seed, and one
  `local_inverse_expansion` step from it supplies the derivative (moves
  nothing, changes what `jacfwd` sees).
- `interface_trace`: reading each side's own points and trusting them to
  coincide would leave a mismatch invisible; here the sides cannot disagree
  on where the points are, only on what they are called. Conforming: right
  side from its own quadrature ordering, flipped if needed, no localisation
  (the fast path stays fast). Non-conforming: localised. Downstream reads the
  same tuple.
- `mesh_groups`: a face's patch becomes an index into a stacked mesh, so the
  interface geometry of a bucket comes out of one `vmap`. The trace
  construction used to cost one traced call per face (measured ~1.1 s each,
  17 s of the 2x2 build); now a few per run.
- `interface_traces` exists because the per-face method returns Python
  scalars for patch and cell, fine in a test loop and hopeless for a jitted
  residual. `geometry=False` skips the three kernels: measured 0.75 s per
  level on the 5-patch disk at 100 000 DOFs, for levels that assemble no
  face; a container built so cannot assemble its faces, and says so. The
  expansions run after both right-side passes and over both cases: they only
  need `(patch, cell, x_hat)`. The accumulators are NumPy (written by
  slicing); the conversion to `jnp` happens once at the exit, which puts the
  geometry in `children`, instead of in each caller face by face.

### 3D: hexahedral patches (2026-10-12)
- One code path for 2D and 3D; the dimension enters only through the macro
  face numbering (`macro_face_side`) and the orientation table
  (`orientations`). The 3D macro-mesh is `mapping/hex_macro_mesh.py`
  (`HexMacroMesh`, trilinear patches, `macro_mesh_box`).
- **Convention: macro faces.** 2D: edge 0..3 counter-clockwise from the south
  (`EDGE_SIDE`: south, east, north, west), as before. 3D: face `f` is the
  side `(axis, is_max) = (f // 2, f % 2)`: west, east, south, north, bottom,
  top (`side_name`). The patch `Mesh` names its boundary groups the same way,
  so `macro_face_name` is what `boundary_faces` reads.
- **Convention: tangential order.** On a side normal to `axis`, the tangential
  axes are the others in increasing order, and everything laid on a side
  (the macro corners, the fine faces from `patch_edge_faces`, the nodes from
  `_tensor_side_nodes`) is row-major in them, last axis fastest. This is the
  order of `boundary_groups` (a slice of the face grid, raveled) and of
  `np.where` on the node multi-index; `_side_grid` reshapes to it.
- **Convention: orientation code.** `orientations(dim)[code] = (perm, flips)`:
  the right side, read as `align(R, code)`, is in the left side's order:
  `align(R)[t] = R[r]` with `r[perm[k]] = t[k]`, reversed along `k` where
  `flips[k]`. Code 0 is the identity. 2D: one tangential axis, code 1 is the
  reversal, so the column holds what the former `flipped` flag held. 3D:
  `code = 4 swap + flip_0 + 2 flip_1` (8 cases: the dihedral group of the
  square). The code sits in column 4 of `interface_pairs`, on conforming rows.
  An RT/Nedelec edge or face DOF with an orientation sign needs exactly this:
  the right side's tangential axis `perm[k]` runs along the left's axis `k`,
  in the opposite direction iff `flips[k]`.
- **The rule: matched on corner nodes** (`side_orientation`). The two
  macro-cells' corner nodes on the shared side are read in each one's
  tangential order (`side_corner_nodes`: corner multi-index to tensor node
  `sum c_k p (p+1)^(dim-1-k)`, valid for any macro order) and the one code
  with `align(right) == left` is kept. It replaces the 2D closed form
  `_faces_are_flipped` (`_EDGE_DIRECTION` and `neighbor_reversed`), which has
  no 3D analogue: with eight orientations, enumerating the rule by hand is
  where a sign goes wrong. In 2D it reproduces the former pairing bit for bit:
  on the O-grid disk (n = 32 per patch) `interface_pairs`, `x_hat_right`,
  `points`, the C0 tables and `owner` are identical before and after. The
  negative control of `test_block_structured_mesh` now patches
  `side_orientation`.
- **Quadrature points on the right side** (`quadrature_permutation`): the
  index, among the right face's own surface points, of each left point under
  the orientation, matched on the reference coordinates and checked (a
  rule not symmetric under the orientation raises). One match per (left axis,
  right axis, code), a handful per mesh; the jitted `_right_sides` takes the
  per-face index array and gathers (`x_hat[perm]`). In 2D that index is
  `n-1-j` for a reversed side, what `x_hat[::-1]` did: same values.
- **Edges and corners shared by more than two patches** need no table of
  their own: in a conforming hexahedral macro-mesh the patches around an edge
  form a chain of face neighbours, so the C0 numbering merges edge and
  corner nodes transitively through the face pairs (connected components,
  see `basis/NOTES.md`). Measured on the 2x2x2 box: the centre node is shared
  by 8 patches, the nodes on the 6 inner half-edges by 4.
- `face_logical_points` is vectorised per face type (it looped per face in
  Python), and `face_unit_cell_points` works in any dimension (the face type
  counts the strides a face index has passed; in 2D the same single
  comparison as before).
- Measured, 2D O-grid disk (gluing only): `BlockStructuredMesh` 1 ms,
  `interface_traces` 0.44-0.55 s before and after (compilation), C0 table
  7.6 ms -> 1.2 ms at n = 32. 3D 2x2x2 box at 2 cells per patch, 48
  interface faces: construction plus traces 0.6 s cold, 3 ms warm.
- Measured, the trap of anisotropic cells: a box `[0,1]^3` cut into 2x1x1
  patches has cells of aspect ratio 2, and a point-Jacobi multigrid then
  needs 7, 11, 22 iterations at 4, 8, 16 cells per patch (two levels), the
  single mesh with the same cells exactly as many: the smoother, not the
  gluing. With cubic cells (`upper=(1, 0.5, 0.5)`): 5, 6, 5.
- Measured on the warped 2x2x2 box, rotated frames, Galerkin coarse levels,
  V(2,2), CG to 1e-8 (`test_block_structured_3d` keeps the small sizes):

  | space | smoother | 4 cells/patch | 8 cells/patch |
  |---|---|---|---|
  | C0 Q1 (3 levels) | Jacobi 2/3 | 6 it, 729 dofs | 6 it, 4 913 dofs |
  | C0 Q2 (3 levels) | Jacobi 2/3 | 9 it, 4 913 dofs | |
  | Nitsche Q1 (3 levels) | Jacobi 2/3 | 29 it | 79 it |
  | Nitsche Q1 (3 levels) | Chebyshev | 30 it | 31 it |
  | DG Q1 (3 levels) | Jacobi 2/3 | 300 (cap) | |
  | DG Q1 (3 levels) | Chebyshev | 42 it | 42 it, 32 768 dofs |
  | DG Q1 (3 levels) | Schwarz | 12 it | 13 it |

  Point Jacobi does not smooth DG Q1 in 3D (the single box: 285 iterations,
  two levels), nor the Nitsche jump modes across levels; Chebyshev does both.
  Schwarz (face patches) diverged on the Nitsche container at 8 cells.
  Timings at 8 cells per patch (setup / compile / solve): C0 2.9 / 2.9 /
  0.02 s, Nitsche 4.2 / 1.8 / 0.05 s, DG (Chebyshev) 12.6 / 1.6 / 0.15 s.
- `match_symmetries` (2026-10-12) is the body of `_match_face_orientations`
  as a function of two node lists, so the block-structured RT / Nedelec map
  matches its occurrences of an edge or face with the face table's own rule
  (same results: a refactor).
- `BlockCellLocator` (`locate`) in 3D (2026-10-12): `patch_corner_planes`,
  `_plane_normal` and the patch's inverse map were already
  dimension-generic, it had only never been run there. Warped rotated 2x2x2
  box, 4 cells per patch, 480 points drawn in known cells: all found, preimage
  round trip 2e-16; 1.8 s on the first call (compilation), 0.75 s on a
  second block mesh of the same shapes. `BlockStructuredVariables`
  still evaluates through `owner_of` (all patches' inverses); switching it to
  `locate` is open.
- Curved hexahedral patches (2026-10-12): the 3D `LagrangeQuadMapping` and
  the ball / shell / cylinder builders are in `mapping/` (see its NOTES). The
  block mesh needed nothing: `side_corner_nodes` already read the corners of
  a macro cell of any order, and the patch `Mesh` only calls its mapping and
  the mapping's Jacobian. Measured on the 7-patch Q2 ball (C0 Q2, relative
  L2 at 1, 2, 4 cells per patch): 5.1e-3, 8.2e-4, 9.9e-5, rates 2.63, 3.04;
  SIPG Q2 on the 5-patch cylinder (4 Gauss points per axis) 2.3e-3, 3.7e-4,
  5.5e-5, 7.5e-6, rates 2.67, 2.73, 2.87 (ball 2.28, 2.67; the warped box
  2.89, 2.95 at the same sizes: further from the asymptote, not off it).
- Multigrid on the curved ball, C0 Q1, Galerkin coarse levels, V(2,2): point
  Jacobi with omega = 2/3 needs 7, 11, 36 iterations at 2, 4, 8 cells per
  patch, the same at two or three levels, so the smoother and not the
  hierarchy. The petal cells have aspect ratios up to about 3; `D^-1 A` then
  has eigenvalues past 3, which omega = 2/3 amplifies. omega = 0.5 gives 9,
  11 and Chebyshev (which estimates the top eigenvalue) 6, 8, 10. Same trap
  on the cylinder (12, 41 at 2/3). Nested macro refinement (each curved
  macro-cell split into 8 on its own map, solved as an `UnstructuredMesh`):
  FE Q2 11 then 15 MG iterations at 2 and 3 levels, plain CG 53 then 123.

## Point location (`point_location.py`)
- The naive answer (invert every cell's map, keep the preimage that lands in
  the unit cube) is what `UnstructuredMesh.find_cell_index` did: `n_cells`
  Newton solves per point. Measured on a 20-cell disk: reading a solution at
  150 points cost 7.4 ms against 0.6 ms for the solve that produced it; told
  the cell and the preimage, the same reading cost 0.63 ms. Eleven times the
  arithmetic, spent locating points that had not moved.
- Found profiling the disk inverse problem: its 2D version took about 0.9 s
  per epoch where the 1D one ran 100 epochs in under two seconds, at
  comparable unknown counts (180 against 80). Observation points and mesh do
  not move while a coefficient is learnt, so cell and preimage are located
  once, outside the loop, and evaluation is a contraction of shape functions
  against DOFs.
- Three ideas that compose:
  1. The search does not need the map. A cell is close to the polygon
     (polyhedron) through its corner nodes, so a few plane tests say how far
     outside a point is, with no iteration. The Newton runs once, on the
     winner, to produce the preimage the caller wanted anyway.
  2. The search does not need every cell. A background grid gives a starting
     guess by index arithmetic; cells adjacent to a wrong guess are the ones
     worth trying next. What is examined does not grow with the mesh.
  3. The search is not differentiated. A cell index has no derivative; the
     evaluation once the cell is known is what is differentiated. That is
     what allows a `while_loop` here (not reverse differentiable, forbidden
     inside the gradient, free outside it).
- Two strategies, offered because they fail differently. `"rings"`: the
  front is the neighbours of the front; branch-free, no heuristic, cannot get
  stuck, but the front grows so a distant start is expensive. `"greedy"`:
  move to the least-outside neighbour; seven candidates per step in 3D (five
  in 2D) whatever the mesh, the merit doubles as the stopping test, but it is
  a descent and can stall in a local minimum on a concave domain (detected
  and reported).
- `"rings"` keeps the front at a fixed size (best cell, its neighbours and
  their neighbours) instead of the true expanding ring: a growing set has no
  shape under `vmap`. Costs a few extra merits; the same code runs for every
  point.
- `cell_corner_planes` ranks, it does not decide: a curved cell bulges away
  from its corner hull, so near a boundary it can be wrong by the cell's
  curvature.
- `_plane_normal` uses the null space of the tangents in every dimension
  instead of a perpendicular in 2D and a cross product in 3D, so the two
  cannot drift apart. It is one batched `np.linalg.svd` (which loops in C):
  on an unstructured disk of 14 400 cells, 57 600 Python calls to a per-face
  SVD cost 0.48 s on their own.
- `cell_neighbours` gives the cell itself, not `-1`, on a boundary face: a
  walk that steps onto a wall stays put instead of gathering out of bounds,
  and a candidate equal to the current cell has a merit already known to be
  worse.
- `background_grid` is sized so buckets are about cell-sized, good enough for
  a couple of steps to finish. A bucket may name a cell the point is not in;
  on a graded mesh it often will. The nearest centre is found with a KD-tree:
  the previous all-pairs distance matrix `bucket_centres[:, None, :] -
  centres[None, :, :]` was `n_buckets x n_cells` with `n_buckets ~ n_cells`,
  quadratic in memory and time (1.7 GB at 14 400 cells, 5.2 GB at 25 600).
  Measured on the unstructured disk: mesh construction spent 3.16 s of 3.2 s,
  2.6 s of it there, the dominant item of the benchmark `setup` column
  whatever the storage mode. Same answer in `O(n log n)`, no memory peak.
- `locator_tables` is separate because `CellLocator.__init__` derived the
  tables with NumPy (`np.asarray(mesh.nodes)`) and the locator was built
  lazily: the first `locate` reached from inside a traced assembly built it
  on a traced mesh (`TracerArrayConversionError`), and rebuilt a setup
  structure at every trace. Computed at mesh construction and carried
  through the pytree, the locator costs nothing per trace and `mesh.nodes`
  no longer has to be a compile-time constant. `counts` stays plain Python
  ints (the only concrete field): `first_guess` does `int(self.counts[axis])`.
- `repair_budget` is small on purpose: failures are rare, and the surplus is
  reported instead of guessed. `tol`: a point exactly on a face belongs to
  both its cells.
- Repair (`_repair_one`): near a face shared by two curved cells the corner
  polygon is ambiguous; a point of a bulging cell lies outside its own
  polygon and inside its neighbour's. Measured on the JET wall, one point in
  1449: the true cell scored `8e-08`, the chosen neighbour exactly `0`. The
  search stopped where its criterion told it to; the criterion was wrong, the
  walk was not. Two rings: one ring cleared JET but left 3 points in 10 000
  on a 500-cell disk, where the true cell sat at graph distance 2 from the
  elected one (`x_hat` around 1.2, barely outside but two faces away). The
  neighbourhood has to reach as far as a misranking can, and a misranking can
  cross a cell.
- `locate` repairs a fixed-size selection of the failures. Three points in
  ten thousand need it; repairing all ten thousand cost four times the whole
  search; repairing exactly those three gives a shape that changes from call
  to call, so JAX recompiles every time (a recompilation storm in a training
  loop). Taking the `repair_budget` worst has the cost of the first and the
  shape of neither: one compilation. Beyond the budget, `ok=False`, never a
  cell that merely looked plausible. With no failure, the stable `argsort`
  selects the first `budget` points, already placed, and the `cond` skips the
  repair anyway.
- `start` / `starts` (2026-11-06, for the interpolation spaces' `hint_cells`):
  the walk starts from given cells instead of the background grid's, e.g.
  the cells of the points one step earlier in a semi-Lagrangian method. Cast
  to the table's dtype (an int32 hint against int64 tables broke the
  `while_loop` carry). A wrong hint costs steps (8 at most), the repair still
  runs.
- `locate_pointwise` exists because `locate` (a `while_loop` and a repair
  under `cond`) run per point inside an outer `vmap` turns the `cond` into a
  `select` that evaluates both branches, so every point pays the repair:
  measured, 7.4 ms of reading became 10.25 ms. It ranks every cell by merit
  (vectorised, `O(n_cells)`) and inverts only the best `candidates`: Newton
  solves drop from `n_cells` to two, worth it because a Newton is twelve
  iterations of a 2x2 solve with a line search and a merit is a few dot
  products. `candidates=2` because the true cell can rank second near curved
  cells (one point in 1449 on the JET wall); one extra Newton removes the
  failure without a branch.
- 3D hexahedra (2026-10-12): the locator is dimension-generic and runs as is.
  On a twisted hex the four corners of a face are not coplanar, so the corner
  "plane" (least squares) misranks more than on quads. Measured on a warped
  (amplitude 0.15 on cells of 0.25), randomly turned 4^3 box, 500 points:
  `greedy` 11 to 17 misses before repair, 1 left after (`ok=False`, reported,
  never silently wrong: its true cell was three faces away); `rings` 0. On the
  unwarped box both 0. A better 3D merit (bilinear face patches) is open.
- `BlockCellLocator`: finding the patch is the curved search, but there are a
  handful of patches, so the merit is tested on all at once (no walk, no
  adjacency, no starting guess). The cell within a structured patch is index
  arithmetic behind one global inverse map. The point goes through the
  patch's global inverse map first: a structured mesh's
  `_cell_to_unit_hypercube` is `points / scale - idx` on the logical domain,
  so a physical point gives coordinates consistent with its own inverse and
  unrelated to `[0,1]^dim`. Measured: preimages spread over `[-5.3, 2.5]`
  while the round trip stayed exact to 1e-16.
- Enclosing planes (`patch_face_slack`, 2026-10-12). The corner plane of a
  curved face is a chord: on the Q2 ball, 20 of 350 points drawn in known
  cells went to the neighbouring petal (round trip off by 0.25), because a
  point on the bulge of a petal's sphere face is outside its chord plane and
  barely outside the planar interface of the next petal. Each face plane is
  now also shifted out by the face's sampled bulge (7 samples per tangential
  axis, times 1.25, plus `tol` times the length scale), which gives a
  polytope holding the patch. The ranking is the former corner-plane merit,
  restricted to the patches whose polytope holds the point (over all of them
  when none does). The true patch is always among them, so this never picks
  a wrong patch the former rule got right, and in 2D (O-grid disk, 20 000
  points) patches, cells and preimages are identical; ball and shell: 0
  misses. Merits measured before the change: the true patch ranked second for
  8 % of the points of the ball, first for all of them with the polytope
  test (4 % ties at zero on the 56-cell ball, which the corner merit breaks).
- SUPERSEDED (2026-11-06): the enclosing planes (`patch_face_slack`,
  `patch_corner_planes`) and the 1-candidate-in-2D rule are gone. The
  interpolation spaces found 488 of 1996 JET wall-mesh points in the wrong
  patch: a curved patch's polytope (even with the bulge slack) covers its
  neighbours, held patches tie at merit zero, the first index wins. Synthetic
  reproducer (tests `test_curved_patches_whose_polytopes_overlap...`): a ring
  of spiral-sided patches (`theta` shifted by `s sin(pi r)`, corners of plain
  sectors); old locator 100 of 240 points in the wrong patch at s = 0.5..1,
  every patch affected. Now `patch_block_planes`: each patch is cut into 4^d
  blocks of its global map (not of the mesh), each with its own corner
  planes; rank = nearest block (squared excess + 1e-6 centre distance);
  2 candidates in any dimension (the rank is a guess, the round trip the
  test). 3 blocks per axis left 1 of 560 points of the 56-patch ball
  unplaced, 4 leaves none (6 neither needed). On the spiral rings: 0 wrong
  patches; the few `ok` False left (s >= 0.8) are the patch's clamped
  Newton inverse failing on the sheared map, not the ranking. The
  interpolation spaces' private locator (cell planes, per-group top-k)
  was deleted: they call `BlockStructuredMesh.locator()`.
- Batched `locate` (2026-11-06): `_invert_chosen` inverts ONE patch per point
  and per round; the points of a group are sorted to the front and handled
  `gather` (256) at a time in a `while_loop`, so cost is ~1 inverse per point
  instead of `candidates` per group (the vmapped `lax.switch` computes every
  branch). Rounds 2..candidates+1 only touch the points not yet placed. The
  chunk program is jitted once per chunk size (`_programs`): the eager
  `lax.map` of a fresh lambda re-traced on every call, which was most of the
  old 134 compiles per call. 80-patch O-grid disk, 20 000 points, CPU,
  second call: 1 group 0.0215 -> 0.0080 ms/point (134 -> 1 compile), 2 groups
  0.036 -> 0.0079 ms/point (151 -> 1). `locate_one` stays branch-free
  (per-group top-k; the callers vmap it). `hint` (patch per point) is only
  ranked first; the cell part of a hint is not used (the inverse is a
  patch-level Newton, no cell seed). No map-level "one family" kernel
  exists: `cell_family` is about bases (`jets` is per patch, programs
  padded), so a one-kernel inverse over cells of different groups is not
  available; gathering by group is the substitute. JET not measured
  (swap saturated).
- `ok` was always True: the patch inverse is clamped to `[0,1]^dim`, so the
  unit-cell check could not fail, and a point outside the domain was located
  with `ok` (6 723 of 6 723 outside points of the O-grid disk). It now also
  requires the round trip `F(F^-1(x))` to land within `tol` times the length
  scale of `x` (one forward map per point, against eight Newton steps):
  0 of 6 723 outside points, and the 120 inside the circle but outside the
  Q2 disk (radius 0.989 to 0.999, the Q2 arcs) are reported too. 2D locate
  time unchanged (0.70-0.78 s for 20 000 points before, 0.71-0.74 s after,
  eager).
- `candidates` (2026-10-12): on the 56-patch ball (2 macro-cells per block
  edge, so the faces inside a petal are curved as well) the polytope test
  holds the point in two patches whose corner merits are both zero, and one
  candidate missed 78 of 1120 points (shell: 111 of 960), now reported by
  `ok`. Inverting the two best-ranked patches and keeping the first that maps
  back finds all of them (the `CellLocator` idiom, same reason). Default 2 in
  3D and 1 in 2D: on the O-grid disk at n = 1 and n = 3 (20 patches) one
  candidate already finds every point (0 of 1 000 and of 1 800), and a second
  would double the cost of every 2D call for nothing measured.

## Point location on a surface: four candidates (2026-10-15)
- `locate_pointwise` (the path of every `local_evaluate`, so of anything
  differentiated in the point) ranks the cells by their planar corner polygon
  and inverts the best `candidates`, without the batch path's ring repair. On a
  curved surface the ranking misses more: on the cubed sphere, over a 48x24
  lon-lat grid, 2 candidates left 54 of 1152 points in a wrong cell at C6 (2 at
  C24), giving wrong values (found through a vorticity read off a DG field by
  `jacfwd`, wrong by 50 %); 4 candidates leave 12 at C6 and 0 at C24, the
  points the batch search rejects too. `ManifoldMesh.locate_pointwise` defaults
  to 4; plane meshes keep 2.

## Point location: repair on a small budget first (2026-10-14)
- A point past a curved cell's corner is ranked to the straight-sided
  neighbour and fails the exact check; the repair finds it in the second ring
  (a corner neighbour, not a face one). The repair runs on a fixed budget of
  points (a static shape): with the full budget of 32, two failures in 128
  points cost 3 ms against 0.3 ms for the search (MAST's Q2 wall mesh). It
  now runs on 4 points first, the full budget only if failures remain:
  0.8 ms.
- Points outside the mesh always fail and always pay the full repair: a
  caller that may hand them (a segment crossing a concave wall) should mask
  them first.


## Block locator built on first use (2026-11-07, perf pass 5)
- `BlockStructuredScheme.__init__` built the block mesh's point locator for
  every container (0.9 s for the three levels of the JET multigrid, coarse
  levels never evaluated). `BlockStructuredMesh.locator` now builds it on
  first use through `scimba.run_outside_traces`, so a first use inside a
  trace (a traced evaluation) still builds it on concrete values.

## Bucket candidates, the default of unstructured meshes (2026-11-16)
- The old default was WRONG, silently, on thin curved cells and at poles.
  Measured on the JET flux cell list (4 x 48, closed core, the cap's wedges
  at the magnetic axis, X-point layer cells of aspect up to ~2600), feet of
  one backward step of a drift along the flux surfaces from the nodes: the
  greedy walk + repair left 277 / 835 / 3 294 of 2 397 / 9 505 / 37 857
  feet unlocated in the closed surfaces (Q2, refine 1 / 2 / 4, about 9-12 %),
  Q3 484 / 1 402; and 232 of the space's own NODES (6 %) before the pole fix
  below, whose values came out `nan`. Every caller reads `ok` only if it
  wants to: an interpolation, an error, a sample projection took the
  unlocated points' values from a wrong cell or an extrapolation. Hints (the
  start cell) change nothing: the walk stops in a straight-sided neighbour
  whose exact preimage is outside, and the repair budget (32) is a few
  percent of the misses.
- Causes: (1) the pole's cells (one collapsed edge) have a singular
  Jacobian on that edge, the Newton solve gave `nan`, the line search's
  `argmin` picked the `nan`; (2) thin curved cells: the planar corner merit
  ranks a neighbour first, the walk stops there (merit 0), the exact inverse
  says outside by 1e-6..1e-2.
- Fix 1 (`UnstructuredMesh._cell_to_unit_hypercube`): where the Newton step
  is not finite, the regularised least-squares step `(J^T J + 1e-12 tr I)^-1
  J^T r`; non-finite trials are skipped; the last (gradient-carrying) step
  falls back to the iterate. Unchanged where `J` is regular (bit-identical).
- Fix 2, `strategy="buckets"` (`CellLocator`, `locator_tables(buckets=True)`,
  `bucket_candidates`): host set-up once, a grid of about 2 buckets per cell
  following the cells across each axis, each bucket listing every cell whose
  node box (widened by 10 % of its extent: a curved edge bulges past its
  nodes) meets it (one vectorised pass, 6 ms on 589 cells; JET Q2 r1: 31 x
  39 buckets, at most 57 cells per bucket, the pole's). Locate: the bucket by
  index arithmetic, the planar merit of its cells, the best 4 ranked by 4
  plain Newton steps from the centre (`_rough_preimage`, no line search), the
  full inverse on the best 2, the first whose preimage is inside AND maps back
  (`|F(y) - x| <= 1e-8 (1 + |x|)`: a point off the mesh can leave the clamped
  Newton at an interior preimage). An unlocated point keeps its best cell with
  the preimage clamped to it (a bounded value next to the mesh, never an
  extrapolation: one unlocated foot at 1e15 had made a whole SL run diverge).
  No walk, no repair (a failure is a point off the mesh), no hint; branch-free,
  so `locate_pointwise` uses the same search (O(1) instead of ranking every
  cell).
- Measured (same feet, cold program excluded, one compile each; before = HEAD before P7):
  greedy 185 000 / 308 000 / 376 000 points/s at Q2 r1 / r2 / r4 with its 9-12 % misses;
  ranking every cell (`locate_pointwise`, the only correct option before) 71 000 / 39 000
  points/s at r1 / r2 (O(n_cells) per point, killed over 4 GB at r4); buckets 70 000 /
  72 000 / 67 000 at Q2 r1 / r2 / r4, 58 000 at r8 (151 105 points, 37 696 cells), 67 000 /
  65 000 at Q3 r1 / r2: flat in the mesh size, 0 feet unlocated in the closed surfaces
  except 3 of 9 505 at Q2 r2 (borderline, 1e-8 outside a curved boundary cell). Variants:
  4 full inverses 47 ms (r1) against 34 ms for 4 rough + 2 full; 1 full inverse after the
  rough ranking lost about 10 % more points.
- Memory: the batch is `chunked_vmap` in chunks of `budget_chunk(point_bytes)`,
  `point_bytes` from the bucket width, the nodes per cell and the Newton steps, calibrated on
  the unchunked measurement (339 000 points of the JET cell list: 7.4 GB, 22 KB a point).
  With the first, 4x pessimistic estimate (760-point chunks) the rate fell to 60 000
  points/s; calibrated (about 3 000 points) 67 000.
- Decision (user, 2026-11-16): "buckets" is the DEFAULT of `UnstructuredMesh`
  (`locator=`) and of `CellLocator`; "greedy" / "rings" stay as options for
  simple meshes where the walk is exact and cheaper. `ManifoldMesh` keeps
  "greedy" (its four-candidate surface search, above; the buckets are not
  measured on surfaces). Older pickled meshes read "buckets" and build the
  bucket tables on first use.

## Points lost by the buckets: ranking, curved layers, the pole's inverse (2026-11-25)
- Measured before (quadrature points of the flux meshes to the wall, located against their own
  cell): MAST-U 612 / 1302 / 629 (pole, Q2 r1 / Q3 r1 / Q2 r2) and 75 / 155 / 288 (O-grid centre),
  ITER 44 / 255 / 166 and 19 / 45 / 68, JET 2 / 5 / 8; JET inside psi_N = 0.95 26, its 4 x 48
  section 9; layers thinner than their edges bulge (8 x 16 cells, Q2, thickness 0.01) 1 528 of
  2 048. A lost point got a neighbour with the preimage clamped to its corner: a gradient of the
  field is then the neighbour's, or garbage (a plasma beta 4 times too small).
- Three causes, each proved on a small case (tests):
  1. the rank of the candidates was how far outside its cell the rough preimage is, SIGNED. Four
     plain Newton steps in a wrong cell can stop inside it (JET cell 821: (0.5501, 0.3811), 3e-2
     away from the point, rank -0.3811) and came before the right, exact preimage ((0.3807,
     0.3807), -0.3807). And the padding of the bucket (copies of its first cell, merit infinite)
     stayed among the candidates: the wrong cell took both places of the full inverse. More
     candidates were worse (103 lost with 8). Now: positive part of the excess + the residual over
     the cell's diameter, infinite for the padding.
  2. a curved cell thinner than the bulge of its edges is several cells outside its corner planes: its
     merit ranks it last. `cell_merits` (host, once): such a cell (planes off its own lattice by more
     than 5 % of its thickness) takes a quadratic least-squares fit of its inverse map, in the
     frame of its centre's Jacobian; the two best cells of that ranking join the four best of the
     planes'. The planes keep the poles (no quadratic inverse there; fits of error above 0.25
     refused): ranking by one merit only, or 2 + 2 candidates, loses the pole's cells (118 on JET).
     The rough Newton starts from the fit (from the centre it stalls at its clip). No curved thin
     cell: no table, the same search.
  3. `_cell_to_unit_hypercube` started from the straight cell's inverse, which degenerates in a pole's
     cell ((0, 0.5) whatever the point): 6 steps ended at 3e-6 and the point was rejected (2, 2) by
     its own cell (92 of 1 600 on a 2 x 8 Q3 disc, 157 of 1 200 on 2 x 6; 8 steps are not enough on
     1 x 5). Now the better of that seed and the nearest node (moved inside the cell); the locator
     gives the rough preimage instead of the straight one.
- After: 0 lost on every case above but MAST-U O-grid Q3 (2 of 91 900, eight cells tied at merit 0),
  JET Q3 (1). Points per second (100 000 quadrature points, loaded machine, before / after): Q1 / Q2 /
  Q3 disk 279 / 290 / 187 k to 260 / 239 / 173 k (the residual of the rough preimages, the second seed),
  JET to the wall Q2 256 to 163 k, Q3 refine 2 188 to 120 k (737 and 1 357 fitted cells: ten
  candidates instead of four). Flat in the mesh size; the chunk rule counts the candidates.

## `UnstructuredMesh.find_cell_index` through the locator (2026-11-18)
- `find_cell_index` inverted the map of every cell for every point, and it is
  the route the generic callers take (post-processed evaluation in
  `cell_expansion`, artificial viscosity, `plots_galerkin`). It now calls
  `locate` (buckets by default) whenever the mesh has its locator tables; the
  test-every-cell search stays only for a mesh built with `build_faces=False`
  (no adjacency, no locator). Measured on the 320-cell disk of
  `test_point_location` with 2560 points, jitted: 2.82 s -> 0.034 s (x82),
  identical cells. `test_it_agrees_with_the_brute_force_it_replaces` keeps an
  inline brute-force oracle; `test_find_cell_index_matches_the_cartesian_one`
  covers both paths.

## `locate_from`: the missed points through the other patch (2026-11-26)
- Measured in the backward spline diocotron (9 patches of 80^2 cubic cells,
  60 681 Greville points, `Interpolate` reads `rho^n` at the feet every step):
  the first inverse from the seeds misses 1 to 3 % of the feet, the points of
  the interfaces that crossed into the next patch. The old `lax.switch` over
  the spill sizes ended in a full location, which ran (65 ms) whenever the
  missed points did not fit the largest size; a `while_loop` of small
  rounds costs 3 to 4 ms of loop overhead.
- Now: the missed points are inverted once through their best-ranked OTHER
  patch (`patch_ranks` with the start patch excluded, one `_invert_chosen`),
  in a batch of the smallest `spill` size that holds them; the few left are
  located from scratch in rounds of the smallest size (one, nearly always).
  Default sizes `(n // 64, n // 32, n // 16)`. One location to compile
  instead of three: a first version with a round of each size compiled 7 s
  more over the run. Same result as `locate` (test at `atol = 1e-11` on the
  logical points, every `spill`).
- `_invert_chosen` handles its points in blocks of `max(gather,
  chunk_size())` instead of `gather` (256): 60 000 points in blocks of 256
  spent 14 ms in 700 rounds of the loop. The chosen points are gathered by
  `nonzero` (in order) instead of an `argsort`.
- `START_STEPS = 3` instead of 4 moved the logical points by 2e-8 on the
  test's displacements (not converged): kept at 4.
- In the diocotron step (profile, 80^2): the location is about 17 ms of a
  75 to 80 ms step, the Poisson solve 41 ms. The compiled step is unchanged
  within the noise of the machine (74.6 to 80 ms against 77.4); the run to
  t = 20 is 57.3 -> 53.8 s, compilation included (with the release of the
  field's tables).

## Reasons moved from docstrings (2026-11-18)

Text removed from the docstrings and comments of `block_structured_mesh.py` and `point_location.py` when they were cut down to what the code does. Reasons already stated above were not repeated.

### block_structured_mesh.py: `orientations`
- In 2D the orientation code is the former `flipped` flag (code 1 is the reversal).

### block_structured_mesh.py: `quadrature_permutation`
- The match is checked so that a quadrature rule that is not symmetric under the orientation raises instead of pairing wrong points.

### block_structured_mesh.py: `_segment_faces_and_caps`
- The continuity caps travel across interfaces the way the cuts did through the plasma pieces.
- Matching knots on the two sides of a segment, else refused, is plan decision D5 (the error messages cite it).

### block_structured_mesh.py: `BlockStructuredMesh` (`breaks`)
- The per-patch breaks are spline knots, from plan `notes/spline_derham_aligned_plan.md` P2/P3.

### point_location.py: `surface_corner_planes`, `surface_neighbours`
- The surface planes are straight-sided like those of a volume cell: they rank, the Newton decides.
- A surface mesh builds no faces, so its adjacency is read off the shared corner nodes.

### point_location.py: `background_grid`
- Buckets per axis follow the number of cells across that axis, the total kept at the isotropic count: a section times one long cell in an angle (Fourier modes) would otherwise spend a third of its buckets on the angle and start its walks too far.

### point_location.py: `_rough_preimage`
- The rough preimage (plain Newton, no line search, clamped) is enough to say which of a few candidate cells holds the point and too rough to evaluate in it.

### point_location.py: `CellLocator`
- `"buckets"` is exact on thin curved cells and at poles; the walks are exact on simple meshes only (JET flux cell list: the greedy walk misplaced 6 % of the nodes, see "Bucket candidates" above).
- `_bucket_chunk` is calibrated on the unchunked measurement: 339 000 points of the JET cell list (Q2, 57 cells in the fullest bucket) took 7.4 GB, 22 KB a point, which the per-point formula reproduces.

### point_location.py: `patch_block_planes`
- The blocks are of the global map, not of the mesh: a patch is better described by its blocks than by one polytope, since a curved or banana-shaped patch has a polytope that covers its neighbours and its blocks do not (see the SUPERSEDED entry above).

### point_location.py: `chunked_vmap`
- Chunks keep the intermediates of a batched `lax.switch` or slot read, which copy the patch data per point, at the size of one chunk.

### point_location.py: `BlockCellLocator`
- The ranking is a guess: a curved patch's polytope may cover its neighbours, and the round trip tells them apart. `_invert` returns `gap` because the inverse is clamped to the patch, so only the round trip tells a point of the patch from one outside it.
- Patches of one structure are stacked and the patch read by its slot: a branch per patch meant 112 copies of the inverse map on JET's wall mesh.
- `locate_one` inverts the candidates of every group with no switch over groups: under an outer `vmap` a switch would compute every group anyway.
- `_invert_chosen` gathers the active points of a group so that a point costs one inverse, instead of one per group.

## Rough preimage from the nearest corner (2026-11-26)
- JET to the wall (scimba-plasma O-grid cell list, Q3): one quadrature point of a curved cell next to the
  X-point, reference (0.966, 0.966), was located in its neighbour, preimage clamped. The ranking's rough
  Newton from the centre reached a root of the cell map's extension at (2.04, 1.17) (`det J` varies 8.7x in
  the cell), so the cell ranked below the neighbour (outside by 0.034) and neither was accepted.
- `_rough_preimage` now starts from the cell's corner nearest the point, moved half a node step inside,
  where it maps closer than the start (2D nodal cells). A collapsed corner (a pole's: two corners at one
  point) is skipped: its seed has no angle (the pole test failed with all 16 nodes as seeds). Cost: 4 corner
  distances and two forward maps per candidate. JET wall: 0 lost points; the bucket and walk tests pass.

## Rough preimage: both seeds, chosen after Newton (2026-11-27)
- The 2026-11-26 rule broke `test_the_carrier_transfers_are_exact_on_curved_cells` (O-grid disk, Q2, point
  (-0.5, -0.43)): two causes. (1) The corners were read from node indices `0, side-1, (side-1) side,
  side^2-1`, paired with unit points by a guessed node order: wrong on that mesh. Now the corners are the
  images of the unit square's corners. (2) Choosing the seed BEFORE Newton by the distance of its image is
  not safe either: from the nearer corner seed of a flat-angle corner of the disk, Newton reached a root of
  the map's extension. Now Newton runs from the centre and from the corner seed (4 steps each) and the
  result is chosen: less outside the unit cell first, then the smaller residual. Cost: twice the rough
  Newton per candidate. Bisected (first bad bc181282f); cell maps, point location, product de Rham and the
  plasma JET section tests pass.
