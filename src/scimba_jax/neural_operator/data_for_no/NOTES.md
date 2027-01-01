# neural_operator/data_for_no: design notes

Docstrings say what the data containers hold; this file says why they are
built that way.

## `PointCloudData` (`point_cloud_data.py`)

### Padded neighbour table instead of a packed one
- The natural storage for lists of different lengths is packed (point 0's
  neighbours, then point 1's, with an offsets array). It wastes nothing and
  is what the class used to do. But the packed length is the total number of
  edges, which depends on the geometry: on two 50-point clouds in the unit
  square, 500 edges against 468. `jit` keys on the shape of every leaf, so a
  cloud stored in a layer gave each geometry its own executable: a cache of 2
  for two clouds where the padded form gives 1.
- The shape `(cloud_size, max_neighbors)` is made of two chosen numbers, so
  different geometries of the same size trace to the same program. The price
  is the padding, and a cap to declare when several geometries must agree.
  `max_neighbors=None` sizes the table on the data (tightest fit, right for a
  single fixed cloud); a batch of geometries needs an explicit
  `max_neighbors`.
- A cloud that does not fit `max_neighbors` raises: dropping the neighbours
  that do not fit would still run and give a wrong answer.
- The packed view (`senders`, `receivers`, `distances`, `neighbor_offsets`)
  is rebuilt on demand by properties. Their length is the edge count, a
  geometry-dependent shape, so they must not be pytree leaves; nothing in
  traced code reads them. This follows the library's preference for
  recomputing over storing.

### `capacity` pads the number of points
- Two geometries rarely have the same number of samples, another
  geometry-dependent shape. `capacity` stores every cloud in a
  `(capacity, dim)` array, with `valid_point` marking the real rows.
- Padded rows sit on top of the first point rather than at the origin or at
  infinity: a point outside the domain would distort a radius search, and a
  NaN would poison every kernel it touches.
- They carry an integration weight of zero (weights are normalised by the
  number of real points), so every integral and every kernel sum weighted by
  `mu` ignores them; no caller has to mask them, which is why it is done here
  rather than in each layer.
- They are excluded from the neighbour search (the search runs on the real
  points, indices are mapped back): searching them would invent neighbours at
  distance zero. They are nobody's neighbour and have none.
- A density given for the real points only is extended with the first point's
  value: padded rows need a positive value they never use.

### Neighbour rebuild
- `refresh_neighbors` is eager and non-differentiable by definition: neighbour
  identities change discontinuously when two points cross a radius.
- `from_points` serves derived clouds such as clustering levels; explicit
  `integration_weights` suit clustered clouds, whose centroid masses are summed
  from their fine children.

## `HierarchicPointCloudData` (`hierarchic_point_cloud_data.py`)
- Coarse levels come from repeated widest-axis median splits: deterministic,
  no dense distance matrix, clusters spatially compact enough for a geometric
  pooling hierarchy. Parent labels address cluster centroids, so they serve
  directly for restriction and prolongation.

## `HierarchicMeshData` (`hierarchic_mesh_data.py`)
- The hierarchy is deliberately one of cell graphs, coarse to fine. The parent
  map between consecutive levels is stored with the levels, so pooling and
  unpooling are gathers and scatters rather than geometric searches.
- For Gmsh domains the parent map comes from `mapping.mesh_hierarchy`
  (`MeshHierarchy`, the Gmsh-facing API): Gmsh is called once for the
  coarsest mesh and each finer level is an exact 1-to-4 split. This preserves
  nesting, the property a multilevel operator needs, and is preferable to
  remeshing independently at every `h` when transfers must be exact.
- Graph arrays stay dynamic pytree leaves, avoiding one compile-time constant
  per mesh level; `prolong` and `restrict_mean` are jit-friendly.
- Nodal graphs are excluded: their transfer needs finite element
  interpolation, not a cell parent map (`NestedTransfer` does that for FE
  DOFs).
- `transfer_info` returns enough to implement a learned pooling without
  recomputing topology: aggregate each coarse node's CSR slice, then unpool
  with `parent_of`. The child count may differ between patches in an
  adaptively refined block hierarchy.
- `restrict_mean` is a primal pooling operator, deliberately distinct from
  residual restriction, which should be the transpose of a learned or
  physics-specific prolongation.
- Block meshes: the parent relation is purely tensorial inside each patch,
  so it holds for curved mappings and non-conforming interfaces alike. A
  patch may refine anisotropically and at its own rate. Interface edges are
  kept by `MeshData`; only the parent map is computed in the patch's tensor
  coordinates.
- Per-level `ball_radii` serve a multilevel network that integrates over a
  larger physical radius on its coarser levels.

### Padded levels
- `MeshData(capacity=...)` makes hierarchies of different meshes share one
  shape, to be stacked and `vmap`-ped; `capacities` is what makes them
  stackable. Parent maps and cross balls are padded the same way: a padded
  fine node has the last padded coarse node for parent, a padded cross pair is
  a loop between the two last padded nodes, and the padded nodes' zero measure
  keeps them out of every measure-weighted pooling. The checks run on the real
  nodes.

### Cross-level balls
- The spatial relation between consecutive levels (fine cells within `r` of
  each coarse centre, in the fine level's ball metric) is searched once at
  construction. It is what a neural-operator pooling integrates over (a ball,
  not the parent map) and, like every ball in `MeshData`, it is read
  afterwards, never searched again.
- Euclidean: a KD-tree on the fine centres. Geodesic: the fine level's edge
  graph, from each coarse centre's nearest fine cell (same anchoring as
  `MeshData.distances_from_point`), one bounded search per chunk of anchors as
  `MeshData` does; the anchor itself (excluded there) belongs to the ball.

## `MeshData` (`mesh_data.py`)

### Topology on the host
- The graph is topology, built eagerly on the host. Keeping that work out of
  a JAX trace matters: connectivity is integer data, needs no gradient, and
  building it with dense `(n, n)` arrays is slow and enlarges the compiled
  neural-operator programs.
- Entities: `"cells"` (default when unambiguous) gives one node per cell,
  joined through interior faces, for `Mesh`, `UnstructuredMesh` and
  `BlockStructuredMesh` (block interfaces are edges too). `"nodes"` gives one
  node per geometric node: Q1 vertices on structured and block meshes, every
  geometric node on an `UnstructuredMesh`. High-order tensor cells are
  connected only along their reference-grid edges, never as a full clique.
- `point_cloud` follows the entity's ordering; passing it suits a state
  sampled on a mesh, omitting it gives cell centres.
- `entity="auto"` refuses an ambiguous point count instead of silently
  connecting the wrong quantity.
- `build_neighbors` is eager sparse CSR; it replaced a dense reachability
  matrix and its repeated dense matrix products.
- The Euclidean radius graph uses `cKDTree` (`O(n log n + E)` host work)
  rather than an `(n, n)` JAX distance matrix. Neighbour topology is discrete:
  rebuild it after moving a dynamic point cloud (Euclidean or geodesic).

### What is in the pytree
- The data a layer reads, and nothing else. The mesh is host-side metadata
  (`mesh`, out of the treedef): in the treedef, two meshes, even of one
  topology, would be two programs and could not be stacked.
- What the layers need from the mesh (cell measures or lumped nodal masses)
  is computed once at construction (`measures`). Before, it was computed at
  every forward pass, reading the mesh as a constant of the program.
- Measures come from the cell quadrature rather than a global `h`, so they
  follow curved mappings, unequal cells and non-conforming patch refinements
  exactly; for unstructured nodal graphs the local `int_K phi_i` terms are
  scattered to shared nodes (finite-element mass lumping).
- `sampling_density`: with a discrete measure `m_i`, `rho_i = 1/(n_nodes m_i)`
  makes the importance weights `1/(n_nodes rho_i)` exactly `m_i`.

### Balls
- `ball_radii` declares balls once, so a layer integrating over `B(x_i, r)`
  reads a stored table (`ball`) instead of searching: the same declare-once
  convention as `PointCloudData.radii`. Reading is a plain lookup, so a layer
  traces and jits with no host-side geometry in the way. Empty by default: a
  graph used for message passing along its edges needs no ball.
- `ball_neighbors` is the eager search; call it directly only for a ball the
  constructor was not told about.
- Geodesic metric (summed edge length along the mesh): two points facing each
  other across a hole are far apart, since only a path around the hole joins
  them. It does not shortcut through a hole the mesh does not cover.
- Geodesic search is one bounded `scipy` Dijkstra per node, in chunks of
  sources (`_bounded_dijkstra_pairs`): a call from Python costs far more than
  a search bounded to a few dozen nodes, and `scipy` runs one call's sources
  in C. Chunking bounds the dense `(chunk, n)` block a call returns (one call
  from all sources would be `(n, n)`). The `limit=radius` cutoff keeps each
  search local, but this still does not scale to very large meshes the way the
  `cKDTree` route does.
- Every geodesic pair is found from both ends, so the list is already directed
  and sorted by source then target, the order `_directed_unique_edges`
  produces: both metrics index their rows identically.
- `distances_from_point(x, "geodesic")` anchors `x` to its nearest node and
  adds the hop: `d_geo(x, j) ~= |x - anchor(x)| + d_geo(anchor(x), j)`. Exact
  when `x` lies in the anchor's cell, an approximation that worsens with mesh
  coarseness otherwise. Eager, not jittable, not differentiable in the choice
  of anchor: one unbounded Dijkstra per call, the price of following the mesh
  edges for a point that is not a node. The Euclidean case is plain JAX,
  traceable and differentiable.

### Padding (as in `PointCloudData`)
- `capacity` makes graphs of different meshes share one shape: one compiled
  program and a `vmap` over meshes.
- Padded nodes come last, sit on the last real node, have zero measure. Padded
  edges and ball pairs are loops on the last padded node, appended at the end
  so every table stays sorted by sender. They never reach a real node: a real
  node's degree, mean and ball sum are those of the exact graph, and a ball
  weight `mu = 0` removes the loops from every quadrature. A capacity too
  small raises; it never truncates.

## `GridData`: the domain compares by type and bounds (2026-10-04)

The domain sits in the `aux_data`, and a domain compares by identity: two grids
built alike had two treedefs, so rebuilding a grid recompiled every FNO that
used it. `_BoundsKeyed` keys the domain on `(type, bounds)`. The bounds must
stay in the key: `fno.py` reads `domain.bounds` at trace time, so they are
constants of the compiled program, and two grids with different bounds need
two programs. The former docstring claimed the opposite (one executable for
different bounds); it was false since the FNO reads the bounds.

## `MeshData`: cell centroids in one compiled program (2026-10-04)

`_cell_centres` looped in Python over `mesh.cell_centroid(i)`, one eager
dispatch chain per cell: 4.75 s on the finest JET level (1932 cells), 0.32 s on
a 32x32 grid. `_cell_centroids` is a module-level `jit(vmap(cell_centroid))`
taking the mesh as an ARGUMENT (closing over it would bake the geometry into
the program): 0.02 s, identical values.

## `MacroPatchData` (`macro_patch_data.py`)
- The support of the patched attention: the macro-cells of a `MacroMesh`,
  each sampled at the images of the same tensor Gauss-Legendre nodes of
  `[0, 1]^2`. Fields are `(P, n, channels)`.
- Two sets of weights, for two integrals: `reference_weights` `(n,)` sum to
  one and integrate on `D'` (the patch inner products); `weights` `(P, n)` are
  `w_q |det J_p(xi_q)|` and integrate on the physical domain (instance norm,
  errors, the flattened cloud given to the cloud networks). Measured on the
  lopsided domain (49 P2 cells): the area is 5.4726 at 3x3, 4x4 and 6x6 nodes,
  the polygon of the wall 5.4735.
- `flat_points()` / `flat_weights()` give the same nodes as one cloud, so a
  patch network and a cloud network can be trained on the same points.
- `patch_mask` pads the number of patches (one shape for several meshes).
- Built cell by cell with one jitted `vmap(forward)` and `vmap(jacfwd)`: the
  mappings of one class share a treedef, so the loop compiles once per class.
