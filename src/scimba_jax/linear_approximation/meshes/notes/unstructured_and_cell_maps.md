# linear_approximation/meshes: Unstructured meshes, Gmsh, cell maps, quad fill

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Unstructured meshes (`unstructured_mesh.py`)

### Design
- What changes from `Mesh` is smaller than it looks: everything the bases and
  schemes ask of a mesh goes through two maps (reference square to cell and
  back), quadrature and a face list. On a grid those maps are diagonal affine
  maps from `n_cells`; here each cell carries its own, interpolated from its
  nodes. The bases (Lagrange, Raviart-Thomas, Nedelec) are untouched.
- The geometry uses the FEM's own shape functions (`sum_j N_j(x_ref) X_j`,
  the tensor Lagrange basis already written for the unknowns): no second
  interpolation scheme, a curved cell costs a higher `p` and nothing else.
  `_reference_lagrange` reuses `local_lagrange_basis` on a one-cell unit
  mesh: geometry and unknowns in the same functions is what makes the
  element isoparametric. `_ReferenceCell` states the identity maps as a tiny
  object instead of special-casing the basis.
- The RT Piola transform needs no change: it differentiates the composed map
  with `jax.jacfwd`, so it follows a bilinear or curved cell as it stands.
- The per-cell maps are one array of node coordinates. A list of mapping
  objects cannot be indexed by a traced cell index (every `vmap` over
  cells), an array can (a gather). `from_macro_mesh` drops `MacroMesh`'s
  per-cell mapping objects for the same reason; its node order is already
  the tensor order of the Lagrange DOFs, so it is a relabelling.
- `_cell_forward` is the single definition of the geometry. It used to be
  written inline in seven places (volume quadrature, face quadrature, face
  normals, cell size, inverse expansion, bilinear seed, point map); an extra
  mapping composed into six would have been a bug in the seventh, found late
  and only on a curved case. Every caller takes its `jacfwd`, so the
  Jacobian of the composition `d(G o F)/dx_ref` comes for free.
- `mapping` is always the identity (`_IDENTITY`): the bases compose it with
  the cell map, so an extra mapping put there was applied twice (removed
  2026-10-04, commit 5a8f6f64). One shared identity: its functions sit in the
  mapping's `aux_data`, and fresh lambdas per mesh made identical meshes
  unequal treedefs, so every rebuild recompiled (as in `cartesian_mesh`).
- `parametrisation` + `cell_parameters` (2026-10-13): the cell map becomes
  `X(sum_j N_j(x_ref) Q_j)`, a Lagrange cell in a parameter space pushed
  through `X`. Asked for by the flux-aligned tokamak study (scimba-plasma-dev
  `mesh/anisotropic_diffusion_bases.py`): an unstructured mesh whose Q_k space
  holds every polynomial of degree k in flux coordinates, the aligned basis
  on a non-aligned mesh. It enters `_cell_forward` only, the single definition
  of the geometry, so quadrature, faces, inverse expansion and Newton follow;
  the bases never see it (unlike the removed `mapping`), hence the separate
  name. `nodes` stay physical: Dirichlet positions, `label_boundary`, the
  locator and the Newton seed (corners) read them, and the constructor checks
  `X(cell_parameters) == nodes[cells]`. Parameters are per cell, not per node,
  so a periodic parameter (an angle) is unwrapped cell by cell while the
  connectivity stays periodic. `X` is any object with `forward(q)`: a
  `BSplineSurface` (children, so differentiable) or a plain object (aux_data,
  compared by identity). Measured on a quarter annulus in polar coordinates:
  area of Q1 cells exact to 4e-16 (0.23 off without), `u = r^2` solved to
  9e-16 by Q2 (9.5e-4 isoparametric).
- `nodes` and `mapping` are `dynamic()`. `nodes` is float geometry written in
  numpy (Python reads it at setup: the locator, face midpoints), which the
  automatic classification would send to the `aux_data` as a compile-time
  constant. `cells`
  (integers) stays in the `aux_data`.
- `dim` is the reference-cell dimension (shape functions, quadrature, node
  count); smaller than the ambient one only for `ManifoldMesh`.
- `n_cells` returns the total as a one-entry array so code reading it as a
  count keeps working.
- `build_faces=False` gives a mesh that integrates over its cells only
  (volume terms, projections, error norms); anything reading a face finds
  empty arrays. An escape hatch for non-conforming connectivity
  (`_build_faces` itself works in any dimension). With no
  faces the `"faces"` mode has nothing to store; `"volumes"` stays.
- `boundary_groups`: a file or a Gmsh loop carries no side names, so
  `label_boundary` names them (`"boundary"` needs no entry, see
  `boundary_faces`). It builds a new dict: the assignment drops the cached
  value key (`ScimbaPytree.__setattr__`), and an in-place update kept the key
  of the mesh without the group. It also takes face indices (2026-10-12), as
  `label_cells` takes cell indices: a Gmsh physical group is a list of faces,
  not a predicate (see "Gmsh files" below).
- `_ReferenceCells` builds the unit cell for any dimension on demand. A fixed
  `{1, 2, 3}` sufficed while meshes filled ordinary space; a phase-space
  product of a 2D domain and a 2D velocity surface has 4D cells, and the
  missing key surfaced as a bare `KeyError` inside the shape functions. The
  objects are kept because the reference cell ends up in a mesh's
  `aux_data`, where two equal-but-distinct objects make two traces.

### Inverse map
- `local_inverse_expansion`: the assembly never searches for a preimage (its
  points are the unit Gauss points pushed forward), but needs a function of
  the physical point, which a weak form differentiates (`u.gradient("x")`).
  Expanding `F^-1` about `x_hat` (inverting `F(x_hat + s) = y_0 + J s +
  B(s, s) / 2` term by term) gives both. Autodiff then gives at the
  quadrature point the exact value, the exact gradient `J^-T grad_xhat`, and
  with the quadratic term the exact Hessian, curvature included. First order
  is exact when only gradients are asked (the usual weak forms). It differs
  from a `custom_jvp` returning a constant `J^-T grad_xhat`: that rule does
  not depend on `y`, so JAX differentiates it to zero and a strong-form
  Laplacian comes out silently null; the series keeps every order right and
  the dropped ones visibly absent. Cheap: `B` is `dim^3` (2x2x2 in 2D),
  against the twelve Newton steps with a 2x2 solve each it replaces.
- `exact_hessian`: one `jacfwd(jacfwd(F))` per quadrature point, measured
  x6.6 on JET's Q3 mesh (9.60 s against 1.46 s) for a solution identical to
  five digits. Needed for a strong-form residual or any second-order term on
  a curved mesh: off, the Hessian is short by the cell's curvature with
  nothing raising (the error the Newton path made before). Measured on a
  10-cell curved disk: the Laplacian of the DG solution differs from a
  finite difference of the same callable by 220 % off, 2e-06 on. The volume
  storage holds no second derivative, so `geom` is ignored then. Gathering
  the cell's nodes only when `geom` is absent: otherwise dead code XLA drops
  at run time but the trace pays (224 equations on a multi-space assembly).
- `_nodes_of` squeezes the index: the DG face path passes a shape-`(1,)`
  index (a `where` on a one-element slice); the Cartesian index arithmetic
  broadcasts, but a gather returns `(1, n_nodes, dim)`, which turns every
  downstream Jacobian into a batch of one and makes `linalg.solve` reject
  the pair. `_unit_hypercube_to_cell` is rank-preserving for the same kind
  of reason (the bases pass a single point and index the result).
- `_cell_to_unit_hypercube` (Newton) is for point location and evaluation at
  arbitrary points only; for the assembly a nonlinear solve is slower and,
  on a distorted cell, unreliable. A fixed step count (`_INVERSE_NEWTON_STEPS
  = 6`): static under jit, and a residual-based stop would be
  differentiated too. It was 12 until 2026-11-22, when 400k moved points of a
  diocotron run spent most of each step in it: from the bilinear seed, 4 plain
  steps reach 1e-14 on the refined disk and on JET (h = 0.1 and 0.05, same
  accepted set as 12), the polar pole (singular J, linear convergence) needs
  6 (`test_reconstruction_polar`). Inversion of 400k points 1.27 s -> 0.67 s,
  `locate` 4.95 s -> 3.30 s (buckets), 1.5 s -> 0.88 s (rings from the old
  cell).
- Rejection by residual (`_INVERSE_RESIDUAL`, relative to the cell
  diameter). The locator accepts a point when x_hat is in [0, 1]^d and never
  looked at the residual: for a point far outside the cell, Newton does not
  converge and the iterate can land inside. Measured on JET h = 0.05 with 12
  steps: one point in 97k (shifted half a cell) accepted with residual 4e-2;
  with 4 steps another one. An unconverged inverse now returns
  `_INVERSE_REJECTED` (2.0, outside the slack), so every caller rejects it;
  an inside point converges to 1e-15 and is untouched.
- Seed: the analytic bilinear inverse through the four corners, exact for a
  straight-edged quad. Starting from (0.5, 0.5) failed on JET's divertor
  notch: four cells out of 483 diverged (round-trip error 3e4) and the basis
  put a spurious maximum of 2.7 (FEM) and 430 (DG) there, while the mesh
  was fine (Jacobians positive, boundary closed). The seed is clamped (on a
  nearly degenerate corner quad it can be huge or NaN; an unclamped seed
  gave 16 failing cells instead of 4) and pushed through the extra mapping
  (that mapping is gone; with a `parametrisation` the corners are the nodes,
  already physical)
  (else Newton starts on the other side of the deformation). In 3D,
  `_bilinear_inverse` (a 2D quadratic) has no trilinear closed form: the
  affine map through the corners (`_affine_through_corners`, a matmul
  against a constant pseudo-inverse, nothing decomposed in the trace) is
  exact for a parallelepiped; the cell centre is what 2D moved away from.
- Backtracking line search then clamp (`_INVERSE_BACKTRACK`,
  `_INVERSE_SLACK = 0.25`, nonzero because a neighbour's quadrature point is
  legitimately outside and `find_cell_index` relies on being told so). A pure
  Newton step leaves a strongly curved element on the first iteration, where
  the map is an extrapolating polynomial and the iterate runs away (how a
  round-trip error of 3e4 arises on a sound cell). Capping the step length
  is not enough: the residual is never required to go down, and the iterate
  stalls against the clamp (2.6e-2 on JET's notch, measured). The six
  candidates are evaluated at once (static count, `forward` is a small
  polynomial); alpha = 1 wins near the root, so the quadratic rate holds.
- Iterate without gradient, then one step that carries it: `d(F^-1) =
  (dF)^-1`, and by the implicit function theorem that single step reproduces
  it once converged. Reverse mode through the scan fails outright: the
  transpose of the solve inside a scan arrives batched, and JAX reads a
  stacked `(n, d, d)` against `(n, d)` as an old-style batched 1D solve. Only
  visible when basis gradients are asked (DG, any weak form). Same ambiguity
  in `_local_weights_points_interface`, hence a per-point `vmap` of the
  solve.
- `unit_cell_quad_points` reads an explicit flag, not
  `hasattr(mesh, "local_inverse_expansion")`: that duck typing read "can
  expand its inverse" as "wants unit points", and when `Mesh` gained the
  expansion for the block-structured interface path every structured mesh
  flipped onto the unit-cell path and 52 tests failed.
- `find_cell_index` is brute force on purpose: point location is not on the
  assembly path, so `O(n_cells)` only at evaluation; the accelerated version
  is `locate`. A one-point batch is squeezed like `Mesh.find_cell_index`
  (given `(1, d)` it answers a `(d,)` point and a scalar index): surprising,
  but `VariablesDG` gathers with the index unsqueezed, so `(1,)` gives a
  batched theta and a mismatched einsum. Reproduced as is: fixing
  the convention is a separate change in the other mesh.
- `locate`: 55x on an 80-cell disk, 417x on a 500-cell one, 106x on the JET
  wall (brute force is `O(n_cells)`). It returns the preimage because a
  caller almost always evaluates a basis there next; recomputing it would
  run the Newton again. `ok` is never silently wrong: the winner is
  confirmed by the exact inverse and a rejected point is repaired or
  reported. `greedy` has a fixed cost per step and can be misled near a
  curved shared face (repaired). The `_scimba_locator` cache saves the
  wrapper object only.
- `_build_locator_tables` runs at construction, after the faces
  (`cell_neighbours` reads them; without faces, no search, and the lazy path
  raises instead of making tables that would answer anything). Built lazily
  by the first `locate`, it ran inside a traced assembly
  (`VariablesFE._classical_local_evaluate_pure` locates a point per
  quadrature node) on a traced mesh, and `cell_corner_planes` raised
  `TracerArrayConversionError` at `np.asarray(mesh.nodes)`; that is why
  `nodes` had to stay a compile-time constant. Paid once at setup. `counts` is the only static field (`first_guess` does
  `int(self.counts[axis])`), so it lives in the `aux_data` apart from the
  array children.

### Faces and storage
- `_faces` is a pure function of `cells`, `order` and `dim`: nothing about
  faces travels through the pytree; an unflattened copy rebuilds them on
  first use, and a copy that never reads a face (an optimiser round trip)
  never pays the host-side sort.
- `_build_faces` assigns left/right sides from a stable `argsort` of the face
  index (first occurrence left, next right), the loop it replaced being half
  the time: 73.8 -> 42.6 ms at 20 480 cells, identical tables (2026-10-04).
  The tables are rebuilt on every unflattened copy (`_scimba_faces` is not
  carried); copies happen at trace time, not per iteration, so no global
  cache was added.
- `label_boundary` computes face midpoints in numpy: a midpoint is linear in
  its cell's nodes, one row of averaged shape functions per face type. It was
  an eager vmap of the full face geometry (Jacobians, Nanson solves): 1272 ms
  for the first call on 20 480 cells, 23 ms after; now 27 ms and < 1 ms. A
  jitted version taking the mesh recompiled at every call, since the call
  changes `boundary_groups`, hence the treedef.
- `_build_faces`: the same interior/boundary criterion as the DOF map, the
  only one available without the file's tags. Local faces are the first and
  last slices of the tensor node grid along each axis, `(-x, +x, -y, +y, -z,
  +z)`, the order of the reference normals and of `surfacic_points`. Faces
  are keyed by their sorted corner nodes: two cells sharing a face agree on
  that set whatever their listing order, and in a conforming mesh the corners
  determine the face (`2**(d-1)` integers instead of `(order+1)**(d-1)`).
- `_match_face_orientations`: the physical face quadrature comes from the left
  cell, so the right cell needs the parameters landing on the same points.
  In 2D the cells agree or disagree on an edge direction (one bit); in 3D a
  shared quadrilateral can be seen through any of the eight symmetries of
  the square. Read off the node lists instead of deduced from geometry: the
  two cells list the very same nodes and exactly one symmetry makes the lists
  equal in a conforming mesh. Candidates `(dim-1)! * 2**(dim-1)`, tried whole
  and vectorised over faces; enumerated because the point is to try them all.
- `faces_right_reversed` is kept because the FEM DOF map is written on it; in
  3D an axis swap is not a flip, so it refuses instead of returning a bit
  right half the time.
- `_store_int_nb` is connectivity, so derived (numpy) and never a pytree
  child: integers have no derivative, and among the children any optimiser
  partitioning a space's parameters stops with "grad requires real- or
  complex-valued inputs, but got int64" from far away.
- Face storage is worth it here and not on a grid: this face geometry is
  interpolated (forward map, Jacobian at every face point, determinant,
  Nanson factor). Measured at 13.7 % of the interior flux assembly on JET
  (1.07 ms of 7.82), the bulk of a DG matvec, paid at every Krylov
  iteration. Held as children: in the `aux_data` they would be compile-time
  constants and the mesh could not differentiate through its geometry. The
  schemes test the fields (`None` = compute on the fly); an absent attribute
  would be an `AttributeError` three frames into the assembly. All stored
  fields are set before any pre-computation (the jitted call flattens the
  mesh mid-constructor). Turning storage off trades the memory back, or
  allows differentiating through node positions (not needed to move the mesh
  by a global mapping, as on the Cartesian one).
- Jitted fills: the eager `vmap` dispatches op by op. Measured on a curved
  patch, 1 167 ms at the first call against 226 ms compiled, ~0 afterwards
  on known shapes. On the 100 000-DOF unstructured disk this alone took the
  setup from 9.4 s to 21.1 s (storing cost more to set up than it saved).
  `_face_expansion_batched` measured on a straight-edged 2-cell mesh, cold:
  eager (`fill_face_expansion` before) 0.65-1.3 s, jitted 0.03-0.07 s. One
  call for both face sets (two executables per level otherwise); a boundary
  face has its owning cell only (`faces_left`), used for both sides.
- The face expansion matters most here: no closed-form inverse, so every
  basis evaluation on a face goes through it. Both sides stored, they differ
  (two unit-cell coordinates per point, different local edges, maybe
  opposite order). The volume storage includes the extra mapping
  (`_cell_forward`), so a mesh under an r-adaptive map stores the map's
  geometry.
- `face_unit_cell_points`: the volume case is trivial (one unit Gauss set for
  all cells), a face is not. `_face_tangential_points(edge)` reads the rule
  of the left cell's face type (its points with the fixed axis removed, the
  order `_face_reference_points` fills), and `_face_weights(edge)` its
  weights. Until 2026-10-23 both read face 0 for every face, which is the
  same thing for an isotropic rule (checked bit for bit in 2D and 3D) and
  wrong for a `ProductQuad`, whose section faces (Gauss x uniform) and phi
  faces (Gauss x Gauss, zero-padded) differ. The right side permutes and
  flips the left side's tangential points, so a symmetric rule per axis is
  all it needs (Gauss and the uniform midpoint rule both are).
- `_local_weights_points` has no `1 / n_cells_total` factor: on a grid that
  scale is the cell volume, here the determinant carries it. Nanson as on
  the Cartesian mesh (`det J * ||J^{-T} n_ref||`, the stretched reference
  edge length) with this cell's `J` and no `scale_face`. `ref_rule` bypasses
  the volume storage for Lobatto condensation (integrating at the basis nodes
  makes the mass diagonal; see `variables/mass.py`); its description was in
  French and is translated here.
- `cell_centroid` is the image of the reference centre, which differs from
  the node average on a curved cell; the bases use it as the origin of
  cell-local coordinates. `cell_extent` uses the same definition as the
  Cartesian mesh (row norms), so a monomial basis is conditioned the same
  way on both.

### Hexahedra and lattice topology (2026-10-12)
- Nothing in `UnstructuredMesh` was 2D-only: `_build_faces`,
  `_match_face_orientations`, the Newton inverse (affine seed in 3D), Nanson
  and storage all ran on hexahedra. What was 2D-only sat downstream (DOF maps,
  refinement, transfers). Checked on a box whose cells are each turned by a
  random symmetry of the cube (all 48, reflections included) and whose nodes
  are relabelled at random: the faces see both axis orders and all four flip
  patterns, and FEM Q1/Q2/Q3 and SIPG Q1/Q2/Q3 give the structured box's
  solution to 3e-15 (`test_unstructured_3d.py`). A reflected cell has
  `det J < 0`: weights use `|det J|`, and the outward normal `J^-T n_ref` does
  not depend on the sign, so nothing had to change.
- Two ways to get hexahedra: a generic `UnstructuredMesh(nodes, cells)` with
  `(p+1)^3` nodes per cell, or `tensor_mesh(section, mesh_1d)` (an
  unstructured quad section times a 1D mesh; `_unstructured_product`). Both
  give the same class, so everything below applies to both.
- `lattice_entities` / `number_lattice_nodes`: the one place that decides
  which lattice nodes two cells share. A node of the `(k+1)^dim` lattice lies
  on the entity spanned by its free axes; it is keyed by that entity's corner
  ids (global, sorted) and its integer multilinear weights on them, sorted the
  same way. The key does not depend on how either cell orients the entity, so
  no orientation table is read: the same code numbers vertices, edges, faces
  and interiors in 2D and 3D, at any degree, and Q3 (four nodes on each face,
  none of them symmetric) glues correctly under all 8 face symmetries. Used by
  `UnstructuredNodalDofMap` (`k` = element degree) and by the refinement in
  `mapping/mesh_hierarchy.py` (`k = 2p`, the resampled lattice). Numbered by
  `dedupe_rows` (successive 1D `np.unique`): measured 2.7x faster than
  `np.unique(axis=0)` on 92 160 rows of 4 columns; entities are numbered first
  (sorted corners) and a node by `entity * n_codes + weight code`, so the wide
  key is never sorted as a row.
- `boundary_cell_faces` finds the boundary from the cells alone (a face seen
  once), for a mesh built without its face table; with faces built the DOF
  maps read `external_faces_idx` instead (cached with the mesh, 0.1 ms against
  7.6 ms on 11 520 cells).

### Local numbering conventions (for anything glued on these cells)
- Nodes: tensor order, first axis slowest: multi-index `(i_0, ..., i_{d-1})`
  at flat `sum_a i_a (p+1)^(d-1-a)`, reference point `i / p`. Same order as
  `local_lagrange_basis`, `macro_mesh` and `tensor_node_order`.
- Corners: flat corner index `sum_a b_a 2^(d-1-a)`, bit `b_a = 1` at the far end
  of axis `a` (`cell_corners`, `_corner_positions`).
- Faces: local face `2 * axis + far`, i.e. `(-x, +x, -y, +y, -z, +z)`; outward
  reference normal `(2 far - 1) e_axis` (`_reference_normal`). A face's
  tangential coordinates are the remaining axes in ascending order
  (`_face_reference_points`); `face_lattice(dim, k)[f]` lists its nodes in that
  order and `face_corner_lattice(dim, p)[f]` its corners.
- Shared face: the left cell is the first occurrence in `_build_faces`, and a
  boundary face's owner is always the left cell. The right cell sees the left
  cell's tangential point `t` as `take(t, faces_right_perm)` then
  `1 - .` on the axes of `faces_right_flip` (`face_unit_cell_points`).
  `faces_right_reversed` is the 2D bit only.
- Edges (3D): not tabulated by the mesh. A cell edge is an entity with one free
  axis in `lattice_entities(3, k)` (its corners give the global vertices). The
  orientation-free convention used here is the one to reuse: orient a shared
  edge from its lower to its higher global vertex id, and give a shared face the
  frame of its corners sorted by global id. A cell's local direction along an
  edge (increasing reference coordinate) agrees with the global one iff its
  first corner has the smaller id; an edge moment of odd degree then takes the
  sign of that comparison.
- Refinement: child `a` (bits first axis slowest, `2a+b` in 2D, `4a+2b+c` in
  3D) covers the reference sub-cell `prod_d [a_d/2, (a_d+1)/2]`; fine cell
  `2^dim * c + a` (`refine_lagrange_cells`, `MeshHierarchy.children_of`).

## Gmsh files (`gmsh_io.py`, `gmsh_shapes.py`, 2026-10-12)
- What existed: `mapping/macro_mesh.py` drives a live Gmsh model for 2D quads
  (`_extract_tensor_quads`, no file, no physical group, no hexahedra). Missing
  were a reader of `.msh` files, hexahedra and the named groups.
- One parser for files and live models: `from_gmsh_model` writes the model to
  a temporary `.msh` and calls `read_gmsh`. Two readers (file text, Gmsh API)
  would be two places to keep in step on node order and groups; the file is
  the one a user brings anyway. Plain numpy, so reading needs no Gmsh. MSH 4.1
  and 2.2, ASCII only (binary refused with the option to change).
- Cost: one numpy conversion per entity block (4.1) or per run of equal
  element type and tag count (2.2, whose lines differ in length), never a
  Python loop per cell. Measured on a 38 947-cell Q2 disk (9.8 MB): 0.23 s,
  0.10 s converting text to numbers and 0.10 s cutting it into sections and
  lines.
- Node order: per element type, the tensor index of each Gmsh node, read off
  `gmsh.model.mesh.getElementProperties` (reference coordinates in
  `[-1, 1]^d`) and tabulated so that reading needs no Gmsh; the test compares
  the table with Gmsh. Quads of degree 1 to 4, hexahedra 1 to 3; the
  incomplete 8-node quad and 20-node hexahedron are refused
  (`Mesh.SecondOrderIncomplete = 0`), as are triangles (recombine).
- Orientation: Gmsh emits the transfinite O-grid petals clockwise (4 of 5
  cells at `n = 1`, 16 of 20 at `n = 2`); they are mirrored along their first
  axis by default (sign of the centre Jacobian of the corner map, vectorised).
  `UnstructuredMesh` does not need it (`|det J|`, outward normals from
  `J^-T n_ref`): `orient=False` gives the same area to 1e-13. A `MacroMesh`
  reorients by its own rule anyway.
- Groups: a face group is matched to the face table on sorted corner ids (one
  `dedupe_rows` for every group), no coordinate and no tolerance. A physical
  curve inside the domain (an interface between two regions) is not a
  boundary: skipped with a warning naming it. A group called `"boundary"` or
  `"all"` would be shadowed by the reserved name in `boundary_faces`: refused
  unless it is the whole boundary. A cell group covering every cell (the
  usual `"domain"`) is not made a region, since `label_cells` refuses
  overlapping regions and every other group would overlap it.
- A planar 2D mesh loses `z`; a curved surface keeps it and becomes a
  `ManifoldMesh`. Gmsh saves only the elements of physical groups once any
  group exists (`Mesh.SaveAll = 0`), so a model with named sides and no
  domain group gives a file with no cell: the error says so.
- Builders (`gmsh_shapes.py`): Gmsh's high-order optimisation only on the
  recombined unstructured meshes. On a transfinite O-grid it moved the
  straight centre square's mid-edge nodes by 1e-10 to 1e-8, and
  `MacroMesh.from_lagrange` then described that cell as curved (`q2` instead
  of `bilinear`, a second traced signature). `generate_ogrid_disk_quad` in
  `mapping/macro_mesh.py` is the older array-returning twin of
  `gmsh_ogrid_disk`; not merged, since its callers' node numbering (measured
  examples) would change.
- Blocks: a transfinite model meshed with one element per block (`n = 1`, or
  `mesh_geo_file(..., one_element_per_block=True)` which sets every curve to
  two nodes) is the macro-mesh of a `BlockStructuredMesh`
  (`GmshMesh.macro_mesh`, with each face group as `(patch, side)` pairs, the
  side named as the patch `Mesh` names it). 3D goes through
  `HexMacroMesh.from_lagrange` at the model's degree (curved hexahedral
  blocks, 2026-10-12; it raised before the 3D `LagrangeQuadMapping`): the Q2
  Gmsh ball at one element per block gives the block mesh the unstructured
  mesh's volume to 1.8e-15 (error to the ball 1.12e-1, the value of the
  analytic `macro_mesh_ogrid_ball` at n = 1), C0 Q2 rate 2.66 between 1 and
  2 cells per patch. The boundary stays the macro one: the Q2 O-grid disk at one
  element per block keeps its area error 3.7e-2 whatever the patch
  refinement.
- SIPG on Gmsh's recombined quads: `sigma = 1.5 p (p + 1)` (enough on the
  O-grids and the turned boxes) is not coercive on these cells (centre
  Jacobian ratio down to 0.31 within a cell): the DG Q1 disk error went from
  2.6e-2 to 4.0e-2 under refinement. `10 p (p + 1)` gives the rates below.
  At `sigma = 24` (Q2) one level stalled at 5e-4 while 10 and 30 did not:
  near the coercivity threshold the error is not monotone in `sigma`.
- Measured (`test_gmsh_io.py`, coarse Gmsh mesh and its split; L2 rates):

  | mesh | FE Q1 | FE Q2 | DG Q1 | DG Q2 |
  |---|---|---|---|---|
  | recombined disk, h = 0.6, 12 -> 48 cells, Dirichlet on "outer" | 1.99 | 3.04 | 1.92 | 3.15 |
  | extruded cylinder, 24 -> 192 hexahedra, Dirichlet on "side" | 1.94 | 2.95 | 2.03 | 2.83 |

  Area / volume error, O-grids at `n = 1, 2, 4`: disk Q1 1.1, 3.1e-1, 8.0e-2;
  disk Q2 3.7e-2, 2.4e-3, 1.5e-4; ball Q2 1.1e-1, 8.8e-3, 6.0e-4 (`2p`).
  Boundary nodes on the circle to 1e-16; distance of the face quadrature
  points to the circle, `n = 2, 4`: Q2 5.6e-4, 3.5e-5; Q3 1.2e-4, 7.8e-6.
  Multigrid (V(2,2), damped Jacobi, FE Q1, CG to 1e-8) on the recombined
  disk at 2, 3, 4 levels: 7, 8, 9 iterations against 24, 49, 107 for plain
  CG; the extruded cylinder at 2, 3 levels: 8, 9 against 29, 57.
- `gmsh_hex_octet_truss` (2026-11-14): periodic octet-truss cell, all hexahedra.
  Cylinders along the 36 struts (corner/face-centre nodes at distance
  1/sqrt 2), fused, intersected with the cube, `setPeriodic` on the twin faces
  (matched by centre of mass), tetrahedra then `Mesh.SubdivisionAlgorithm=2` +
  `refine()` (tet -> 4 hexes; `Recombine*` gave tets plus pyramids). Traps:
  `getBoundingBox` of a surface is padded by ~1e-6, so a face is "on x = 0" at
  a 1e-5 tolerance, not 1e-7 (else no face is found, no periodicity and no
  named side, silently); `MeshSizeFromPoints=0`, since the OCC points carry
  size 0 and the size then never reached the volume. The hex count is nearly
  independent of `mesh_size` at the coarse end (8868 cells at 0.3): the
  fusion leaves tiny curves that fix the surface size. Twin nodes of opposite
  faces agree to 3e-7 only (OCC tolerance); see the periodic DOF map.
  Seams: two radii (0.1 octahedron edges, 0.05 face half diagonals) made
  `setPeriodic` fail ("different number of points", 28 vs 26): the ellipse a
  strut cuts on x = 1 is the mirror image of the one on x = 0, with its
  cylinder seam elsewhere, hence one more vertex. Fix: every cylinder is
  built along z (seam on +x) and rotated so that its seam lies on the
  coordinate axis the strut is perpendicular to. At `mesh_size` >~ 0.2 the
  tetrahedral mesher leaves ~30 face nodes near the corner (1,1,1) unused
  with the 0.05 radius (the reader refuses: "nodes that no cell uses");
  0.15 and below are fine (HXT does the same).

## One family of cells (`cell_family.py`, 2026-11-06)
- Why: on a block-structured mesh every per-patch kernel compiled once per
  patch SHAPE (cell counts, knot vectors): 18 shapes on the JET wall mesh
  at refine 2, so 18 programs for each of the error norms, the fast
  engine's tables, the continuity basis jets... A `lax.switch` over patches
  under `vmap` runs every branch. The cure is a kernel that does not depend
  on the patch: one vmap over all cells, each cell's data gathered by index.
- What a cell needs, in arrays of one shape: the basis's 1D extraction
  operators (`BSplineCells`, `(d, p+1, p+1)` per cell, any regularity) and
  the map's geometry at the points the kernel reads (`cell_points`: `x` and
  `J = dx/dy`, unit-cell `y`, read off the patch map's own `jets`, whose
  programs are padded to a few shapes for all patches).
- The map's Bezier net per cell (the first design) does not apply here: the
  flux-aligned pieces' maps have their own knots, not those of the
  analysis cells (81 breaks for 8 cells along a piece), so a cell holds
  several polynomial pieces of the map. The geometry at the points is exact
  whatever the knots.
- Detection is static (`cell_family`): every basis answers
  `cell_family_key(mesh)` with one key, every map has `jets`, the mesh
  evaluates at unit-cell points, no post-processing, test basis = trial
  basis. Anything else returns None: the callers keep the per-group path.
  `CELL_BATCHING = "group"` forces it (both paths agree to rounding:
  `tests/test_jax/linear_approximation/test_cell_family.py`).
- Users: `error_analysis` (a container's L2 / H1 errors in one program),
  `continuity.VariablesPatchSpace.basis_jets` (`_cell_basis_jets`),
  `fast_assembly._full_tables` (the tables of all the patches of a
  container, `_batch_tables`), and, without a family (plain arrays of one
  shape), `ConformingProjector._joined` and the weighted COO triplets of
  `coo_from_blocks`. Measured: JET wall g1 refine 2 (scratchpad perf_wall,
  doc_math meshes page 5).

## Unstructured meshes from cell maps (`cell_maps.py`, 2026-11-06)
- Asked for by the tokamak study (scimba-plasma-dev `flux_aligned_mesh/unstructured.py`):
  the flux-aligned pieces and a fill to the wall as ONE `UnstructuredMesh`, one cell type,
  one `vmap` over all cells (measured on JET: the level's programs are
  `_volume_geometry_batched`, `_space_tables` and `run`, whatever the cell count).
- A cell set is duck-typed (`n_cells`, `points(x_ref, cells)`), not a class hierarchy:
  `PatchCells` (pieces of patches through their maps) and `CoonsCells` (the fill) are the
  two in use. Named "cell set" because `cell_family.py` (one kernel for the cells of a
  block-structured mesh) already uses "family".
- Shared nodes merged by POSITION (KD-tree pairs within 1e-9 of the bounding-box
  diagonal, connected components), not through an interface table: a block-structured
  mesh's interfaces, a fill's borrowed faces and an X-point where many pieces meet all
  come out of the same rule. The flux gluing's curves agree to 1e-10, well inside.
- A collapsed edge (a polar cap's cells) is refused: the lattice numbering keys a node by
  its corner ids, and two equal corners would give several DOFs at one point (a field
  multivalued at the pole). The tokamak's closed core is filled by the quad fill instead.
- Every level of `cells_hierarchy` is sampled from the maps (refine 1, 2, 4): the domain
  boundary and the aligned geometry converge with the level, unlike
  `unstructured_mesh_hierarchy`, whose levels keep the coarse interpolant. The Morton
  order gives children `4c + a`, so `MeshHierarchy` and the nested transfers apply as they
  are (levels nested in the reference cells, not geometrically).
- Exactness: a B-spline of degree p is a polynomial on a knot span; a piece's cells are
  uniform in its box and may contain knots (flux pieces: cells from `cell_breaks`), so the
  tokamak geometry is interpolated, `O(h^(q+1))`; exact on cells inside a span (test).
- Pytree maps go through one module-level jitted evaluation per map structure; a plain
  object (no `tree_flatten`) is evaluated eagerly.

## Spline cells, poles, any refinement ratio (`cell_maps.py`, 2026-11-08)
- Asked for by the tokamak study (scimba-plasma-dev `flux_aligned_mesh/cell_list.py`): the glued
  B-spline patches of a flux-aligned mesh to the wall become ONE cell list (the patches serve
  the generation only), so that the cost does not depend on the patch or piece count.
- `SplineSurfaceCells`: the cells of tensor B-spline surfaces, rectangles of per-surface break
  vectors (non-uniform: the knots), evaluated on the HOST from the control points (`scipy`
  basis rows, the unique parameters per direction then a gather). `PatchCells` goes through one
  jitted program per map structure: 14-34 patches of different knot vectors would have been
  14-34 compilations at generation. `flipped` reverses the second reference coordinate per
  surface (a negative Jacobian; the unstructured cells must be counter-clockwise). `jets` gives
  the reference Jacobian (G^1 frames of an HB space).
- Poles: `sampled_cells(collapsed=True)` accepts one collapsed edge per cell (a polar cap's cells
  at the axis). Its nodes merge into one (the DOF table is the connectivity, so the field is
  single-valued there: the C^0 pole). The face table drops collapsed faces (zero measure, shared
  by every cap cell: neither interior nor boundary), and so does `boundary_cell_faces`: a
  Dirichlet condition would otherwise pin the pole (the block path had that bug, plasma NOTES).
  Two collapsed edges in a cell stay refused.
- `cells_hierarchy(refines=(1, 3))`: any increasing refinements, each dividing the next; the
  children of a sub-cell are its `k x k` sub-cells in the `k a_0 + a_1` order the nested
  transfer reads (`MeshHierarchy.children_of` inverts the parents: within a parent the fine
  indices are increasing in that order for row-major and Morton sub-cell numberings alike).
  `NestedTransfer` reads `k` off the children table (`child_interpolation_matrices(order, dim,
  ratio)`); the ratio-2 matrices and injection are unchanged (test).

## Conforming quadrilateral fill (`quad_fill.py`, 2026-11-06)
- Goal: quadrilaterals only between a cell set's free boundary and a polygon, the set's
  edges kept whole (conformity), the polygon the boundary exactly.
- What failed, in order (JET 12 x 128, wall 456 vertices):
  - Gmsh Blossom with the edges fixed (transfinite 2 nodes): 82 triangles left (16 to 18
    with Delaunay / MeshAdapt), all next to the wall's dense vertices, even with an even
    number of boundary edges per region and `RecombineMinimumQuality` lowered; the
    full-quad algorithms subdivide every curve, fixed ones included;
  - local repairs (two triangles merged, a triangle and its neighbour re-cut into a
    hexagon with a wall midpoint): flat cells on straight wall runs (a 180-degree corner
    reads 1e-17 in floating point, hence `_MIN_CORNER`);
  - splitting the triangles in three and the strips of quadrilaterals they start: 2
    strips of JET reach an aligned edge.
- Kept: pair the free edges, Gmsh on the coarse edges, cut every element (quad in four,
  triangle in three). The midpoint of a coarse edge is the inner node, so the halves are
  the inner edges and the fill conforms by construction; triangles are harmless. The
  fill's cells are half the coarse size (`mesh_size` is the coarse one, 4x the median free
  edge by default; inner node sizes are twice their edges).
- Pairs may not have a reflex fill corner sharper than 45 degrees as middle node (the
  chord would cross the cells): MAST-U's free chamber targets have corners of 65 to 90
  degrees at odd positions. An unpaired edge stays whole with a path of coarse quads to a
  polygon side (breadth-first, quads only): each region keeps an even boundary count.
  Templates: two opposite whole edges -> 2 quads (mid to mid), two adjacent -> 3 quads
  around the centre (a 2-quad split of that hexagon always has a 180-degree corner).
- Target edges on the wall: a curved aligned edge whose ends are on the polygon may cut a
  wall corner (JET: up to 1.1 mm); `on_ratio` (midpoint within 0.25 of the length) puts it
  on the boundary, else a sliver region of 1 mm would be meshed. Its chords also crossed
  the wall in Gmsh's 1D mesh before this rule.
- Quality (q = 1, smallest scaled Jacobian of the fill; JET / ITER / MAST-U): 0.018 /
  0.27 / -0.63 (2 folds) at first; ear flips + polygon vertex size <= 2 sides + smoothing
  (accepted where the worst corner does not drop): 0.069 / 0.38 / 0.045, first percentile
  0.39 / 0.51 / 0.21, no fold at q = 1..3. MAST-U's worst is a fan at a wall notch.
- Thin gaps: Gmsh's 1D mesh is the chords; where a chord crosses the polygon Gmsh loops
  on "splitting those edges and trying again" (JET at 4 x 48 hung in a test). A pair whose
  chord crosses the polygon or the inner boundary is not formed (`_crossings`), and an
  inner edge whose own chord crosses the polygon is refused before Gmsh with a message
  (JET 4 x 48: the aligned edges along the inner wall; 12 x 128 builds).
- A test disc of 16 curved faces folded at q = 3 with a coarse fill (curvature blended over
  one sub-cell); 32 faces do not. Check `cell_quality` at the degree used.
- Gate (2026-11-06): one patch shape (cell counts and map leaves' shapes)
  gives no family. The JET HB container at refine 1 is 7318 patches of one
  shape, already one group: the family read the geometry patch by patch
  (7318 `jets` calls) and its errors went 3.4 -> 28 s cold (2.8 -> 6.7 s
  warm). With the gate, the per-group path again.

## Ratio-2 chains (`cell_maps.refinement_chain`, 2026-11-09)
- `cells_hierarchy(refines=r)` (an integer) and `hermite_cells_hierarchy(refines=r)` build
  `refinement_chain(r)`: `r = m 2^k`, `m` odd, gives `(1, m, 2m, ..., r)`, ratio 2 on every fine step,
  the odd factor on the coarsest. A single step of ratio `r` leaves the smoother every frequency
  above `1 / r` of the coarse grid.
- Measured: test pieces (Q2, cell-block sweep) 8 CG its at r = 2, 4, 8 with the chain, 18 / 39 with
  one step of ratio 4 / 8; JET g1 Q2 cell list (strips, pole out of them): one ratio-4 step 70 its,
  the chain (1, 2, 4) 26; with the pole's star block the chain takes 22. Ratio 3 (r = 3) stays one
  step: 21 its on JET g1 with the star (9 at r = 2).

## Eager `locate` as one compiled program (2026-11-16)

- `UnstructuredMesh.locate(points)` on a concrete mesh and points, with the
  mesh's own strategy and no options, runs as one jitted function of the mesh
  pytree and the points (`concrete_jit`): the locator is rebuilt from
  `_locator_tables` inside the trace, as when a jitted evaluation locates.
  Eager, every primitive of the ranking, the inversion and the repair was its
  own program. Measured on the point-location tests: 2501 -> 1135 programs,
  34.4 -> 19.6 s of compilation, 23 -> 14 s of test time.
- Same for `evaluate_mesh_weights_points` (`Mesh` and `UnstructuredMesh`) and
  for an eager `BlockMatvec` product (`transfer/hierarchy.py`): measured on
  the 16 test files that call them most, 8541 -> 6840 programs, 175.5 ->
  151.4 s of compilation.

## Reasons moved from docstrings: unstructured meshes and Gmsh (2026-11-18)

Docstrings of these files were cut to what the code does. Reasons already
written above (Design, Inverse map, Hexahedra and lattice topology, Gmsh
files) were dropped from the docstrings without repetition here; the rest is
below.

### unstructured_mesh.py: `_safe_newton_step`
- A cell with a collapsed edge (a pole) has a singular Jacobian on that edge:
  the plain solve gives `nan` there and the whole Newton iteration is lost.
  The regularised step `(J^T J + lambda I)^-1 J^T r` uses
  `lambda = 1e-12 tr(J^T J) + finfo.tiny` (the `tiny` keeps it nonzero on a
  zero Jacobian). Elsewhere it equals the Newton step up to rounding, so
  only the singular case uses it (Fix 1 of the bucket locator section in
  `block_structured_and_point_location.md`).

### unstructured_mesh.py: `UnstructuredMesh(locator=...)`
- The walks `"greedy"` / `"rings"` are exact on simple meshes only: on the
  JET flux cell list the greedy walk misplaced 6 % of the nodes and 30 % of
  slightly moved points, silently (2026-11-16). Hence `"buckets"` as default.

### gmsh_io.py: `GmshMesh.simplices`; gmsh_shapes.py: `_finish`, `gmsh_hex_octet_truss`
- The tetrahedra (triangles) kept before the split into hexahedra
  (quadrilaterals) are what a coarse P1 level of a multigrid is made from
  (`transfer.sparse.simplex_coarse_transfer`); for the octet truss, the
  coarse level of the homogenisation multigrid.

### gmsh_shapes.py: `gmsh_hex_octet_truss(face_strut_radius=...)`
- Microgen's octet-truss example uses strut radii 0.1 (inside the cell) and
  0.05 (half diagonals in the cube faces), the two radii of the seam trap
  described in "Gmsh files" above.

### spline_patch_mesh.py: `spline_patch_mesh`
- Uniform breaks give the plain mesh of `mapping`, bit for bit.
- `is_identity_mapping` defaults to False since a non-affine map or
  non-uniform breaks are never the identity; True is for an identity `F` on
  uniform breaks.

## Reasons moved from docstrings: cell families, cell maps, quad fill (2026-11-18)

### cell_family.py: module
- When the bases of all the patches come from one parametric family
  (B-splines of one degree), a cell's basis is described by arrays of one
  shape (its 1D extraction operators) and its geometry by the map's jets at
  the points the kernel reads, so every cell of every patch goes through one
  vmapped function, its data gathered by cell index (doc_math
  `linear_approximation/meshes/doc_math`, page "One family of cells").
- The patch map's `jets` runs its own padded programs, a few for all
  patches; the geometry is read there at the unit-cell points of every cell.
  `wants_unit_cell_points` holds on a block patch, and the kernels evaluate
  the basis at unit-cell points too.
- Examples of "no family": a lambda map, a basis without family, mixed
  families or degrees.
- Vector and density families (the spline H(curl), H(div) and L2 members,
  `BSplineDerhamCells`) declare a Piola map (`piola(key)`: covariant,
  contravariant or density). Their `evaluate_cell` gives the unit-cell
  functions and `cell_basis` maps them with the unit-cell Jacobian `J`.
  A gradient of a Piola-mapped function needs `dJ`: `cell_points(order=2)`
  reads the map's second derivatives and the caller differentiates through
  `J(z) = J + H (z - y)`, exact to first order at `y`. A vector space's
  orientation signs travel in `CellFamily.signs`.

### cell_family.py: cell_family (one-shape gate)
- With one patch shape the family's geometry, read patch by patch, costs
  more than the per-group path (see "Gate (2026-11-06)" above: 7318 HB
  patches of one shape on JET, errors 3.4 -> 28 s).

### cell_maps.py: module, SplineSurfaceCells, SurfaceQuadCells
- `PatchCells` maps may be B-splines or any `_QuadMapping`; `CoonsCells`
  edges are straight or borrowed from another set's cell face (the
  conforming fill of `quad_fill.py`).
- A map that is a polynomial of degree `p <= order` on each cell is
  reproduced exactly; cutting `SplineSurfaceCells` along the knots makes
  every cell one polynomial piece of the map, reproduced exactly by a
  Lagrange cell of the map's degree.
- `SurfaceQuadCells` exists for the transition cells of a conforming
  coarsening inside one patch (a quad template), whose parameter cells are
  not rectangles.

### cell_maps.py: sampled_cells, cells_hierarchy, certified_cells
- `sampled_cells(collapsed=True)`: merging the collapsed edge's nodes makes a
  continuous field single-valued at the pole.
- `cells_hierarchy(coarse_order=...)`: the extra level at a lower degree is a
  small coarsest level for the multigrid cycle's dense factorisation.
- `certified_cells`: the Bernstein bound covers the whole cell, between the
  quadrature points included, because a degree-2 interpolant of a curved map
  can fold near a corner while every Gauss point is fine.

### quad_fill.py: module (algorithm)
- Regions: the set's boundary loops are oriented with the cells on their
  left. An edge whose ends lie on the polygon and that stays close to it is
  a boundary edge; the other edges form chains from the polygon back to it,
  and each fill region is bounded by chains (reversed) and polygon arcs,
  traced in turn. A loop that never touches the polygon is a hole of the
  region containing it (an outer loop) or, with `fill_holes`, a region of
  its own.
- Coarse fill: consecutive free edges are paired into one coarse edge, Gmsh
  meshes the regions with those coarse edges kept whole (quadrilaterals and
  some triangles), then every coarse element is cut through its edges'
  midpoints and its centre (four quadrilaterals, or three for a triangle).
  An edge that cannot be paired (an odd chain, a reflex corner) stays whole
  along a path of quadrilaterals to the polygon.
- A fill cell along the set is a `CoonsCells` cell whose edge there is the
  set's cell face itself: both sides sample the same curve, at any degree
  and refinement.

### quad_fill.py: conforming_quad_fill (`gap`)
- Measured on JET: `gap` shortens the slivers but lowers the smallest
  scaled Jacobian (0.067 -> 0.033), hence off by default.

### quad_fill.py: _pairing, _whole_paths, _subdivided, _flipped_ears
- `_pairing`: a pair whose chord crosses an obstacle (a thin gap between the
  inner cells and the polygon) would make Gmsh's 1D mesh intersect itself.
- `_whole_paths`: ending each path on a polygon side keeps an even number of
  boundary edges in every region.
- `_subdivided`: the midpoint of a coarse inner line is the inner node
  between its two edges, which is why each half is exactly one inner edge.
- `_flipped_ears`: cut into quadrilaterals, an ear at a nearly straight
  boundary vertex gives a cell whose corner there is the boundary's own
  angle (close to 180 degrees), hence the re-cut.

## Near-duplicates unified (2026-11-18)

Root note: `notes/architecture_rationalisation_audit.md`, section
"Near-duplicates: basis, meshes, transfer".

- **Storage pipeline pieces in `StorageModes`**: `_STORAGE_FIELDS` (declared
  once), `_clear_storage`, `_fill_face_storage` and `fill_face_expansion`
  with the hook `_wants_face_expansion` (Cartesian: faces stored, unit-cell
  points wanted and `wants_face_expansion`; unstructured: faces stored and
  built, and `wants_face_expansion` since 2026-11-29: the unstructured hook
  ignored the flag the finite-volume scheme lowers, so every FV scheme on an
  unstructured mesh compiled and filled the `F^-1` expansion nobody reads). Checked on every storage mode of a Cartesian and an unstructured
  mesh: the stored arrays bit-identical, the treedefs and leaf counts
  unchanged (the fields are still set in the same order, the mixin has no
  field of its own).
- **Not moved: the volume fill.** The Cartesian mesh has a host lattice path
  and fills volumes before faces; the unstructured one fills faces first.
  Each jitted fill flattens `self`, so the order decides which stored arrays
  the next fill sees as inputs: a shared order is a compile-signature change
  to measure first.
- `point_location` reads `unstructured_mesh._corner_positions` (its
  `_corner_columns` was the same function); `quad_fill._corner_quality` is
  `_cell_quality` of one polygon; `_ProductMap` maps and inverts through one
  `_per_factor(z, method)`.

## Coons jets and cell criteria (`cell_maps.py`, 2026-11-26)
- `CoonsCells.jets`: the Coons map's reference Jacobian, analytic (bilinear part, blend derivative times
  the curve's departure from its chord, blend times the source's derivative along the borrowed face, sign
  of a reversed face); `points` is its value part (bit-identical to the old `points`). Needs `jets` on the
  source. Why: scimba-plasma's O-grid hole cells now stay exact Coons cells (their ring edges span knots of
  merged aligned cells: no bicubic Bezier equals them), and `cell_criteria`, `StackedCells.jets` and the
  HB/certification code read Jacobians. Checked against central differences (1e-10).
- `cell_criteria(cells, tol)` -> `CellCriteria(area, aspect, jacobian_ratio, neighbour_ratio)`, `.summary(cells)`:
  areas by 4 x 4 Gauss, aspect from the curved face lengths (17 points), `min det J / max det J` on a 5 x 5
  grid corners included (sign of the median), neighbours through faces whose two corners merge within `tol`.
  Jacobians from `jets`, central differences where a set has none. Host numpy, any cell set: a measurable
  quality before a mesh is built (`cell_quality` needs the `UnstructuredMesh`). JET 12 x 128 cell list:
  about 1 s.

## A closed surface filled with hexahedra, affine split (`gmsh_shapes.gmsh_hex_from_surface`, `gmsh_io.split_simplices`, 2026-11-27)
- Why: the liver example starts from a triangulated surface (MeshLab OBJ). The
  triangles become a Gmsh discrete surface, `classifySurfaces` (feature angle
  40 degrees, reparametrisable patches) and `createGeometry` give it a
  parametrisation, so the surface is remeshed at the volume size (input median
  edge 4 mm, tetrahedra 20 mm) on the input shape; the volume is the surface
  loop. Input checked first: every edge shared by exactly two triangles
  (refused otherwise). Reading the OBJ is `meshio` (already a dependency).
- The split is done in numpy, not by Gmsh's `refine` (`SubdivisionAlgorithm 2`):
  after `refine` Gmsh moves the new nodes (smoothing, and onto the curved
  reparametrised surface), and some hexahedra fold. Measured with the 3D
  `cell_quality`: liver at h = 20, 45 folded of 7492 (scaled Jacobian down to
  -0.81, aspect up to 1103); the octet-truss cell of
  `gmsh_hex_octet_truss(0.1, 1, 0.15, face_strut_radius=0.05)`, 63 folded of
  14016. `split_simplices` puts the new nodes at the edge midpoints, face and
  simplex centroids (each hexahedron convex, the split conforming, the
  boundary the polyhedron of the tetrahedra): liver h = 20, 0 folded, scaled
  Jacobian min 0.095 (1st percentile 0.19, median 0.50), aspect max 8.7; h = 15
  (13 872 hexahedra), min 0.098, aspect max 12.3. The nodes sit exactly at the
  split points, so `simplex_coarse_transfer` interpolates P1 exactly.
- `read_gmsh_simplices` reads the simplex `.msh` through the same parser
  (`_parse`), face groups (triangles) become 3 quads each, matched to the split
  by sorted vertex triples (`dedupe_rows`). `_finish(subdivide="affine")` writes
  the model to a temporary file and reads it that way; order 1 only.
- Volume: the polyhedron's (liver 1.896e6 mm^3 at h = 20, 1.918e6 at h = 15,
  surface 1.948e6). Order 2 on the reparametrised surface would bring the
  boundary nodes back on the surface, at the price of Gmsh moving nodes again:
  not done.
- Open: `gmsh_hex_octet_truss` still uses Gmsh's `refine` (its 63 folded
  cells): switching it to `subdivide="affine"` is one argument but changes the
  homogenisation numbers recorded in the example and the benchmark; left to
  the user.
- `cell_quality` (`cell_maps.py`) is now dimension-free: `det J` by
  `np.linalg.det`, scaled Jacobian `det J / prod_a |d_a x|`, aspect over the
  `dim` side derivatives, the `2^dim` corners by default. 2D values unchanged
  (same corner order).

## Curved hexahedra through Gmsh's quadratic tetrahedra (`gmsh_io.curve_split`, `elevate_order`, `closest_points_on_surface`, 2026-11-27)
- Why: the liver at h = 20 looked faceted ("pointy"): the boundary of the
  straight split is the polyhedron of the tetrahedra (volume -2.67 %, mean
  distance OBJ vertices to boundary 0.89 mm).
- Tried first and dropped: moving every boundary-face node to its closest
  point of the input triangulation (`snap_boundary`). Nodes moved up to 7 mm
  (a cell size), across thin parts, and folded 38 of 7 492 cells (straight)
  and 263 (after raising the degree). A node-by-node projection has no
  validity control.
- Kept: Gmsh makes the tetrahedra quadratic (`setOrder(2)`, edge nodes on the
  reparametrised surface) and untangles them (`HighOrderOptimize = 2`); the
  split cells are raised to degree 2 (`elevate_order`: lattice nodes by the
  multilinear map, `number_lattice_nodes`, vertex ids kept so the face groups
  carry over) and every lattice node is moved by its tetrahedron's P2 map
  (`curve_split`, barycentric coordinates in the straight tetrahedron). The
  P2 maps agree on shared faces, so the cells stay conforming. Liver h = 20:
  0 folded, scaled Jacobian min 0.05 to 0.07, volume -0.72 %, mean distance
  0.35 mm; h = 12: -0.10 %, 0.10 mm. Gmsh's high-order optimisation is not
  bit-reproducible from run to run (threads): the min scaled Jacobian and the
  load integral of the example move in the third digit.
- `read_gmsh_simplices` reads 10-node tetrahedra (6-node triangles for the
  face groups); the edge order `_TET10_EDGES` is checked against
  `getElementProperties` in the test, and `curve_split` against a quadratic
  map of space, which P2 reproduces exactly.
- `closest_points_on_surface`: the region test of Ericson (5.1.5)
  vectorised over the `candidates` triangles of nearest centroid (default 16;
  exact when the closest triangle is among them, points near the surface).
  Used by the example (support centre) and to measure the distances.
- `simplex_coarse_transfer` reads the cell corners (`cell_corners`), so it
  takes a mesh of any degree; a corner off its straight simplex keeps clipped
  barycentric coordinates (constants exact).
