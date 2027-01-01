# linear_approximation/transfer: Hierarchies and multigrid levels

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Levels and hierarchies (`hierarchy.py`)

- A hierarchy is two lists that must stay in step, the levels (coarse to fine)
  and the transfers between consecutive ones. Keeping them in one object lets
  `MG` be written once and be identical for a Cartesian grid, a patch
  container and a nested GMSH hierarchy: everything mesh-specific happens in a
  builder here, and nothing downstream branches on it.
- A level is not just a space: coarse levels evaluate their own residual (what
  "rediscretised coarse operator" means, and what FAS requires), so a level
  carries the scheme plus `residual_fn(u) -> F(u)` and `matvec(v) -> J v`
  (linearised at the level's point), flat and bound. Binding them here rather
  than passing a scheme around is deliberate: the framework has two JVP
  conventions in circulation, and the place to reconcile them is where the
  scheme is known, once.
- One physical model for the whole hierarchy: building each level's scheme
  with the same model object is intended (one problem). What must not happen
  is that object being flattened once per level inside a single traced pytree.

### `Level` as a pytree
- The operators are properties rather than stored closures. They used to be
  two callable fields bound at construction, which made a hierarchy impossible
  to pass to a `jit`: a callable is not a JAX type, so the whole thing was
  captured, and capturing a level turns every array it holds into a
  compile-time constant. Measured on the 5-patch disk at 100 000 DOFs, that is
  what made `storage=all` cost 31 % more compilation than no storage: XLA
  constant-folded a 302 MB gather out of the stored Jacobians. A closure built
  from `self` inside a traced call closes over tracers, which is wanted: the
  rule is "no closures made at setup out of concrete data".
- `blocks` is a child (arrays, not a closure), so a level travels through a
  `jit` with its operator assembled, and `matvec` is a gather, an `einsum` and
  a scatter instead of the quadrature of the whole level at every product. The
  residual at the point comes out of the same trace as the blocks and is kept
  (`residual_lin`), so a linear solve at that point has nothing left to
  assemble (`LinearKrylov.operator_source`).
- `level_from_scheme`: on a linear problem the linearisation point is
  immaterial, hence the zero default. `space` is `variables_list` for a
  multi-space scheme (no singular `variables`): nothing reads the field (the
  cycle goes through `scheme`), it is carried for whoever inspects a level, so
  a list rather than an error.
- `Level.csr`: what a sparse direct solver takes (`scipy.sparse.linalg.splu`,
  or any other handed to `MG`). The dense `assemble_level_operator` scatters
  the same triplets into an `(n, n)` array, which a 42 632-dof Helmholtz coarse
  level cannot afford (14.5 GB, 333 s of dense LU, measured).
- `Level.relinearised(scheme=...)`: an inverse problem's step changes `theta`
  as well as `u`.

### `BlockMatvec`
- Its output has the input's shape (2026-10-23): a flat vector in, a flat
  vector out, so a scheme can return it as its linearisation unwrapped (the
  lambda that reshaped hid `coo()` from the Schwarz extraction, which then
  probed).
- A callable, so every consumer of `Level.matvec` is served as before, and an
  object carrying what it is made of, so a smoother wanting the diagonal or a
  dense sub-block reads it from `blocks` (via the scheme's `coo_from_blocks`)
  instead of probing with coloured vectors: the probing was the whole of a
  smoother's setup, and its compilation the whole of that cost. No
  `__slots__`: `jax.jit(matvec)` keeps a weak reference to the callable, which
  a slotted instance cannot provide. A pytree, so a preconditioner holding one
  (a coloured Jacobi handing its linearisation over) can be passed to a jit.
- `coo` under a trace is tried rather than refused: the pattern is numpy
  bookkeeping, which a DG scheme reads off traced slots (a multigrid rebuilt
  inside a jitted Newton step, `newton_krylov_relinearised`), and the smoothers
  then probe instead. But a CG-FEM scheme's pattern comes from its static
  connectivity (`StaticTable`), only the values are traced, and the triplets
  build fine. Refusing them sent the Schwarz smoother down the probing path,
  whose colouring had never been computed eagerly (the eager setup had taken
  the triplets) and cannot be under the trace on an unstructured mesh: a
  `TracerArrayConversionError` when a Navier-Stokes Newton rebuilt its
  velocity multigrid on the cylinder's gmsh mesh.
- `inverse_diagonal` on traced blocks (2026-10-31): read directly
  (`diagonal_from_blocks`, else the triplets when `rows`/`cols` are
  concrete), no compiled helper; it used to return None, so every per-solve
  Jacobi probed (solvers NOTES, "The diagonal of each solve").
- `inverse_diagonal`: the entries `coo` gives with `row == col`, but the values
  never leave the device. Taking them eagerly through the triplets cost 133
  op-by-op compilations and 0.6-0.8 s of a smoother's setup on the 5-patch
  disk, for `n_dofs` floats. Only float leaves are traced; integer leaves
  (cell and slot tables, connectivity) are the pattern `coo_from_blocks` reads
  with numpy (`int(np.asarray(slots)[f])`), so they are static arguments, the
  same from one setup to the next, and the executable is shared by every
  rebuild of the same geometry. `_inverse_diagonal` takes `cls` rather than its
  bound `coo_from_blocks`: a bound method is a new object at every access and
  would miss the jit cache every time.
- A scheme with `diagonal_from_blocks` (CG-FEM, 2026-10-12) gives the diagonal
  without the triplets. Their row and column arrays are `n_cells k^2` int64
  each, numpy at trace time, so constants of this executable: on a 3D vector
  Q2 at 16^3 (27 M entries) the first call took 0.68 s and 0.6 GB of
  transient, and 0.2 GB stayed with the cached executable. Read off the
  blocks: 0.057 s, nothing kept, the same diagonal bit for bit (2D and 3D,
  Laplacian, vector Laplacian, Stokes, a partly released Dirichlet side).
  The method answers `None` (and the triplets serve) for a nonlocal term, a
  cell holding one node twice, or a subclass with its own triplets.
- `global_fast_diagonalisation` (2026-10-27): the scheme's separable model of
  its blocks, inverted on the tensor grid (galerkin/fem NOTES, "Separable
  models"); the diagonal comes from `inverse_diagonal`, so the setup is two
  compiled calls. Eager only, like `patch_fast_diagonalisation`.

### `Level.constrained`
- The cycle needs the strongly imposed DOFs, and ignoring them is a silent and
  costly bug: a strong Dirichlet condition zeroes their rows, so the residual
  is zero there and the restriction carries nothing, but the prolongation
  writes there. Measured on H(div) RT_0 16x16 with 64 constrained DOFs out of
  544: residual 0.00 on the boundary, prolonged coarse correction 1.13 there
  against 1.18 inside; the cycle injects a full-size perturbation into unknowns
  that must keep their value, and `||J e_bord|| = 1.0` shows the operator sees
  it. Invisible while the multigrid served only weak conditions (a Nitsche
  scheme constrains no DOF).
- Only the nodes of the Dirichlet sides (`_dirichlet_nodes`), not the whole
  boundary: `_boundary_node_indices` is the entire boundary, constrained only
  when every side is Dirichlet (the cavity). With a natural side (an outflow,
  a Neumann or Robin wall) those nodes are free rows, and zeroing them smooths
  and corrects another problem. Measured on the Schäfer-Turek channel: the 15
  outflow nodes of the finest level counted as constrained, and the Stokes
  solve took 1 005 FGMRES iterations. When the scheme does not say which
  conditions are Dirichlet, the whole boundary is kept, as before.
- Nodes are expanded to the flat DOFs of every component: the scheme numbers
  constrained rows by node (`dofsl` is `(n_nodes, out_dim)`, a Dirichlet row
  fixes the whole node), the cycle zeroes flat vectors. Used as they were, on a
  two-component velocity node `i` hit flat entry `i` (component `i % 2` of node
  `i // 2`) and the true boundary DOFs were never zeroed: the Galerkin coarse
  operator came out 14 % asymmetric on its free DOFs (Stokes Q2 velocity,
  8x8 -> 4x4), silently. Scalar spaces were unaffected.
- A multi-space scheme carries one table per space, each numbered from zero:
  they are shifted by their space's offset. Without that, `np.asarray` of
  arrays of differing lengths raised "inhomogeneous shape" (noisy at least);
  with two spaces of the same size it would have accepted a 2-D array and
  zeroed the wrong DOFs silently.

- A patch container gives its width (`out_dim`) instead of
  `variables.dofsl.shape[-1]`: that view is flat when the patches are refined
  differently, and its last axis is then the total size (2026-10-12, when the
  Nitsche container started declaring its constrained nodes).

- The DOF width is read off `dofsl_shape` when the variables have one (a
  patch container: from its block shapes, 2026-11-05). Reading `dofsl`
  sliced every patch of a traced container out of its group: 9 reads per
  V-cycle trace at 0.4 s each on JET's wall mesh (227 pieces).

### `Hierarchy`
- Transfers are checked against the levels on the DOF count, not object
  identity: a transfer built from an equivalent copy of the space is
  legitimate, one built from the wrong level is a bug. Through the transfer's
  own examples rather than `transfer.coarse.dofsl`: a container whose patches
  carry different degrees cannot stack its DOFs (`BlockStructuredVariables`
  says so), while the transfer over it is well defined; asking the space turned
  a mixed-order multipatch hierarchy into a `NotImplementedError` raised far
  from its cause.
- `prolong_flat` casts to the vector's precision: a transfer whose weights stay
  float64 would lift a float32 cycle back to float64 (`MG(precision=...)`).

### Choosing a transfer (`transfer_between`, `transfer_between_spaces`)
- The rule reads the space, never a class name: whether DOFs are shared
  between cells, and whether the mesh knows its children by arithmetic or by a
  table. Container: block-diagonal `PatchTransfer` over per-patch transfers,
  or `ConformingPatchTransfer` when it carries `patch_to_global` (C0 re-gluing,
  shared DOFs; the branch reads the numbering). Broken space (no
  `connectivity`): cellwise. Nodal with a child table: `NestedTransfer`. Nodal
  on a Cartesian grid: `StructuredTransfer`. A rule rather than a table of
  types lets the benchmark's six geometries share one line of code; a list
  would cover only the cases someone thought of.
- Multi-space: one transfer per space, chosen as if alone (spaces never share
  a DOF; the coupling lives in the weak form, not in the numbering), so a
  multi-space with different meshes and orders carries different transfers
  without the cycle noticing. `transfer_between_spaces` was pulled out because
  a multi-space scheme has only spaces, no sub-scheme per unknown.
- Broken spaces: the basis decides (`_is_tensor_nodal`, a Kronecker test at the
  tensor Lagrange nodes), not the DOF count. `CellwiseTransfer` can only refuse
  by count, and a tensor Legendre basis has the count of a Q1 and would have
  been interpolated as one silently. A tensor Taylor basis of degree p has
  exactly the count of a Q_p: taken for nodal, it was interpolated as one,
  measured a prolongation off by 117 % and a shifted-Laplacian multigrid whose
  Krylov diverged (600 iterations, residual 5x its start) where the Lagrange
  one took 92. Without a logical evaluator, the test is made at the physical
  nodes of cell 0; only a mesh that cannot place them falls back on the count.
  The logical-evaluator path is eager on purpose: a jit around the fresh
  closure compiled once per call (30 calls, 0.69 s on a 5-patch DG hierarchy),
  while eager ops are cached by shape. A "vec" basis repeats each scalar shape
  function on every component.
- Splines are recognised by what they declare (`spline_regularity`); vector
  elements by their `dof_layout` (face moments carrying an orientation).
  `StructuredTransfer` already refused vector elements by DOF count, but
  without knowing what to propose.

### Galerkin coarse levels (`galerkin_projector`, `_levels_from`)
- The projector is dispatched on the fine scheme's class, with the transfer's
  cell-local prolongation and the fine level's concrete blocks for the pattern.
  Nothing of the coarse level is assembled or traced: on the 5-patch disk at
  11 520 DOFs, a rediscretised level cost 2.4 s of trace and compilation of its
  element matrices, independent of its size, paid L times for L levels. Kept by
  the hierarchy, it is what `MG.relinearise` applies to the fine blocks of a
  new Newton iterate, inside the jitted step (static pattern).
- `coarse_blocks`: `"rediscretised"` (D12, every level assembles its own),
  `"galerkin"`, `"auto"` (default: Galerkin whenever the finest level holds
  blocks its scheme can coarsen, rediscretised otherwise: a `"jvp"` scheme, a
  class without `galerkin_projector`, a transfer that is not cell-local).
  Decided level by level: under `"auto"` a level whose transfer is not
  cell-local (splines) or whose finer neighbour holds no blocks rediscretises,
  and the level below may project again from what it assembled. Measured at
  10 000 DOFs, three levels: Galerkin halves the setup (5-patch disk
  16.0 -> 8.5 s, mapped disk 6.0 -> 2.8 s) for iteration counts within two of
  the rediscretised ones. A Galerkin level relinearised by `MG.relinearise`
  reassembles from its scheme, i.e. rediscretises: the mode is a construction
  choice, not a property the level remembers.

### Builders
- `build_hierarchy_structured` is one of the two places the kind of mesh is
  consulted (coarsening a Cartesian grid is dividing `n_cells`). It also serves
  a patch container of Cartesian patches: the factory returns the container
  and the transfer rule reads its numbering. Hence no `build_hierarchy_patch`:
  coarsening a container is coarsening each patch, and a second function would
  be the same body under another name. It takes a factory rather than a space
  because a level owes the cycle its own residual (D12) and only the caller
  knows how the scheme is put together (model, basis, boundary conditions).
- Counts not divisible by `refine` all the way down raise: silently rounding
  would build levels that are not nested and a transfer wrong in a way no shape
  check catches.
- `coarse_factory`: under `"galerkin"` nothing reads a coarse level's stored
  geometry (blocks projected, smoothers and factorisation read those blocks,
  transfer reads topology), so a factory building coarse meshes with
  `storage=False` skips what was 1.5 s of the 2.4 s a cold 5-patch container
  cost per level. Under `"rediscretised"` the coarse levels assemble and read
  whatever storage they have.
- `build_hierarchy_nested` is the unstructured counterpart; the difference is
  indexing, not cost (children by a table, `MeshHierarchy.children_of`, instead
  of arithmetic). The levels must come from `mesh_hierarchy` (genuine 1-to-4
  refinements): two meshes generated independently at `h` and `h/2` are not
  nested, the child table is meaningless, and the prolongation is wrong
  without anything raising.

### Assembling a level densely (`assemble_level_operator`)
- Keyed on `(jvp_fn, scheme structure, shapes)` (`_level_columns`), not on
  `level.matvec`: `Level.matvec` is a property that rebuilds its closure at
  every access, and an assembly keyed on it was never reused; the coarse
  operator was reassembled in full at every multigrid build (0.95 s CG-FEM,
  1.76 s DG per build, the first cost of the cycle). The property must not be
  cached for that reason: it closes over `dofsl_lin`, which a FAS updates, so
  a kept closure would be stale. The argument had to come out, not the
  closure be frozen.
- With triplets, one scatter-add (`_dense_from_triplets`); a container (no
  triplets) takes block products column by column, the blocks as arguments
  (`_make_block_columns_fn`, keyed by class and shapes).
- The probe width is capped at `n_dofs`: otherwise a coarse level smaller than
  `chunk` is probed with `chunk` columns and the vmapped batch exceeds the
  scatter operand's dimension, invalid for the GPU HLO verifier and silent on
  CPU. Capping the width rather than each chunk's end keeps every chunk the
  same shape, hence a single trace of the residual.
- `csr_from_triplets` works host side in scipy (values leave the device once),
  with sorted indices and summed duplicates, as `splu` and external solvers
  expect.

## Multigrid through a vertex-frame extraction (2026-10-30, plan 2.7)

- The levels keep one patch per coarse element (its isoparametric map) with
  `k x k` cells; level `k` takes the refined frame's `E`
  (`basis.vertex_extraction.refine_frame_mesh`,
  `frame_extraction_on_patches`), the coarsest the frame `E` itself. The
  transfer is `ConformingPatchTransfer` unchanged: `P = R_f P_loc E_c`, the
  per-patch parametric HB prolongation, the fine left inverse by small
  solves (no masters). Exact (6e-16) because the refined frame space
  contains the coarse one.
- Measured, warped 2 x 2 frame mesh (random scalings), Poisson, V(2,2)
  MG-CG to 1e-8 on 2 / 3 / 4 levels (1 to 8 cells per element): damped
  Jacobi 14 / 17 / 18, Jacobi-Chebyshev 14 / 17 / 19, the default 13 / 15 /
  16; Galerkin and rediscretised coarse levels give the same counts.

## MG through a vertex-frame E at n = 2 (2026-10-31)

- `refine_frame_mesh` and `frame_extraction_on_patches` are written per
  order `p` (`(1/2)^p B` at the coarse vertices, `tau^p` and `rho^p` on the
  edges, `k^|q|` on the patches): with one factor per axis they serve n = 2
  unchanged. Warped 2 x 2 quintic frame mesh (S5, random vertex scalings):
  `P = R_f P_loc E_c` reproduces the coarse field to 8e-16; MG-CG V(2,2)
  with the cell-closure Chebyshev 18 / 20 / 22 iterations on 2 / 3 / 4
  levels (225 to 2601 DOFs), Dirichlet data or natural conditions alike.
  Damped Jacobi diverges and Jacobi-Chebyshev takes 150 then more than 300
  iterations: the diagonal spans 13 orders of magnitude (second
  derivatives scaled by `h^2` and the betas).
- Nothing C^2-specific was built: no triangular frame (G^2 coupling of the
  frame vectors) and no Dirichlet rows of several entries.
- Found: the Dirichlet lifting of a quintic parametric HB space on these
  field maps (datum derivatives up to order (2, 2) pulled back through the
  maps) makes the linearisation take more than 5 GB to compile at 81 DOFs
  (0.3 s and 20 MB without Dirichlet conditions), before and after this
  session; the n = 2 MG test therefore used natural conditions. Fixed
  2026-10-31 (basis NOTES "Dirichlet data of parametric HB through a map",
  fem NOTES "Container Dirichlet data"): the test runs both, 18 / 20
  iterations either way.

## `_cell_weights` on the host (2026-11-06)
- The per-cell Kronecker weights of a structured or spline transfer are
  gathers and products of concrete matrices: in numpy when concrete (the
  jitted version compiled one program per patch shape of a container's
  transfer, 16 on the JET wall mesh); the jitted one is kept for traced
  matrices. Same products.

## Levels coarsened by any integer ratio (`build_hierarchy_structured`, 2026-11-06)
- `refine` takes one ratio per pair of consecutive levels (coarse first) as
  well as one ratio for all: `(3, 2)` builds 12 -> 6 -> 2 cells. The
  transfers were already nested for any ratio (knot insertion, nodal
  interpolation); only the level counts assumed one ratio. Wanted by the
  flux-aligned meshes of scimba-plasma-dev at `refine = 3` (3 -> 1 -> 1/2),
  refused before. Test: `test_levels_coarsened_by_any_integer_ratio`
  (Q1, 12 -> 6 -> 2, V(2,2) Jacobi contraction 0.141).

## Finest level beside the transfers (`_finest_beside`, 2026-11-07, perf pass 6)
- In a Galerkin hierarchy the finest level's blocks are the one assembly
  program (traced 0.8 s, compiled 1.3 s, run: 2.1 s on the flux-aligned JET
  r2 level). `build_hierarchy_structured` makes that level in a thread
  while the transfers are built (they read the schemes, not the blocks);
  the compilation runs outside the GIL. Concrete JAX set-ups only (the
  caller's trace is thread-local; torch is left as it was).
- Tried: the finest scheme built first, so that the thread also covers the
  coarse containers. Worse on JET (20.4 against 19.7 s): the finest E is
  the last one ready (its dissection takes 4 s in its worker), the main
  thread then waited 1.6 s for it, and the coarse containers' Python
  shared the GIL with the trace. Coarse first stays.

## A coarse level from a sparse prolongation (`sparse.py`, 2026-11-15)
- Why: a mesh that no mesh refines (Gmsh's hexahedra split from tetrahedra)
  can still contain a coarse space: P1 on the tetrahedra lies in isoparametric
  Q1 on their split. Such a coarse space has no scheme (scimba has no
  tetrahedron), so the level is the matrix `P^T A P` (`MatrixLevel`, COO
  triplets in a `CooMatvec`) and the transfer a COO `P` on the nodes, applied
  to each component (`SparseTransfer`; `restrict_dual` is the derived exact
  transpose). `MG` reads a level through `n_dofs`, `shape`, `matvec` and
  `matvec.coo()` for its coarse LU, which is all a `MatrixLevel` has; it is
  only ever the coarsest level (never smoothed, `relinearised` returns itself,
  no Dirichlet rows, `projectors=[None]`, so no refresh).
- `P^T A P` on the host with scipy, from the fine level's triplets (`Level.csr`):
  structure and values both concrete, one product, no compile.
- `simplex_coarse_transfer`: Gmsh smooths the split nodes after `refine`
  (tetrahedron centroids moved by up to 9e-3, edge midpoints by 4e-2 on the
  0.3 octet mesh), so nothing is matched by the split's exact positions. The
  tet vertices are untouched (matched to nodes at 1e-16); each hexahedron has
  exactly one of them as a corner, and its parent is the nearest-centroid
  tetrahedron holding that vertex in which the hexahedron centre is the
  deepest. A fine DOF's row comes from its first cell, with the barycentric
  coordinates of its actual position, clipped and renormalised: constants are
  kept exactly (partition of unity, tested), affine fields exactly when the
  nodes sit at the split points (tested on a Kuhn split).
- First try, dropped: the barycentric helper broadcast `(n, 8, 3)` against
  `(n, 1, 1, 3)` into `(n, n, 8, 3)` (5 GB at 8k cells before the guard killed
  it): the points and the simplices must share their leading axes.

## Levels by break removal (`SplineDerhamTransfer`, `build_hierarchy_levels`, 2026-11-18)

- `SplineDerhamTransfer` asked an integer cell ratio per axis and regular
  children (`structured_children_nd`) for its cell-local form; the 1D
  matrices were already knot insertion on any nested knots. It now finds
  each fine cell's parent per axis from the breaks (the coarse cell holding
  the fine cell's centre) and checks that the fine breaks contain the coarse
  ones: any nested breaks (graded, flux-aligned, a level made by
  `SplineDeRham.coarsened`). `refine` is gone from it (`parents` per axis
  instead; read by the anisotropic test only).
- `build_hierarchy_levels(factory, levels, coarse_blocks)`: the part of
  `build_hierarchy_structured` after the cell counts (deferred preparation
  under Galerkin, finest beside the transfers, `_levels_from`), for levels
  described otherwise; `build_hierarchy_structured` calls it.
- Measured (H1 p = 2, PCG 1e-8 relative, V(2, 2), Chebyshev over cell
  closures, coarsest 4 cells per patch, 8 / 16 / 32 cells per patch, 2 / 3 / 4
  levels): breaks of no rule on the annulus 4 / 4 / 4; graded T-junction
  (ratio 8) 7 / 8 / 10, O-grid 7 / 9 / 11, annulus 4 / 6 / 9. On the graded
  layouts these are the uniform-refinement hierarchy's counts (its graded
  breaks are nested: the same levels, the same counts); uniform breaks give
  4 / 4 / 4, so the growth comes from the stretched cells, not from the
  coarsening (larger Schwarz blocks on the T-junction: 5 / 7 / 8). H(curl) and
  H(div) (AFW stars) on the graded T-junction: 10 / 14 at 8 / 16. Prolongation
  error at points 4e-16 to 2e-15. Rule 10: `coarsened` 0 programs, 12 ms;
  `hierarchy` (H1, T-junction) 24 / 29 programs, cold 1.8 / 2.2 s at 8 / 16
  (2 / 3 levels), warm rebuild 0 programs, 0.04 / 0.08 s.
- Open: a rule for odd pieces (both sides of a segment would have to agree on
  which break goes), the graded-cell smoothing (line or anisotropic blocks).

## The P1 coarse level refreshed inside a solve (`SimplexGalerkinProjector`, `SimplexLevel`, 2026-11-27)
- Why: a Newton solve that sets its multigrid up on each Jacobian (`per_solve`
  + `rebuild_preconditioner`) relinearises the levels inside the trace. The
  `MatrixLevel` of `galerkin_matrix_level` is a host product (scipy) with no
  projector: `per_solve` refused it (`with_model_of(None, ...)`, "a
  rediscretised coarse level cannot follow"). The liver example (hexahedra
  split from tetrahedra, no coarse hexahedral mesh) needs it.
- The product is done cell by cell: each split cell lies in one simplex, and
  the restriction of `P` to it is the barycentric coordinates of its nodes in
  that simplex (`SimplexTransfer.cell_weights`, kept by
  `simplex_coarse_transfer`). `A_s = sum_{c in s} W_c^T A_c W_c` is one
  `einsum` over the fine element matrices and one `segment_sum` by parent
  simplex: the P1 element matrices. No global sparse product, no host step;
  the cost is that of reading the fine blocks once. On the liver at h = 20
  (7 492 hexahedra, 1 873 tetrahedra) the coarse level has 1 740 DOFs.
- `SimplexLevel` holds those element matrices; its `matvec` (`SimplexMatvec`)
  applies them by gather and `segment_sum` and gives `coo()` for the dense LU.
  Held DOFs: a coarse node is held where its fine node is (the vertices on the
  fine Dirichlet sides); their rows and columns are the identity. The coarse
  operator is then `P^T A_raw P` off the held DOFs, `A_raw` the element
  matrices before the Dirichlet rows: it agrees with the host
  `galerkin_matrix_level` there (test), and differs near the held nodes, where
  the host product sees the fine identity rows. Measured on the linearised
  liver (V(2, 2) Chebyshev): 53 iterations against 38 for the host coarse
  level; V(3, 3) with `lower_fraction=0.1`: 30 (plain CG 2 025).
- `Level.with_blocks(blocks, point, residual)`: what a Galerkin refresh builds
  (`MG._relinearised_hierarchy`, `MG.refreshed`). It used to call `Level(...)`
  directly, which turned any special level into a plain one; `SimplexLevel`
  and `MatrixLevel` override it to keep their kind.
- `simplex_galerkin_hierarchy(fine, simplices)` takes a Q1 level or a
  hierarchy whose coarsest level is Q1 (a Q1 level under Q2 on the same cells,
  `build_hierarchy_nested` over a `MeshHierarchy([mesh, mesh])` with the
  identity as children, `NestedDegreeTransfer`), and puts the P1 level under it.
- Batch: the projector, the level and the cycle are pytrees whose structure is
  numpy (parents, simplex nodes, held DOFs) and whose values are traced, so a
  batch of loads sets one cycle up per member (test: two loads in
  `solve_pure_batch` equal the two solves).
